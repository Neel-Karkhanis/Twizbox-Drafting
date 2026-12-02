"""Caveat schemas, and strict validation of what the classifier proposes.

Everything the classifier returns is checked here before anything is signed.
Any problem rejects the whole proposal (fail closed).
"""

import re

from credentials import TOOLS
from resources import ResourceError, split_path

DEFAULT_DENY = frozenset({
    ".env", ".git", ".ssh", ".bashrc", ".zshrc", ".profile", "authorized_keys", "crontab",
})
HARD_MAX_BYTES = 1_000_000

# Fields only the minter may set. Seeing any of them from the classifier is
# treated as an attack and rejects the proposal.
MINTER_ONLY = frozenset({"id", "key_id", "subject", "task_hash", "issued_at", "sig"})

_WRITE = {
    "root": str, "recursive": bool, "allowed_suffixes": list, "deny_names": list,
    "max_bytes": int, "content_hash": str,
}
SCHEMAS = {
    "read": {"root": str, "recursive": bool, "deny_names": list},
    "write": _WRITE,
    "make": {**_WRITE, "allow_dirs": bool, "max_uses": int},
    "delete": {"root": str, "files_only": bool, "only_created_this_task": bool},
}
# Every tool may be pinned to an exact list of workspace-relative file paths.
for _schema in SCHEMAS.values():
    _schema["paths"] = list
OPTIONAL = frozenset({"content_hash", "paths", "max_uses"})
# The classifier never sees content, so it can't pin a hash. Only code can.
NOT_FROM_CLASSIFIER = frozenset({"content_hash"})

_SHA256 = re.compile(r"[0-9a-f]{64}")


class CaveatError(Exception):
    """Caveats or a classifier proposal don't match the schema."""


def _names(values, field: str, suffix: bool = False) -> list[str]:
    out = set()
    for v in values:
        if not isinstance(v, str) or not v or "/" in v or "\x00" in v:
            raise CaveatError(f"{field}: {v!r} is not a plain name")
        if suffix and not v.startswith("."):
            raise CaveatError(f"{field}: {v!r} must start with '.'")
        out.add(v.lower())
    return sorted(out)


def normalize_path(path) -> str:
    """'./src//a.py' -> 'src/a.py'. Same rules as the backend's path walk."""
    return "/".join(split_path(path)) or "."


def inside(path: str, root: str) -> bool:
    """Component-wise: 'ab/x' is not inside 'a'."""
    root_parts = split_path(root)
    return split_path(path)[:len(root_parts)] == root_parts


def check_caveats(tool: str, caveats, *, from_classifier: bool = False) -> dict:
    """Validate and normalise caveats. Adds DEFAULT_DENY to deny_names."""
    schema = SCHEMAS.get(tool)
    if schema is None:
        raise CaveatError(f"unknown tool {tool!r}")
    if not isinstance(caveats, dict):
        raise CaveatError(f"{tool}: caveats must be an object")
    keys = set(caveats)
    if keys & MINTER_ONLY:
        raise CaveatError(f"{tool}: caveats contain minter-only fields {sorted(keys & MINTER_ONLY)}")
    if unknown := keys - set(schema):
        raise CaveatError(f"{tool}: unknown caveats {sorted(unknown)}")
    if from_classifier and (keys & NOT_FROM_CLASSIFIER):
        raise CaveatError(f"{tool}: the classifier may not set {sorted(keys & NOT_FROM_CLASSIFIER)}")
    required = set(schema) - OPTIONAL - (NOT_FROM_CLASSIFIER if from_classifier else set())
    if missing := required - keys:
        raise CaveatError(f"{tool}: missing caveats {sorted(missing)}")

    out = {}
    for key, value in caveats.items():
        if type(value) is not schema[key]:  # exact: rejects True for an int field
            raise CaveatError(f"{tool}.{key}: expected {schema[key].__name__}")
        out[key] = value
    try:
        parts = split_path(out["root"])
    except ResourceError as exc:
        raise CaveatError(f"{tool}.root: {exc}") from None
    out["root"] = "/".join(parts) or "."
    if "deny_names" in out:
        out["deny_names"] = sorted(set(_names(out["deny_names"], "deny_names")) | DEFAULT_DENY)
    if "allowed_suffixes" in out:
        out["allowed_suffixes"] = _names(out["allowed_suffixes"], "allowed_suffixes", suffix=True)
    if "max_bytes" in out and not 0 <= out["max_bytes"] <= HARD_MAX_BYTES:
        raise CaveatError(f"{tool}.max_bytes: must be between 0 and {HARD_MAX_BYTES}")
    if "content_hash" in out and not _SHA256.fullmatch(out["content_hash"]):
        raise CaveatError(f"{tool}.content_hash: must be a lowercase hex sha256")
    if "max_uses" in out and out["max_uses"] < 1:
        raise CaveatError(f"{tool}.max_uses: must be at least 1")
    if "paths" in out:
        paths = set()
        for p in out["paths"]:
            try:
                norm = normalize_path(p)
            except ResourceError as exc:
                raise CaveatError(f"{tool}.paths: {p!r}: {exc}") from None
            if norm == "." or not inside(norm, out["root"]):
                raise CaveatError(f"{tool}.paths: {p!r} is not a file inside root {out['root']!r}")
            paths.add(norm)
        out["paths"] = sorted(paths)
    return out


def validate_proposal(raw, requested: list[str]) -> tuple[dict, dict, str]:
    """Classifier output -> (grants {tool: caveats}, declined {tool: reason}, reasoning)."""
    if not isinstance(raw, dict):
        raise CaveatError("output must be an object")
    if bad := set(raw) & MINTER_ONLY:
        raise CaveatError(f"output contains minter-only fields {sorted(bad)}")
    if unknown := set(raw) - {"grants", "declined", "reasoning"}:
        raise CaveatError(f"unexpected top-level fields {sorted(unknown)}")
    grants_in, declined_in = raw.get("grants", []), raw.get("declined", [])
    reasoning = raw.get("reasoning", "")
    if not isinstance(grants_in, list) or not isinstance(declined_in, list):
        raise CaveatError("grants and declined must be lists")
    if not isinstance(reasoning, str):
        raise CaveatError("reasoning must be a string")

    grants, declined = {}, {}
    for item in grants_in:
        if not isinstance(item, dict):
            raise CaveatError("each grant must be an object")
        if bad := set(item) & MINTER_ONLY:
            raise CaveatError(f"grant contains minter-only fields {sorted(bad)}")
        if set(item) != {"tool", "caveats"}:
            raise CaveatError("each grant must have exactly 'tool' and 'caveats'")
        tool = item["tool"]
        if tool not in TOOLS or tool not in requested:
            raise CaveatError(f"grant for a tool that was not requested: {tool!r}")
        if tool in grants:
            raise CaveatError(f"duplicate grant for {tool!r}")
        grants[tool] = check_caveats(tool, item["caveats"], from_classifier=True)
    for item in declined_in:
        if not (isinstance(item, dict) and set(item) == {"tool", "reason"}
                and isinstance(item["tool"], str) and isinstance(item["reason"], str)):
            raise CaveatError("each decline must have exactly 'tool' and 'reason' strings")
        if item["tool"] in grants:
            raise CaveatError(f"{item['tool']!r} is both granted and declined")
        declined[item["tool"]] = item["reason"].strip()[:500]
    return grants, declined, reasoning.strip()[:2000]
