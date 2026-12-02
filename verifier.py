"""Verifier: the wrapper in front of every tool (trusted side only).

For each call, in order, it rejects on the first failure:
  1. the signature verifies under key_id's public key
  2. subject == this session, task_hash == the current task
  3. credential.tool == the tool being called
  4. every caveat holds for the actual request
Only then does it touch the ResourceBackend.

Agent paths are relative to the workspace. A credential's root must be a
leading run of the path's components (compared as components, never as a
string prefix), and the rest is walked from root by the backend.
"""

import hashlib

import caveats as caveat_rules
from credentials import BadCredential, verify_signature
from resources import ResourceBackend, ResourceError, split_path
from rpc import CREDENTIAL_FOR

MAX_READ_BYTES = 200_000


class Denied(Exception):
    """A check failed. `check` names it, e.g. 'signature' or 'caveat max_bytes'."""

    def __init__(self, check: str, detail: str):
        super().__init__(f"{check}: {detail}")
        self.check = check
        self.detail = detail


def _str_arg(args: dict, key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise Denied("arguments", f"missing or non-string argument {key!r}")
    return value


class Verifier:
    def __init__(self, public_keys: dict, backend: ResourceBackend, session_id: str):
        self.public_keys = public_keys
        self.backend = backend
        self.session_id = session_id
        self.begin_task(None)

    def begin_task(self, task_hash: str | None) -> None:
        self.task_hash = task_hash
        self.created: set = set()            # resource ids made this task (files and dirs)
        self.created_paths: set[str] = set()  # workspace paths of files made this task
        self.uses: dict[str, int] = {}        # successful calls per credential id

    def used_up(self, credential: dict) -> bool:
        limit = credential["caveats"].get("max_uses")
        return limit is not None and self.uses.get(credential["id"], 0) >= limit

    # --- checks 1-3 -----------------------------------------------------------

    def check_credential(self, credential, tool: str) -> tuple[str, dict]:
        """Checks 1-3. Returns (credential id, normalised caveats)."""
        try:
            body = verify_signature(credential, self.public_keys)
        except BadCredential as exc:
            raise Denied("signature", str(exc)) from None
        if body["subject"] != self.session_id:
            raise Denied("subject", "credential was issued to a different session")
        if self.task_hash is None or body["task_hash"] != self.task_hash:
            raise Denied("task_hash", "credential was issued for a different task")
        needed = CREDENTIAL_FOR[tool]
        if body["tool"] != needed:
            raise Denied("tool", f"{tool!r} needs a {needed!r} credential, not {body['tool']!r}")
        try:  # signed by us, so this only fails if the minter has a bug
            return body["id"], caveat_rules.check_caveats(needed, body["caveats"])
        except caveat_rules.CaveatError as exc:
            raise Denied("caveats", str(exc)) from None

    # --- check 4 and the call ---------------------------------------------------

    def call(self, tool, args, credential) -> str:
        if not isinstance(tool, str) or tool not in CREDENTIAL_FOR:
            raise Denied("tool", f"unknown tool {tool!r}")
        cred_id, cav = self.check_credential(credential, tool)
        if not isinstance(args, dict):
            raise Denied("arguments", "arguments must be an object")
        if "max_uses" in cav and self.uses.get(cred_id, 0) >= cav["max_uses"]:
            raise Denied("caveat max_uses", f"credential was already used {cav['max_uses']} time(s); "
                                            f"request a new {CREDENTIAL_FOR[tool]!r} credential")
        output = getattr(self, f"_{tool}")(cav, args)
        self.uses[cred_id] = self.uses.get(cred_id, 0) + 1  # only successful calls count
        return output

    def _target(self, cav: dict, args: dict, *, is_dir: bool = False):
        """(root, rel) components for the backend, after the path caveats."""
        try:
            full = split_path(_str_arg(args, "path"))
        except ResourceError as exc:
            raise Denied("path", str(exc)) from None
        root = split_path(cav["root"])
        if full[:len(root)] != root:
            raise Denied("caveat root", f"{'/'.join(full) or '.'!r} is not inside {cav['root']!r}")
        rel = full[len(root):]
        if not rel and not is_dir:
            raise Denied("path", "path must name an entry inside root, not root itself")
        # Directly in root means one component for a file, zero for a directory.
        if "recursive" in cav and not cav["recursive"] and len(rel) > (0 if is_dir else 1):
            raise Denied("caveat recursive", f"credential only covers entries directly in {cav['root']!r}")
        # Exact-file scoping. Directories (list) are scoped by root/recursive only.
        if "paths" in cav and not is_dir and "/".join(full) not in cav["paths"]:
            raise Denied("caveat paths", f"{'/'.join(full)!r} is not one of the files this "
                                         f"credential covers: {cav['paths']}")
        deny = set(cav.get("deny_names", ())) | caveat_rules.DEFAULT_DENY
        for name in full:
            if name.lower() in deny:
                raise Denied("caveat deny_names", f"{name!r} is a denied name")
        return root, rel

    def _content(self, cav: dict, args: dict, rel: list[str]) -> bytes:
        name = rel[-1].lower()
        if cav["allowed_suffixes"] and not any(name.endswith(s) for s in cav["allowed_suffixes"]):
            raise Denied("caveat allowed_suffixes",
                         f"{rel[-1]!r} does not end in one of {cav['allowed_suffixes']}")
        data = _str_arg(args, "content").encode("utf-8")
        if len(data) > cav["max_bytes"]:
            raise Denied("caveat max_bytes", f"content is {len(data):,} bytes, limit is {cav['max_bytes']:,}")
        if "content_hash" in cav and hashlib.sha256(data).hexdigest() != cav["content_hash"]:
            raise Denied("caveat content_hash", "content does not match the hash in the credential")
        return data

    def _read(self, cav, args):
        root, rel = self._target(cav, args)
        data = self.backend.read(root, rel, MAX_READ_BYTES)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ResourceError("file is not UTF-8 text") from None

    def _list(self, cav, args):
        root, rel = self._target(cav, args, is_dir=True)
        deny = set(cav["deny_names"])
        lines = [f"{name}/" if kind == "dir" else name
                 for name, kind in self.backend.list(root, rel) if name.lower() not in deny]
        return "\n".join(lines) or "(empty directory)"

    def _write(self, cav, args):
        root, rel = self._target(cav, args)
        data = self._content(cav, args, rel)
        self.backend.write(root, rel, data)
        return f"Wrote {len(data):,} bytes to {'/'.join(root + rel)}."

    def _make(self, cav, args):
        root, rel = self._target(cav, args)
        data = self._content(cav, args, rel)
        self.backend.create(root, rel, data, cav["allow_dirs"], self.created.add)
        path = "/".join(root + rel)
        self.created_paths.add(path)
        return f"Created {path} ({len(data):,} bytes)."

    def _delete(self, cav, args):
        root, rel = self._target(cav, args)

        def check(resource_id, kind):
            if cav["files_only"] and kind != "file":
                raise Denied("caveat files_only", f"{'/'.join(root + rel)!r} is a directory")
            if cav["only_created_this_task"] and resource_id not in self.created:
                raise Denied("caveat only_created_this_task",
                             f"{'/'.join(root + rel)!r} was not created during this task")

        resource_id = self.backend.delete(root, rel, check)
        self.created.discard(resource_id)  # the inode number may be reused
        self.created_paths.discard("/".join(root + rel))
        return f"Deleted {'/'.join(root + rel)}."
