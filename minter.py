"""Minter: turns classifier proposals into signed credentials (trusted side only).

1. propose(): ask the classifier, validate its output strictly
   (caveats.validate_proposal). Any problem means nothing is granted.
2. bind(): code-only rules applied on top of the classifier's caveats, so the
   LLM can't skip them (exact-file binding, single-use make).
3. issue(): fill in every field the LLM must not control (id, key_id, subject,
   task_hash, issued_at) and sign. The classifier's reasoning goes to the
   audit log, keyed by credential id, never into a credential.
"""

import json
import time
from pathlib import Path
from typing import Callable

from caveats import CaveatError, check_caveats, inside, validate_proposal
from credentials import Signer, task_hash

Proposer = Callable[[str, list[str]], dict]


def bind(tool: str, template: dict, created_paths: set[str]) -> dict | str:
    """Caveats to sign, or a decline reason. `template` is validated classifier output.

    - If the classifier set `paths`, the prompt named the files: use them as is.
    - Otherwise make is single-use, so each new file goes back through the
      classifier, and read/write/delete cover only files made this task.
    """
    cav = dict(template)
    if "paths" in cav:
        return check_caveats(tool, cav)
    if tool == "make":
        cav["max_uses"] = 1
        return check_caveats(tool, cav)
    paths = sorted(p for p in created_paths if inside(p, cav["root"]))
    if not paths and tool in ("write", "delete"):
        return (f"the request names no files and none have been created in this task yet, "
                f"so {tool} has nothing to cover; create the file with make first")
    cav["paths"] = paths  # empty for read: it can still list, but not open files
    return check_caveats(tool, cav)


class Minter:
    def __init__(self, signer: Signer, session_id: str, propose: Proposer, audit_path,
                 warn: Callable[[str], None] = lambda message: None):
        self.signer = signer
        self.session_id = session_id
        self._propose = propose
        self.audit_path = Path(audit_path)
        self.warn = warn

    def _audit(self, **event) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": int(time.time()), **event}) + "\n")

    def propose(self, prompt: str, tool_names: list[str]) -> tuple[dict, dict, str]:
        """Returns ({tool: caveats}, {tool: decline reason}, reasoning). Fails closed:
        every requested tool ends up in exactly one of the two dicts."""
        th = task_hash(prompt)
        grants, declined = {}, {}
        try:
            raw = self._propose(prompt, list(tool_names))
        except Exception as exc:  # any failure means no credentials
            reasoning = f"classifier unavailable ({exc})"
            self._audit(event="classifier_error", task_hash=th, tools=tool_names, error=str(exc))
        else:
            try:
                grants, declined, reasoning = validate_proposal(raw, tool_names)
            except CaveatError as exc:
                reasoning = f"classifier output was rejected ({exc})"
                self._audit(event="rejected_output", task_hash=th, tools=tool_names,
                            error=str(exc), output=repr(raw)[:4000])

        for tool, cav in grants.items():
            if cav["root"] == "." and cav.get("recursive") and "paths" not in cav:
                message = f"classifier granted {tool} over the whole workspace, recursively"
                self.warn(message)
                self._audit(event="warning", task_hash=th, tool=tool, message=message,
                            caveats=cav, reasoning=reasoning)
        reasons = {}
        for tool in tool_names:
            if tool not in grants:
                reasons[tool] = declined.get(tool) or reasoning or "the classifier did not grant it"
                self._audit(event="decline", tool=tool, task_hash=th, reason=reasons[tool])
        return grants, reasons, reasoning

    def issue(self, prompt: str, tool: str, caveats: dict, reasoning: str) -> dict:
        th = task_hash(prompt)
        cred = self.signer.issue(self.session_id, th, tool, caveats)
        self._audit(event="mint", credential_id=cred["id"], tool=tool, subject=self.session_id,
                    task_hash=th, caveats=caveats, reasoning=reasoning)
        return cred
