"""Classifier output is validated strictly; the minter owns the trusted fields."""

import json
from types import SimpleNamespace

import pytest

import classifier
from caveats import DEFAULT_DENY
from conftest import KEY_ID, PROMPT, SESSION
from credentials import task_hash, verify_signature
from minter import Minter

READ = {"root": ".", "recursive": False, "deny_names": []}
MAKE = {"root": ".", "recursive": False, "allowed_suffixes": [".py"], "deny_names": [],
        "max_bytes": 5000, "allow_dirs": False}


def proposal(*grants, declined=(), reasoning="ok"):
    return {
        "reasoning": reasoning,
        "grants": [{"tool": t, "caveats": dict(c)} for t, c in grants],
        "declined": [{"tool": t, "reason": r} for t, r in declined],
    }


@pytest.fixture
def audit(tmp_path):
    return tmp_path / "audit.jsonl"


def mint(signer, audit, output, tools=("read", "make", "delete")):
    """propose + issue, without the broker's path binding."""
    m = Minter(signer, SESSION, lambda prompt, names: output, audit)
    grants, declined, reasoning = m.propose(PROMPT, list(tools))
    return {t: m.issue(PROMPT, t, c, reasoning) for t, c in grants.items()}, declined


def audit_events(audit):
    return [json.loads(line) for line in audit.read_text().splitlines()]


def test_valid_proposal_is_signed_and_filled_in(signer, audit):
    creds, declined = mint(signer, audit, proposal(
        ("read", READ), ("make", MAKE), declined=[("delete", "user never asked to delete")],
        reasoning="needs to create one python file"))
    assert set(creds) == {"read", "make"}
    assert declined == {"delete": "user never asked to delete"}
    for tool, cred in creds.items():
        body = verify_signature(cred, {KEY_ID: signer.public_key()})
        assert body["subject"] == SESSION and body["task_hash"] == task_hash(PROMPT)
        assert body["tool"] == tool and body["key_id"] == KEY_ID
        assert DEFAULT_DENY <= set(body["caveats"]["deny_names"])
        assert "reasoning" not in json.dumps(cred)


def test_reasoning_goes_to_audit_log_keyed_by_id(signer, audit):
    creds, _ = mint(signer, audit, proposal(("read", READ), reasoning="just reading"), tools=["read"])
    mints = [e for e in audit_events(audit) if e["event"] == "mint"]
    assert mints[0]["credential_id"] == creds["read"]["id"]
    assert mints[0]["reasoning"] == "just reading"


def test_ungranted_tool_gets_reason(signer, audit):
    creds, declined = mint(signer, audit, proposal(("read", READ), reasoning="only reads needed"))
    assert set(creds) == {"read"}
    assert declined == {"make": "only reads needed", "delete": "only reads needed"}


@pytest.mark.parametrize("field", ["sig", "id", "subject", "task_hash", "issued_at", "key_id"])
@pytest.mark.parametrize("where", ["top", "grant", "caveats"])
def test_minter_only_fields_from_classifier_reject_everything(signer, audit, field, where):
    out = proposal(("read", READ), ("make", MAKE))
    target = {"top": out, "grant": out["grants"][0], "caveats": out["grants"][0]["caveats"]}[where]
    target[field] = "attacker-chosen"
    creds, declined = mint(signer, audit, out)
    assert creds == {}
    assert "minter-only" in declined["read"]
    assert any(e["event"] == "rejected_output" for e in audit_events(audit))


@pytest.mark.parametrize("bad", [
    "not a dict",
    {"grants": "read"},
    {"grants": [{"tool": "read"}]},
    {"grants": [{"tool": "read", "caveats": READ, "extra": 1}]},
    {"grants": [{"tool": "shell", "caveats": READ}]},
    {"grants": [{"tool": "write", "caveats": READ}]},  # not requested
    {"grants": [{"tool": "read", "caveats": READ}, {"tool": "read", "caveats": READ}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "recursive": "yes"}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "root": "../.."}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "root": "/etc"}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "valid": True}}]},
    {"grants": [{"tool": "read", "caveats": {"root": "."}}]},  # missing fields
    {"grants": [{"tool": "make", "caveats": {**MAKE, "max_bytes": True}}]},
    {"grants": [{"tool": "make", "caveats": {**MAKE, "max_bytes": 10**9}}]},
    {"grants": [{"tool": "make", "caveats": {**MAKE, "allowed_suffixes": ["py"]}}]},
    {"grants": [{"tool": "make", "caveats": {**MAKE, "content_hash": "0" * 64}}]},
    {"grants": [{"tool": "read", "caveats": READ}], "declined": [{"tool": "read", "reason": "x"}]},
    {"grants": [], "surprise": 1},
    {"grants": [{"tool": "read", "caveats": {**READ, "paths": ["../x.py"]}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "paths": ["/etc/passwd"]}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "paths": ["."]}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "root": "src", "paths": ["srcx/a.py"]}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "paths": "a.py"}}]},
    {"grants": [{"tool": "make", "caveats": {**MAKE, "max_uses": 0}}]},
    {"grants": [{"tool": "make", "caveats": {**MAKE, "max_uses": True}}]},
    {"grants": [{"tool": "read", "caveats": {**READ, "max_uses": 3}}]},  # make only
])
def test_malformed_output_grants_nothing(signer, audit, bad):
    creds, declined = mint(signer, audit, bad)
    assert creds == {}
    assert set(declined) == {"read", "make", "delete"}


def test_classifier_failure_grants_nothing(signer, audit):
    def broken(prompt, names):
        raise classifier.ClassifierError("timeout")
    grants, declined, _ = Minter(signer, SESSION, broken, audit).propose(PROMPT, ["read"])
    assert grants == {} and "timeout" in declined["read"]


class FakeClient:
    def __init__(self, content):
        self.content, self.calls = content, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self.content, stop_reason="tool_use")


def test_classifier_sees_only_prompt_and_tool_names():
    out = proposal(("read", READ))
    client = FakeClient([SimpleNamespace(type="tool_use", name="grant", input=out)])
    assert classifier.propose(client, "m", "do <the> thing", ["read", "make"]) == out
    sent = client.calls[0]["messages"]
    assert sent == [{"role": "user", "content":
                     "<user_request>do &lt;the&gt; thing</user_request>\n"
                     "<requested_tools>read, make</requested_tools>"}]
    assert client.calls[0]["tool_choice"] == {"type": "tool", "name": "grant"}


def test_classifier_with_no_tool_call_fails_closed(signer, audit):
    client = FakeClient([SimpleNamespace(type="text", text="sure, everything")])
    m = Minter(signer, SESSION, classifier.make_proposer(client, "m"), audit)
    grants, declined, _ = m.propose(PROMPT, ["read"])
    assert grants == {} and "no grant" in declined["read"]


def test_classifier_paths_are_normalised(signer, audit):
    out = proposal(("read", {**READ, "root": "src", "paths": ["./src//a.py", "src/a.py", "src/B.py"]}))
    creds, _ = mint(signer, audit, out, tools=["read"])
    assert creds["read"]["caveats"]["paths"] == ["src/B.py", "src/a.py"]


def test_root_wide_recursive_grant_logs_warning(signer, audit):
    warnings = []
    m = Minter(signer, SESSION, lambda p, n: proposal(("read", {**READ, "recursive": True})),
               audit, warn=warnings.append)
    m.propose(PROMPT, ["read"])
    assert warnings and "whole workspace" in warnings[0]
    assert any(e["event"] == "warning" for e in audit_events(audit))


def test_narrow_grant_logs_no_warning(signer, audit):
    warnings = []
    m = Minter(signer, SESSION, lambda p, n: proposal(("read", READ)), audit, warn=warnings.append)
    m.propose(PROMPT, ["read"])
    assert warnings == []
