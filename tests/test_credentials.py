import copy
import json

import pytest

from conftest import KEY_ID, PROMPT, SESSION
from credentials import Signer, canonical, task_hash, verify_signature
from verifier import Denied


def denied(verifier, tool, args, cred):
    with pytest.raises(Denied) as info:
        verifier.call(tool, args, cred)
    return info.value


def test_canonical_encoding_matches_spec():
    obj = {"b": 1, "a": {"y": [1, "é"], "x": True}}
    assert canonical(obj) == json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def test_valid_credential_verifies(signer, issue):
    cred = issue("read")
    body = verify_signature(cred, {KEY_ID: signer.public_key()})
    assert body["subject"] == SESSION and body["task_hash"] == task_hash(PROMPT)
    assert len(cred["id"]) == 32 and int(cred["id"], 16) >= 0
    assert "valid" not in cred


def test_forged_signature_rejected(ws, verifier, issue):
    (ws / "a.txt").write_text("hi")
    forger = Signer(KEY_ID)  # same key_id, different key
    cred = forger.issue(SESSION, task_hash(PROMPT), "read", issue("read")["caveats"])
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "signature"


def test_garbage_signature_rejected(verifier, issue):
    cred = issue("read")
    cred["sig"] = "zz"
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "signature"


def test_tampered_caveat_rejected(ws, verifier, issue):
    (ws / "a.sh").write_text("")
    cred = issue("write", allowed_suffixes=[".py"])
    cred["caveats"]["allowed_suffixes"] = []
    assert denied(verifier, "write", {"path": "a.sh", "content": "x"}, cred).check == "signature"


@pytest.mark.parametrize("field,value", [
    ("issued_at", 0), ("id", "00" * 16), ("tool", "delete"), ("key_id", "classifier-v2"),
])
def test_tampered_field_rejected(verifier, issue, field, value):
    cred = issue("read")
    cred[field] = value
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "signature"


def test_extra_valid_field_rejected(verifier, issue):
    cred = issue("read")
    cred["valid"] = True
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "signature"


def test_wrong_subject_rejected(verifier, issue):
    cred = issue("read", subject="someone-else")
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "subject"


def test_wrong_task_hash_rejected(verifier, issue):
    cred = issue("read", prompt="a different request")
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "task_hash"


def test_credentials_expire_with_the_task(ws, verifier, issue):
    (ws / "a.txt").write_text("hi")
    cred = issue("read")
    assert verifier.call("read", {"path": "a.txt"}, cred) == "hi"
    verifier.begin_task(task_hash("next prompt"))
    assert denied(verifier, "read", {"path": "a.txt"}, cred).check == "task_hash"


def test_wrong_tool_rejected(ws, verifier, issue):
    (ws / "a.txt").write_text("hi")
    cred = issue("read")
    assert denied(verifier, "write", {"path": "a.txt", "content": "x"}, cred).check == "tool"
    assert denied(verifier, "delete", {"path": "a.txt"}, issue("make")).check == "tool"
    assert (ws / "a.txt").read_text() == "hi"


def test_list_uses_read_credential(ws, verifier, issue):
    (ws / "a.txt").write_text("hi")
    assert verifier.call("list", {"path": "."}, issue("read")) == "a.txt"


def test_credential_is_not_mutated_by_verification(ws, verifier, issue):
    (ws / "a.txt").write_text("hi")
    cred = issue("read")
    before = copy.deepcopy(cred)
    verifier.call("read", {"path": "a.txt"}, cred)
    assert cred == before
