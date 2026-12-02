"""Bind on first use, through the broker: when the prompt names no files,
write/delete only ever cover files the agent made this task."""

import pytest

from credentials import Signer
from main import Broker
from minter import Minter
from resources import PosixBackend
from verifier import Verifier

PROMPT = "Write me a script that converts miles to kilometres."
MAKE = {"root": ".", "recursive": False, "allowed_suffixes": [".py"], "deny_names": [],
        "max_bytes": 5000, "allow_dirs": False}
WRITE = {"root": ".", "recursive": False, "allowed_suffixes": [".py"], "deny_names": [],
         "max_bytes": 5000}
DELETE = {"root": ".", "files_only": True, "only_created_this_task": True}
READ = {"root": ".", "recursive": False, "deny_names": []}
TEMPLATES = {"make": MAKE, "write": WRITE, "delete": DELETE, "read": READ}


class FakeClassifier:
    def __init__(self, overrides=None):
        self.calls = []
        self.templates = {**TEMPLATES, **(overrides or {})}

    def __call__(self, prompt, tool_names):
        self.calls.append(list(tool_names))
        return {"reasoning": "test", "declined": [],
                "grants": [{"tool": t, "caveats": dict(self.templates[t])} for t in tool_names]}


@pytest.fixture
def setup(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "old.py").write_text("preexisting")

    def make_broker(overrides=None):
        signer = Signer("classifier-v1")
        verifier = Verifier({"classifier-v1": signer.public_key()}, PosixBackend(ws), "s")
        fake = FakeClassifier(overrides)
        broker = Broker(verifier, Minter(signer, "s", fake, tmp_path / "audit.jsonl"),
                        read_prompt=lambda: PROMPT, log=lambda m: None)
        broker.handle("next_prompt", {})
        return broker, fake
    return ws, make_broker


def creds(broker, *tools):
    return broker.handle("request_credentials", {"tools": list(tools)})


def call(broker, tool, cred, **args):
    return broker.handle("call_tool", {"tool": tool, "args": args, "credential": cred})


def test_write_and_delete_declined_until_a_file_is_made(setup):
    ws, make_broker = setup
    broker, fake = make_broker()
    reply = creds(broker, "write", "delete", "read")
    assert set(reply["declined"]) == {"write", "delete"}
    assert "make first" in reply["declined"]["write"]
    assert reply["credentials"]["read"]["caveats"]["paths"] == []
    assert fake.calls == [["write", "delete", "read"]]


def test_bind_on_first_use(setup):
    ws, make_broker = setup
    broker, fake = make_broker()
    make = creds(broker, "make")["credentials"]["make"]
    assert make["caveats"]["max_uses"] == 1 and "paths" not in make["caveats"]
    assert call(broker, "make", make, path="convert.py", content="x")["ok"]

    write = creds(broker, "write")["credentials"]["write"]
    delete = creds(broker, "delete")["credentials"]["delete"]
    read = creds(broker, "read")["credentials"]["read"]
    for cred in (write, delete, read):
        assert cred["caveats"]["paths"] == ["convert.py"]

    assert call(broker, "write", write, path="convert.py", content="y")["ok"]
    assert call(broker, "read", read, path="convert.py") == {"ok": True, "output": "y"}
    for tool, args in [("write", {"path": "old.py", "content": ""}), ("read", {"path": "old.py"}),
                       ("delete", {"path": "old.py"})]:
        reply = call(broker, tool, {"write": write, "read": read, "delete": delete}[tool], **args)
        assert not reply["ok"] and "caveat paths" in reply["error"]
    assert (ws / "old.py").read_text() == "preexisting"


def test_second_file_needs_a_new_make_from_the_classifier(setup):
    ws, make_broker = setup
    broker, fake = make_broker()
    first = creds(broker, "make")["credentials"]["make"]
    assert creds(broker, "make")["credentials"]["make"] == first  # unused: same credential
    assert call(broker, "make", first, path="a.py", content="a")["ok"]
    reply = call(broker, "make", first, path="b.py", content="b")
    assert not reply["ok"] and "caveat max_uses" in reply["error"]

    second = creds(broker, "make")["credentials"]["make"]
    assert second["id"] != first["id"]
    assert fake.calls == [["make"], ["make"]]
    assert call(broker, "make", second, path="b.py", content="b")["ok"]
    assert creds(broker, "write")["credentials"]["write"]["caveats"]["paths"] == ["a.py", "b.py"]


def test_classifier_cannot_lift_single_use_make(setup):
    ws, make_broker = setup
    broker, _ = make_broker({"make": {**MAKE, "max_uses": 50}})
    assert creds(broker, "make")["credentials"]["make"]["caveats"]["max_uses"] == 1


def test_named_files_use_classifier_paths(setup):
    ws, make_broker = setup
    (ws / "notes.py").write_text("n")
    broker, _ = make_broker({"write": {**WRITE, "paths": ["notes.py"]}})
    write = creds(broker, "write")["credentials"]["write"]
    assert write["caveats"]["paths"] == ["notes.py"]
    assert call(broker, "write", write, path="notes.py", content="new")["ok"]
    reply = call(broker, "write", write, path="old.py", content="")
    assert not reply["ok"] and "caveat paths" in reply["error"]


def test_credentials_rebind_within_root_only(setup):
    ws, make_broker = setup
    (ws / "src").mkdir()
    broker, _ = make_broker({"write": {**WRITE, "root": "src"}})
    make = creds(broker, "make")["credentials"]["make"]
    assert call(broker, "make", make, path="top.py", content="x")["ok"]
    # top.py is outside write's root, so write still has nothing to cover.
    assert "write" in creds(broker, "write")["declined"]
