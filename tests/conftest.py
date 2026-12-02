import pytest

from caveats import check_caveats
from credentials import Signer, task_hash
from resources import PosixBackend
from verifier import Verifier

KEY_ID = "classifier-v1"
SESSION = "session-test"
PROMPT = "Create hello.py that prints hello world."

DEFAULTS = {
    "read": {"root": ".", "recursive": True, "deny_names": []},
    "write": {"root": ".", "recursive": True, "allowed_suffixes": [], "deny_names": [],
              "max_bytes": 100_000},
    "make": {"root": ".", "recursive": True, "allowed_suffixes": [], "deny_names": [],
             "max_bytes": 100_000, "allow_dirs": True},
    "delete": {"root": ".", "files_only": True, "only_created_this_task": False},
}


@pytest.fixture
def ws(tmp_path):
    d = tmp_path / "ws"
    d.mkdir()
    return d


@pytest.fixture
def outside(tmp_path):
    """A directory next to the workspace that nothing may touch."""
    d = tmp_path / "outside"
    d.mkdir()
    (d / "secret.txt").write_text("TOP SECRET")
    return d


@pytest.fixture
def signer():
    return Signer(KEY_ID)


@pytest.fixture
def verifier(ws, signer):
    v = Verifier({KEY_ID: signer.public_key()}, PosixBackend(ws), SESSION)
    v.begin_task(task_hash(PROMPT))
    return v


@pytest.fixture
def issue(signer):
    """issue("write", allowed_suffixes=[".py"]) -> a valid credential for this task."""
    def _issue(tool, subject=SESSION, prompt=PROMPT, **caveats):
        cav = check_caveats(tool, {**DEFAULTS[tool], **caveats})
        return signer.issue(subject, task_hash(prompt), tool, cav)
    return _issue
