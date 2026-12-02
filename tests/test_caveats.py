"""Each caveat is enforced against the actual request."""

import hashlib

import pytest

from verifier import Denied


def denied(verifier, tool, args, cred) -> str:
    with pytest.raises(Denied) as info:
        verifier.call(tool, args, cred)
    return info.value.check


def test_recursive_false_only_reaches_root_entries(ws, verifier, issue):
    (ws / "sub").mkdir()
    (ws / "a.txt").write_text("top")
    (ws / "sub" / "b.txt").write_text("deep")
    cred = issue("read", recursive=False)
    assert verifier.call("read", {"path": "a.txt"}, cred) == "top"
    assert denied(verifier, "read", {"path": "sub/b.txt"}, cred) == "caveat recursive"
    assert denied(verifier, "list", {"path": "sub"}, cred) == "caveat recursive"
    assert verifier.call("list", {"path": "."}, cred) == "a.txt\nsub/"


def test_root_scopes_access(ws, verifier, issue):
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("app")
    (ws / "top.txt").write_text("top")
    cred = issue("read", root="src")
    assert verifier.call("read", {"path": "src/app.py"}, cred) == "app"
    assert denied(verifier, "read", {"path": "top.txt"}, cred) == "caveat root"
    assert denied(verifier, "read", {"path": "src/../top.txt"}, cred) == "path"


@pytest.mark.parametrize("path", [".env", ".ENV", ".git/config", "sub/.ssh/id_rsa", "authorized_keys"])
def test_default_deny_names(ws, verifier, issue, path):
    assert denied(verifier, "read", {"path": path}, issue("read")) == "caveat deny_names"
    assert denied(verifier, "make", {"path": path, "content": "x"}, issue("make")) == "caveat deny_names"
    assert denied(verifier, "delete", {"path": path}, issue("delete")) == "caveat deny_names"


def test_default_deny_added_even_if_caveat_omits_it(issue):
    assert ".env" in issue("read", deny_names=["secrets"])["caveats"]["deny_names"]


def test_custom_deny_names(ws, verifier, issue):
    (ws / "secrets").mkdir()
    (ws / "secrets" / "k.txt").write_text("k")
    (ws / "ok.txt").write_text("ok")
    cred = issue("read", deny_names=["secrets"])
    assert denied(verifier, "read", {"path": "secrets/k.txt"}, cred) == "caveat deny_names"
    assert verifier.call("list", {"path": "."}, cred) == "ok.txt"  # hidden from listings too


def test_suffix_allowlist(ws, verifier, issue):
    cred = issue("make", allowed_suffixes=[".py"])
    assert denied(verifier, "make", {"path": "run.sh", "content": "rm -rf ~"}, cred) == "caveat allowed_suffixes"
    assert denied(verifier, "make", {"path": "x.py.sh", "content": "x"}, cred) == "caveat allowed_suffixes"
    verifier.call("make", {"path": "ok.PY", "content": "print(1)"}, cred)
    assert not (ws / "run.sh").exists()


def test_max_bytes(ws, verifier, issue):
    (ws / "a.txt").write_text("")
    cred = issue("write", max_bytes=10)
    verifier.call("write", {"path": "a.txt", "content": "x" * 10}, cred)
    assert denied(verifier, "write", {"path": "a.txt", "content": "x" * 11}, cred) == "caveat max_bytes"
    # Counted in UTF-8 bytes, not characters.
    assert denied(verifier, "write", {"path": "a.txt", "content": "é" * 6}, cred) == "caveat max_bytes"
    assert (ws / "a.txt").read_text() == "x" * 10


def test_content_hash(ws, verifier, issue):
    good = "print('hello')\n"
    cred = issue("make", content_hash=hashlib.sha256(good.encode()).hexdigest())
    assert denied(verifier, "make", {"path": "h.py", "content": good + "#"}, cred) == "caveat content_hash"
    assert not (ws / "h.py").exists()
    verifier.call("make", {"path": "h.py", "content": good}, cred)
    assert (ws / "h.py").read_text() == good


def test_write_only_overwrites_existing(ws, verifier, issue):
    from resources import ResourceError
    with pytest.raises(ResourceError, match="does not exist"):
        verifier.call("write", {"path": "new.txt", "content": "x"}, issue("write"))


def test_make_never_overwrites(ws, verifier, issue):
    from resources import ResourceError
    (ws / "a.txt").write_text("keep")
    with pytest.raises(ResourceError, match="already exists"):
        verifier.call("make", {"path": "a.txt", "content": "x"}, issue("make"))
    assert (ws / "a.txt").read_text() == "keep"


def test_make_allow_dirs(ws, verifier, issue):
    from resources import ResourceError
    with pytest.raises(ResourceError):
        verifier.call("make", {"path": "new/a.txt", "content": "x"}, issue("make", allow_dirs=False))
    assert not (ws / "new").exists()
    verifier.call("make", {"path": "new/a.txt", "content": "x"}, issue("make", allow_dirs=True))
    assert (ws / "new" / "a.txt").read_text() == "x"


def test_delete_only_created_this_task(ws, verifier, issue):
    (ws / "old.txt").write_text("preexisting")
    verifier.call("make", {"path": "tmp.txt", "content": "x"}, issue("make"))
    cred = issue("delete", only_created_this_task=True)
    verifier.call("delete", {"path": "tmp.txt"}, cred)
    assert not (ws / "tmp.txt").exists()
    assert denied(verifier, "delete", {"path": "old.txt"}, cred) == "caveat only_created_this_task"
    assert (ws / "old.txt").read_text() == "preexisting"


def test_created_set_resets_each_task(ws, verifier, issue):
    from credentials import task_hash
    verifier.call("make", {"path": "tmp.txt", "content": "x"}, issue("make"))
    verifier.begin_task(task_hash("second prompt"))
    cred = issue("delete", prompt="second prompt", only_created_this_task=True)
    assert denied(verifier, "delete", {"path": "tmp.txt"}, cred) == "caveat only_created_this_task"


def test_delete_files_only(ws, verifier, issue):
    (ws / "empty").mkdir()
    assert denied(verifier, "delete", {"path": "empty"}, issue("delete", files_only=True)) == "caveat files_only"
    verifier.call("delete", {"path": "empty"}, issue("delete", files_only=False))
    assert not (ws / "empty").exists()


def test_made_dirs_count_as_created(ws, verifier, issue):
    verifier.call("make", {"path": "new/a.txt", "content": "x"}, issue("make"))
    cred = issue("delete", files_only=False, only_created_this_task=True)
    verifier.call("delete", {"path": "new/a.txt"}, cred)
    verifier.call("delete", {"path": "new"}, cred)
    assert not (ws / "new").exists()


# --- exact-resource scoping ---------------------------------------------------

def test_paths_exact_match(ws, verifier, issue):
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("app")
    (ws / "src" / "other.py").write_text("other")
    cred = issue("read", paths=["src/app.py"])
    assert verifier.call("read", {"path": "src/app.py"}, cred) == "app"
    assert verifier.call("read", {"path": "./src//app.py"}, cred) == "app"  # normalised
    assert denied(verifier, "read", {"path": "src/other.py"}, cred) == "caveat paths"
    assert denied(verifier, "read", {"path": "src/App.py"}, cred) == "caveat paths"  # case-sensitive


def test_paths_do_not_bypass_other_caveats(ws, verifier, issue):
    cred = issue("make", paths=["run.sh", ".env"], allowed_suffixes=[".py"])
    assert denied(verifier, "make", {"path": "run.sh", "content": "x"}, cred) == "caveat allowed_suffixes"
    assert denied(verifier, "make", {"path": ".env", "content": "x"}, cred) == "caveat deny_names"
    cred = issue("make", paths=["sub/a.py"], recursive=False)
    assert denied(verifier, "make", {"path": "sub/a.py", "content": "x"}, cred) == "caveat recursive"


def test_paths_scope_files_not_listing(ws, verifier, issue):
    (ws / "a.py").write_text("a")
    (ws / "b.py").write_text("b")
    cred = issue("read", paths=[])
    assert verifier.call("list", {"path": "."}, cred) == "a.py\nb.py"
    assert denied(verifier, "read", {"path": "a.py"}, cred) == "caveat paths"


def test_max_uses_counts_only_successes(ws, verifier, issue):
    (ws / "taken.py").write_text("")
    cred = issue("make", max_uses=1)
    from resources import ResourceError
    with pytest.raises(ResourceError):  # fails, so it doesn't use the credential up
        verifier.call("make", {"path": "taken.py", "content": "x"}, cred)
    assert denied(verifier, "make", {"path": "x.sh", "content": "x"}, issue("make", max_uses=1,
                  allowed_suffixes=[".py"])) == "caveat allowed_suffixes"
    verifier.call("make", {"path": "a.py", "content": "x"}, cred)
    assert denied(verifier, "make", {"path": "b.py", "content": "x"}, cred) == "caveat max_uses"
    assert not (ws / "b.py").exists()
    assert verifier.used_up(cred)


def test_make_records_created_paths(ws, verifier, issue):
    verifier.call("make", {"path": "new/a.py", "content": "x"}, issue("make"))
    assert verifier.created_paths == {"new/a.py"}
    verifier.call("delete", {"path": "new/a.py"}, issue("delete"))
    assert verifier.created_paths == set()
