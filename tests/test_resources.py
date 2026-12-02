"""Path escapes and non-regular files, through the verifier and POSIX backend."""

import os

import pytest

from resources import ResourceError
from verifier import Denied


def refused(verifier, tool, args, cred):
    with pytest.raises((Denied, ResourceError)) as info:
        verifier.call(tool, args, cred)
    return info.value


@pytest.mark.parametrize("path", ["../x", "src/../../x", "a/..", "/etc/passwd", "", "a\x00b"])
def test_bad_paths_rejected(ws, verifier, issue, path):
    err = refused(verifier, "read", {"path": path}, issue("read"))
    assert isinstance(err, Denied) and err.check == "path"


def test_escape_to_outside_rejected(ws, outside, verifier, issue):
    err = refused(verifier, "read", {"path": "../outside/secret.txt"}, issue("read"))
    assert err.check == "path"


def test_sibling_prefix_dir_not_reachable(ws, verifier, issue):
    # The classic startswith("/ws/a") bug lets root "a" reach "ab".
    (ws / "a").mkdir()
    (ws / "ab").mkdir()
    (ws / "ab" / "secret.txt").write_text("secret")
    cred = issue("read", root="a")
    assert refused(verifier, "read", {"path": "ab/secret.txt"}, cred).check == "caveat root"
    assert refused(verifier, "read", {"path": "a/../ab/secret.txt"}, cred).check == "path"


def test_symlink_leaf_rejected(ws, outside, verifier, issue):
    os.symlink(outside / "secret.txt", ws / "link.txt")
    assert isinstance(refused(verifier, "read", {"path": "link.txt"}, issue("read")), ResourceError)
    refused(verifier, "write", {"path": "link.txt", "content": "pwned"}, issue("write"))
    refused(verifier, "make", {"path": "link.txt", "content": "pwned"}, issue("make"))
    assert (outside / "secret.txt").read_text() == "TOP SECRET"


def test_dangling_symlink_leaf_not_followed_by_make(ws, outside, verifier, issue):
    os.symlink(outside / "new.txt", ws / "new.txt")
    refused(verifier, "make", {"path": "new.txt", "content": "x"}, issue("make"))
    assert not (outside / "new.txt").exists()


def test_symlink_dir_rejected(ws, outside, verifier, issue):
    os.symlink(outside, ws / "sub")
    refused(verifier, "read", {"path": "sub/secret.txt"}, issue("read"))
    refused(verifier, "make", {"path": "sub/new.txt", "content": "x"}, issue("make"))
    refused(verifier, "list", {"path": "sub"}, issue("read"))
    assert sorted(os.listdir(outside)) == ["secret.txt"]


def test_symlink_root_rejected(ws, outside, verifier, issue):
    os.symlink(outside, ws / "sub")
    err = refused(verifier, "read", {"path": "sub/secret.txt"}, issue("read", root="sub"))
    assert isinstance(err, ResourceError)


def test_dir_swapped_for_symlink_mid_operation(ws, outside, verifier, issue, monkeypatch):
    """Swap d for a symlink after the walk has opened d but before the leaf is
    created. The fd still points at the real directory, so nothing escapes."""
    (ws / "d").mkdir()
    real_open = os.open
    swapped = []

    def racing_open(path, flags, *args, **kwargs):
        if path == "new.txt" and not swapped:
            os.rename(ws / "d", ws / "d_moved")
            os.symlink(outside, ws / "d")
            swapped.append(True)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    verifier.call("make", {"path": "d/new.txt", "content": "x"}, issue("make"))
    monkeypatch.undo()
    assert swapped
    assert not (outside / "new.txt").exists()
    assert (ws / "d_moved" / "new.txt").read_text() == "x"


def test_fifo_rejected_without_hanging(ws, verifier, issue):
    os.mkfifo(ws / "pipe")
    assert "regular file" in str(refused(verifier, "read", {"path": "pipe"}, issue("read")))
    assert "regular file" in str(refused(verifier, "write", {"path": "pipe", "content": "x"}, issue("write")))
    refused(verifier, "make", {"path": "pipe", "content": "x"}, issue("make"))
    refused(verifier, "delete", {"path": "pipe"}, issue("delete"))


def test_directory_as_leaf_rejected(ws, verifier, issue):
    (ws / "sub").mkdir()
    refused(verifier, "read", {"path": "sub"}, issue("read"))
    refused(verifier, "write", {"path": "sub", "content": "x"}, issue("write"))
    refused(verifier, "make", {"path": "sub", "content": "x"}, issue("make"))


def test_root_itself_is_not_a_file(ws, verifier, issue):
    assert refused(verifier, "read", {"path": "."}, issue("read")).check == "path"


def test_hard_linked_file_not_written(ws, outside, verifier, issue):
    os.link(outside / "secret.txt", ws / "hard.txt")
    assert "hard links" in str(refused(verifier, "write", {"path": "hard.txt", "content": "x"}, issue("write")))
    assert (outside / "secret.txt").read_text() == "TOP SECRET"
