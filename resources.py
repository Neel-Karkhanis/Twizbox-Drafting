"""Resource backends: the only code that touches storage.

The verifier talks in terms of a root and a path relative to it, both given as
lists of components. A backend turns those into operations. PosixBackend does
it with directory fds; a Twizzler backend would map the same calls onto objects
and gates.
"""

import errno
import os
import stat
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Callable

ResourceId = tuple  # opaque to callers; (st_dev, st_ino) for POSIX


class ResourceError(Exception):
    """The operation can't be done on this resource."""


def split_path(path) -> list[str]:
    """Agent path -> components. '.' (the root itself) gives []."""
    if not isinstance(path, str) or not path:
        raise ResourceError("path must be a non-empty string")
    if "\x00" in path:
        raise ResourceError("path contains a NUL byte")
    if path.startswith("/"):
        raise ResourceError("absolute paths are not allowed")
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ResourceError("'..' is not allowed in paths")
    return parts


class ResourceBackend(ABC):
    @abstractmethod
    def read(self, root: list[str], rel: list[str], limit: int) -> bytes:
        """Contents of an existing regular file. Raises if larger than limit."""

    @abstractmethod
    def list(self, root: list[str], rel: list[str]) -> list[tuple[str, str]]:
        """(name, kind) for each entry of a directory; kind is file/dir/other."""

    @abstractmethod
    def write(self, root: list[str], rel: list[str], data: bytes) -> ResourceId:
        """Replace the contents of an existing regular file."""

    @abstractmethod
    def create(
        self, root: list[str], rel: list[str], data: bytes, make_parents: bool,
        record: Callable[[ResourceId], None],
    ) -> None:
        """Create a new file (never an existing one). Calls record() for each
        directory and file it creates."""

    @abstractmethod
    def delete(
        self, root: list[str], rel: list[str], check: Callable[[ResourceId, str], None]
    ) -> ResourceId:
        """Delete a file or empty directory. check(id, kind) runs first and may
        raise to refuse."""


# --- POSIX ------------------------------------------------------------------

_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _CLOEXEC
_LEAF_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | _CLOEXEC
_ERRORS = {
    errno.ELOOP: "is a symlink",
    errno.ENOTDIR: "a path component is a symlink or not a directory",
    errno.ENXIO: "is not a regular file",
    errno.EISDIR: "is a directory",
    errno.EEXIST: "already exists",
    errno.ENOENT: "does not exist",
    errno.ENOTEMPTY: "directory is not empty",
}


def _rid(st: os.stat_result) -> ResourceId:
    return (st.st_dev, st.st_ino)


def _require_regular(fd: int) -> os.stat_result:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ResourceError("is not a regular file")
    return st


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


@contextmanager
def _os_errors(path: list[str]):
    try:
        yield
    except ResourceError as exc:
        raise ResourceError(f"{'/'.join(path) or '.'}: {exc}") from None
    except OSError as exc:
        reason = _ERRORS.get(exc.errno, exc.strerror or str(exc))
        raise ResourceError(f"{'/'.join(path) or '.'}: {reason}") from None


class PosixBackend(ResourceBackend):
    def __init__(self, base):
        # Trusted, set by the operator; never derived from agent input.
        self.base = os.fspath(base)

    @contextmanager
    def _walk(self, root, sub, record=None):
        """fd of base/root/sub, opening each component relative to its parent
        with O_NOFOLLOW. If record is given, missing parts of sub are created."""
        fd = os.open(self.base, os.O_RDONLY | os.O_DIRECTORY | _CLOEXEC)
        try:
            for i, name in enumerate(root + sub):
                try:
                    child = os.open(name, _DIR_FLAGS, dir_fd=fd)
                except FileNotFoundError:
                    if record is None or i < len(root):
                        raise
                    os.mkdir(name, 0o755, dir_fd=fd)
                    child = os.open(name, _DIR_FLAGS, dir_fd=fd)
                    record(_rid(os.fstat(child)))
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    def read(self, root, rel, limit):
        with _os_errors(rel), self._walk(root, rel[:-1]) as parent:
            fd = os.open(rel[-1], os.O_RDONLY | _LEAF_FLAGS, dir_fd=parent)
            try:
                st = _require_regular(fd)
                if st.st_size > limit:
                    raise ResourceError(f"larger than the {limit:,}-byte read limit")
                chunks, total = [], 0
                while chunk := os.read(fd, 65536):
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > limit:
                        raise ResourceError(f"larger than the {limit:,}-byte read limit")
                return b"".join(chunks)
            finally:
                os.close(fd)

    def list(self, root, rel):
        with _os_errors(rel), self._walk(root, rel) as fd:
            entries = []
            for name in sorted(os.listdir(fd)):
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                kind = "dir" if stat.S_ISDIR(st.st_mode) else (
                    "file" if stat.S_ISREG(st.st_mode) else "other")
                entries.append((name, kind))
            return entries

    def write(self, root, rel, data):
        with _os_errors(rel), self._walk(root, rel[:-1]) as parent:
            # No O_TRUNC/O_CREAT here: truncate only after fstat says it's a
            # regular file. O_NONBLOCK makes a FIFO fail (ENXIO) instead of hang.
            fd = os.open(rel[-1], os.O_WRONLY | _LEAF_FLAGS, dir_fd=parent)
            try:
                st = _require_regular(fd)
                if st.st_nlink > 1:
                    raise ResourceError("file has other hard links")
                os.ftruncate(fd, 0)
                _write_all(fd, data)
                return _rid(st)
            finally:
                os.close(fd)

    def create(self, root, rel, data, make_parents, record):
        with _os_errors(rel), self._walk(root, rel[:-1], record if make_parents else None) as parent:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _LEAF_FLAGS
            fd = os.open(rel[-1], flags, 0o644, dir_fd=parent)
            try:
                record(_rid(_require_regular(fd)))
                _write_all(fd, data)
            finally:
                os.close(fd)

    def delete(self, root, rel, check):
        with _os_errors(rel), self._walk(root, rel[:-1]) as parent:
            st = os.stat(rel[-1], dir_fd=parent, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                kind = "file"
            elif stat.S_ISDIR(st.st_mode):
                kind = "dir"
            else:
                raise ResourceError("is not a regular file or directory")
            check(_rid(st), kind)
            # POSIX has no unlink-by-fd, so another process could swap the name
            # between the stat and the unlink. Both use the same parent fd, so
            # this can't leave root, but it could remove an entry that check()
            # never saw. The agent itself can't race here: the broker handles
            # its calls one at a time.
            if kind == "file":
                os.unlink(rel[-1], dir_fd=parent)
            else:
                os.rmdir(rel[-1], dir_fd=parent)
            return _rid(st)
