"""Crash-conscious, symlink-resistant small artifact writes and reads."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Iterator, NoReturn

from .journal_errors import JournalCapacityError, JournalConflictError, JournalIntegrityError


class AtomicWriteError(OSError):
    """Base error for an unsafe or failed atomic artifact operation."""


class AtomicWriteConflict(AtomicWriteError, FileExistsError):
    """A create-only write found an existing destination."""


def _target_path(path: str | os.PathLike[str]) -> Path:
    target = Path(path).expanduser()
    if not target.name or target.name in {".", ".."}:
        raise AtomicWriteError(f"invalid artifact target: {path!r}")
    return target.absolute()


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(
    path: str | os.PathLike[str],
    payload: bytes,
    *,
    overwrite: bool = False,
    mode: int = 0o600,
) -> Path:
    """Atomically publish bytes, create-only unless ``overwrite`` is explicit."""

    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if mode & ~0o777:
        raise ValueError("mode must contain only permission bits")
    target = _target_path(path)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise AtomicWriteError(f"refusing symlink destination: {target}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=parent
    )
    temporary = Path(temporary_name)
    published = False
    try:
        os.fchmod(descriptor, mode)
        raw_descriptor = descriptor
        descriptor = -1
        with os.fdopen(raw_descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

        if overwrite:
            if target.is_symlink():
                raise AtomicWriteError(f"refusing symlink destination: {target}")
            os.replace(temporary, target)
        else:
            try:
                os.link(temporary, target, follow_symlinks=False)
            except FileExistsError as exc:
                raise AtomicWriteConflict(f"artifact already exists: {target}") from exc
            temporary.unlink()
        published = True
        _fsync_directory(parent)
        return target
    except OSError as exc:
        if isinstance(exc, AtomicWriteError):
            raise
        raise AtomicWriteError(f"cannot atomically publish {target}: {exc}") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if not published:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def atomic_write_json(
    path: str | os.PathLike[str],
    value: Any,
    *,
    overwrite: bool = False,
    mode: int = 0o600,
) -> Path:
    """Publish deterministic UTF-8 JSON with a trailing newline."""

    try:
        encoded = (
            json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AtomicWriteError(f"value is not canonical JSON: {exc}") from exc
    return atomic_write_bytes(path, encoded, overwrite=overwrite, mode=mode)


def stable_read_bytes(path: str | os.PathLike[str]) -> bytes:
    """Read one unchanged regular file without following a final symlink."""

    target = _target_path(path)
    try:
        before = os.lstat(target)
    except OSError as exc:
        raise AtomicWriteError(f"cannot stat artifact {target}: {exc}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise AtomicWriteError(f"artifact is not a regular file: {target}")
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(target, flags)
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            payload = stream.read()
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise AtomicWriteError(f"cannot read artifact {target}: {exc}") from exc
    if (before.st_dev, before.st_ino, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
    ):
        raise AtomicWriteError(f"artifact changed while being read: {target}")
    return payload


# Authenticated journal primitives retain the historical inode and mode checks.
def _journal_fail(message: str) -> NoReturn:
    raise JournalIntegrityError(message)

def _journal_identity(status: os.stat_result) -> tuple[int, int]:
    return (status.st_dev, status.st_ino)

def _journal_stable_file(status: os.stat_result) -> tuple[int, ...]:
    return (status.st_dev, status.st_ino, status.st_mode, status.st_uid, status.st_nlink, status.st_size, status.st_mtime_ns, status.st_ctime_ns)

def _journal_directory_status(path: Path, where: str, *, private: bool=True) -> os.stat_result:
    try:
        status = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f'cannot inspect {where}') from error
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.geteuid() or (private and status.st_mode & 18):
        _journal_fail(f'{where} must be a current-UID directory with no shared writers')
    return status

def _journal_directory_flags() -> int:
    return os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)

def _journal_open_directory(path: Path, where: str, *, private: bool=True) -> tuple[int, tuple[int, int]]:
    named = _journal_directory_status(path, where, private=private)
    try:
        descriptor = os.open(path, _journal_directory_flags())
    except OSError as error:
        raise JournalIntegrityError(f'cannot safely open {where}') from error
    try:
        held = os.fstat(descriptor)
        if not stat.S_ISDIR(held.st_mode) or _journal_identity(held) != _journal_identity(named) or held.st_uid != os.geteuid() or (private and held.st_mode & 18):
            _journal_fail(f'{where} changed while opening')
        return (descriptor, _journal_identity(held))
    except BaseException:
        os.close(descriptor)
        raise

def _journal_reauthenticate_directory(path: Path, descriptor: int, identity: tuple[int, int], where: str, *, private: bool=True) -> None:
    held = os.fstat(descriptor)
    named = _journal_directory_status(path, where, private=private)
    if _journal_identity(held) != identity or _journal_identity(named) != identity:
        _journal_fail(f'{where} identity changed')

def _journal_fsync_directory(path: Path, where: str, *, private: bool=True) -> None:
    (descriptor, identity) = _journal_open_directory(path, where, private=private)
    try:
        os.fsync(descriptor)
        _journal_reauthenticate_directory(path, descriptor, identity, where, private=private)
    finally:
        os.close(descriptor)

def _journal_ensure_directory(path: Path, where: str) -> None:
    created = False
    try:
        os.mkdir(path, 448)
        created = True
    except FileExistsError:
        pass
    _journal_directory_status(path, where)
    if created:
        _journal_fsync_directory(path.parent, f'{where} parent')

def _journal_read_regular(path: Path, *, maximum: int, where: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise JournalIntegrityError(f'cannot safely open {where}') from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid() or before.st_nlink != 1 or (stat.S_IMODE(before.st_mode) != 256) or (not 0 <= before.st_size <= maximum):
            _journal_fail(f'{where} must be a read-only current-UID single-link bounded regular file')
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                _journal_fail(f'{where} was truncated while reading')
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _journal_fail(f'{where} grew while reading')
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _journal_stable_file(before) != _journal_stable_file(after):
        _journal_fail(f'{where} changed while reading')
    try:
        named = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f'{where} pathname disappeared') from error
    if _journal_stable_file(named) != _journal_stable_file(after):
        _journal_fail(f'{where} pathname no longer identifies the authenticated inode')
    return b''.join(chunks)

def _journal_hash_regular(path: Path, *, maximum: int, where: str) -> tuple[str, int]:
    """Authenticate one file while retaining only a streaming SHA-256."""
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise JournalIntegrityError(f'cannot safely open {where}') from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid() or before.st_nlink != 1 or (stat.S_IMODE(before.st_mode) != 256) or (not 0 <= before.st_size <= maximum):
            _journal_fail(f'{where} must be a read-only current-UID single-link bounded regular file')
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                _journal_fail(f'{where} was truncated while hashing')
            digest.update(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _journal_fail(f'{where} grew while hashing')
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _journal_stable_file(before) != _journal_stable_file(after):
        _journal_fail(f'{where} changed while hashing')
    try:
        named = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f'{where} pathname disappeared') from error
    if _journal_stable_file(named) != _journal_stable_file(after):
        _journal_fail(f'{where} pathname no longer identifies the authenticated inode')
    return (digest.hexdigest(), before.st_size)

def _journal_snapshot_directory(path: Path, where: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    _journal_directory_status(path, where)
    try:
        entries = tuple(path.iterdir())
    except OSError as error:
        raise JournalIntegrityError(f'cannot enumerate {where}') from error
    rows: list[tuple[str, tuple[int, ...]]] = []
    for entry in entries:
        try:
            status = entry.lstat()
        except OSError as error:
            raise JournalIntegrityError(f'cannot inspect {where} entry') from error
        rows.append((entry.name, _journal_stable_file(status)))
    return tuple(sorted(rows))

def publish_journal_bytes(path: Path, raw: bytes, *, where: str, conflict_on_difference: bool, maximum: int) -> bool:
    """Publish exact bytes; return whether this call created the target."""
    if len(raw) > maximum:
        raise JournalCapacityError(f'{where} exceeds max_artifact_bytes')
    try:
        path.lstat()
    except FileNotFoundError:
        pass
    else:
        current = _journal_read_regular(path, maximum=maximum, where=where)
        if current == raw:
            return False
        if conflict_on_difference:
            raise JournalConflictError(f'immutable {where} is already committed to different bytes')
        _journal_fail(f'content-addressed {where} has unexpected bytes')
    (descriptor, temporary_name) = tempfile.mkstemp(dir=path.parent, prefix='.segmented-stage-', suffix='.tmp')
    temporary = Path(temporary_name)
    temporary_identity: tuple[int, int] | None = None
    published_identity: tuple[int, int] | None = None
    linked = False
    try:
        offset = 0
        while offset < len(raw):
            written = os.write(descriptor, raw[offset:])
            if written <= 0:
                raise OSError(f'short write while staging {where}')
            offset += written
        os.fchmod(descriptor, 256)
        os.fsync(descriptor)
        staged = os.fstat(descriptor)
        temporary_identity = _journal_identity(staged)
        if not stat.S_ISREG(staged.st_mode) or staged.st_uid != os.geteuid() or staged.st_nlink != 1 or (staged.st_size != len(raw)) or (stat.S_IMODE(staged.st_mode) != 256):
            raise OSError(f'staged {where} inode is invalid')
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError:
            current = _journal_read_regular(path, maximum=maximum, where=where)
            if current == raw:
                return False
            if conflict_on_difference:
                raise JournalConflictError(f'immutable {where} is already committed to different bytes')
            _journal_fail(f'content-addressed {where} has unexpected bytes')
        linked = True
        published = path.lstat()
        if _journal_identity(published) != temporary_identity or published.st_nlink != 2:
            raise OSError(f'published {where} inode does not match its stage')
        published_identity = temporary_identity
        temporary.unlink()
        temporary_identity = None
        _journal_fsync_directory(path.parent, f'{where} parent')
        final = path.lstat()
        if final.st_nlink != 1 or _journal_read_regular(path, maximum=maximum, where=where) != raw:
            raise OSError(f'published {where} failed final authentication')
        return True
    except BaseException:
        if linked and published_identity is not None:
            try:
                current = path.lstat()
                if _journal_identity(current) == published_identity:
                    path.unlink()
                    _journal_fsync_directory(path.parent, f'{where} parent')
            except OSError:
                pass
        raise
    finally:
        os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def locked_journal_directory(
    path: Path, where: str, *, shared: bool = False,
    expected_identity: tuple[int, int] | None = None,
) -> Iterator[None]:
    """Hold and reauthenticate the directory inode for one journal operation."""
    import fcntl

    descriptor, identity = _journal_open_directory(path, where)
    try:
        if expected_identity is not None and identity != expected_identity:
            _journal_fail('read-only journal root identity changed')
        fcntl.flock(descriptor, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        _journal_reauthenticate_directory(path, descriptor, identity, where)
        yield
        _journal_reauthenticate_directory(path, descriptor, identity, where)
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)
