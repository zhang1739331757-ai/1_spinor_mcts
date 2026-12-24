# Historical journal format; filesystem primitives are owned by artifacts.atomic.
#!/usr/bin/env python3
'Durable immutable storage for segmented denominator-search journals. Full notes: docs/native_support_packaging_notes_v1.md.'
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Iterator, Mapping, NoReturn

from .journal_errors import (
    JournalCapacityError,
    JournalConflictError,
    JournalIntegrityError,
    JournalReadOnlyError,
    SegmentedJournalError,
)
from .atomic import (
    publish_journal_bytes, locked_journal_directory,
    _journal_directory_flags as _directory_flags,
    _journal_directory_status as _directory_status,
    _journal_ensure_directory as _ensure_directory,
    _journal_fsync_directory as _fsync_directory,
    _journal_hash_regular as _hash_regular,
    _journal_identity as _identity,
    _journal_open_directory as _open_directory,
    _journal_read_regular as _read_regular,
    _journal_reauthenticate_directory as _reauthenticate_directory,
    _journal_snapshot_directory as _snapshot_directory,
    _journal_stable_file as _stable_file,
)


RECEIPT_SCHEMA = "rational-denominator-segmented-receipt-v1"
_ARTIFACTS_DIRECTORY = "artifacts"
_RECEIPTS_DIRECTORY = "receipts"
_ARTIFACT_SUFFIX = ".bin"
_MAX_ORDINAL = 10**20 - 1
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_ARTIFACT_NAME = re.compile(r"([0-9a-f]{64})\.bin\Z")
_RECEIPT_NAME = re.compile(
    r"([0-9]{20})\.([A-Za-z0-9][A-Za-z0-9._-]{0,63})\.receipt\.json\Z"
)
_TEMPORARY_PREFIX = ".segmented-stage-"
_TEMPORARY_SUFFIX = ".tmp"












def _fail(message: str) -> NoReturn:
    raise JournalIntegrityError(message)


def _exact_positive_int(value: object, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{where} must be an exact positive integer")
    return value


def _ordinal(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_ORDINAL:
        raise ValueError(f"ordinal must be an exact integer in 0..{_MAX_ORDINAL}")
    return value


def _component(value: object, where: str) -> str:
    if type(value) is not str or _SAFE_COMPONENT.fullmatch(value) is None:
        raise ValueError(
            f"{where} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}"
        )
    return value


def _digest(value: object, where: str) -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{where} must be a lower-case SHA-256 digest")
    return value


def _validate_json_value(value: object) -> None:
    """Accept only finite, native JSON trees (not tuple/custom coercions)."""

    stack = [value]
    seen_containers: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None or type(current) in {str, bool, int}:
            continue
        if type(current) is float:
            if not math.isfinite(current):
                raise ValueError("canonical JSON cannot contain non-finite floats")
            continue
        if type(current) is list:
            identity = id(current)
            if identity in seen_containers:
                raise ValueError("canonical JSON cannot contain cyclic/shared containers")
            seen_containers.add(identity)
            stack.extend(reversed(current))
            continue
        if type(current) is dict:
            identity = id(current)
            if identity in seen_containers:
                raise ValueError("canonical JSON cannot contain cyclic/shared containers")
            seen_containers.add(identity)
            for key, item in reversed(tuple(current.items())):
                if type(key) is not str:
                    raise TypeError("canonical JSON object keys must be exact strings")
                stack.append(item)
            continue
        raise TypeError(
            f"canonical JSON cannot encode {type(current).__name__}"
        )


def canonical_json_bytes(value: object) -> bytes:
    """Return one newline-terminated deterministic UTF-8 JSON document."""

    _validate_json_value(value)
    try:
        text = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return text.encode("utf-8") + b"\n"
    except (UnicodeEncodeError, ValueError) as error:
        raise ValueError("value cannot be represented as canonical UTF-8 JSON") from error


def _payload_bytes(payload: object) -> bytes:
    if type(payload) is bytes:
        return payload
    if type(payload) is bytearray:
        return bytes(payload)
    if type(payload) is memoryview:
        return payload.tobytes()
    return canonical_json_bytes(payload)


def _reject_constant(token: str) -> NoReturn:
    raise JournalIntegrityError(f"receipt contains non-finite JSON token {token}")


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise JournalIntegrityError(f"receipt contains duplicate key {key!r}")
        result[key] = value
    return result


def _decode_canonical_json(raw: bytes) -> dict[str, object]:
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        _fail("receipt must end in exactly one newline")
    try:
        value = json.loads(
            raw[:-1].decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JournalIntegrityError("receipt is not valid UTF-8 JSON") from error
    if type(value) is not dict:
        _fail("receipt must be a JSON object")
    try:
        encoded = canonical_json_bytes(value)
    except (TypeError, ValueError) as error:
        raise JournalIntegrityError("receipt JSON tree is invalid") from error
    if encoded != raw:
        _fail("receipt is not canonical JSON")
    return value


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Portable commitment to one content-addressed payload."""

    namespace: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _component(self.namespace, "artifact namespace")
        _digest(self.sha256, "artifact SHA-256")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError("artifact size_bytes must be an exact non-negative integer")


@dataclass(frozen=True, slots=True)
class ReceiptRecord:
    """One authenticated ordinal/phase receipt discovered by a strict scan."""

    ordinal: int
    phase: str
    ref: ArtifactRef

    def __post_init__(self) -> None:
        _ordinal(self.ordinal)
        _component(self.phase, "receipt phase")
        if type(self.ref) is not ArtifactRef:
            raise TypeError("receipt ref must be an exact ArtifactRef")


@dataclass(frozen=True, slots=True)
class _Usage:
    files: int
    bytes: int


@dataclass(frozen=True, slots=True)
class _StoreState:
    usage: _Usage
    artifacts: Mapping[tuple[str, str], ArtifactRef]
    receipts: Mapping[tuple[int, str], ReceiptRecord]
    namespaces: frozenset[str]


def _identity(status: os.stat_result) -> tuple[int, int]:
    return status.st_dev, status.st_ino


def _stable_file(status: os.stat_result) -> tuple[int, ...]:
    return (
        status.st_dev,
        status.st_ino,
        status.st_mode,
        status.st_uid,
        status.st_nlink,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _directory_status(path: Path, where: str, *, private: bool = True) -> os.stat_result:
    try:
        status = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f"cannot inspect {where}") from error
    if (
        not stat.S_ISDIR(status.st_mode)
        or status.st_uid != os.geteuid()
        or (private and status.st_mode & 0o022)
    ):
        _fail(f"{where} must be a current-UID directory with no shared writers")
    return status


def _directory_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )


def _open_directory(path: Path, where: str, *, private: bool = True) -> tuple[int, tuple[int, int]]:
    named = _directory_status(path, where, private=private)
    try:
        descriptor = os.open(path, _directory_flags())
    except OSError as error:
        raise JournalIntegrityError(f"cannot safely open {where}") from error
    try:
        held = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(held.st_mode)
            or _identity(held) != _identity(named)
            or held.st_uid != os.geteuid()
            or (private and held.st_mode & 0o022)
        ):
            _fail(f"{where} changed while opening")
        return descriptor, _identity(held)
    except BaseException:
        os.close(descriptor)
        raise


def _reauthenticate_directory(
    path: Path,
    descriptor: int,
    identity: tuple[int, int],
    where: str,
    *,
    private: bool = True,
) -> None:
    held = os.fstat(descriptor)
    named = _directory_status(path, where, private=private)
    if _identity(held) != identity or _identity(named) != identity:
        _fail(f"{where} identity changed")


def _fsync_directory(path: Path, where: str, *, private: bool = True) -> None:
    descriptor, identity = _open_directory(path, where, private=private)
    try:
        os.fsync(descriptor)
        _reauthenticate_directory(
            path, descriptor, identity, where, private=private
        )
    finally:
        os.close(descriptor)


def _ensure_directory(path: Path, where: str) -> None:
    created = False
    try:
        os.mkdir(path, 0o700)
        created = True
    except FileExistsError:
        pass
    _directory_status(path, where)
    if created:
        _fsync_directory(path.parent, f"{where} parent")


def _read_regular(path: Path, *, maximum: int, where: str) -> bytes:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise JournalIntegrityError(f"cannot safely open {where}") from error
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode) != 0o400
            or not 0 <= before.st_size <= maximum
        ):
            _fail(
                f"{where} must be a read-only current-UID single-link bounded regular file"
            )
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                _fail(f"{where} was truncated while reading")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail(f"{where} grew while reading")
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _stable_file(before) != _stable_file(after):
        _fail(f"{where} changed while reading")
    try:
        named = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f"{where} pathname disappeared") from error
    if _stable_file(named) != _stable_file(after):
        _fail(f"{where} pathname no longer identifies the authenticated inode")
    return b"".join(chunks)


def _hash_regular(
    path: Path,
    *,
    maximum: int,
    where: str,
) -> tuple[str, int]:
    """Authenticate one file while retaining only a streaming SHA-256."""

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise JournalIntegrityError(f"cannot safely open {where}") from error
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode) != 0o400
            or not 0 <= before.st_size <= maximum
        ):
            _fail(
                f"{where} must be a read-only current-UID single-link "
                "bounded regular file"
            )
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                _fail(f"{where} was truncated while hashing")
            digest.update(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail(f"{where} grew while hashing")
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _stable_file(before) != _stable_file(after):
        _fail(f"{where} changed while hashing")
    try:
        named = path.lstat()
    except OSError as error:
        raise JournalIntegrityError(f"{where} pathname disappeared") from error
    if _stable_file(named) != _stable_file(after):
        _fail(f"{where} pathname no longer identifies the authenticated inode")
    return digest.hexdigest(), before.st_size


def _snapshot_directory(path: Path, where: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    _directory_status(path, where)
    try:
        entries = tuple(path.iterdir())
    except OSError as error:
        raise JournalIntegrityError(f"cannot enumerate {where}") from error
    rows: list[tuple[str, tuple[int, ...]]] = []
    for entry in entries:
        try:
            status = entry.lstat()
        except OSError as error:
            raise JournalIntegrityError(f"cannot inspect {where} entry") from error
        rows.append((entry.name, _stable_file(status)))
    return tuple(sorted(rows))


def _receipt_document(ordinal: int, phase: str, ref: ArtifactRef) -> bytes:
    return canonical_json_bytes(
        {
            "artifact": {
                "namespace": ref.namespace,
                "sha256": ref.sha256,
                "size_bytes": ref.size_bytes,
            },
            "ordinal": ordinal,
            "phase": phase,
            "schema": RECEIPT_SCHEMA,
        }
    )


def _receipt_from_document(
    raw: bytes,
    *,
    expected_ordinal: int,
    expected_phase: str,
) -> ReceiptRecord:
    document = _decode_canonical_json(raw)
    if set(document) != {"artifact", "ordinal", "phase", "schema"}:
        _fail("receipt document keys mismatch")
    if document["schema"] != RECEIPT_SCHEMA:
        _fail("receipt schema mismatch")
    if document["ordinal"] != expected_ordinal or type(document["ordinal"]) is not int:
        _fail("receipt ordinal does not match its fixed name")
    if document["phase"] != expected_phase or type(document["phase"]) is not str:
        _fail("receipt phase does not match its fixed name")
    raw_ref = document["artifact"]
    if type(raw_ref) is not dict or set(raw_ref) != {
        "namespace",
        "sha256",
        "size_bytes",
    }:
        _fail("receipt artifact reference is malformed")
    try:
        ref = ArtifactRef(
            namespace=raw_ref["namespace"],  # type: ignore[arg-type]
            sha256=raw_ref["sha256"],  # type: ignore[arg-type]
            size_bytes=raw_ref["size_bytes"],  # type: ignore[arg-type]
        )
    except (TypeError, ValueError) as error:
        raise JournalIntegrityError("receipt artifact reference is invalid") from error
    return ReceiptRecord(expected_ordinal, expected_phase, ref)


class SegmentedJournal:
    """A bounded content-addressed store with immutable named receipts."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_artifact_bytes: int,
        max_total_bytes: int,
        max_files: int,
    ) -> None:
        candidate = Path(root)
        if not candidate.is_absolute() or candidate == Path(candidate.anchor):
            raise ValueError("journal root must be an absolute non-root path")
        self.root = candidate
        self.max_artifact_bytes = _exact_positive_int(
            max_artifact_bytes, "max_artifact_bytes"
        )
        self.max_total_bytes = _exact_positive_int(
            max_total_bytes, "max_total_bytes"
        )
        self.max_files = _exact_positive_int(max_files, "max_files")
        self._initialize()

    @classmethod
    def open_existing_read_only(
        cls,
        root: str | os.PathLike[str],
        *,
        max_artifact_bytes: int,
        max_total_bytes: int,
        max_files: int,
    ) -> "ReadOnlySegmentedJournal":
        """Open and authenticate an existing store without recovery or writes."""

        if cls is not SegmentedJournal:
            raise TypeError(
                "read-only journal opener requires exact SegmentedJournal"
            )
        return ReadOnlySegmentedJournal(
            root,
            max_artifact_bytes=max_artifact_bytes,
            max_total_bytes=max_total_bytes,
            max_files=max_files,
        )

    @property
    def artifacts_directory(self) -> Path:
        return self.root / _ARTIFACTS_DIRECTORY

    @property
    def receipts_directory(self) -> Path:
        return self.root / _RECEIPTS_DIRECTORY

    def _initialize(self) -> None:
        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal initialization requires an exact writable journal"
            )
        if not self.root.exists():
            _directory_status(self.root.parent, "journal root parent", private=False)
            try:
                os.mkdir(self.root, 0o700)
            except FileExistsError:
                pass
            _directory_status(self.root, "journal root")
            _fsync_directory(
                self.root.parent, "journal root parent", private=False
            )
        else:
            _directory_status(self.root, "journal root")
        _ensure_directory(self.artifacts_directory, "artifact directory")
        _ensure_directory(self.receipts_directory, "receipt directory")
        # A process can die after fsyncing a temporary inode, or after linking
        # that inode to its immutable destination but before unlinking the
        # temporary name.  Recover only the private names created by this
        # module while holding the journal lock; all other unexpected entries
        # still fail closed in the strict audit.
        with self._locked():
            self._audit_store()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError("writable journal lock requires an exact writable journal")
        with locked_journal_directory(self.root, "journal root"):
            self._recover_interrupted_publications()
            yield


    def _artifact_path(self, namespace: str, digest: str) -> Path:
        return (
            self.artifacts_directory
            / _component(namespace, "artifact namespace")
            / f"{_digest(digest, 'artifact SHA-256')}{_ARTIFACT_SUFFIX}"
        )

    def _receipt_path(self, ordinal: int, phase: str) -> Path:
        return self.receipts_directory / (
            f"{_ordinal(ordinal):020d}."
            f"{_component(phase, 'receipt phase')}.receipt.json"
        )

    def _recover_temporary_directory(
        self,
        directory: Path,
        where: str,
    ) -> None:
        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal recovery requires an exact writable journal"
            )
        _directory_status(directory, where)
        try:
            entries = tuple(directory.iterdir())
        except OSError as error:
            raise JournalIntegrityError(
                f"cannot enumerate {where} during recovery"
            ) from error
        changed = False
        for entry in entries:
            name = entry.name
            if not (
                name.startswith(_TEMPORARY_PREFIX)
                and name.endswith(_TEMPORARY_SUFFIX)
                and len(name)
                > len(_TEMPORARY_PREFIX) + len(_TEMPORARY_SUFFIX)
            ):
                continue
            try:
                status = entry.lstat()
            except OSError as error:
                raise JournalIntegrityError(
                    f"cannot inspect interrupted publication in {where}"
                ) from error
            if (
                not stat.S_ISREG(status.st_mode)
                or status.st_uid != os.geteuid()
                or status.st_nlink not in {1, 2}
            ):
                _fail(
                    f"interrupted publication in {where} is not a safe "
                    "current-UID regular inode"
                )
            try:
                entry.unlink()
            except OSError as error:
                raise JournalIntegrityError(
                    f"cannot remove interrupted publication in {where}"
                ) from error
            changed = True
        if changed:
            _fsync_directory(directory, where)

    def _recover_interrupted_publications(self) -> None:
        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal recovery requires an exact writable journal"
            )
        self._recover_temporary_directory(
            self.receipts_directory,
            "receipt directory",
        )
        try:
            namespaces = tuple(self.artifacts_directory.iterdir())
        except OSError as error:
            raise JournalIntegrityError(
                "cannot enumerate artifact directory during recovery"
            ) from error
        for namespace_path in namespaces:
            _component(namespace_path.name, "on-disk artifact namespace")
            _directory_status(
                namespace_path,
                f"artifact namespace {namespace_path.name}",
            )
            self._recover_temporary_directory(
                namespace_path,
                f"artifact namespace {namespace_path.name}",
            )

    def _capacity(self, usage: _Usage, *, files: int, bytes_: int) -> None:
        if files < 0 or bytes_ < 0:
            raise AssertionError("prospective capacity delta cannot be negative")
        if usage.files + files > self.max_files:
            raise JournalCapacityError("journal max_files cap would be exceeded")
        if usage.bytes + bytes_ > self.max_total_bytes:
            raise JournalCapacityError("journal max_total_bytes cap would be exceeded")

    def _publish_exact(self, path: Path, raw: bytes, *, where: str, conflict_on_difference: bool) -> bool:
        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError("journal publication requires an exact writable journal")
        return publish_journal_bytes(path, raw, where=where, conflict_on_difference=conflict_on_difference, maximum=self.max_artifact_bytes)


    def _audit_store(self) -> _StoreState:
        root_before = _snapshot_directory(self.root, "journal root")
        if {name for name, _ in root_before} != {
            _ARTIFACTS_DIRECTORY,
            _RECEIPTS_DIRECTORY,
        }:
            _fail("journal root contains missing or unexpected entries")
        _directory_status(self.artifacts_directory, "artifact directory")
        _directory_status(self.receipts_directory, "receipt directory")

        files = 0
        total_bytes = 0
        # Keep only authenticated commitments in the inventory.  Retaining
        # every payload here makes one audit consume O(total journal bytes)
        # of RAM; callers that need bytes read only their selected artifact.
        artifacts: dict[tuple[str, str], ArtifactRef] = {}
        namespaces_before = _snapshot_directory(
            self.artifacts_directory, "artifact directory"
        )
        if len(namespaces_before) > self.max_files:
            raise JournalCapacityError("artifact namespace count exceeds max_files")
        for namespace, status_row in namespaces_before:
            _component(namespace, "on-disk artifact namespace")
            namespace_path = self.artifacts_directory / namespace
            if not stat.S_ISDIR(status_row[2]):
                _fail("artifact directory contains a non-directory namespace")
            _directory_status(namespace_path, f"artifact namespace {namespace}")
            members_before = _snapshot_directory(
                namespace_path, f"artifact namespace {namespace}"
            )
            for name, member_status in members_before:
                match = _ARTIFACT_NAME.fullmatch(name)
                if match is None or not stat.S_ISREG(member_status[2]):
                    _fail(
                        f"artifact namespace {namespace} contains an unexpected entry"
                    )
                files += 1
                total_bytes += member_status[5]
                if files > self.max_files:
                    raise JournalCapacityError("actual journal files exceed max_files")
                if member_status[5] > self.max_artifact_bytes:
                    raise JournalCapacityError(
                        "actual artifact exceeds max_artifact_bytes"
                    )
                if total_bytes > self.max_total_bytes:
                    raise JournalCapacityError(
                        "actual journal bytes exceed max_total_bytes"
                    )
                actual_digest, actual_size = _hash_regular(
                    namespace_path / name,
                    maximum=self.max_artifact_bytes,
                    where=f"artifact {namespace}/{name}",
                )
                if actual_digest != match.group(1):
                    _fail(f"artifact {namespace}/{name} digest/name mismatch")
                if actual_size != member_status[5]:
                    _fail(f"artifact {namespace}/{name} size changed")
                ref = ArtifactRef(namespace, actual_digest, actual_size)
                key = (namespace, actual_digest)
                if key in artifacts:
                    _fail("duplicate content-addressed artifact entry")
                artifacts[key] = ref
            if _snapshot_directory(
                namespace_path, f"artifact namespace {namespace}"
            ) != members_before:
                _fail(f"artifact namespace {namespace} changed during scan")

        receipts: dict[tuple[int, str], ReceiptRecord] = {}
        receipts_before = _snapshot_directory(
            self.receipts_directory, "receipt directory"
        )
        for name, receipt_status in receipts_before:
            match = _RECEIPT_NAME.fullmatch(name)
            if match is None or not stat.S_ISREG(receipt_status[2]):
                _fail("receipt directory contains an unexpected entry")
            files += 1
            total_bytes += receipt_status[5]
            if files > self.max_files:
                raise JournalCapacityError("actual journal files exceed max_files")
            if receipt_status[5] > self.max_artifact_bytes:
                raise JournalCapacityError(
                    "actual receipt exceeds max_artifact_bytes"
                )
            if total_bytes > self.max_total_bytes:
                raise JournalCapacityError(
                    "actual journal bytes exceed max_total_bytes"
                )
            ordinal = int(match.group(1))
            phase = match.group(2)
            raw = _read_regular(
                self.receipts_directory / name,
                maximum=self.max_artifact_bytes,
                where=f"receipt {name}",
            )
            record = _receipt_from_document(
                raw, expected_ordinal=ordinal, expected_phase=phase
            )
            key = (ordinal, phase)
            if key in receipts:
                _fail("duplicate ordinal/phase receipt")
            target = artifacts.get((record.ref.namespace, record.ref.sha256))
            if target != record.ref:
                _fail(f"receipt {name} refers to a missing artifact")
            receipts[key] = record

        if _snapshot_directory(
            self.artifacts_directory, "artifact directory"
        ) != namespaces_before:
            _fail("artifact directory changed during scan")
        if _snapshot_directory(
            self.receipts_directory, "receipt directory"
        ) != receipts_before:
            _fail("receipt directory changed during scan")
        if _snapshot_directory(self.root, "journal root") != root_before:
            _fail("journal root changed during scan")
        return _StoreState(
            _Usage(files, total_bytes),
            artifacts,
            receipts,
            frozenset(name for name, _ in namespaces_before),
        )

    def put_artifact(self, namespace: str, payload: object) -> ArtifactRef:
        """Idempotently persist bytes (or canonical JSON) by SHA-256."""

        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal publication requires an exact writable journal"
            )
        return self.put_artifacts(((namespace, payload),))[0]

    def _prepare_artifact_batch(
        self,
        entries: tuple[tuple[str, object], ...],
    ) -> list[tuple[ArtifactRef, bytes]]:
        if type(entries) is not tuple or not entries:
            raise TypeError("artifact batch must be a nonempty exact tuple")
        if len(entries) > 2 * self.max_files:
            raise JournalCapacityError("artifact batch item count exceeds cap")
        prepared: list[tuple[ArtifactRef, bytes]] = []
        for row in entries:
            if type(row) is not tuple or len(row) != 2:
                raise TypeError(
                    "artifact batch row must be a namespace/payload tuple"
                )
            resolved_namespace = _component(row[0], "artifact namespace")
            raw = _payload_bytes(row[1])
            if len(raw) > self.max_artifact_bytes:
                raise JournalCapacityError("artifact exceeds max_artifact_bytes")
            prepared.append(
                (
                    ArtifactRef(
                        resolved_namespace,
                        hashlib.sha256(raw).hexdigest(),
                        len(raw),
                    ),
                    raw,
                )
            )
        return prepared

    def put_artifacts(
        self,
        entries: tuple[tuple[str, object], ...],
    ) -> tuple[ArtifactRef, ...]:
        """Publish a small content-addressed batch after one capacity reserve.

        Publication remains append-only rather than rollback-based.  If a
        process dies between members, a retry is safe and the combined
        reservation guarantees that the remaining members still fit.
        """

        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal publication requires an exact writable journal"
            )
        prepared = self._prepare_artifact_batch(entries)
        with self._locked():
            state = self._audit_store()
            missing: dict[tuple[str, str], tuple[ArtifactRef, bytes]] = {}
            for ref, raw in prepared:
                key = (ref.namespace, ref.sha256)
                existing = state.artifacts.get(key)
                if existing is not None:
                    if existing != ref:
                        _fail(
                            "existing content-addressed artifact commitment "
                            "mismatch"
                        )
                    if _read_regular(
                        self._artifact_path(ref.namespace, ref.sha256),
                        maximum=self.max_artifact_bytes,
                        where=f"artifact {ref.namespace}/{ref.sha256}",
                    ) != raw:
                        _fail(
                            "existing content-addressed artifact bytes mismatch"
                        )
                    continue
                previous = missing.get(key)
                if previous is not None and previous != (ref, raw):
                    _fail("artifact batch contains a SHA-256 collision")
                missing[key] = (ref, raw)
            requested_namespaces = {
                ref.namespace for ref, _raw in missing.values()
            }
            if (
                len(state.namespaces | requested_namespaces)
                > self.max_files
            ):
                raise JournalCapacityError(
                    "artifact namespace count would exceed max_files"
                )
            self._capacity(
                state.usage,
                files=len(missing),
                bytes_=sum(len(raw) for _ref, raw in missing.values()),
            )
            for ref, raw in missing.values():
                namespace_path = self.artifacts_directory / ref.namespace
                _ensure_directory(
                    namespace_path,
                    f"artifact namespace {ref.namespace}",
                )
                self._publish_exact(
                    self._artifact_path(ref.namespace, ref.sha256),
                    raw,
                    where=f"artifact {ref.namespace}/{ref.sha256}",
                    conflict_on_difference=False,
                )
            final = self._audit_store()
            for ref, _raw in prepared:
                if final.artifacts.get((ref.namespace, ref.sha256)) != ref:
                    _fail("published artifact is absent after strict scan")
            return tuple(ref for ref, _raw in prepared)

    def commit_artifacts_with_receipt(
        self,
        entries: tuple[tuple[str, object], ...],
        *,
        ordinal: int,
        phase: str,
        receipt_payload: object,
    ) -> tuple[tuple[ArtifactRef, ...], ArtifactRef]:
        """Reserve and publish an artifact batch plus its named commit point."""

        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal publication requires an exact writable journal"
            )
        prepared = self._prepare_artifact_batch(entries)
        resolved_ordinal = _ordinal(ordinal)
        resolved_phase = _component(phase, "receipt phase")
        raw_receipt_payload = _payload_bytes(receipt_payload)
        if len(raw_receipt_payload) > self.max_artifact_bytes:
            raise JournalCapacityError(
                "receipt payload exceeds max_artifact_bytes"
            )
        receipt_ref = ArtifactRef(
            "receipts",
            hashlib.sha256(raw_receipt_payload).hexdigest(),
            len(raw_receipt_payload),
        )
        receipt_raw = _receipt_document(
            resolved_ordinal,
            resolved_phase,
            receipt_ref,
        )
        if len(receipt_raw) > self.max_artifact_bytes:
            raise JournalCapacityError("named receipt exceeds max_artifact_bytes")
        receipt_path = self._receipt_path(resolved_ordinal, resolved_phase)
        all_prepared = prepared + [(receipt_ref, raw_receipt_payload)]

        with self._locked():
            state = self._audit_store()
            existing_receipt = state.receipts.get(
                (resolved_ordinal, resolved_phase)
            )
            if existing_receipt is not None and existing_receipt.ref != receipt_ref:
                raise JournalConflictError(
                    "immutable ordinal/phase receipt already has different bytes"
                )

            missing: dict[tuple[str, str], tuple[ArtifactRef, bytes]] = {}
            for ref, raw in all_prepared:
                key = (ref.namespace, ref.sha256)
                existing = state.artifacts.get(key)
                if existing is not None:
                    if existing != ref or _read_regular(
                        self._artifact_path(ref.namespace, ref.sha256),
                        maximum=self.max_artifact_bytes,
                        where=f"artifact {ref.namespace}/{ref.sha256}",
                    ) != raw:
                        _fail(
                            "existing batched receipt artifact commitment "
                            "mismatch"
                        )
                    continue
                previous = missing.get(key)
                if previous is not None and previous != (ref, raw):
                    _fail("receipt artifact batch contains a SHA-256 collision")
                missing[key] = (ref, raw)

            if existing_receipt is not None:
                if missing:
                    _fail(
                        "committed batched receipt is missing referenced "
                        "stage artifacts"
                    )
                return (
                    tuple(ref for ref, _raw in prepared),
                    receipt_ref,
                )

            requested_namespaces = {
                ref.namespace for ref, _raw in missing.values()
            }
            if (
                len(state.namespaces | requested_namespaces)
                > self.max_files
            ):
                raise JournalCapacityError(
                    "artifact namespace count would exceed max_files"
                )
            self._capacity(
                state.usage,
                files=len(missing) + 1,
                bytes_=(
                    sum(len(raw) for _ref, raw in missing.values())
                    + len(receipt_raw)
                ),
            )
            for ref, raw in missing.values():
                namespace_path = self.artifacts_directory / ref.namespace
                _ensure_directory(
                    namespace_path,
                    f"artifact namespace {ref.namespace}",
                )
                self._publish_exact(
                    self._artifact_path(ref.namespace, ref.sha256),
                    raw,
                    where=f"artifact {ref.namespace}/{ref.sha256}",
                    conflict_on_difference=False,
                )
            self._publish_exact(
                receipt_path,
                receipt_raw,
                where=f"receipt {resolved_ordinal}/{resolved_phase}",
                conflict_on_difference=True,
            )
            final = self._audit_store()
            for ref, _raw in all_prepared:
                if final.artifacts.get((ref.namespace, ref.sha256)) != ref:
                    _fail(
                        "batched receipt artifact is absent after strict scan"
                    )
            if final.receipts.get(
                (resolved_ordinal, resolved_phase)
            ) != ReceiptRecord(
                resolved_ordinal,
                resolved_phase,
                receipt_ref,
            ):
                _fail("batched receipt is absent after strict scan")
            return (
                tuple(ref for ref, _raw in prepared),
                receipt_ref,
            )

    def read_artifact(self, ref: ArtifactRef) -> bytes:
        """Strictly authenticate and return one referenced payload."""

        if type(ref) is not ArtifactRef:
            raise TypeError("ref must be an exact ArtifactRef")
        ref.__post_init__()
        if ref.size_bytes > self.max_artifact_bytes:
            raise JournalCapacityError("artifact reference exceeds max_artifact_bytes")
        with self._locked():
            state = self._audit_store()
            loaded = state.artifacts.get((ref.namespace, ref.sha256))
            if loaded is None:
                raise JournalIntegrityError("referenced artifact is missing")
            if loaded != ref:
                raise JournalIntegrityError("artifact reference size commitment mismatch")
            return _read_regular(
                self._artifact_path(ref.namespace, ref.sha256),
                maximum=self.max_artifact_bytes,
                where=f"artifact {ref.namespace}/{ref.sha256}",
            )

    def commit_receipt(
        self,
        ordinal: int,
        phase: str,
        payload: object,
    ) -> ArtifactRef:
        """Commit one immutable ordinal/phase receipt.

        Repeating the call with byte-identical payload is idempotent.  A
        different payload for the same fixed name raises JournalConflictError.
        """

        if type(self) is not SegmentedJournal:
            raise JournalReadOnlyError(
                "journal publication requires an exact writable journal"
            )
        resolved_ordinal = _ordinal(ordinal)
        resolved_phase = _component(phase, "receipt phase")
        raw = _payload_bytes(payload)
        if len(raw) > self.max_artifact_bytes:
            raise JournalCapacityError("receipt payload exceeds max_artifact_bytes")
        ref = ArtifactRef("receipts", hashlib.sha256(raw).hexdigest(), len(raw))
        receipt_raw = _receipt_document(resolved_ordinal, resolved_phase, ref)
        if len(receipt_raw) > self.max_artifact_bytes:
            raise JournalCapacityError("named receipt exceeds max_artifact_bytes")
        receipt_path = self._receipt_path(resolved_ordinal, resolved_phase)

        with self._locked():
            state = self._audit_store()
            existing_receipt = state.receipts.get(
                (resolved_ordinal, resolved_phase)
            )
            if existing_receipt is not None:
                if existing_receipt.ref != ref:
                    raise JournalConflictError(
                        "immutable ordinal/phase receipt already has different bytes"
                    )
                existing_artifact = state.artifacts.get(
                    (ref.namespace, ref.sha256)
                )
                if existing_artifact != ref or _read_regular(
                    self._artifact_path(ref.namespace, ref.sha256),
                    maximum=self.max_artifact_bytes,
                    where=f"receipt payload {ref.sha256}",
                ) != raw:
                    _fail("idempotent receipt payload authentication failed")
                return ref

            artifact_exists = (ref.namespace, ref.sha256) in state.artifacts
            added_files = 1 + (0 if artifact_exists else 1)
            added_bytes = len(receipt_raw) + (0 if artifact_exists else len(raw))
            if (
                not artifact_exists
                and ref.namespace not in state.namespaces
                and len(state.namespaces) >= self.max_files
            ):
                raise JournalCapacityError(
                    "artifact namespace count would exceed max_files"
                )
            self._capacity(
                state.usage, files=added_files, bytes_=added_bytes
            )
            if not artifact_exists:
                namespace_path = self.artifacts_directory / ref.namespace
                _ensure_directory(namespace_path, "receipt artifact namespace")
                self._publish_exact(
                    self._artifact_path(ref.namespace, ref.sha256),
                    raw,
                    where=f"receipt payload {ref.sha256}",
                    conflict_on_difference=False,
                )
            self._publish_exact(
                receipt_path,
                receipt_raw,
                where=f"receipt {resolved_ordinal}/{resolved_phase}",
                conflict_on_difference=True,
            )
            final = self._audit_store()
            if final.receipts.get(
                (resolved_ordinal, resolved_phase)
            ) != ReceiptRecord(resolved_ordinal, resolved_phase, ref):
                _fail("published receipt is absent after strict scan")
            return ref

    def scan_receipts(self) -> tuple[ReceiptRecord, ...]:
        """Strictly authenticate the complete store and list named receipts."""

        with self._locked():
            state = self._audit_store()
            return tuple(
                record
                for _, record in sorted(
                    state.receipts.items(), key=lambda item: item[0]
                )
            )


class _FrozenReadOnlyJournalType(type):
    """Prevent ordinary replacement of the read-only class endpoints."""

    def __new__(mcls, name, bases, namespace, **kwargs):
        cls = super().__new__(mcls, name, bases, namespace, **kwargs)
        type.__setattr__(cls, "_read_only_journal_type_sealed", False)
        return cls

    def seal(cls) -> None:
        type.__setattr__(cls, "_read_only_journal_type_sealed", True)

    def __setattr__(cls, name, value) -> None:
        if getattr(cls, "_read_only_journal_type_sealed", False):
            raise TypeError(f"{cls.__name__} class endpoints are frozen")
        super().__setattr__(name, value)

    def __delattr__(cls, name) -> None:
        if getattr(cls, "_read_only_journal_type_sealed", False):
            raise TypeError(f"{cls.__name__} class endpoints are frozen")
        super().__delattr__(name)


@contextmanager
def _read_only_locked(journal: "ReadOnlySegmentedJournal") -> Iterator[None]:
    """Authenticate and share-lock an existing tree without recovery."""
    if type(journal) is not ReadOnlySegmentedJournal:
        raise TypeError("read-only lock requires exact ReadOnlySegmentedJournal")
    expected_identity = object.__getattribute__(journal, "_ReadOnlySegmentedJournal__root_identity")
    with locked_journal_directory(journal.root, "journal root", shared=True, expected_identity=expected_identity):
        yield



class ReadOnlySegmentedJournal(metaclass=_FrozenReadOnlyJournalType):
    """Independent existing-only reader with no publication endpoints.

    This type deliberately neither inherits from nor retains a writable
    ``SegmentedJournal``.  Its fixed slots contain only immutable
    configuration and the authenticated root identity.  Consequently,
    ordinary instance-dictionary or method-shadowing tricks cannot recover a
    writer.  Every read performs the same complete strict audit as the
    writable reader, under a shared lock, but never invokes recovery.
    """

    __slots__ = (
        "__root",
        "__max_artifact_bytes",
        "__max_total_bytes",
        "__max_files",
        "__root_identity",
    )

    def __setattr__(self, _name: str, _value: object) -> None:
        raise AttributeError("read-only journal is immutable")

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_artifact_bytes: int,
        max_total_bytes: int,
        max_files: int,
    ) -> None:
        if type(self) is not ReadOnlySegmentedJournal:
            raise TypeError(
                "read-only journal construction requires the exact type"
            )
        candidate = Path(root)
        if not candidate.is_absolute() or candidate == Path(candidate.anchor):
            raise ValueError("journal root must be an absolute non-root path")
        artifact_cap = _exact_positive_int(
            max_artifact_bytes,
            "max_artifact_bytes",
        )
        total_cap = _exact_positive_int(max_total_bytes, "max_total_bytes")
        file_cap = _exact_positive_int(max_files, "max_files")
        root_status = _directory_status(candidate, "journal root")
        _directory_status(
            candidate / _ARTIFACTS_DIRECTORY,
            "artifact directory",
        )
        _directory_status(
            candidate / _RECEIPTS_DIRECTORY,
            "receipt directory",
        )
        object.__setattr__(
            self,
            "_ReadOnlySegmentedJournal__root",
            candidate,
        )
        object.__setattr__(
            self,
            "_ReadOnlySegmentedJournal__max_artifact_bytes",
            artifact_cap,
        )
        object.__setattr__(
            self,
            "_ReadOnlySegmentedJournal__max_total_bytes",
            total_cap,
        )
        object.__setattr__(
            self,
            "_ReadOnlySegmentedJournal__max_files",
            file_cap,
        )
        object.__setattr__(
            self,
            "_ReadOnlySegmentedJournal__root_identity",
            _identity(root_status),
        )
        with _read_only_locked(self):
            SegmentedJournal._audit_store(self)

    @property
    def root(self) -> Path:
        return object.__getattribute__(
            self,
            "_ReadOnlySegmentedJournal__root",
        )

    @property
    def max_artifact_bytes(self) -> int:
        return object.__getattribute__(
            self,
            "_ReadOnlySegmentedJournal__max_artifact_bytes",
        )

    @property
    def max_total_bytes(self) -> int:
        return object.__getattribute__(
            self,
            "_ReadOnlySegmentedJournal__max_total_bytes",
        )

    @property
    def max_files(self) -> int:
        return object.__getattribute__(
            self,
            "_ReadOnlySegmentedJournal__max_files",
        )

    @property
    def artifacts_directory(self) -> Path:
        return self.root / _ARTIFACTS_DIRECTORY

    @property
    def receipts_directory(self) -> Path:
        return self.root / _RECEIPTS_DIRECTORY

    def scan_receipts(self) -> tuple[ReceiptRecord, ...]:
        """Authenticate the complete store and list its named receipts."""

        if type(self) is not ReadOnlySegmentedJournal:
            raise TypeError("read-only scan requires the exact reader type")
        with _read_only_locked(self):
            state = SegmentedJournal._audit_store(self)
            return tuple(
                record
                for _, record in sorted(
                    state.receipts.items(),
                    key=lambda item: item[0],
                )
            )

    def read_artifact(self, ref: ArtifactRef) -> bytes:
        """Authenticate the complete store and return one referenced payload."""

        if type(self) is not ReadOnlySegmentedJournal:
            raise TypeError("read-only read requires the exact reader type")
        if type(ref) is not ArtifactRef:
            raise TypeError("ref must be an exact ArtifactRef")
        ref.__post_init__()
        if ref.size_bytes > self.max_artifact_bytes:
            raise JournalCapacityError(
                "artifact reference exceeds max_artifact_bytes"
            )
        with _read_only_locked(self):
            state = SegmentedJournal._audit_store(self)
            loaded = state.artifacts.get((ref.namespace, ref.sha256))
            if loaded is None:
                raise JournalIntegrityError("referenced artifact is missing")
            if loaded != ref:
                raise JournalIntegrityError(
                    "artifact reference size commitment mismatch"
                )
            path = (
                self.artifacts_directory
                / _component(ref.namespace, "artifact namespace")
                / f"{_digest(ref.sha256, 'artifact SHA-256')}{_ARTIFACT_SUFFIX}"
            )
            return _read_regular(
                path,
                maximum=self.max_artifact_bytes,
                where=f"artifact {ref.namespace}/{ref.sha256}",
            )

    def __copy__(self):
        raise TypeError("read-only journal cannot be copied")

    def __deepcopy__(self, _memo):
        raise TypeError("read-only journal cannot be copied")

    def __reduce__(self):
        raise TypeError("read-only journal cannot be serialized")

    def __reduce_ex__(self, _protocol):
        raise TypeError("read-only journal cannot be serialized")


_FrozenReadOnlyJournalType.seal(ReadOnlySegmentedJournal)


__all__ = [
    "ArtifactRef",
    "JournalCapacityError",
    "JournalConflictError",
    "JournalIntegrityError",
    "JournalReadOnlyError",
    "ReadOnlySegmentedJournal",
    "RECEIPT_SCHEMA",
    "ReceiptRecord",
    "SegmentedJournal",
    "SegmentedJournalError",
    "canonical_json_bytes",
]
