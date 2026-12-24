"""Create-only leases and monotonic resume journals for exact shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import atomic as _atomic
from . import segmented_journal as _segments
from .atomic import (
    AtomicWriteConflict,
    atomic_write_json,
    stable_read_bytes,
)


_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class JournalError(ValueError):
    pass


class LeaseConflict(JournalError):
    pass


def _identifier(name: str, value: object) -> str:
    if type(value) is not str or not _ID.fullmatch(value):
        raise JournalError(f"invalid {name}")
    return value


def _digest(name: str, value: object) -> str:
    if type(value) is not str or len(value) != 64:
        raise JournalError(f"{name} must be one lowercase SHA-256 hex digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as exc:
        raise JournalError(f"{name} is not hexadecimal") from exc
    if len(decoded) != 32 or value != value.lower():
        raise JournalError(f"{name} must be one lowercase SHA-256 hex digest")
    return value


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(stable_read_bytes(path))
    except (OSError, json.JSONDecodeError) as exc:
        raise JournalError(f"invalid journal record: {path}") from exc
    if type(value) is not dict:
        raise JournalError(f"journal record must be an object: {path}")
    return value


@dataclass(frozen=True)
class ShardRange:
    start: int
    stop: int

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.stop) is not int:
            raise TypeError("shard bounds must be exact integers")
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("shard range must satisfy 0 <= start < stop")


@dataclass(frozen=True)
class Lease:
    shard_id: str
    run_digest: str
    owner: str
    token: str
    bounds: ShardRange


class ExactRunJournal:
    """Small filesystem journal; large payloads remain in the artifact store."""

    schema_version = "spinor-mcts-exact-journal-v1"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().absolute()

    def acquire(
        self,
        *,
        shard_id: str,
        run_digest: str,
        owner: str,
        bounds: ShardRange,
    ) -> Lease:
        shard_id = _identifier("shard_id", shard_id)
        run_digest = _digest("run_digest", run_digest)
        owner = _identifier("owner", owner)
        token = _canonical_digest(
            {
                "schema_version": self.schema_version,
                "shard_id": shard_id,
                "run_digest": run_digest,
                "owner": owner,
                "start": bounds.start,
                "stop": bounds.stop,
            }
        )
        record = {
            "schema_version": self.schema_version,
            "shard_id": shard_id,
            "run_digest": run_digest,
            "owner": owner,
            "token": token,
            "range": {"start": bounds.start, "stop": bounds.stop},
        }
        try:
            atomic_write_json(self._lease_path(shard_id), record)
        except AtomicWriteConflict as exc:
            raise LeaseConflict(f"shard lease already exists: {shard_id}") from exc
        return Lease(shard_id, run_digest, owner, token, bounds)

    def write_cursor(self, lease: Lease, next_index: int) -> Path:
        self._validate_lease(lease)
        if type(next_index) is not int or not (
            lease.bounds.start <= next_index <= lease.bounds.stop
        ):
            raise JournalError("resume cursor is outside its shard range")
        path = self._cursor_path(lease.shard_id)
        if path.exists():
            current = _read_json(path)
            if current.get("lease_token") != lease.token:
                raise JournalError("resume cursor belongs to another lease")
            previous = current.get("next_index")
            if type(previous) is not int or next_index < previous:
                raise JournalError("resume cursor cannot move backwards")
        return atomic_write_json(
            path,
            {
                "schema_version": self.schema_version,
                "lease_token": lease.token,
                "run_digest": lease.run_digest,
                "next_index": next_index,
            },
            overwrite=True,
        )

    def read_cursor(self, lease: Lease) -> int:
        self._validate_lease(lease)
        path = self._cursor_path(lease.shard_id)
        if not path.exists():
            return lease.bounds.start
        record = _read_json(path)
        if (
            record.get("lease_token") != lease.token
            or record.get("run_digest") != lease.run_digest
        ):
            raise JournalError("resume cursor identity mismatch")
        value = record.get("next_index")
        if type(value) is not int or not (
            lease.bounds.start <= value <= lease.bounds.stop
        ):
            raise JournalError("resume cursor is invalid")
        return value

    def commit(self, lease: Lease, payload_digest: str) -> Path:
        self._validate_lease(lease)
        payload_digest = _digest("payload_digest", payload_digest)
        if self.read_cursor(lease) != lease.bounds.stop:
            raise JournalError("cannot commit an incomplete shard")
        record = {
            "schema_version": self.schema_version,
            "shard_id": lease.shard_id,
            "run_digest": lease.run_digest,
            "lease_token": lease.token,
            "range": {"start": lease.bounds.start, "stop": lease.bounds.stop},
            "payload_digest": payload_digest,
        }
        return atomic_write_json(self._commit_path(lease.shard_id), record)

    def committed_ranges(self) -> tuple[ShardRange, ...]:
        commits = self.root / "commits"
        if not commits.exists():
            return ()
        ranges: list[ShardRange] = []
        for path in sorted(commits.glob("*.json")):
            record = _read_json(path)
            bounds = record.get("range")
            if type(bounds) is not dict:
                raise JournalError("commit range is missing")
            ranges.append(ShardRange(bounds.get("start"), bounds.get("stop")))
        return tuple(ranges)

    def require_contiguous_cover(self, start: int, stop: int) -> None:
        expected = start
        for bounds in sorted(self.committed_ranges(), key=lambda item: item.start):
            if bounds.start != expected:
                kind = "overlap" if bounds.start < expected else "missing"
                raise JournalError(f"{kind} shard range at index {expected}")
            expected = bounds.stop
        if expected != stop:
            raise JournalError(f"missing shard range at index {expected}")

    def _validate_lease(self, lease: Lease) -> None:
        if type(lease) is not Lease:
            raise TypeError("lease must have exact type Lease")
        record = _read_json(self._lease_path(lease.shard_id))
        expected = {
            "schema_version": self.schema_version,
            "shard_id": lease.shard_id,
            "run_digest": lease.run_digest,
            "owner": lease.owner,
            "token": lease.token,
            "range": {"start": lease.bounds.start, "stop": lease.bounds.stop},
        }
        if record != expected:
            raise JournalError("lease identity or bytes differ")

    def _lease_path(self, shard_id: str) -> Path:
        return self.root / "leases" / f"{shard_id}.json"

    def _cursor_path(self, shard_id: str) -> Path:
        return self.root / "cursors" / f"{shard_id}.json"

    def _commit_path(self, shard_id: str) -> Path:
        return self.root / "commits" / f"{shard_id}.json"


@dataclass(frozen=True)
class ExactJournalLimits:
    max_artifact_bytes: int = 64 * 1024**2
    max_total_bytes: int = 1024**3
    max_files: int = 65536
    max_shards: int = 4096

    def __post_init__(self) -> None:
        for name, maximum in (
            ("max_artifact_bytes", 4 * 1024**3),
            ("max_total_bytes", 1024**4),
            ("max_files", 1_000_000),
            ("max_shards", 65536),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an exact integer in 1..{maximum}")
        if self.max_artifact_bytes > self.max_total_bytes:
            raise ValueError("artifact cap exceeds total journal cap")


@dataclass(frozen=True)
class JournalShard:
    shard_id: str
    bounds: ShardRange

    def __post_init__(self) -> None:
        _identifier("shard_id", self.shard_id)
        if type(self.bounds) is not ShardRange:
            raise TypeError("bounds must have exact type ShardRange")
        self.bounds.__post_init__()
        if self.bounds.stop > 2**64 - 1:
            raise ValueError("shard bounds exceed uint64")


@dataclass(frozen=True)
class JournalFinalArtifacts:
    result: bytes
    summary: bytes
    next_source: bytes | None
    result_path: Path
    summary_path: Path
    next_source_path: Path | None


class DurableExactRunJournal:
    """One process owns a run; immutable receipts authenticate its progress.

    V1 journals retain their old API. This separate v2 format composes the
    existing segmented store, including its crash recovery and capacity checks.
    Checkpoints bind progress to bytes. Only a named commit counts as a completed
    shard; a cursor or an orphan payload cannot establish coverage. Symbolic
    verification of opaque payloads remains the caller's responsibility.
    """

    schema_version = "spinor-mcts-durable-exact-run-v2"
    _event_phase = re.compile(r"(?:cursor|failure)-([0-9]{20})\Z")

    def __init__(
        self, root: str | Path, *, run_digest: str, owner: str,
        shards: tuple[JournalShard, ...],
        limits: ExactJournalLimits = ExactJournalLimits(),
    ) -> None:
        if type(limits) is not ExactJournalLimits:
            raise TypeError("limits must have exact type ExactJournalLimits")
        limits.__post_init__()
        self.root = Path(root).expanduser().absolute()
        if self.root == Path(self.root.anchor):
            raise ValueError("journal root must not be a filesystem root")
        self.run_digest = _digest("run_digest", run_digest)
        self.owner = _identifier("owner", owner)
        if type(shards) is not tuple or not 1 <= len(shards) <= limits.max_shards:
            raise ValueError("shards must be a bounded nonempty exact tuple")
        end = 0
        ids = set()
        for shard in shards:
            if type(shard) is not JournalShard:
                raise TypeError("shards must have exact type JournalShard")
            shard.__post_init__()
            if shard.shard_id in ids or shard.bounds.start != end:
                raise JournalError("shard plan has duplicate, missing or overlapping ranges")
            ids.add(shard.shard_id)
            end = shard.bounds.stop
        self.shards = shards
        self.limits = limits
        self._ordinals = {shard.shard_id: i for i, shard in enumerate(shards)}
        self._descriptor: int | None = None
        self._pid: int | None = None
        self._store: _segments.SegmentedJournal | None = None
        self._run_record = {
            "schema_version": self.schema_version,
            "run_digest": self.run_digest,
            "owner": self.owner,
            "shards": [self._shard_record(shard) for shard in shards],
        }

    @staticmethod
    def _shard_record(shard: JournalShard) -> dict[str, object]:
        return {"shard_id": shard.shard_id,
                "range": {"start": shard.bounds.start, "stop": shard.bounds.stop}}

    def __enter__(self) -> "DurableExactRunJournal":
        import fcntl

        if self._descriptor is not None:
            raise LeaseConflict("journal already has an active writer")
        # The caller supplies an existing parent directory. No hidden workspace
        # or legacy-output location is created or consulted.
        try:
            os.mkdir(self.root, 0o700)
            _atomic._fsync_directory(self.root.parent)
        except FileExistsError:
            pass
        descriptor, identity = _atomic._journal_open_directory(self.root, "exact run")
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise LeaseConflict("exact output namespace already has an active writer") from exc
            _atomic._journal_reauthenticate_directory(self.root, descriptor, identity, "exact run")
            if any(path.name != "store" for path in self.root.iterdir()):
                raise JournalError("exact namespace contains an unknown entry or a v1 journal")
            self._descriptor, self._identity, self._pid = descriptor, identity, os.getpid()
            self._store = _segments.SegmentedJournal(
                self.root / "store", max_artifact_bytes=self.limits.max_artifact_bytes,
                max_total_bytes=self.limits.max_total_bytes, max_files=self.limits.max_files,
            )
            self._store_identity = _atomic._journal_identity(
                _atomic._journal_directory_status(self._store.root, "exact store")
            )
            records = self._records(initializing=True)
            existing = records.get((0, "run"))
            if existing is None:
                if records:
                    raise JournalError("existing exact events have no run identity")
                self._store.commit_receipt(0, "run", self._run_record)
            else:
                self._require_record(existing, self._run_record, "run identity")
            return self
        except BaseException:
            self._descriptor = self._pid = self._store = None
            # Closing our descriptor releases only this open-file lock.
            os.close(descriptor)
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        import fcntl

        descriptor = self._descriptor
        self._descriptor = None
        try:
            if descriptor is not None:
                # An inherited object must not unlock the parent's flock.
                try:
                    if self._pid == os.getpid():
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                finally:
                    os.close(descriptor)
        finally:
            self._pid = self._store = None

    def _active(self) -> _segments.SegmentedJournal:
        if self._descriptor is None or self._pid != os.getpid() or self._store is None:
            raise JournalError("journal operation requires its active owning process")
        _atomic._journal_reauthenticate_directory(
            self.root, self._descriptor, self._identity, "exact run")
        if _atomic._journal_identity(_atomic._journal_directory_status(
            self._store.root, "exact store")) != self._store_identity:
            raise JournalError("exact store identity changed")
        return self._store

    def _records(self, *, initializing: bool = False) -> dict[tuple[int, str], _segments.ArtifactRef]:
        rows = self._active().scan_receipts()
        records = {(row.ordinal, row.phase): row.ref for row in rows}
        # Authenticate the run before interpreting ordinals under the caller's
        # expected plan. Another run's layout is not a malformed shard of ours.
        run = records.get((0, "run"))
        if run is not None:
            self._require_record(run, self._run_record, "run identity")
        elif records or not initializing:
            raise JournalError("exact events have no run identity")
        for row in rows:
            if row.phase in {"run", "final"}:
                valid = row.ordinal == 0
            else:
                valid = row.ordinal < len(self.shards) and (
                    row.phase in {"lease", "commit"} or self._event_phase.fullmatch(row.phase))
            if not valid:
                raise JournalError("unknown exact event or shard ordinal")
        return records

    def _require_record(self, ref, expected: dict, where: str) -> None:
        if self._active().read_artifact(ref) != _segments.canonical_json_bytes(expected):
            raise JournalError(f"{where} identity or canonical bytes differ")

    def _document(self, ref) -> dict:
        try:
            return _segments._decode_canonical_json(self._active().read_artifact(ref))
        except (ValueError, TypeError, RecursionError) as exc:
            raise JournalError("invalid exact event document") from exc

    def _lease_record(self, shard_id: str) -> tuple[Lease, dict]:
        _identifier("shard_id", shard_id)
        try:
            shard = self.shards[self._ordinals[shard_id]]
        except KeyError as exc:
            raise JournalError("shard is absent from the declared run plan") from exc
        record = {"schema_version": self.schema_version, "kind": "lease",
                  "run_digest": self.run_digest, "owner": self.owner,
                  **self._shard_record(shard)}
        token = _canonical_digest(record)
        record["token"] = token
        return Lease(shard_id, self.run_digest, self.owner, token, shard.bounds), record

    def acquire(self, shard_id: str, *, resume: bool = False) -> Lease:
        if type(resume) is not bool:
            raise TypeError("resume must be an exact boolean")
        store = self._active()
        lease, record = self._lease_record(shard_id)
        ordinal = self._ordinals[shard_id]
        existing = self._records().get((ordinal, "lease"))
        if existing is not None:
            self._require_record(existing, record, "shard lease")
            if not resume:
                raise LeaseConflict("shard lease already exists; explicit resume is required")
        else:
            store.commit_receipt(ordinal, "lease", record)
        return lease

    def _validate(self, lease: Lease) -> int:
        self._active()
        if type(lease) is not Lease:
            raise TypeError("lease must have exact type Lease")
        if type(lease.bounds) is not ShardRange:
            raise JournalError("lease bounds type differs")
        lease.bounds.__post_init__()
        expected, record = self._lease_record(lease.shard_id)
        if lease != expected:
            raise JournalError("lease identity differs")
        ordinal = self._ordinals[lease.shard_id]
        existing = self._records().get((ordinal, "lease"))
        if existing is None:
            raise JournalError("shard lease is missing")
        self._require_record(existing, record, "shard lease")
        return ordinal

    def _event(self, lease: Lease, kind: str) -> dict:
        return {"schema_version": self.schema_version, "kind": kind,
                "run_digest": self.run_digest, "lease_token": lease.token,
                **self._shard_record(JournalShard(lease.shard_id, lease.bounds))}

    @staticmethod
    def _ref_record(ref: _segments.ArtifactRef) -> dict:
        return {"namespace": ref.namespace, "sha256": ref.sha256, "size_bytes": ref.size_bytes}

    @staticmethod
    def _ref(value: object, namespace: str) -> _segments.ArtifactRef:
        if type(value) is not dict or set(value) != {"namespace", "sha256", "size_bytes"}:
            raise JournalError("invalid exact artifact reference")
        if value["namespace"] != namespace:
            raise JournalError("exact artifact namespace differs")
        return _segments.ArtifactRef(**value)

    def _cursor(self, lease: Lease) -> tuple[int, _segments.ArtifactRef | None, _segments.ArtifactRef | None]:
        ordinal = self._validate(lease)
        latest = (lease.bounds.start, None, None)
        for (index, phase), receipt in sorted(self._records().items()):
            if index != ordinal or not phase.startswith("cursor-"):
                continue
            position = int(phase[7:])
            if not lease.bounds.start <= position <= lease.bounds.stop:
                raise JournalError("cursor is outside its shard range")
            document = self._document(receipt)
            payload = self._ref(document.get("payload"), "shard-payloads")
            self._require_record(receipt, {
                **self._event(lease, "cursor"), "next_index": position,
                "payload": self._ref_record(payload)}, "cursor")
            self._active().read_artifact(payload)
            latest = position, payload, receipt
        return latest

    def read_cursor(self, lease: Lease) -> tuple[int, bytes | None]:
        position, payload, _receipt = self._cursor(lease)
        return position, None if payload is None else self._active().read_artifact(payload)

    def write_cursor(self, lease: Lease, next_index: int, payload: bytes) -> None:
        ordinal = self._validate(lease)
        if type(payload) is not bytes:
            raise TypeError("checkpoint payload must be exact bytes")
        if type(next_index) is not int or not lease.bounds.start <= next_index <= lease.bounds.stop:
            raise JournalError("cursor is outside its shard range")
        previous, previous_payload, _receipt = self._cursor(lease)
        if next_index < previous:
            raise JournalError("resume cursor cannot move backwards")
        ref = _segments.ArtifactRef("shard-payloads", hashlib.sha256(payload).hexdigest(), len(payload))
        if next_index == previous and previous_payload is not None and ref != previous_payload:
            raise JournalError("checkpoint at the same cursor has different bytes")
        document = {**self._event(lease, "cursor"), "next_index": next_index,
                    "payload": self._ref_record(ref)}
        self._active().commit_artifacts_with_receipt(
            (("shard-payloads", payload),), ordinal=ordinal,
            phase=f"cursor-{next_index:020d}", receipt_payload=document)

    def commit(self, lease: Lease, payload_digest: str) -> bool:
        ordinal = self._validate(lease)
        _digest("payload_digest", payload_digest)
        position, payload, cursor = self._cursor(lease)
        if position != lease.bounds.stop or payload is None or cursor is None:
            raise JournalError("cannot commit an incomplete shard")
        if payload.sha256 != payload_digest:
            raise JournalError("commit payload hash differs from the authenticated cursor")
        document = {**self._event(lease, "commit"), "cursor_receipt_sha256": cursor.sha256,
                    "payload": self._ref_record(payload)}
        existing = self._records().get((ordinal, "commit"))
        if existing is not None:
            self._require_record(existing, document, "committed shard")
            return False
        self._active().commit_receipt(ordinal, "commit", document)
        return True

    def read_committed(self, lease: Lease) -> bytes | None:
        ordinal = self._validate(lease)
        receipt = self._records().get((ordinal, "commit"))
        if receipt is None:
            return None
        position, payload, cursor = self._cursor(lease)
        if position != lease.bounds.stop or payload is None or cursor is None:
            raise JournalError("committed shard has no complete authenticated cursor")
        self._require_record(receipt, {
            **self._event(lease, "commit"), "cursor_receipt_sha256": cursor.sha256,
            "payload": self._ref_record(payload)}, "committed shard")
        return self._active().read_artifact(payload)

    def record_failure(self, lease: Lease, message: str) -> bool:
        ordinal = self._validate(lease)
        if type(message) is not str or len(message.encode("utf-8")) > 8192:
            raise ValueError("failure message must be bounded UTF-8 text")
        if self.read_committed(lease) is not None:
            return False
        self.status(lease)
        count = sum(index == ordinal and phase.startswith("failure-")
                    for index, phase in self._records())
        self._active().commit_receipt(ordinal, f"failure-{count + 1:020d}", {
            **self._event(lease, "failure"), "attempt": count + 1, "message": message})
        return True

    def status(self, lease: Lease) -> str:
        ordinal = self._validate(lease)
        if self.read_committed(lease) is not None:
            return "complete"
        failures = [(phase, ref) for (index, phase), ref in self._records().items()
                    if index == ordinal and phase.startswith("failure-")]
        for number, (phase, ref) in enumerate(sorted(failures), start=1):
            doc = self._document(ref)
            message = doc.get("message")
            if type(message) is not str or len(message.encode("utf-8")) > 8192:
                raise JournalError("invalid failure message")
            if int(phase[8:]) != number:
                raise JournalError("failure event sequence has a gap")
            self._require_record(ref, {**self._event(lease, "failure"),
                "attempt": number, "message": message}, "failure")
        return "failed" if failures else "pending"

    def require_contiguous_cover(self) -> tuple[str, ...]:
        commits = []
        records = self._records()
        for ordinal, shard in enumerate(self.shards):
            lease, _record = self._lease_record(shard.shard_id)
            if (ordinal, "lease") not in records or self.read_committed(lease) is None:
                raise JournalError(f"missing committed shard: {shard.shard_id}")
            commits.append(records[ordinal, "commit"].sha256)
        return tuple(commits)

    def commit_final(self, result: bytes, summary: bytes, *, next_source: bytes | None = None) -> None:
        commits = self.require_contiguous_cover()
        values = {"result": result, "summary": summary, "next-source": next_source}
        if type(result) is not bytes or type(summary) is not bytes or (next_source is not None and type(next_source) is not bytes):
            raise TypeError("final artifacts must be exact bytes")
        entries = tuple((name, raw) for name, raw in values.items() if raw is not None)
        refs = {name: self._ref_record(_segments.ArtifactRef(name,
            hashlib.sha256(raw).hexdigest(), len(raw))) for name, raw in entries}
        self._active().commit_artifacts_with_receipt(entries, ordinal=0, phase="final",
            receipt_payload={"schema_version": self.schema_version, "kind": "final",
                "run_digest": self.run_digest, "commits": list(commits), "artifacts": refs})

    def read_final(self) -> JournalFinalArtifacts | None:
        receipt = self._records().get((0, "final"))
        if receipt is None:
            return None
        commits = self.require_contiguous_cover()
        document = self._document(receipt)
        refs = document.get("artifacts")
        if type(refs) is not dict or set(refs) not in ({"result", "summary"}, {"result", "summary", "next-source"}):
            raise JournalError("final artifact inventory differs")
        parsed = {name: self._ref(value, name) for name, value in refs.items()}
        self._require_record(receipt, {"schema_version": self.schema_version, "kind": "final",
            "run_digest": self.run_digest, "commits": list(commits),
            "artifacts": {name: self._ref_record(ref) for name, ref in parsed.items()}}, "final commit")
        values = {name: self._active().read_artifact(ref) for name, ref in parsed.items()}
        paths = {name: self._active().artifacts_directory / ref.namespace / f"{ref.sha256}.bin"
                 for name, ref in parsed.items()}
        return JournalFinalArtifacts(values["result"], values["summary"], values.get("next-source"),
            paths["result"], paths["summary"], paths.get("next-source"))


__all__ = [
    "DurableExactRunJournal",
    "ExactJournalLimits",
    "ExactRunJournal",
    "JournalError",
    "JournalFinalArtifacts",
    "JournalShard",
    "Lease",
    "LeaseConflict",
    "ShardRange",
]
