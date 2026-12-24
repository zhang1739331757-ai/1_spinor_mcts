"""Old-byte to new-behavior migration receipts without importing archive code."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from spinor_mcts.artifacts.atomic import stable_read_bytes


SCHEMA_VERSION = "spinor-mcts-replay-migration-receipt-v1"


def _sha(value: object, where: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise TypeError(f"{where} must be one lowercase SHA-256 digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{where} is not hexadecimal") from exc
    if len(decoded) != 32 or value != value.lower():
        raise ValueError(f"{where} must be one lowercase SHA-256 digest")
    return value


@dataclass(frozen=True)
class MigrationReceipt:
    capability_id: str
    old_raw_sha256: str
    new_source_sha256: str
    input_sha256: str
    output_sha256: str
    verifier: str
    status: str = "verified"
    details: Mapping[str, Any] | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.capability_id) is not str or not self.capability_id:
            raise TypeError("capability_id must be non-empty")
        for name in (
            "old_raw_sha256",
            "new_source_sha256",
            "input_sha256",
            "output_sha256",
        ):
            _sha(getattr(self, name), name)
        if type(self.verifier) is not str or not self.verifier:
            raise TypeError("verifier must be non-empty")
        if self.status not in {"verified", "failed", "censored"}:
            raise ValueError("migration receipt status differs")
        if self.details is not None and type(self.details) is not dict:
            raise TypeError("migration receipt details must have exact type dict")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("migration receipt schema version differs")

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "capability_id": self.capability_id,
            "input_sha256": self.input_sha256,
            "new_source_sha256": self.new_source_sha256,
            "old_raw_sha256": self.old_raw_sha256,
            "output_sha256": self.output_sha256,
            "schema_version": self.schema_version,
            "status": self.status,
            "verifier": self.verifier,
        }
        if self.details is not None:
            record["details"] = dict(self.details)
        return record

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "MigrationReceipt":
        if type(value) is not dict:
            raise TypeError("migration receipt must have exact type dict")
        required = {
            "capability_id", "input_sha256", "new_source_sha256",
            "old_raw_sha256", "output_sha256", "schema_version", "status", "verifier",
        }
        optional = {"details"}
        if set(value) - required - optional or required - set(value):
            raise ValueError("migration receipt fields differ")
        return cls(**dict(value))


def sha256_bytes(payload: bytes) -> str:
    if type(payload) is not bytes:
        raise TypeError("payload must have exact type bytes")
    return hashlib.sha256(payload).hexdigest()


def verify_archive_binding(
    repository_root: str | Path, bridge_record: Mapping[str, Any]
) -> bytes:
    if type(bridge_record) is not dict:
        raise TypeError("bridge record must have exact type dict")
    locator = bridge_record.get("archive_locator")
    if type(locator) is not str or locator.startswith("/") or ".." in Path(locator).parts:
        raise ValueError("archive locator must be one repository-relative path")
    payload = stable_read_bytes(Path(repository_root).absolute() / locator)
    expected = _sha(bridge_record.get("raw_sha256"), "bridge raw_sha256")
    if sha256_bytes(payload) != expected:
        raise ValueError("archive bytes differ from bridge raw_sha256")
    return payload


def make_migration_receipt(
    *, capability_id: str, old_raw_sha256: str, new_source: bytes,
    frozen_input: bytes, verified_output: bytes, verifier: str,
    details: dict[str, Any] | None = None,
) -> MigrationReceipt:
    return MigrationReceipt(
        capability_id=capability_id,
        old_raw_sha256=old_raw_sha256,
        new_source_sha256=sha256_bytes(new_source),
        input_sha256=sha256_bytes(frozen_input),
        output_sha256=sha256_bytes(verified_output),
        verifier=verifier,
        details=details,
    )


def load_receipt(path: str | Path) -> MigrationReceipt:
    try:
        record = json.loads(stable_read_bytes(path))
    except json.JSONDecodeError as exc:
        raise ValueError("migration receipt is not valid JSON") from exc
    return MigrationReceipt.from_record(record)


__all__ = [
    "MigrationReceipt", "SCHEMA_VERSION", "load_receipt",
    "make_migration_receipt", "sha256_bytes", "verify_archive_binding",
]
