"""Locked compare-and-swap registry for model and dataset pointers."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from spinor_mcts.dataio.codecs.json import canonical_json_bytes, loads_json

from .atomic import atomic_write_bytes, stable_read_bytes


REGISTRY_SCHEMA = "spinor-mcts-workspace-registry-v1"


class RegistryConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class RegistrySnapshot:
    record: dict[str, Any]
    digest: str | None


class WorkspaceRegistry:
    """Linux workspace registry; no last-writer-wins update is permitted."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().absolute()
        self.lock_path = self.path.with_name(f".{self.path.name}.lock")

    def read(self) -> RegistrySnapshot:
        if not self.path.exists():
            return RegistrySnapshot(
                {"schema": REGISTRY_SCHEMA, "models": {}, "pointers": {}}, None
            )
        payload = stable_read_bytes(self.path)
        value = loads_json(payload, require_canonical=True)
        if type(value) is not dict or set(value) != {"models", "pointers", "schema"}:
            raise ValueError("workspace registry fields differ")
        if value["schema"] != REGISTRY_SCHEMA:
            raise ValueError("workspace registry schema differs")
        if type(value["models"]) is not dict or type(value["pointers"]) is not dict:
            raise TypeError("workspace registry maps differ")
        return RegistrySnapshot(value, hashlib.sha256(payload).hexdigest())

    def compare_and_swap(
        self,
        *,
        expected_digest: str | None,
        record: Mapping[str, Any],
    ) -> RegistrySnapshot:
        if type(record) is not dict:
            record = dict(record)
        if set(record) != {"models", "pointers", "schema"}:
            raise ValueError("workspace registry fields differ")
        if record["schema"] != REGISTRY_SCHEMA:
            raise ValueError("workspace registry schema differs")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                import fcntl
            except ImportError as exc:  # pragma: no cover - documented Linux support
                raise RuntimeError("workspace registry locking requires POSIX fcntl") from exc
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            current = self.read()
            if current.digest != expected_digest:
                raise RegistryConflict(
                    f"registry parent differs: expected={expected_digest}, actual={current.digest}"
                )
            payload = canonical_json_bytes(dict(record))
            atomic_write_bytes(self.path, payload, overwrite=current.digest is not None)
            return RegistrySnapshot(dict(record), hashlib.sha256(payload).hexdigest())
        finally:
            try:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)


__all__ = [
    "REGISTRY_SCHEMA", "RegistryConflict", "RegistrySnapshot", "WorkspaceRegistry",
]
