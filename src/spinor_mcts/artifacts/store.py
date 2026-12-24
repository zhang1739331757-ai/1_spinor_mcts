"""Small content-addressed artifact store built on atomic primitives."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spinor_mcts.dataio.codecs.json import canonical_json_bytes, loads_json

from .atomic import AtomicWriteConflict, atomic_write_bytes, stable_read_bytes


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class StoredObject:
    sha256: str
    byte_count: int
    media_type: str

    def __post_init__(self) -> None:
        if type(self.sha256) is not str or not _SHA256.fullmatch(self.sha256):
            raise TypeError("stored object sha256 must be lowercase hexadecimal")
        if type(self.byte_count) is not int or self.byte_count < 0:
            raise TypeError("stored object byte_count must be a non-negative integer")
        if type(self.media_type) is not str or not self.media_type:
            raise TypeError("stored object media_type must be a non-empty string")


class ContentAddressedStore:
    """Publish immutable bytes once and verify every read."""

    def __init__(self, root: str | Path, *, maximum_object_bytes: int = 64 << 20) -> None:
        if type(maximum_object_bytes) is not int or maximum_object_bytes <= 0:
            raise TypeError("maximum_object_bytes must be one positive exact integer")
        self.root = Path(root).expanduser().absolute()
        self.maximum_object_bytes = maximum_object_bytes

    def put_bytes(
        self, payload: bytes, *, media_type: str = "application/octet-stream"
    ) -> StoredObject:
        if type(payload) is not bytes:
            raise TypeError("artifact payload must have exact type bytes")
        if len(payload) > self.maximum_object_bytes:
            raise ArtifactIntegrityError("artifact exceeds maximum_object_bytes")
        digest = hashlib.sha256(payload).hexdigest()
        path = self._path(digest)
        try:
            atomic_write_bytes(path, payload)
        except AtomicWriteConflict:
            existing = stable_read_bytes(path)
            if existing != payload:
                raise ArtifactIntegrityError("digest path contains different bytes")
        return StoredObject(digest, len(payload), media_type)

    def put_json(self, value: Any) -> StoredObject:
        return self.put_bytes(
            canonical_json_bytes(value), media_type="application/json"
        )

    def get_bytes(self, reference: StoredObject | str) -> bytes:
        digest = reference.sha256 if type(reference) is StoredObject else reference
        if type(digest) is not str or not _SHA256.fullmatch(digest):
            raise TypeError("artifact digest must be lowercase SHA-256 hexadecimal")
        payload = stable_read_bytes(self._path(digest))
        if len(payload) > self.maximum_object_bytes:
            raise ArtifactIntegrityError("stored artifact exceeds configured limit")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != digest:
            raise ArtifactIntegrityError(
                f"stored artifact digest differs: expected={digest}, actual={actual}"
            )
        if type(reference) is StoredObject and len(payload) != reference.byte_count:
            raise ArtifactIntegrityError("stored artifact byte count differs")
        return payload

    def get_json(self, reference: StoredObject | str) -> Any:
        return loads_json(self.get_bytes(reference), require_canonical=True)

    def has(self, digest: str) -> bool:
        if type(digest) is not str or not _SHA256.fullmatch(digest):
            return False
        return self._path(digest).is_file()

    def _path(self, digest: str) -> Path:
        return self.root / "sha256" / digest[:2] / digest[2:]


__all__ = ["ArtifactIntegrityError", "ContentAddressedStore", "StoredObject"]
