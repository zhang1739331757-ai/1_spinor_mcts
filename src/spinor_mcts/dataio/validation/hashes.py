"""Hash helpers with exact lowercase SHA-256 verification."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

from ..codecs.json import canonical_json_bytes
from ..errors import IntegrityError
from ..schema._validation import sha256_hex


def sha256_bytes(raw: bytes | bytearray | memoryview) -> str:
    if type(raw) not in {bytes, bytearray, memoryview}:
        raise TypeError("hash input must be exact bytes-like data")
    return sha256(bytes(raw)).hexdigest()


def sha256_canonical_json(value: Any, *, allow_floats: bool = False) -> str:
    return sha256(canonical_json_bytes(value, allow_floats=allow_floats)).hexdigest()


def verify_sha256(
    raw: bytes | bytearray | memoryview,
    expected_sha256: str,
    *,
    where: str,
) -> None:
    expected = sha256_hex(expected_sha256, f"{where} expected SHA-256")
    actual = sha256_bytes(raw)
    if actual != expected:
        raise IntegrityError(
            f"{where} SHA-256 mismatch: expected={expected}, actual={actual}"
        )


__all__ = ["sha256_bytes", "sha256_canonical_json", "verify_sha256"]
