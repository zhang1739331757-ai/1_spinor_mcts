"""Content-addressed byte commitments."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping

from ..errors import IntegrityError
from ._validation import (
    exact_fields,
    exact_integer,
    exact_object,
    exact_text,
    sha256_hex,
)


CONTENT_DIGEST_SCHEMA = "spinor-mcts.content-digest"
CONTENT_DIGEST_VERSION = 1


@dataclass(frozen=True)
class ContentDigest:
    """A byte count and SHA-256 that must always be verified together."""

    byte_count: int
    sha256: str
    schema: str = CONTENT_DIGEST_SCHEMA
    schema_version: int = CONTENT_DIGEST_VERSION

    def __post_init__(self) -> None:
        if type(self.schema) is not str or self.schema != CONTENT_DIGEST_SCHEMA:
            raise ValueError("content digest schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != CONTENT_DIGEST_VERSION
        ):
            raise ValueError("content digest schema version differs")
        exact_integer(self.byte_count, "content digest byte_count", minimum=0)
        sha256_hex(self.sha256, "content digest sha256")

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray | memoryview) -> "ContentDigest":
        if type(raw) not in {bytes, bytearray, memoryview}:
            raise TypeError("content must be exact bytes-like data")
        payload = bytes(raw)
        return cls(byte_count=len(payload), sha256=sha256(payload).hexdigest())

    def verify(self, raw: bytes | bytearray | memoryview, *, where: str) -> None:
        actual = ContentDigest.from_bytes(raw)
        if actual != self:
            raise IntegrityError(
                f"{where} content differs: expected "
                f"{self.byte_count} bytes/{self.sha256}, got "
                f"{actual.byte_count} bytes/{actual.sha256}"
            )

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "byte_count": self.byte_count,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "sha256": self.sha256,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "ContentDigest":
        record = exact_object(value, "content digest")
        exact_fields(
            record,
            required={"byte_count", "schema", "schema_version", "sha256"},
            where="content digest",
        )
        return cls(
            byte_count=exact_integer(
                record["byte_count"],
                "content digest byte_count",
                minimum=0,
            ),
            sha256=sha256_hex(record["sha256"], "content digest sha256"),
            schema=exact_text(record["schema"], "content digest schema"),
            schema_version=exact_integer(
                record["schema_version"],
                "content digest schema_version",
                minimum=1,
            ),
        )


__all__ = [
    "CONTENT_DIGEST_SCHEMA",
    "CONTENT_DIGEST_VERSION",
    "ContentDigest",
]
