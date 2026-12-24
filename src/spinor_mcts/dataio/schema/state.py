"""Core-independent, content-addressed expression state records."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping, TypeVar

from ..codecs.expression import ExpressionRecordCodec
from ..codecs.json import canonical_json_bytes
from ..errors import IntegrityError
from ._validation import (
    exact_fields,
    exact_integer,
    exact_object,
    identifier,
    sha256_hex,
)


STATE_RECORD_SCHEMA = "spinor-mcts.state-record"
STATE_RECORD_VERSION = 1
STATE_ID_DOMAIN = "spinor-mcts.context-bound-state-id.v1"
STATE_RECORD_DIGEST_DOMAIN = "spinor-mcts.state-record.v1"

ExpressionT = TypeVar("ExpressionT")


def _state_id_payload(
    *,
    context: Mapping[str, Any],
    expression_schema: str,
    canonical_sha256: str,
) -> dict[str, Any]:
    return {
        "canonical_sha256": canonical_sha256,
        "context": dict(context),
        "digest_domain": STATE_ID_DOMAIN,
        "expression_schema": expression_schema,
    }


def _record_payload(
    *,
    state_id: str,
    canonical_sha256: str,
    canonical_byte_count: int,
    context: Mapping[str, Any],
    expression_schema: str,
    expression: Mapping[str, Any],
    state_roles: tuple[str, ...],
    source_id: str,
) -> dict[str, Any]:
    return {
        "canonical_byte_count": canonical_byte_count,
        "canonical_sha256": canonical_sha256,
        "context": dict(context),
        "digest_domain": STATE_RECORD_DIGEST_DOMAIN,
        "expression": dict(expression),
        "expression_schema": expression_schema,
        "schema": STATE_RECORD_SCHEMA,
        "schema_version": STATE_RECORD_VERSION,
        "source_id": source_id,
        "state_id": state_id,
        "state_roles": list(state_roles),
    }


@dataclass(frozen=True)
class StateRecord:
    """Authenticated expression payload whose symbolic codec is injected."""

    state_id: str
    canonical_sha256: str
    canonical_byte_count: int
    context: Mapping[str, Any]
    expression_schema: str
    expression: Mapping[str, Any]
    state_roles: tuple[str, ...]
    source_id: str
    record_sha256: str
    schema: str = STATE_RECORD_SCHEMA
    schema_version: int = STATE_RECORD_VERSION

    def __post_init__(self) -> None:
        sha256_hex(self.state_id, "state_id")
        sha256_hex(self.canonical_sha256, "state canonical_sha256")
        exact_integer(
            self.canonical_byte_count,
            "state canonical_byte_count",
            minimum=1,
        )
        context = exact_object(self.context, "state context")
        if not context:
            raise ValueError("state context may not be empty")
        expression = exact_object(self.expression, "state expression")
        identifier(self.expression_schema, "state expression_schema")
        identifier(self.source_id, "state source_id")
        if type(self.state_roles) is not tuple or not self.state_roles:
            raise TypeError("state_roles must be a non-empty exact tuple")
        checked_roles = tuple(
            identifier(role, f"state_roles[{index}]")
            for index, role in enumerate(self.state_roles)
        )
        if checked_roles != tuple(sorted(set(checked_roles))):
            raise ValueError("state_roles must be sorted and unique")
        sha256_hex(self.record_sha256, "state record_sha256")
        if self.schema != STATE_RECORD_SCHEMA:
            raise ValueError("state record schema differs")
        if type(self.schema_version) is not int or self.schema_version != STATE_RECORD_VERSION:
            raise ValueError("state record schema version differs")

        expected_state_id = sha256(
            canonical_json_bytes(
                _state_id_payload(
                    context=context,
                    expression_schema=self.expression_schema,
                    canonical_sha256=self.canonical_sha256,
                )
            )
        ).hexdigest()
        if self.state_id != expected_state_id:
            raise IntegrityError(
                f"context-bound state_id mismatch: expected={expected_state_id}, "
                f"actual={self.state_id}"
            )
        payload = _record_payload(
            state_id=self.state_id,
            canonical_sha256=self.canonical_sha256,
            canonical_byte_count=self.canonical_byte_count,
            context=context,
            expression_schema=self.expression_schema,
            expression=expression,
            state_roles=self.state_roles,
            source_id=self.source_id,
        )
        expected_record = sha256(canonical_json_bytes(payload)).hexdigest()
        if self.record_sha256 != expected_record:
            raise IntegrityError(
                f"state record_sha256 mismatch: expected={expected_record}, "
                f"actual={self.record_sha256}"
            )

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        payload = _record_payload(
            state_id=self.state_id,
            canonical_sha256=self.canonical_sha256,
            canonical_byte_count=self.canonical_byte_count,
            context=self.context,
            expression_schema=self.expression_schema,
            expression=self.expression,
            state_roles=self.state_roles,
            source_id=self.source_id,
        )
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "StateRecord":
        record = exact_object(value, "state record")
        exact_fields(
            record,
            required={
                "canonical_byte_count",
                "canonical_sha256",
                "context",
                "digest_domain",
                "expression",
                "expression_schema",
                "record_sha256",
                "schema",
                "schema_version",
                "source_id",
                "state_id",
                "state_roles",
            },
            where="state record",
        )
        if record["digest_domain"] != STATE_RECORD_DIGEST_DOMAIN:
            raise ValueError("state record digest domain differs")
        raw_roles = record["state_roles"]
        if type(raw_roles) is not list:
            raise TypeError("state_roles must be an exact JSON array")
        return cls(
            state_id=sha256_hex(record["state_id"], "state_id"),
            canonical_sha256=sha256_hex(
                record["canonical_sha256"],
                "state canonical_sha256",
            ),
            canonical_byte_count=exact_integer(
                record["canonical_byte_count"],
                "state canonical_byte_count",
                minimum=1,
            ),
            context=exact_object(record["context"], "state context"),
            expression_schema=identifier(
                record["expression_schema"],
                "state expression_schema",
            ),
            expression=exact_object(record["expression"], "state expression"),
            state_roles=tuple(raw_roles),
            source_id=identifier(record["source_id"], "state source_id"),
            record_sha256=sha256_hex(
                record["record_sha256"],
                "state record_sha256",
            ),
            schema=record["schema"],
            schema_version=record["schema_version"],
        )


def make_state_record(
    expression: ExpressionT,
    *,
    codec: ExpressionRecordCodec[ExpressionT],
    context: Mapping[str, Any],
    state_roles: tuple[str, ...],
    source_id: str,
) -> StateRecord:
    """Build one state without importing the concrete core expression type."""

    expression_record = dict(codec.encode(expression))
    canonical = codec.canonical_bytes(expression)
    if type(canonical) is not bytes or not canonical:
        raise TypeError("expression codec canonical_bytes must return non-empty bytes")
    canonical_digest = sha256(canonical).hexdigest()
    state_id = sha256(
        canonical_json_bytes(
            _state_id_payload(
                context=context,
                expression_schema=codec.schema_id,
                canonical_sha256=canonical_digest,
            )
        )
    ).hexdigest()
    payload = _record_payload(
        state_id=state_id,
        canonical_sha256=canonical_digest,
        canonical_byte_count=len(canonical),
        context=context,
        expression_schema=codec.schema_id,
        expression=expression_record,
        state_roles=state_roles,
        source_id=source_id,
    )
    return StateRecord(
        state_id=state_id,
        canonical_sha256=canonical_digest,
        canonical_byte_count=len(canonical),
        context=dict(context),
        expression_schema=codec.schema_id,
        expression=expression_record,
        state_roles=state_roles,
        source_id=source_id,
        record_sha256=sha256(canonical_json_bytes(payload)).hexdigest(),
    )


def verify_state_expression(
    state: StateRecord,
    codec: ExpressionRecordCodec[ExpressionT],
) -> ExpressionT:
    """Reconstruct canonical bytes and reject a syntactically valid forgery."""

    state.__post_init__()
    if codec.schema_id != state.expression_schema:
        raise IntegrityError(
            "expression codec schema differs: "
            f"record={state.expression_schema!r}, codec={codec.schema_id!r}"
        )
    expression = codec.decode(state.expression)
    canonical = codec.canonical_bytes(expression)
    if type(canonical) is not bytes:
        raise TypeError("expression codec canonical_bytes must return exact bytes")
    actual_digest = sha256(canonical).hexdigest()
    if len(canonical) != state.canonical_byte_count or actual_digest != state.canonical_sha256:
        raise IntegrityError(
            "expression canonical content differs from state commitment: "
            f"expected={state.canonical_byte_count}/{state.canonical_sha256}, "
            f"actual={len(canonical)}/{actual_digest}"
        )
    return expression


__all__ = [
    "STATE_ID_DOMAIN",
    "STATE_RECORD_DIGEST_DOMAIN",
    "STATE_RECORD_SCHEMA",
    "STATE_RECORD_VERSION",
    "StateRecord",
    "make_state_record",
    "verify_state_expression",
]
