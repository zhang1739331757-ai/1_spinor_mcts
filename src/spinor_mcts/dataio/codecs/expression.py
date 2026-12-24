"""Injected expression-codec boundary.

M4 must not import frontend or rewrite implementations.  A core expression
codec can satisfy this Protocol once its canonical representation is available.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, TypeVar, runtime_checkable


ExpressionT = TypeVar("ExpressionT")


@runtime_checkable
class ExpressionRecordCodec(Protocol[ExpressionT]):
    """Translate one typed expression to an exact, canonical record."""

    @property
    def schema_id(self) -> str:
        """Stable identifier for the expression wire schema."""

    def encode(self, expression: ExpressionT) -> Mapping[str, Any]:
        """Return an exact JSON object; executable payloads are forbidden."""

    def decode(self, record: Mapping[str, Any]) -> ExpressionT:
        """Validate and reconstruct one typed expression."""

    def canonical_bytes(self, expression: ExpressionT) -> bytes:
        """Return the context-aware canonical bytes committed by its digest."""


__all__ = ["ExpressionRecordCodec", "ExpressionT"]
