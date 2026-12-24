"""Exact shared state audit extracted from the legacy mixed planner."""
from __future__ import annotations

from dataclasses import dataclass

from .complexity import SparseComplexity
from .ir import SparseExpression


MIXED_TERM_ACTION_STATE_AUDIT_V1 = "spinor-mixed-term-action-state-audit-v1"


def _positive_exact_int(value: object, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise TypeError(f"{where} must be one positive exact integer")
    return value


def _nonnegative_exact_int(value: object, where: str) -> int:
    if type(value) is not int or value < 0:
        raise TypeError(f"{where} must be one non-negative exact integer")
    return value


def _digest(value: object, where: str) -> bytes:
    if type(value) is not bytes or len(value) != 32:
        raise TypeError(f"{where} must be exact 32-byte SHA-256 data")
    return value


@dataclass(frozen=True)
class MixedTermActionStateAudit:
    digest: bytes
    complexity: SparseComplexity
    canonical_bytes: int
    version: str = MIXED_TERM_ACTION_STATE_AUDIT_V1

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version != MIXED_TERM_ACTION_STATE_AUDIT_V1:
            raise ValueError("mixed state-audit version differs")
        _digest(self.digest, "state digest")
        if type(self.complexity) is not SparseComplexity:
            raise TypeError("state complexity must have exact SparseComplexity type")
        for name in (
            "terms",
            "numerator_atoms",
            "denominator_atoms",
            "coefficient_bits",
        ):
            _nonnegative_exact_int(
                getattr(self.complexity, name), f"state complexity {name}"
            )
        _positive_exact_int(self.canonical_bytes, "state canonical byte count")

    @classmethod
    def of(cls, state: SparseExpression) -> "MixedTermActionStateAudit":
        if type(state) is not SparseExpression:
            raise TypeError("state audit requires an exact SparseExpression")
        return cls(
            bytes(state.digest),
            SparseComplexity.of(state),
            len(state.canonical_bytes),
        )
