"""Target-blind complexity measures for exact sparse expressions.

This module deliberately lives below search environments so reward, reporting,
and tests can compare exact states without importing a candidate enumerator or
any optional numerical/model dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

from .ir import SparseExpression


@dataclass(frozen=True, order=True)
class SparseComplexity:
    """Configuration-independent simplicity tuple for a sparse expression."""

    terms: int
    numerator_atoms: int
    denominator_atoms: int
    coefficient_bits: int

    @classmethod
    def of(cls, expression: SparseExpression) -> "SparseComplexity":
        if not isinstance(expression, SparseExpression):
            raise TypeError("expression must be a SparseExpression")
        terms, numerator, denominator, bits = expression.complexity
        return cls(terms, numerator, denominator, bits)

    @property
    def scalar(self) -> float:
        """Return the established target-blind scalarization."""

        return (
            8.0 * self.terms
            + self.numerator_atoms
            + self.denominator_atoms
            + 0.05 * self.coefficient_bits
        )


__all__ = ["SparseComplexity"]
