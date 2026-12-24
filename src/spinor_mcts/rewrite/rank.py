"""Exact target-independent plateau ordering, extracted from the legacy bridge."""
from __future__ import annotations

from typing import Tuple

from spinor_mcts.core.complexity import SparseComplexity
from spinor_mcts.core.ir import SparseExpression


ComplexityRank = Tuple[int, int, int, int, int]


def complexity_rank(value: SparseExpression | SparseComplexity) -> ComplexityRank:
    """Return the public, target-independent plateau ordering.

    Term count dominates.  At equal term count, total Laurent degree is
    minimized before denominator degree, numerator degree and exact coefficient
    bit size.  Digests are intentionally *not* part of semantic improvement;
    callers use them only to break ties between equally simple states.
    """

    complexity = (
        SparseComplexity.of(value)
        if isinstance(value, SparseExpression)
        else value
    )
    if not isinstance(complexity, SparseComplexity):
        raise TypeError("value must be a SparseExpression or SparseComplexity")
    return (
        complexity.terms,
        complexity.numerator_atoms + complexity.denominator_atoms,
        complexity.denominator_atoms,
        complexity.numerator_atoms,
        complexity.coefficient_bits,
    )
