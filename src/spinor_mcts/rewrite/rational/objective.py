"""Exact historical lexicographic rational plateau objective."""
from __future__ import annotations

from spinor_mcts.core.rational.ir import RationalExpression
from spinor_mcts.rewrite.rational.closure import RationalClosureStateProfile

RATIONAL_MACRO_OBJECTIVE_VERSION = (
    "rational-plateau-lex:numerator-terms,blocks,denominator-terms,"
    "numerator-atoms,laurent-denominator-atoms,formal-denominator-atoms,"
    "coefficient-bits:v1"
)


def rational_macro_objective(
    state_or_profile: RationalExpression | RationalClosureStateProfile,
) -> tuple[int, int, int, int, int, int, int]:
    """Return the versioned exact plateau objective used for acceptance."""

    profile = (
        state_or_profile
        if isinstance(state_or_profile, RationalClosureStateProfile)
        else RationalClosureStateProfile.of(state_or_profile)
    )
    if not isinstance(profile, RationalClosureStateProfile):
        raise TypeError("value must be a rational expression or state profile")
    return (
        profile.numerator_terms,
        profile.blocks,
        profile.denominator_terms,
        profile.numerator_atoms,
        profile.laurent_denominator_atoms,
        profile.denominator_atoms,
        profile.coefficient_bits,
    )


