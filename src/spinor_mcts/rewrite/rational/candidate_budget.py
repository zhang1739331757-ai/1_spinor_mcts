"""Exact linear-build budget profile for rational term-action candidates.

This helper extracts the per-term accounting technique first exercised by
``tools.rational_fast_exact_closure``.  It changes no action vocabulary and
does not construct or validate replacements: the caller supplies the frozen
core-rule RHS term-count function, while exact execution remains with the
ordinary symbolic engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from spinor_mcts.rewrite.identities import ActionRef
from spinor_mcts.core.ir import LaurentMonomial, SparseExpression


@dataclass(frozen=True, slots=True)
class _TermBudgetItem:
    term: LaurentMonomial
    term_id: bytes
    power_map: Mapping[object, int]
    atom_count: int
    numerator_bits: int
    denominator_bits: int
    max_abs_exponent: int


class CoreTermActionBudgetProfile:
    """O(1)+local-atoms equivalent of the generic term-action preflight."""

    def __init__(
        self,
        expression: SparseExpression,
        budget: object,
        *,
        replacement_term_count: Callable[[SparseExpression, ActionRef], int],
    ) -> None:
        if not isinstance(expression, SparseExpression):
            raise TypeError("term profile expression must be SparseExpression")
        if not callable(replacement_term_count):
            raise TypeError("replacement_term_count must be callable")
        profiles = []
        for term in expression.terms:
            powers = dict(term.powers)
            profiles.append(
                _TermBudgetItem(
                    term=term,
                    term_id=term.term_id,
                    power_map=powers,
                    atom_count=sum(abs(value) for value in powers.values()),
                    numerator_bits=abs(term.coefficient.numerator).bit_length(),
                    denominator_bits=term.coefficient.denominator.bit_length(),
                    max_abs_exponent=max(
                        (abs(value) for value in powers.values()),
                        default=0,
                    ),
                )
            )
        by_id = {profile.term_id: profile for profile in profiles}
        if len(by_id) != len(profiles):
            raise RuntimeError("term profile refuses a term-id collision")
        self.expression = expression
        self.budget = budget
        self.replacement_term_count = replacement_term_count
        self.profiles = tuple(profiles)
        self.by_id = by_id
        self.total_atoms = sum(profile.atom_count for profile in profiles)
        self.total_numerator_bits = sum(
            profile.numerator_bits for profile in profiles
        )
        self.total_denominator_bits = sum(
            profile.denominator_bits for profile in profiles
        )
        self.invalid_exponent_ids = frozenset(
            profile.term_id
            for profile in profiles
            if profile.max_abs_exponent > budget.max_atom_exponent
        )

    @staticmethod
    def _coefficient_bound(
        count: int,
        numerator_bits: int,
        denominator_bits: int,
    ) -> int:
        if not count:
            return 0
        if count == 1:
            return numerator_bits + denominator_bits
        return numerator_bits + 2 * denominator_bits + count

    def fits(self, action: ActionRef) -> bool:
        """Match the generic profile exactly for one exact term action."""

        if type(action) is not ActionRef or action.scope != "term":
            raise TypeError("term profile accepts exact term actions only")
        if action.term_id is None:
            return False
        selected = self.by_id.get(action.term_id)
        if selected is None:
            return False
        exponent = selected.power_map.get(action.anchor, 0)
        if exponent <= 0:
            return False

        budget = self.budget
        replacement_terms = self.replacement_term_count(self.expression, action)
        term_cap = min(
            budget.max_product_term_bound,
            budget.max_polynomial_terms,
        )
        atom_cap = min(
            budget.max_product_atom_bound,
            budget.max_polynomial_atoms,
        )
        if self.invalid_exponent_ids - {selected.term_id}:
            return False

        output_terms = self.expression.term_count - 1
        output_atoms = self.total_atoms - selected.atom_count
        raw_coefficient_count = output_terms
        raw_numerator_bits = self.total_numerator_bits - selected.numerator_bits
        raw_denominator_bits = (
            self.total_denominator_bits - selected.denominator_bits
        )
        if (
            output_terms > term_cap
            or output_atoms > atom_cap
            or self._coefficient_bound(
                raw_coefficient_count,
                raw_numerator_bits,
                raw_denominator_bits,
            )
            > budget.max_coefficient_bits
        ):
            return False

        # Term actions consume exactly one positive anchor occurrence.  Thus
        # the legacy capped-power call has exponent one and returns this same
        # RHS term count (including the over-cap sentinel behavior).
        sequence_count = replacement_terms
        if sequence_count > term_cap - output_terms:
            return False
        output_terms += sequence_count
        if sequence_count:
            rest_atoms = selected.atom_count - 1
            atoms_per_sequence = rest_atoms + 3
            if atoms_per_sequence and sequence_count > (
                atom_cap - output_atoms
            ) // atoms_per_sequence:
                return False
            output_atoms += sequence_count * atoms_per_sequence

            maximum = 0
            for atom, value in selected.power_map.items():
                adjusted = value - 1 if atom == action.anchor else value
                maximum = max(maximum, abs(adjusted))
            if maximum + 1 > budget.max_atom_exponent:
                return False

            if selected.numerator_bits and sequence_count > (
                budget.max_coefficient_bits - raw_numerator_bits
            ) // selected.numerator_bits:
                return False
            raw_numerator_bits += sequence_count * selected.numerator_bits
            if selected.denominator_bits and sequence_count > (
                budget.max_coefficient_bits - raw_denominator_bits
            ) // selected.denominator_bits:
                return False
            raw_denominator_bits += sequence_count * selected.denominator_bits
            raw_coefficient_count += sequence_count
            if self._coefficient_bound(
                raw_coefficient_count,
                raw_numerator_bits,
                raw_denominator_bits,
            ) > budget.max_coefficient_bits:
                return False
        return True
