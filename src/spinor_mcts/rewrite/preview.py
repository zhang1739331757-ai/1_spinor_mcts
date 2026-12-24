# Exact-only slice of spinor_mcts/rewrite_preview.py; see docs/rational_migration.md.
"""Cheap exact previews for dynamic rewrite candidates.

MCTS expansion should score action *descriptors* without constructing one full
successor expression per legal action.  For a sparse Laurent sum, an action
only changes a handful of canonical monomial keys.  This module computes the
resulting complexity exactly from that local coefficient delta; the complete
child state is still materialized only for the selected edge.

The preview is also useful as an auditable oracle teacher.  It contains no
target expression and never evaluates hidden benchmark answers.
"""
from __future__ import annotations

from ..runtime.work_observer import count_native_work

from dataclasses import dataclass
from fractions import Fraction
from typing import FrozenSet, Iterable, Mapping, MutableMapping, TypeAlias
from spinor_mcts.rewrite.identities import (
    ActionRef,
    action_delta,
    action_replacement,
)
from spinor_mcts.core.ir import LaurentMonomial, Powers, SparseExpression
from spinor_mcts.core.complexity import SparseComplexity


def _coefficient_bits(coefficient: Fraction) -> int:
    if not coefficient:
        return 0
    return (
        coefficient.numerator.bit_length()
        + coefficient.denominator.bit_length()
    )


def _power_degrees(powers: Powers) -> tuple[int, int]:
    return (
        sum(max(exponent, 0) for _, exponent in powers),
        sum(max(-exponent, 0) for _, exponent in powers),
    )


@dataclass(frozen=True)
class RewritePreview:
    """Exact target-blind complexity change caused by one local action."""

    action: ActionRef
    before: SparseComplexity
    after: SparseComplexity
    touched_monomials: int
    added_terms: int

    @property
    def term_reduction(self) -> int:
        return self.before.terms - self.after.terms

    @property
    def scalar_improvement(self) -> float:
        return self.before.scalar - self.after.scalar

    @property
    def improves(self) -> bool:
        return self.after < self.before


# An exact sparse vector in the Laurent-monomial basis.  ``frozenset`` is
# intentional: it gives coefficient-map equality (including a final exact
# equality check after Python's hash lookup), rather than relying on a digest
# whose collision resistance would be weaker than the algebraic claim below.
ActionDeltaSignature: TypeAlias = FrozenSet[tuple[Powers, Fraction]]


class ActionPreviewer:
    """Cache the immutable part of exact local action previews for one state."""

    def __init__(
        self,
        expression: SparseExpression,
        *,
        replacement_cache: MutableMapping[
            tuple[object, str, object, tuple[int, ...]],
            tuple[LaurentMonomial, ...],
        ]
        | None = None,
    ) -> None:
        if not isinstance(expression, SparseExpression):
            raise TypeError("expression must be a SparseExpression")
        self.expression = expression
        self.before = SparseComplexity.of(expression)
        self._coefficients: Mapping[Powers, Fraction] = {
            term.powers: term.coefficient for term in expression.terms
        }
        self._terms_by_id: Mapping[bytes, LaurentMonomial] = {
            term.term_id: term for term in expression.terms
        }
        self._replacement_cache = (
            replacement_cache if replacement_cache is not None else {}
        )

    def _local_changes(
        self, action: ActionRef
    ) -> tuple[tuple[bytes, ...], tuple[LaurentMonomial, ...]]:
        """Resolve a term action while caching its shared, small identity RHS."""

        if action.scope != "term":
            delta = action_delta(self.expression, action)
            return delta.removed_term_ids, delta.added_terms
        assert action.term_id is not None
        try:
            selected = self._terms_by_id[action.term_id]
        except KeyError as error:
            raise ValueError("action contains a stale term id") from error
        if selected.exponent(action.anchor) <= 0:
            raise ValueError("action anchor is absent from the selected numerator")
        cache_key = (
            self.expression.context,
            action.rule_id,
            action.anchor,
            action.params,
        )
        replacement_terms = self._replacement_cache.get(cache_key)
        if replacement_terms is None:
            replacement_terms = action_replacement(
                self.expression, action
            ).terms
            self._replacement_cache[cache_key] = replacement_terms
        rest = selected.with_power_delta(action.anchor, -1)
        return (
            (selected.term_id,),
            tuple(rest.multiply(term) for term in replacement_terms),
        )

    def _coefficient_delta(
        self, action: ActionRef
    ) -> tuple[dict[Powers, Fraction], int]:
        """Return the canonical sparse coefficients of ``child - base``.

        Only terms removed or added by the local rewrite are visited.  Like
        terms are collected exactly over :class:`fractions.Fraction`, and
        zero coefficients are discarded.  The second result preserves the
        pre-collection RHS size used by the preview feature schema.
        """

        removed_term_ids, added_terms = self._local_changes(action)
        changes: dict[Powers, Fraction] = {}
        for term_id in removed_term_ids:
            try:
                removed = self._terms_by_id[term_id]
            except KeyError as error:
                raise ValueError("action delta contains a stale term id") from error
            changes[removed.powers] = (
                changes.get(removed.powers, Fraction(0)) - removed.coefficient
            )
        for added in added_terms:
            changes[added.powers] = (
                changes.get(added.powers, Fraction(0)) + added.coefficient
            )
        return (
            {
                powers: coefficient
                for powers, coefficient in changes.items()
                if coefficient
            },
            len(added_terms),
        )

    def canonical_delta_signature(self, action: ActionRef) -> ActionDeltaSignature:
        """Return an exact local signature for successor equivalence.

        For two legal actions on *this same base expression*, their canonical
        children are equal if and only if these signatures are equal, because

        ``child(action) = base + coefficient_delta(action)``.

        The base expression's unchanged terms are never copied or
        materialized.  The signature is an exact finite coefficient map, not
        a probabilistic hash.  Signatures from different previewer/base
        instances must not be compared as successor identities.
        """

        count_native_work('delta_signature')
        changes, _ = self._coefficient_delta(action)
        return frozenset(changes.items())

    def preview(self, action: ActionRef) -> RewritePreview:
        count_native_work('preview')
        changes, added_term_count = self._coefficient_delta(action)

        terms = self.before.terms
        numerator = self.before.numerator_atoms
        denominator = self.before.denominator_atoms
        coefficient_bits = self.before.coefficient_bits
        for powers, coefficient_delta in changes.items():
            old_coefficient = self._coefficients.get(powers, Fraction(0))
            new_coefficient = old_coefficient + coefficient_delta
            positive, negative = _power_degrees(powers)
            if old_coefficient:
                terms -= 1
                numerator -= positive
                denominator -= negative
                coefficient_bits -= _coefficient_bits(old_coefficient)
            if new_coefficient:
                terms += 1
                numerator += positive
                denominator += negative
                coefficient_bits += _coefficient_bits(new_coefficient)

        after = SparseComplexity(
            terms, numerator, denominator, coefficient_bits
        )
        return RewritePreview(
            action,
            self.before,
            after,
            touched_monomials=len(changes),
            added_terms=added_term_count,
        )

    def preview_many(
        self, actions: Iterable[ActionRef]
    ) -> tuple[RewritePreview, ...]:
        return tuple(self.preview(action) for action in actions)


def rank_previews(
    expression: SparseExpression,
    actions: Iterable[ActionRef],
) -> tuple[RewritePreview, ...]:
    """Return deterministic best-first exact previews.

    The environment's configuration-independent complexity tuple is the
    primary order.  Stable action fingerprints resolve exact ties.
    """

    previews = ActionPreviewer(expression).preview_many(actions)
    return tuple(
        sorted(
            previews,
            key=lambda preview: (
                preview.after,
                preview.action.fingerprint,
            ),
        )
    )
