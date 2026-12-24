'Certified front-end lowering boundary for sparse production search.'
from __future__ import annotations

from ...runtime.work_observer import native_output

from dataclasses import dataclass
from typing import Tuple

from ...core.algebra import Bracket
from ...rewrite.identities import lower_atom, lower_frontend
from ...core.ir import (
    Atom,
    ImaginaryUnit,
    KinematicContext,
    SparseExpression,
    atom_record,
)


SEARCH_PREPARATION_SCHEMA = "spinor-search-preparation-v1"
NON_LAURENT_DENOMINATOR_CODE = "frontend_denominator_requires_rationalization"


def _context_payload(context: KinematicContext) -> dict[str, object]:
    return {
        "n_particles": context.n_particles,
        "massless": context.massless,
        "total_momentum_zero": context.total_momentum_zero,
        "dimension": context.dimension,
        "metric": context.metric,
        "epsilon0123": context.epsilon0123,
    }


@dataclass(frozen=True)
class NonLaurentDenominatorIssue:
    """One denominator atom whose exact lowering is not one monomial."""

    term_site_id: bytes
    atom: Atom
    exponent: int
    lowered_term_count: int
    lowered_digest: bytes

    def __post_init__(self) -> None:
        if len(self.term_site_id) != 32:
            raise ValueError("term_site_id must be a SHA-256 digest")
        if self.exponent >= 0:
            raise ValueError("a denominator issue requires a negative exponent")
        if self.lowered_term_count < 0:
            raise ValueError("lowered_term_count must be non-negative")
        if len(self.lowered_digest) != 32:
            raise ValueError("lowered_digest must be a SHA-256 digest")

    @property
    def reason(self) -> str:
        return "zero_lowering" if self.lowered_term_count == 0 else "polynomial_lowering"

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-safe, stable diagnostic record."""

        return {
            "term_site_id": self.term_site_id.hex(),
            "atom": atom_record(self.atom),
            "exponent": self.exponent,
            "lowered_term_count": self.lowered_term_count,
            "lowered_digest": self.lowered_digest.hex(),
            "reason": self.reason,
        }


class NonLaurentFrontendDenominatorError(ValueError):
    'A typed denominator needs a rational IR, not Laurent monomials.'

    code = NON_LAURENT_DENOMINATOR_CODE
    schema = SEARCH_PREPARATION_SCHEMA

    def __init__(
        self,
        *,
        source_digest: bytes,
        context: KinematicContext,
        issues: Tuple[NonLaurentDenominatorIssue, ...],
    ) -> None:
        if len(source_digest) != 32:
            raise ValueError("source_digest must be a SHA-256 digest")
        if not issues:
            raise ValueError("a non-Laurent denominator error needs at least one issue")
        self.source_digest = source_digest
        self.context = context
        self.issues = issues
        atom_names = ", ".join(str(issue.atom) for issue in issues[:3])
        suffix = "" if len(issues) <= 3 else f", ... ({len(issues)} total)"
        super().__init__(
            f"{self.code}: {atom_names}{suffix}; exact lowering is zero or a "
            "multi-term polynomial and cannot be raised to a negative power "
            "in the sparse Laurent IR; rationalize the denominator or use a "
            "rational-function search representation"
        )

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-safe error record suitable for CLI/API reporting."""

        return {
            "schema": self.schema,
            "code": self.code,
            "source_digest": self.source_digest.hex(),
            "context": _context_payload(self.context),
            "issues": [issue.to_payload() for issue in self.issues],
        }


def _denominator_issues(
    expression: SparseExpression,
) -> Tuple[NonLaurentDenominatorIssue, ...]:
    # A typed atom may occur in many canonical terms.  Cache the exact lowering
    # by atom while retaining a separate issue for each rewrite site/exponent.
    lowered_by_atom: dict[Atom, SparseExpression] = {}
    issues: list[NonLaurentDenominatorIssue] = []
    for term in expression.terms:
        for atom, exponent in term.powers:
            if exponent >= 0 or isinstance(atom, (Bracket, ImaginaryUnit)):
                continue
            lowered = lowered_by_atom.get(atom)
            if lowered is None:
                lowered = lower_atom(expression.context, atom)
                lowered_by_atom[atom] = lowered
            if lowered.term_count != 1:
                issues.append(
                    NonLaurentDenominatorIssue(
                        term.site_id,
                        atom,
                        exponent,
                        lowered.term_count,
                        lowered.digest,
                    )
                )
    return tuple(issues)


def prepare_for_search(expression: SparseExpression) -> SparseExpression:
    'Return the exact bracket-Laurent state accepted by production search.'

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    if expression.is_bracket_only:
        return expression

    issues = _denominator_issues(expression)
    if issues:
        raise NonLaurentFrontendDenominatorError(
            source_digest=expression.digest,
            context=expression.context,
            issues=issues,
        )

    prepared = native_output('frontend_lowering', lower_frontend, expression)
    if not prepared.is_bracket_only:
        # This is an internal invariant rather than a user input error: every
        # currently declared frontend atom must have a certified bracket
        # lowering before it is admitted to production search.
        raise RuntimeError("frontend lowering did not produce bracket Laurent form")
    return prepared


__all__ = [
    "SEARCH_PREPARATION_SCHEMA",
    "NON_LAURENT_DENOMINATOR_CODE",
    "NonLaurentDenominatorIssue",
    "NonLaurentFrontendDenominatorError",
    "prepare_for_search",
]
