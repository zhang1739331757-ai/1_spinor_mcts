# Migrated from spinor_mcts/linear_pair.py; reviewed local-only M0 source.
'Opt-in exact denominator-free linear-momentum pair rewrites.'
from __future__ import annotations

from ..runtime.work_observer import count_native_work, observed_output

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from typing import Iterator

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import (
    ExpressionDelta,
    KinematicContext,
    LaurentMonomial,
    SparseExpression,
    atom_record,
    require_exact_laurent_monomial,
    require_exact_sparse_expression,
)


LINEAR_PAIR_ACTION_VERSION = "spinor-momentum-linear-pair-action-v1"
LINEAR_PAIR_RULESET_VERSION = "spinor-momentum-linear-pair-ruleset-v1"
RULE_MOMENTUM_LINEAR_PAIR = "momentum.linear_pair"


class LinearPairBudgetExceeded(ValueError):
    """Raised before enumeration or RHS construction exceeds its exact cap."""


@dataclass(frozen=True)
class LinearPairBudget:
    'Allocation contract for the opt-in linear-pair vocabulary.'

    max_actions: int = 4096
    max_replacement_terms: int = 256

    def __post_init__(self) -> None:
        if type(self.max_actions) is not int or self.max_actions <= 0:
            raise TypeError("max_actions must be an exact positive integer")
        if (
            type(self.max_replacement_terms) is not int
            or self.max_replacement_terms <= 0
        ):
            raise TypeError(
                "max_replacement_terms must be an exact positive integer"
            )


DEFAULT_LINEAR_PAIR_BUDGET = LinearPairBudget()


def _require_budget(budget: LinearPairBudget | None) -> LinearPairBudget:
    if budget is None:
        budget = DEFAULT_LINEAR_PAIR_BUDGET
    if type(budget) is not LinearPairBudget:
        raise TypeError("budget must be an exact LinearPairBudget")
    # Frozen instances can still be corrupted through object.__setattr__.
    budget.__post_init__()
    return budget


def _validate_context_shape(context: KinematicContext) -> None:
    if type(context) is not KinematicContext:
        raise TypeError("linear-pair context must be an exact KinematicContext")
    if type(context.n_particles) is not int or context.n_particles < 2:
        raise TypeError("context n_particles must be an exact integer >= 2")
    if type(context.massless) is not bool:
        raise TypeError("context massless flag must be an exact bool")
    if type(context.total_momentum_zero) is not bool:
        raise TypeError("context total_momentum_zero flag must be an exact bool")
    if type(context.dimension) is not int:
        raise TypeError("context dimension must be an exact integer")
    if type(context.metric) is not str:
        raise TypeError("context metric must be an exact string")
    if type(context.epsilon0123) is not int:
        raise TypeError("context epsilon0123 must be an exact integer")
    # Recheck all remaining KinematicContext invariants at the trust boundary.
    context.__post_init__()


def _require_linear_pair_kinematics(context: KinematicContext) -> None:
    _validate_context_shape(context)
    if not context.total_momentum_zero:
        raise ValueError(
            "momentum.linear_pair requires total momentum conservation"
        )
    if not context.massless:
        raise ValueError("momentum.linear_pair requires massless momenta")


def _validate_anchor(anchor: Bracket, expected_kind: str, name: str) -> None:
    if (
        type(anchor) is not Bracket
        or type(anchor.kind) is not str
        or anchor.kind != expected_kind
        or type(anchor.i) is not int
        or type(anchor.j) is not int
        or anchor.i <= 0
        or anchor.i >= anchor.j
    ):
        word = "angle" if expected_kind == "a" else "square"
        raise TypeError(
            f"{name} must be an exact canonical positive-label {word} Bracket"
        )


def _other_endpoint(anchor: Bracket, middle: int) -> int:
    if middle == anchor.i:
        return anchor.j
    if middle == anchor.j:
        return anchor.i
    raise ValueError("middle must be an endpoint of both anchors")


def _validate_pair_key(
    context: KinematicContext,
    angle_anchor: Bracket,
    square_anchor: Bracket,
    middle: int,
) -> tuple[int, int]:
    _require_linear_pair_kinematics(context)
    _validate_anchor(angle_anchor, "a", "angle_anchor")
    _validate_anchor(square_anchor, "s", "square_anchor")
    if type(middle) is not int or middle <= 0:
        raise TypeError("middle must be an exact positive integer")
    labels = (
        angle_anchor.i,
        angle_anchor.j,
        square_anchor.i,
        square_anchor.j,
        middle,
    )
    if any(label > context.n_particles for label in labels):
        raise ValueError("linear-pair label lies outside the kinematic context")
    if middle not in {angle_anchor.i, angle_anchor.j}.intersection(
        {square_anchor.i, square_anchor.j}
    ):
        raise ValueError("middle must be an endpoint of both anchors")
    return (
        _other_endpoint(angle_anchor, middle),
        _other_endpoint(square_anchor, middle),
    )


def _replacement_term_count(
    context: KinematicContext,
    angle_anchor: Bracket,
    square_anchor: Bracket,
    middle: int,
) -> int:
    left, right = _validate_pair_key(
        context, angle_anchor, square_anchor, middle
    )
    # q=middle is the isolated source; q=left or q=right vanishes by
    # antisymmetry.  When left==right this correctly counts that label once.
    return context.n_particles - len({left, middle, right})


@dataclass(frozen=True)
class LinearPairActionRef:
    """Stable, replayable reference to one term-local bracket-pair site."""

    angle_anchor: Bracket
    square_anchor: Bracket
    middle: int
    term_id: bytes
    scope: str = "term"

    def __post_init__(self) -> None:
        _validate_anchor(self.angle_anchor, "a", "angle_anchor")
        _validate_anchor(self.square_anchor, "s", "square_anchor")
        if type(self.middle) is not int or self.middle <= 0:
            raise TypeError("middle must be an exact positive integer")
        if self.middle not in {
            self.angle_anchor.i,
            self.angle_anchor.j,
        }.intersection({self.square_anchor.i, self.square_anchor.j}):
            raise ValueError("middle must be an endpoint of both anchors")
        if type(self.term_id) is not bytes or len(self.term_id) != 32:
            raise ValueError(
                "term-scoped linear-pair action needs an exact 32-byte term id"
            )
        if type(self.scope) is not str:
            raise TypeError("linear-pair scope must be an exact string")
        if self.scope != "term":
            raise ValueError("momentum.linear_pair scope is fixed to term")

    @property
    def rule_id(self) -> str:
        """Rule-family key consumed by policy and SparseMCTS descriptors."""

        _require_exact_action(self)
        return RULE_MOMENTUM_LINEAR_PAIR

    @property
    def record(self) -> list[object]:
        _require_exact_action(self)
        return [
            LINEAR_PAIR_ACTION_VERSION,
            RULE_MOMENTUM_LINEAR_PAIR,
            atom_record(self.angle_anchor),
            atom_record(self.square_anchor),
            self.middle,
            self.term_id.hex(),
            "term",
        ]

    @property
    def fingerprint(self) -> bytes:
        payload = json.dumps(
            self.record,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        return hashlib.sha256(payload).digest()

    @property
    def fingerprint_hex(self) -> str:
        return self.fingerprint.hex()


def _require_exact_action(action: LinearPairActionRef) -> None:
    if type(action) is not LinearPairActionRef:
        raise TypeError("action must be an exact LinearPairActionRef")
    action.__post_init__()


def _parse_anchor_record(record: object, expected_kind: str, name: str) -> Bracket:
    if type(record) is not list or len(record) != 4:
        raise TypeError(f"{name} record must be an exact four-item list")
    tag, kind, left, right = record
    if type(tag) is not str or tag != "bracket":
        raise ValueError(f"{name} record must carry the bracket tag")
    if type(kind) is not str or kind != expected_kind:
        raise ValueError(f"{name} record has the wrong bracket kind")
    if type(left) is not int or type(right) is not int:
        raise TypeError(f"{name} labels must be exact integers")
    anchor = Bracket(kind, left, right)
    _validate_anchor(anchor, expected_kind, name)
    return anchor


def linear_pair_action_from_record(record: object) -> LinearPairActionRef:
    """Strictly reconstruct an action from its canonical replay record."""

    if type(record) is not list or len(record) != 7:
        raise TypeError("linear-pair action record must be an exact seven-item list")
    version, rule_id, angle_record, square_record, middle, term_hex, scope = record
    if type(version) is not str or version != LINEAR_PAIR_ACTION_VERSION:
        raise ValueError("unsupported linear-pair action record version")
    if type(rule_id) is not str or rule_id != RULE_MOMENTUM_LINEAR_PAIR:
        raise ValueError("linear-pair action record has the wrong rule id")
    if type(middle) is not int:
        raise TypeError("record middle must be an exact integer")
    if type(term_hex) is not str or len(term_hex) != 64:
        raise TypeError("record term id must be an exact 64-character hex string")
    try:
        term_id = bytes.fromhex(term_hex)
    except ValueError as error:
        raise ValueError("record term id is not hexadecimal") from error
    if term_id.hex() != term_hex:
        raise ValueError("record term id must use canonical lowercase hexadecimal")
    if type(scope) is not str or scope != "term":
        raise ValueError("linear-pair action record scope must be term")
    return LinearPairActionRef(
        _parse_anchor_record(angle_record, "a", "angle_anchor"),
        _parse_anchor_record(square_record, "s", "square_anchor"),
        middle,
        term_id,
        scope,
    )


def _validate_cached_replacement_key(
    context: KinematicContext,
    angle_anchor: Bracket,
    square_anchor: Bracket,
    middle: int,
    max_replacement_terms: int,
) -> tuple[int, int, int]:
    if type(max_replacement_terms) is not int or max_replacement_terms <= 0:
        raise TypeError(
            "max_replacement_terms cache key must be an exact positive integer"
        )
    left, right = _validate_pair_key(
        context, angle_anchor, square_anchor, middle
    )
    count = context.n_particles - len({left, middle, right})
    if count > max_replacement_terms:
        raise LinearPairBudgetExceeded(
            "linear-pair replacement needs "
            f"{count} terms, exceeding max_replacement_terms="
            f"{max_replacement_terms}"
        )
    return left, right, count


def _build_replacement_cache():
    @lru_cache(maxsize=4096)
    def cached(
        context: KinematicContext,
        angle_anchor: Bracket,
        square_anchor: Bracket,
        middle: int,
        max_replacement_terms: int,
    ) -> tuple[LaurentMonomial, ...]:
        # Defense in depth: reflective access to the closure-local LRU still
        # validates exact types, kinematics and allocation bounds before an
        # invalid miss can enter the cache.
        left, right, predicted_count = _validate_cached_replacement_key(
            context,
            angle_anchor,
            square_anchor,
            middle,
            max_replacement_terms,
        )
        source_angle_sign, source_angle = Bracket.make("a", left, middle)
        source_square_sign, source_square = Bracket.make("s", middle, right)
        if source_angle != angle_anchor or source_square != square_anchor:
            raise AssertionError("validated pair did not reconstruct its anchors")
        source_sign = source_angle_sign * source_square_sign
        terms: list[LaurentMonomial] = []
        for label in range(1, context.n_particles + 1):
            if label == middle:
                continue
            angle_sign, angle = Bracket.make("a", left, label)
            square_sign, square = Bracket.make("s", label, right)
            if angle is None or square is None:
                continue
            terms.append(
                LaurentMonomial.from_mapping(
                    -source_sign * angle_sign * square_sign,
                    {angle: 1, square: 1},
                )
            )
        if len(terms) != predicted_count:
            raise AssertionError("linear-pair replacement count drifted")
        return tuple(terms)

    def checked(
        context: KinematicContext,
        angle_anchor: Bracket,
        square_anchor: Bracket,
        middle: int,
        max_replacement_terms: int,
    ) -> tuple[LaurentMonomial, ...]:
        # Validate before functools hashes the arguments.  In particular,
        # bool and int must never alias the same LRU key.
        _validate_cached_replacement_key(
            context,
            angle_anchor,
            square_anchor,
            middle,
            max_replacement_terms,
        )
        return cached(
            context,
            angle_anchor,
            square_anchor,
            middle,
            max_replacement_terms,
        )

    checked.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    checked.cache_info = cached.cache_info  # type: ignore[attr-defined]
    return checked


_linear_pair_replacement_terms = _build_replacement_cache()
del _build_replacement_cache


def momentum_linear_pair_replacement(
    context: KinematicContext,
    angle_anchor: Bracket,
    square_anchor: Bracket,
    middle: int,
    *,
    budget: LinearPairBudget | None = None,
) -> SparseExpression:
    """Return the exact denominator-free RHS replacing the canonical pair."""

    active = _require_budget(budget)
    terms = _linear_pair_replacement_terms(
        context,
        angle_anchor,
        square_anchor,
        middle,
        active.max_replacement_terms,
    )
    return SparseExpression(terms, context=context)


linear_pair_replacement = momentum_linear_pair_replacement


def _require_expression(expression: SparseExpression) -> None:
    require_exact_sparse_expression(expression)


def _resolve_site(
    expression: SparseExpression,
    action: LinearPairActionRef,
) -> LaurentMonomial:
    _require_expression(expression)
    _require_exact_action(action)
    _require_linear_pair_kinematics(expression.context)
    _validate_pair_key(
        expression.context,
        action.angle_anchor,
        action.square_anchor,
        action.middle,
    )
    selected = expression.term_by_id(action.term_id)
    if selected is None:
        raise ValueError("linear-pair action site is stale")
    return _require_selected_linear_pair_action_site_v1(
        expression,
        action,
        selected,
    )


def _require_selected_linear_pair_action_site_v1(
    expression: SparseExpression,
    action: LinearPairActionRef,
    selected: LaurentMonomial,
) -> LaurentMonomial:
    'Re-attest one already selected exact pair site without a base scan.'

    if type(expression) is not SparseExpression:
        raise TypeError("expression must have exact type SparseExpression")
    _require_exact_action(action)
    _require_linear_pair_kinematics(expression.context)
    _validate_pair_key(
        expression.context,
        action.angle_anchor,
        action.square_anchor,
        action.middle,
    )
    require_exact_laurent_monomial(selected)
    if selected.term_id != action.term_id:
        raise ValueError("selected linear-pair action site is stale or mismatched")
    if (
        selected.exponent(action.angle_anchor) <= 0
        or selected.exponent(action.square_anchor) <= 0
    ):
        raise ValueError("linear-pair action site no longer contains both anchors")
    return selected


def _linear_pair_action_delta_from_selected_site_v1(
    expression: SparseExpression,
    action: LinearPairActionRef,
    selected: LaurentMonomial,
    *,
    budget: LinearPairBudget | None = None,
) -> ExpressionDelta:
    'Build one exact local delta from an outer-authenticated selected site.'

    active = _require_budget(budget)
    exact_selected = _require_selected_linear_pair_action_site_v1(
        expression,
        action,
        selected,
    )
    replacement = momentum_linear_pair_replacement(
        expression.context,
        action.angle_anchor,
        action.square_anchor,
        action.middle,
        budget=active,
    )
    rest = exact_selected.with_power_delta(
        action.angle_anchor,
        -1,
    ).with_power_delta(action.square_anchor, -1)
    added = tuple(rest.multiply(term) for term in replacement.terms)
    # The removed anchors had strictly positive exponents and every RHS factor
    # has exponent +1, so this action itself cannot introduce a denominator.
    return ExpressionDelta((exact_selected.term_id,), added)


def require_legal_linear_pair_action_site(
    expression: SparseExpression,
    action: LinearPairActionRef,
) -> None:
    """Validate one exact live pair site without constructing its RHS."""

    _resolve_site(expression, action)




def linear_pair_action_replacement(
    expression: SparseExpression,
    action: LinearPairActionRef,
    *,
    budget: LinearPairBudget | None = None,
) -> SparseExpression:
    """Return an action RHS after validating its current term-local site."""

    active = _require_budget(budget)
    _resolve_site(expression, action)
    return momentum_linear_pair_replacement(
        expression.context,
        action.angle_anchor,
        action.square_anchor,
        action.middle,
        budget=active,
    )


def linear_pair_action_delta(
    expression: SparseExpression,
    action: LinearPairActionRef,
    *,
    budget: LinearPairBudget | None = None,
) -> ExpressionDelta:
    """Build the exact local delta for one denominator-free pair rewrite."""

    active = _require_budget(budget)
    selected = _resolve_site(expression, action)
    return _linear_pair_action_delta_from_selected_site_v1(
        expression,
        action,
        selected,
        budget=active,
    )


@observed_output('primitive_apply')
def apply_linear_pair_action(
    expression: SparseExpression,
    action: LinearPairActionRef,
    *,
    budget: LinearPairBudget | None = None,
) -> SparseExpression:
    delta = linear_pair_action_delta(expression, action, budget=budget)
    return delta.apply(expression)


def _positive_anchors(
    term: LaurentMonomial,
) -> tuple[tuple[Bracket, ...], tuple[Bracket, ...]]:
    angles = tuple(
        atom
        for atom, exponent in term.powers
        if type(atom) is Bracket and atom.kind == "a" and exponent > 0
    )
    squares = tuple(
        atom
        for atom, exponent in term.powers
        if type(atom) is Bracket and atom.kind == "s" and exponent > 0
    )
    return angles, squares


def _candidate_middles(
    angle_anchor: Bracket,
    square_anchor: Bracket,
) -> tuple[int, ...]:
    return tuple(
        sorted(
            {angle_anchor.i, angle_anchor.j}.intersection(
                {square_anchor.i, square_anchor.j}
            )
        )
    )


def linear_pair_action_count_up_to(
    expression: SparseExpression,
    *,
    limit: int,
) -> int:
    'Return ``min(exact action count, limit + 1)`` without actions or RHSs.'

    _require_expression(expression)
    if type(limit) is not int or limit < 0:
        raise TypeError("limit must be a non-negative exact integer")
    if not (
        expression.context.massless
        and expression.context.total_momentum_zero
    ):
        return 0

    # Fail closed over the complete candidate-key domain before bounded
    # counting.  Only pairs with a shared middle are candidates: unrelated
    # atoms remain outside this optional action vocabulary, matching complete
    # enumeration.  This pass constructs neither ActionRefs nor RHS terms.
    for term in expression.terms:
        angles, squares = _positive_anchors(term)
        for angle_anchor in angles:
            for square_anchor in squares:
                for middle in _candidate_middles(
                    angle_anchor,
                    square_anchor,
                ):
                    _validate_pair_key(
                        expression.context,
                        angle_anchor,
                        square_anchor,
                        middle,
                    )

    cap = limit + 1
    action_count = 0
    for term in expression.terms:
        angles, squares = _positive_anchors(term)
        for angle_anchor in angles:
            for square_anchor in squares:
                action_count += len(
                    _candidate_middles(angle_anchor, square_anchor)
                )
                if action_count >= cap:
                    return cap
    return action_count


def preflight_linear_pair_action_domain(
    expression: SparseExpression,
    *,
    budget: LinearPairBudget,
) -> int:
    'Validate the complete bounded domain before actions or RHSs exist.'

    if type(budget) is not LinearPairBudget:
        raise TypeError("budget must be an exact LinearPairBudget")
    active = _require_budget(budget)
    action_count = linear_pair_action_count_up_to(
        expression,
        limit=active.max_actions,
    )
    if action_count > active.max_actions:
        raise LinearPairBudgetExceeded(
            "linear-pair domain has at least "
            f"{action_count} actions, exceeding max_actions={active.max_actions}"
        )
    if action_count == 0:
        return 0

    largest_replacement = 0
    for term in expression.terms:
        angles, squares = _positive_anchors(term)
        for angle_anchor in angles:
            for square_anchor in squares:
                for middle in _candidate_middles(angle_anchor, square_anchor):
                    largest_replacement = max(
                        largest_replacement,
                        _replacement_term_count(
                            expression.context,
                            angle_anchor,
                            square_anchor,
                            middle,
                        ),
                    )
    if largest_replacement > active.max_replacement_terms:
        raise LinearPairBudgetExceeded(
            "linear-pair domain needs a replacement with "
            f"{largest_replacement} terms, exceeding max_replacement_terms="
            f"{active.max_replacement_terms}"
        )
    return action_count


def iter_linear_pair_actions(
    expression: SparseExpression,
    *,
    budget: LinearPairBudget | None = None,
) -> Iterator[LinearPairActionRef]:
    'Lazily enumerate the complete bounded term-scoped action domain.'

    active = _require_budget(budget)
    expected_count = preflight_linear_pair_action_domain(
        expression,
        budget=active,
    )
    if expected_count == 0:
        return
    emitted = 0
    for term in expression.terms:
        angles, squares = _positive_anchors(term)
        term_id = term.term_id
        for angle_anchor in angles:
            for square_anchor in squares:
                for middle in _candidate_middles(angle_anchor, square_anchor):
                    count_native_work('candidate')
                    emitted += 1
                    yield LinearPairActionRef(
                        angle_anchor,
                        square_anchor,
                        middle,
                        term_id,
                    )
    if emitted != expected_count:
        raise AssertionError("linear-pair candidate domain changed between passes")


def linear_pair_actions(
    expression: SparseExpression,
    *,
    budget: LinearPairBudget | None = None,
) -> tuple[LinearPairActionRef, ...]:
    return tuple(iter_linear_pair_actions(expression, budget=budget))


# Familiar module-local aliases without modifying the existing core API.
action_replacement = linear_pair_action_replacement
action_delta = linear_pair_action_delta
apply_action = apply_linear_pair_action


__all__ = [
    "LINEAR_PAIR_ACTION_VERSION",
    "LINEAR_PAIR_RULESET_VERSION",
    "RULE_MOMENTUM_LINEAR_PAIR",
    "LinearPairBudgetExceeded",
    "LinearPairBudget",
    "DEFAULT_LINEAR_PAIR_BUDGET",
    "LinearPairActionRef",
    "linear_pair_action_from_record",
    "momentum_linear_pair_replacement",
    "linear_pair_replacement",
    "linear_pair_action_replacement",
    "linear_pair_action_delta",
    "apply_linear_pair_action",
    "linear_pair_action_count_up_to",
    "preflight_linear_pair_action_domain",
    "require_legal_linear_pair_action_site",
    "iter_linear_pair_actions",
    "linear_pair_actions",
    "action_replacement",
    "action_delta",
    "apply_action",
]
