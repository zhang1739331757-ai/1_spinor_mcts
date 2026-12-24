'Certified spinor-helicity identities on the sparse Laurent IR.'
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations, product
import json
from typing import Iterable, Iterator, Sequence, Tuple

from ..runtime.work_observer import count_native_work, observed_output

from ..core.algebra import Bracket
from ..core.exact_types import require_exact_labels
from ..core.ir import (
    Atom,
    DotProduct,
    Epsilon4,
    ExpressionDelta,
    I,
    ImaginaryUnit,
    KinematicContext,
    LaurentMonomial,
    MomentumSquare,
    SparseExpression,
    SpinorChain,
    SpinorTrace,
    require_exact_atom,
    require_exact_kinematic_context,
    require_exact_sparse_expression,
    atom_record,
)


SHIH_CORE_RULESET = "shih-core-schouten-momentum-momentum-square-v1"
FRONTEND_RULESET = "spinor-frontend-chain-trace-epsilon-invariants-v4"

RULE_SCHOUTEN = "schouten.isolate"
RULE_MOMENTUM = "momentum.linear"
RULE_MOMENTUM_SQUARE = "momentum.square"
CORE_RULES = (RULE_SCHOUTEN, RULE_MOMENTUM, RULE_MOMENTUM_SQUARE)
RULESET_VERSION = SHIH_CORE_RULESET

MAX_ACTION_REPLACEMENT_TERMS = 4_096
MAX_WHOLE_ACTION_POWER_MULTIPLICATIONS = 128
MAX_WHOLE_ACTION_RAW_TERM_PRODUCTS = 1_000_000
MAX_WHOLE_ACTION_POWER_INTERMEDIATE_TERMS = 250_000
MAX_WHOLE_ACTION_SELECTED_TERMS = 1_000_000
MAX_WHOLE_ACTION_OUTPUT_TERMS = 1_000_000


class ExactIdentityPowerBudgetExceeded(RuntimeError):
    """A whole-action power was rejected before excessive materialization."""


class ExactIdentityRHSBudgetExceeded(RuntimeError):
    """An exact rule RHS was rejected before excessive materialization."""


def _require_exact_bracket(bracket: object, name: str = "bracket") -> Bracket:
    if type(bracket) is not Bracket:
        raise TypeError(f"{name} must have exact type Bracket")
    bracket.__post_init__()
    return bracket



def _core_rule_is_available(context: KinematicContext, rule_id: str) -> bool:
    'Return whether the declared kinematics justify one core identity.'
    require_exact_kinematic_context(context)

    if rule_id == RULE_SCHOUTEN:
        return True
    if rule_id == RULE_MOMENTUM:
        return context.total_momentum_zero and context.massless
    if rule_id == RULE_MOMENTUM_SQUARE:
        return context.total_momentum_zero and context.massless
    raise ValueError(f"unknown core rule: {rule_id}")


def _validate_labels(context: KinematicContext, labels: Iterable[int]) -> tuple[int, ...]:
    require_exact_kinematic_context(context)
    labels = require_exact_labels(labels, "identity labels")
    if any(label > context.n_particles for label in labels):
        raise ValueError("identity parameter outside the kinematic context")
    return labels


def _canonical_momentum_sum(labels: Iterable[int]) -> tuple[int, ...]:
    """Canonicalize a unit-coefficient momentum sum, rejecting weights."""

    labels = require_exact_labels(labels, "momentum labels")
    if len(labels) != len(set(labels)):
        raise ValueError(
            "duplicate labels in a momentum sum are unsupported; "
            "weighted momenta require a weighted momentum-sum type"
        )
    return tuple(sorted(labels))


def _opposite(kind: str) -> str:
    return "s" if kind == "a" else "a"


def momentum_sum_normal_form(
    context: KinematicContext,
    labels: Sequence[int],
) -> tuple[int, tuple[int, ...]]:
    'Return a deterministic signed representative of one momentum sum.'

    labels = _canonical_momentum_sum(labels)
    _validate_labels(context, labels)
    if not labels or not context.total_momentum_zero:
        return 1, labels
    complement = tuple(
        label
        for label in range(1, context.n_particles + 1)
        if label not in labels
    )
    if (len(complement), complement) < (len(labels), labels):
        return -1, complement
    return 1, labels


def _require_massless_frontend_context(
    context: KinematicContext, operation: str
) -> None:
    'Validate the convention shared by bracket frontend lowerings.'
    require_exact_kinematic_context(context)
    if not context.massless:
        raise ValueError(f"{operation} requires massless elementary momenta")
    if context.metric != "+---":
        raise ValueError(f"{operation} currently requires the +--- metric convention")


def _oriented_term(
    context: KinematicContext,
    coefficient: int | Fraction,
    factors: Iterable[tuple[str, int, int, int]],
) -> LaurentMonomial | None:
    """Build a Laurent term and absorb antisymmetry signs exactly."""
    coefficient = Fraction(coefficient)
    powers: dict[Bracket, int] = {}
    for kind, left, right, exponent in factors:
        _validate_labels(context, (left, right))
        sign, bracket = Bracket.make(kind, left, right)
        if not sign or bracket is None:
            return None
        if sign < 0 and abs(exponent) % 2:
            coefficient = -coefficient
        powers[bracket] = powers.get(bracket, 0) + exponent
    return LaurentMonomial.from_mapping(coefficient, powers)


def _expression(
    context: KinematicContext, terms: Iterable[LaurentMonomial | None]
) -> SparseExpression:
    return SparseExpression((term for term in terms if term is not None), context=context)


def bracket_expression(
    context: KinematicContext, kind: str, left: int, right: int
) -> SparseExpression:
    return _expression(context, (_oriented_term(context, 1, ((kind, left, right, 1),)),))


def schouten_zero(
    context: KinematicContext, kind: str, i: int, j: int, k: int, l: int
) -> SparseExpression:
    """Return the canonical three-product Pluecker polynomial equal to zero."""
    _validate_labels(context, (i, j, k, l))
    if len({i, j, k, l}) != 4:
        raise ValueError("Schouten labels must be distinct")
    return _expression(
        context,
        (
            _oriented_term(context, 1, ((kind, i, j, 1), (kind, k, l, 1))),
            _oriented_term(context, 1, ((kind, j, k, 1), (kind, i, l, 1))),
            _oriented_term(context, 1, ((kind, k, i, 1), (kind, j, l, 1))),
        ),
    )


def schouten_replacement(
    context: KinematicContext,
    bracket: Bracket,
    pk: int,
    pl: int,
) -> SparseExpression:
    """CDS/Shih single-bracket Schouten isolation rule."""
    _require_exact_bracket(bracket)
    pi, pj = bracket.i, bracket.j
    _validate_labels(context, (pi, pj, pk, pl))
    if len({pi, pj, pk, pl}) != 4:
        raise ValueError("Schouten isolation needs four distinct labels")
    kind = bracket.kind
    return _expression(
        context,
        (
            _oriented_term(
                context,
                1,
                (
                    (kind, pi, pl, 1),
                    (kind, pk, pj, 1),
                    (kind, pk, pl, -1),
                ),
            ),
            _oriented_term(
                context,
                1,
                (
                    (kind, pi, pk, 1),
                    (kind, pj, pl, 1),
                    (kind, pk, pl, -1),
                ),
            ),
        ),
    )


def momentum_conservation_zero(
    context: KinematicContext, left: int, right: int
) -> SparseExpression:
    """Return ``sum_j <left j>[j right]``, zero when total momentum vanishes."""
    _validate_labels(context, (left, right))
    if not context.total_momentum_zero:
        raise ValueError("linear momentum identity requires total momentum conservation")
    if not context.massless:
        raise ValueError("linear momentum identity requires massless momenta")
    _validate_labels(context, (left, right))
    return _expression(
        context,
        (
            _oriented_term(
                context,
                1,
                (("a", left, middle, 1), ("s", middle, right, 1)),
            )
            for middle in range(1, context.n_particles + 1)
        ),
    )


def momentum_replacement(
    context: KinematicContext,
    bracket: Bracket,
    pout1: int,
    pout2: int,
) -> SparseExpression:
    """Exact single-bracket isolation used by Shih's ``momentum`` action."""
    _require_exact_bracket(bracket)
    _validate_labels(context, (bracket.i, bracket.j, pout1, pout2))
    if not context.total_momentum_zero:
        raise ValueError("momentum replacement requires total momentum conservation")
    if not context.massless:
        raise ValueError("momentum replacement requires massless momenta")
    _validate_labels(context, (bracket.i, bracket.j, pout1, pout2))
    if pout1 not in {bracket.i, bracket.j}:
        raise ValueError("pout1 must be one endpoint of the selected bracket")
    in_arg = bracket.j if pout1 == bracket.i else bracket.i
    if pout2 == in_arg:
        raise ValueError("pout2 would make the reference denominator vanish")

    if bracket.kind == "a":
        larg, rarg = pout1, pout2
        denominator = ("s", in_arg, pout2, -1)
        orientation_sign = 1 if pout1 == bracket.i else -1
    else:
        larg, rarg = pout2, pout1
        denominator = ("a", pout2, in_arg, -1)
        orientation_sign = 1 if pout1 == bracket.j else -1

    terms = []
    for middle in range(1, context.n_particles + 1):
        if middle in {in_arg, larg, rarg}:
            continue
        terms.append(
            _oriented_term(
                context,
                -orientation_sign,
                (
                    ("a", larg, middle, 1),
                    ("s", middle, rarg, 1),
                    denominator,
                ),
            )
        )
    return _expression(context, terms)


def momentum_square_expansion(
    context: KinematicContext, labels: Sequence[int]
) -> SparseExpression:
    """Lower ``(sum labels)^2 = sum_{i<j}<ij>[ji]``."""
    _require_massless_frontend_context(context, "momentum-square expansion")
    labels = _canonical_momentum_sum(labels)
    _validate_labels(context, labels)
    return _expression(
        context,
        (
            _oriented_term(
                context,
                1,
                (("a", left, right, 1), ("s", right, left, 1)),
            )
            for left, right in combinations(labels, 2)
        ),
    )


def momentum_square_normal_form(
    context: KinematicContext, labels: Sequence[int]
) -> SparseExpression:
    'Lower ``P_S^2`` after canonical momentum-complement selection.'

    _, normalized = momentum_sum_normal_form(context, labels)
    return momentum_square_expansion(context, normalized)


def momentum_square_partition_zero(
    context: KinematicContext, labels: Sequence[int]
) -> SparseExpression:
    """Return ``P_S^2-P_complement^2``, zero by total momentum conservation."""
    require_exact_kinematic_context(context)
    if not context.total_momentum_zero:
        raise ValueError("partition identity requires total momentum conservation")
    labels = _canonical_momentum_sum(labels)
    _validate_labels(context, labels)
    complement = tuple(
        label for label in range(1, context.n_particles + 1) if label not in labels
    )
    return momentum_square_expansion(context, labels).add(
        momentum_square_expansion(context, complement).scale(-1)
    )


def momentum_square_replacement(
    context: KinematicContext,
    bracket: Bracket,
    mom_add: Sequence[int] = (),
) -> SparseExpression:
    """Exact subset variant used by Shih's ``momentum_sq`` action."""
    _require_exact_bracket(bracket)
    _validate_labels(context, (bracket.i, bracket.j))
    if not context.total_momentum_zero:
        raise ValueError("momentum-square replacement requires momentum conservation")
    if not context.massless:
        raise ValueError("momentum-square replacement requires massless momenta")
    mom_add = _canonical_momentum_sum(mom_add)
    _validate_labels(context, mom_add)
    if set(mom_add) & {bracket.i, bracket.j}:
        raise ValueError("mom_add must be disjoint from the target bracket")
    lhs = tuple(sorted((bracket.i, bracket.j, *mom_add)))
    rhs = tuple(
        label for label in range(1, context.n_particles + 1) if label not in lhs
    )
    denominator = (_opposite(bracket.kind), bracket.i, bracket.j, -1)
    terms = []
    for left, right in combinations(rhs, 2):
        terms.append(
            _oriented_term(
                context,
                1,
                (("a", left, right, 1), ("s", left, right, 1), denominator),
            )
        )
    for left, right in combinations(lhs, 2):
        if (left, right) == (bracket.i, bracket.j):
            continue
        terms.append(
            _oriented_term(
                context,
                -1,
                (("a", left, right, 1), ("s", left, right, 1), denominator),
            )
        )
    return _expression(context, terms)


def dot_product_expansion(
    context: KinematicContext, dot: DotProduct
) -> SparseExpression:
    """Lower ``P_A.P_B`` by bilinearity and ``2 p_i.p_j=<ij>[ji]``."""
    if type(dot) is not DotProduct:
        raise TypeError("dot must have exact type DotProduct")
    require_exact_atom(dot)
    _require_massless_frontend_context(context, "dot-product lowering")
    _validate_labels(context, dot.left + dot.right)
    return _expression(
        context,
        (
            _oriented_term(
                context,
                Fraction(1, 2),
                (("a", left, right, 1), ("s", right, left, 1)),
            )
            for left in dot.left
            for right in dot.right
            if left != right
        ),
    )


def dot_product_normal_form(
    context: KinematicContext, dot: DotProduct
) -> SparseExpression:
    """Lower a dot product after normalizing both momentum sums."""
    if type(dot) is not DotProduct:
        raise TypeError("dot must have exact type DotProduct")
    require_exact_atom(dot)

    left_sign, left = momentum_sum_normal_form(context, dot.left)
    right_sign, right = momentum_sum_normal_form(context, dot.right)
    if not left or not right:
        # P_empty and, with conservation enabled, P_all are exactly zero.
        _require_massless_frontend_context(context, "dot-product lowering")
        return SparseExpression.zero(context)
    return dot_product_expansion(context, DotProduct(left, right)).scale(
        left_sign * right_sign
    )


def chain_expansion(
    context: KinematicContext, chain: SpinorChain
) -> SparseExpression:
    """Open a massless spinor chain into alternating elementary brackets."""
    if type(chain) is not SpinorChain:
        raise TypeError("chain must have exact type SpinorChain")
    require_exact_atom(chain)
    _require_massless_frontend_context(context, "chain opening")
    labels = (chain.left, chain.right) + tuple(
        label for insertion in chain.insertions for label in insertion
    )
    _validate_labels(context, labels)
    terms = []
    for selected in product(*chain.insertions):
        word = (chain.left, *selected, chain.right)
        factors = []
        kind = chain.left_kind
        for left, right in zip(word, word[1:]):
            factors.append((kind, left, right, 1))
            kind = _opposite(kind)
        terms.append(_oriented_term(context, 1, factors))
    return _expression(context, terms)


def chain_normal_form(
    context: KinematicContext, chain: SpinorChain
) -> SparseExpression:
    """Open a spinor chain using canonical momentum-sum representatives."""
    if type(chain) is not SpinorChain:
        raise TypeError("chain must have exact type SpinorChain")
    require_exact_atom(chain)

    sign = 1
    insertions = []
    for insertion in chain.insertions:
        insertion_sign, normalized = momentum_sum_normal_form(context, insertion)
        sign *= insertion_sign
        if not normalized:
            _require_massless_frontend_context(context, "chain opening")
            return SparseExpression.zero(context)
        insertions.append(normalized)
    normalized_chain = SpinorChain(
        chain.left_kind,
        chain.left,
        tuple(insertions),
        chain.right,
    )
    return chain_expansion(context, normalized_chain).scale(sign)


def _chiral_trace_expansion(
    context: KinematicContext, labels: Sequence[int], chirality: str
) -> SparseExpression:
    if chirality not in {"+", "-"}:
        raise ValueError("chiral trace requires +/- chirality")
    labels = tuple(labels)
    # Validate before the odd-gamma trace shortcut.  Otherwise an invalid
    # particle label could be silently accepted merely because the result is
    # algebraically zero for a valid word of that length.
    _validate_labels(context, labels)
    if len(labels) % 2:
        return SparseExpression.zero(context)
    factors = []
    kind = "a" if chirality == "+" else "s"
    for index, left in enumerate(labels):
        right = labels[(index + 1) % len(labels)]
        factors.append((kind, left, right, 1))
        kind = _opposite(kind)
    return _expression(context, (_oriented_term(context, 1, factors),))


def trace_expansion(
    context: KinematicContext, trace: SpinorTrace
) -> SparseExpression:
    """Lower massless chiral/Dirac traces of arbitrary even length."""
    if type(trace) is not SpinorTrace:
        raise TypeError("trace must have exact type SpinorTrace")
    require_exact_atom(trace)
    _require_massless_frontend_context(context, "trace lowering")
    plus = _chiral_trace_expansion(context, trace.labels, "+")
    minus = _chiral_trace_expansion(context, trace.labels, "-")
    if trace.chirality == "+":
        return plus
    if trace.chirality == "-":
        return minus
    if trace.chirality == "dirac":
        return plus.add(minus)
    # tr(gamma5 word) = tr_+(word)-tr_-(word) in the declared convention.
    return plus.add(minus.scale(-1))


def epsilon4_expansion(
    context: KinematicContext, epsilon: Epsilon4
) -> SparseExpression:
    'Lower a Levi-Civita contraction exactly over ``Q(I)``.'
    if type(epsilon) is not Epsilon4:
        raise TypeError("epsilon must have exact type Epsilon4")
    require_exact_atom(epsilon)
    _require_massless_frontend_context(context, "epsilon lowering")
    _validate_labels(context, epsilon.labels)
    gamma5 = trace_expansion(context, SpinorTrace("gamma5", epsilon.labels))
    imaginary = SparseExpression(
        (LaurentMonomial.from_mapping(1, {I: 1}),), context=context
    )
    return gamma5.multiply(imaginary).scale(Fraction(context.epsilon0123, 4))


def epsilon4_square_expansion(
    context: KinematicContext, epsilon: Epsilon4
) -> SparseExpression:
    'Return ``epsilon(i,j,k,l)**2`` as a real bracket polynomial.'
    return epsilon4_expansion(context, epsilon).power(2)


def lower_atom(context: KinematicContext, atom: Atom) -> SparseExpression:
    require_exact_kinematic_context(context)
    require_exact_atom(atom)
    if type(atom) is Bracket:
        return SparseExpression(
            (LaurentMonomial.from_mapping(1, {atom: 1}),), context=context
        )
    if type(atom) is MomentumSquare:
        return momentum_square_normal_form(context, atom.labels)
    if type(atom) is DotProduct:
        return dot_product_normal_form(context, atom)
    if type(atom) is SpinorChain:
        return chain_normal_form(context, atom)
    if type(atom) is SpinorTrace:
        return trace_expansion(context, atom)
    if type(atom) is Epsilon4:
        return epsilon4_expansion(context, atom)
    if type(atom) is ImaginaryUnit:
        return SparseExpression(
            (LaurentMonomial.from_mapping(1, {I: 1}),), context=context
        )
    raise TypeError(type(atom))


def lower_frontend(expression: SparseExpression) -> SparseExpression:
    'Deterministically lower front-end atoms to bracket Laurent form.'
    require_exact_sparse_expression(expression)
    result = SparseExpression.zero(expression.context)
    for term in expression.terms:
        expanded = SparseExpression(
            (LaurentMonomial(term.coefficient),), context=expression.context
        )
        for atom, exponent in term.powers:
            lowered = lower_atom(expression.context, atom)
            if exponent < 0 and (
                lowered.term_count != 1
                or lowered.terms[0].coefficient == 0
            ):
                raise ValueError(
                    "cannot Laurent-lower a zero or multi-term frontend atom in a "
                    "denominator; rationalize the polynomial explicitly first"
                )
            if exponent >= 0:
                expanded = expanded.multiply(lowered.power(exponent))
            else:
                lowered_term = lowered.terms[0]
                inverse = LaurentMonomial(
                    lowered_term.coefficient ** exponent,
                    tuple((factor, power * exponent) for factor, power in lowered_term.powers),
                )
                expanded = expanded.multiply(
                    SparseExpression((inverse,), context=expression.context)
                )
        result = result.add(expanded)
    return result


_ACTION_REF_FINGERPRINT_CACHE_SIZE = 32_768


def _validate_action_ref_fingerprint_fields(
    rule_id: str,
    anchor_kind: str,
    anchor_i: int,
    anchor_j: int,
    params: tuple[int, ...],
    term_id: bytes | None,
    scope: str,
) -> None:
    'Validate the scalar cache key before it reaches ``functools``.'

    if type(rule_id) is not str:
        raise TypeError("action rule_id must be an exact string")
    if rule_id not in {
        RULE_SCHOUTEN,
        RULE_MOMENTUM,
        RULE_MOMENTUM_SQUARE,
    }:
        raise ValueError("unknown core rule")
    if (
        type(anchor_kind) is not str
        or anchor_kind not in {"a", "s"}
        or type(anchor_i) is not int
        or type(anchor_j) is not int
        or anchor_i <= 0
        or anchor_i >= anchor_j
    ):
        raise TypeError("action anchor must be one exact canonical Bracket")
    if type(params) is not tuple or any(type(label) is not int for label in params):
        raise TypeError("action params must be an exact tuple of exact integers")
    if type(scope) is not str:
        raise TypeError("action scope must be an exact string")
    if scope not in {"term", "whole"}:
        raise ValueError("scope must be term or whole")
    if scope == "term" and (type(term_id) is not bytes or len(term_id) != 32):
        raise ValueError("term-scoped action needs an exact 32-byte stable term id")
    if scope == "whole" and term_id is not None:
        raise ValueError("whole-scoped action cannot carry a term id")


def _build_action_ref_fingerprint_cache():
    """Return a checked scalar-key LRU for byte-identical action hashes."""

    @lru_cache(maxsize=_ACTION_REF_FINGERPRINT_CACHE_SIZE)
    def cached(
        rule_id: str,
        anchor_kind: str,
        anchor_i: int,
        anchor_j: int,
        params: tuple[int, ...],
        term_id: bytes | None,
        scope: str,
    ) -> bytes:
        # Defense in depth for tests or diagnostics which reflect into this
        # closure.  Normal callers can reach the LRU only through ``checked``.
        _validate_action_ref_fingerprint_fields(
            rule_id,
            anchor_kind,
            anchor_i,
            anchor_j,
            params,
            term_id,
            scope,
        )
        record = [
            rule_id,
            ["bracket", anchor_kind, anchor_i, anchor_j],
            list(params),
            term_id.hex() if term_id is not None else None,
            scope,
        ]
        payload = json.dumps(record, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(payload).digest()

    def checked(
        rule_id: str,
        anchor_kind: str,
        anchor_i: int,
        anchor_j: int,
        params: tuple[int, ...],
        term_id: bytes | None,
        scope: str,
    ) -> bytes:
        _validate_action_ref_fingerprint_fields(
            rule_id,
            anchor_kind,
            anchor_i,
            anchor_j,
            params,
            term_id,
            scope,
        )
        return cached(
            rule_id,
            anchor_kind,
            anchor_i,
            anchor_j,
            params,
            term_id,
            scope,
        )

    checked.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    checked.cache_info = cached.cache_info  # type: ignore[attr-defined]
    return checked


_action_ref_fingerprint_from_fields = _build_action_ref_fingerprint_cache()
del _build_action_ref_fingerprint_cache


@dataclass(frozen=True)
class ActionRef:
    """Stable dynamic rewrite action; no dense term-index vocabulary."""

    rule_id: str
    anchor: Bracket
    params: Tuple[int, ...]
    term_id: bytes | None
    scope: str = "term"  # term or whole

    def __post_init__(self) -> None:
        if type(self.rule_id) is not str:
            raise TypeError("action rule_id must be an exact string")
        if self.rule_id not in {
            RULE_SCHOUTEN,
            RULE_MOMENTUM,
            RULE_MOMENTUM_SQUARE,
        }:
            raise ValueError("unknown core rule")
        if (
            type(self.anchor) is not Bracket
            or type(self.anchor.kind) is not str
            or type(self.anchor.i) is not int
            or type(self.anchor.j) is not int
            or self.anchor.i <= 0
            or self.anchor.j <= 0
        ):
            raise TypeError(
                "action anchor must be an exact positive-label Bracket"
            )
        if type(self.params) is not tuple or any(
            type(label) is not int for label in self.params
        ):
            raise TypeError(
                "action params must be an exact tuple of exact integers"
            )
        if type(self.scope) is not str:
            raise TypeError("action scope must be an exact string")
        if self.scope not in {"term", "whole"}:
            raise ValueError("scope must be term or whole")
        if self.scope == "term" and (
            type(self.term_id) is not bytes or len(self.term_id) != 32
        ):
            raise ValueError(
                "term-scoped action needs an exact 32-byte stable term id"
            )
        if self.scope == "whole" and self.term_id is not None:
            raise ValueError("whole-scoped action cannot carry a term id")

    @property
    def record(self) -> list[object]:
        return [
            self.rule_id,
            atom_record(self.anchor),
            list(self.params),
            self.term_id.hex() if self.term_id is not None else None,
            self.scope,
        ]

    @property
    def fingerprint(self) -> bytes:
        # Preserve the historical duck-typed behavior of subclasses.  Only an
        # exact ActionRef enters the scalar-key cache used by the MCTS hot path.
        if type(self) is not ActionRef:
            payload = json.dumps(self.record, separators=(",", ":")).encode("ascii")
            return hashlib.sha256(payload).digest()
        if type(self.anchor) is not Bracket:
            raise TypeError("action anchor must be one exact canonical Bracket")
        return _action_ref_fingerprint_from_fields(
            self.rule_id,
            self.anchor.kind,
            self.anchor.i,
            self.anchor.j,
            self.params,
            self.term_id,
            self.scope,
        )


def action_replacement(
    expression: SparseExpression, action: ActionRef
) -> SparseExpression:
    'Return the exact bracket expression substituted by ``action``.'
    require_exact_sparse_expression(expression)
    _require_exact_action_ref(action)
    return SparseExpression(
        _action_replacement_terms(
            expression.context,
            action.rule_id,
            action.anchor,
            action.params,
        ),
        context=expression.context,
    )


def _validate_action_replacement_key(
    context: KinematicContext,
    rule_id: str,
    anchor: Bracket,
    params: tuple[int, ...],
) -> None:
    require_exact_kinematic_context(context)
    _require_exact_bracket(anchor, "replacement anchor")
    if type(context) is not KinematicContext:
        raise TypeError("replacement context must be an exact KinematicContext")
    if type(rule_id) is not str or rule_id not in CORE_RULES:
        raise ValueError("replacement rule_id must be an exact core rule")
    if (
        type(anchor) is not Bracket
        or type(anchor.kind) is not str
        or type(anchor.i) is not int
        or type(anchor.j) is not int
        or anchor.i <= 0
        or anchor.j <= 0
    ):
        raise TypeError(
            "replacement anchor must be an exact positive-label Bracket"
        )
    if type(params) is not tuple or any(
        type(label) is not int for label in params
    ):
        raise TypeError(
            "replacement params must be an exact tuple of exact integers"
        )


def action_replacement_term_count(
    context: KinematicContext,
    rule_id: str,
    anchor: Bracket,
    params: tuple[int, ...],
) -> int:
    """Return the exact canonical term count of one core-rule RHS."""

    _validate_action_replacement_key(context, rule_id, anchor, params)
    n_particles = context.n_particles
    if type(n_particles) is not int or n_particles < 2:
        raise TypeError("replacement particle count must be an exact integer")

    if rule_id == RULE_SCHOUTEN:
        if len(params) != 2:
            raise ValueError("Schouten action expects pk,pl")
        pk, pl = params
        _validate_labels(context, (anchor.i, anchor.j, pk, pl))
        if len({anchor.i, anchor.j, pk, pl}) != 4:
            raise ValueError("Schouten isolation needs four distinct labels")
        return 2

    if rule_id == RULE_MOMENTUM:
        if not context.total_momentum_zero:
            raise ValueError(
                "momentum replacement requires total momentum conservation"
            )
        if not context.massless:
            raise ValueError("momentum replacement requires massless momenta")
        if len(params) != 2:
            raise ValueError("momentum action expects pout1,pout2")
        pout1, pout2 = params
        _validate_labels(context, (anchor.i, anchor.j, pout1, pout2))
        if pout1 not in {anchor.i, anchor.j}:
            raise ValueError("pout1 must be one endpoint of the selected bracket")
        in_arg = anchor.j if pout1 == anchor.i else anchor.i
        if pout2 == in_arg:
            raise ValueError("pout2 would make the reference denominator vanish")
        return n_particles - len({in_arg, pout1, pout2})

    if not context.total_momentum_zero:
        raise ValueError(
            "momentum-square replacement requires momentum conservation"
        )
    if not context.massless:
        raise ValueError(
            "momentum-square replacement requires massless momenta"
        )
    mom_add = _canonical_momentum_sum(params)
    _validate_labels(context, mom_add)
    if set(mom_add) & {anchor.i, anchor.j}:
        raise ValueError("mom_add must be disjoint from the target bracket")
    lhs_size = 2 + len(mom_add)
    rhs_size = n_particles - lhs_size
    return (
        rhs_size * (rhs_size - 1) // 2
        + lhs_size * (lhs_size - 1) // 2
        - 1
    )


def _require_action_replacement_term_budget(
    context: KinematicContext,
    rule_id: str,
    anchor: Bracket,
    params: tuple[int, ...],
) -> int:
    term_count = action_replacement_term_count(
        context,
        rule_id,
        anchor,
        params,
    )
    if term_count > MAX_ACTION_REPLACEMENT_TERMS:
        raise ExactIdentityRHSBudgetExceeded(
            "exact action RHS exceeds its trusted term budget"
        )
    return term_count


def _build_action_replacement_cache():
    """Create a checked wrapper while keeping the raw LRU callable private."""

    @lru_cache(maxsize=4096)
    def cached(
        context: KinematicContext,
        rule_id: str,
        anchor: Bracket,
        params: tuple[int, ...],
    ) -> tuple[LaurentMonomial, ...]:
        # Defense in depth for reflective access to this closure-local
        # callable: an invalid miss must never be inserted into the cache.
        predicted_terms = _require_action_replacement_term_budget(
            context,
            rule_id,
            anchor,
            params,
        )
        if rule_id == RULE_SCHOUTEN:
            if len(params) != 2:
                raise ValueError("Schouten action expects pk,pl")
            replacement = schouten_replacement(
                context, anchor, params[0], params[1]
            )
        elif rule_id == RULE_MOMENTUM:
            if len(params) != 2:
                raise ValueError("momentum action expects pout1,pout2")
            replacement = momentum_replacement(
                context, anchor, params[0], params[1]
            )
        elif rule_id == RULE_MOMENTUM_SQUARE:
            replacement = momentum_square_replacement(
                context,
                anchor,
                params,
            )
        else:  # pragma: no cover - checked before the cache boundary
            raise AssertionError("validated core rule disappeared")
        if replacement.term_count != predicted_terms:
            raise AssertionError("exact action RHS term-count preflight drifted")
        return replacement.terms

    def checked(
        context: KinematicContext,
        rule_id: str,
        anchor: Bracket,
        params: tuple[int, ...],
    ) -> tuple[LaurentMonomial, ...]:
        'Validate a rule key before the private LRU hashes it.'

        _require_action_replacement_term_budget(
            context,
            rule_id,
            anchor,
            params,
        )
        return cached(context, rule_id, anchor, params)

    # Test/operations hooks clear or inspect the cache only through the checked
    # boundary; the decorated callable itself is intentionally not module-level.
    checked.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    checked.cache_info = cached.cache_info  # type: ignore[attr-defined]
    return checked


_action_replacement_terms = _build_action_replacement_cache()
del _build_action_replacement_cache


def _require_exact_action_ref(action: ActionRef) -> None:
    if type(action) is not ActionRef:
        raise TypeError("action must be an exact ActionRef")
    # Frozen dataclasses can still be corrupted through object.__setattr__.
    # Re-run the same constructor checks at every public execution boundary.
    action.__post_init__()


@dataclass
class _ExactWholeActionWorkMeter:
    """Exact work counters plus a conservative per-intermediate term bound."""

    multiplication_calls: int = 0
    raw_term_products: int = 0
    selected_terms: int = 0
    output_terms: int = 0

    def require_valid(self) -> "_ExactWholeActionWorkMeter":
        maxima = (
            (
                "multiplication_calls",
                MAX_WHOLE_ACTION_POWER_MULTIPLICATIONS,
            ),
            ("raw_term_products", MAX_WHOLE_ACTION_RAW_TERM_PRODUCTS),
            ("selected_terms", MAX_WHOLE_ACTION_SELECTED_TERMS),
            ("output_terms", MAX_WHOLE_ACTION_OUTPUT_TERMS),
        )
        for field, maximum in maxima:
            current = getattr(self, field)
            if type(current) is not int or current < 0 or current > maximum:
                raise AssertionError(
                    f"whole-action {field} counter is invalid"
                )
        return self

    def require_power_call_capacity(self, exponent: int) -> int:
        """Preflight every binary-power multiply before the first one runs."""

        self.require_valid()
        if type(exponent) is not int or exponent < 0:
            raise TypeError(
                "whole-action power must be a non-negative exact integer"
            )
        if exponent == 0:
            return 0
        remaining = (
            MAX_WHOLE_ACTION_POWER_MULTIPLICATIONS
            - self.multiplication_calls
        )
        bit_length = exponent.bit_length()
        # Every positive exponent needs at least bit_length calls.  Reject
        # before bit_count scans an adversarially wide integer.
        if bit_length > remaining:
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action power multiplication-call budget exceeded"
            )
        planned = exponent.bit_count() + bit_length - 1
        if planned > remaining:
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action power multiplication-call budget exceeded"
            )
        return planned

    def multiply_power(
        self,
        left: SparseExpression,
        right: SparseExpression,
    ) -> SparseExpression:
        """Multiply only after exact pair-work and intermediate preflights."""

        self.require_valid()
        if type(left) is not SparseExpression or type(right) is not SparseExpression:
            raise TypeError(
                "whole-action power operands must be exact SparseExpression values"
            )
        if left.context != right.context:
            raise ValueError("whole-action power operand contexts differ")
        if (
            self.multiplication_calls
            >= MAX_WHOLE_ACTION_POWER_MULTIPLICATIONS
        ):
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action power multiplication-call budget exceeded"
            )
        raw_products = left.term_count * right.term_count
        if raw_products > (
            MAX_WHOLE_ACTION_RAW_TERM_PRODUCTS - self.raw_term_products
        ):
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action raw term-product budget exceeded"
            )
        # SparseExpression.multiply visits exactly raw_products monomial pairs.
        # Canonical collection can only merge or cancel those candidates, so
        # this is a proved pre-materialization upper bound on the next state.
        if raw_products > MAX_WHOLE_ACTION_POWER_INTERMEDIATE_TERMS:
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action power intermediate-term budget exceeded"
            )
        self.multiplication_calls += 1
        self.raw_term_products += raw_products
        result = left.multiply(right)
        if result.term_count > raw_products:
            raise AssertionError(
                "whole-action canonical product exceeded its raw term bound"
            )
        return result

    def charge_selected(self) -> None:
        self.require_valid()
        if self.selected_terms >= MAX_WHOLE_ACTION_SELECTED_TERMS:
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action selected-term budget exceeded"
            )
        self.selected_terms += 1

    def charge_output(self, amount: int) -> None:
        """Reserve exact rest-by-power products before creating any of them."""

        self.require_valid()
        if type(amount) is not int or amount < 0:
            raise AssertionError(
                "whole-action output charge must be a non-negative exact integer"
            )
        if amount > (
            MAX_WHOLE_ACTION_RAW_TERM_PRODUCTS - self.raw_term_products
        ):
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action raw term-product budget exceeded"
            )
        if amount > (MAX_WHOLE_ACTION_OUTPUT_TERMS - self.output_terms):
            raise ExactIdentityPowerBudgetExceeded(
                "whole-action output-term budget exceeded"
            )
        self.raw_term_products += amount
        self.output_terms += amount


def _power_whole_action_replacement(
    replacement: SparseExpression,
    exponent: int,
    work_meter: _ExactWholeActionWorkMeter,
) -> SparseExpression:
    """Binary power with exact preflight before every materialization."""

    planned_calls = work_meter.require_power_call_capacity(exponent)
    calls_before = work_meter.multiplication_calls
    result = SparseExpression.one(replacement.context)
    base = replacement
    power = exponent
    while power:
        if power & 1:
            result = work_meter.multiply_power(result, base)
        power //= 2
        if power:
            base = work_meter.multiply_power(base, base)
    if work_meter.multiplication_calls - calls_before != planned_calls:
        raise AssertionError("whole-action power call preflight drifted")
    return result


def action_delta(expression: SparseExpression, action: ActionRef) -> ExpressionDelta:
    require_exact_sparse_expression(expression)
    _require_exact_action_ref(action)
    replacement_terms = _action_replacement_terms(
        expression.context,
        action.rule_id,
        action.anchor,
        action.params,
    )
    if action.scope == "term":
        assert action.term_id is not None
        selected = expression.term_by_id(action.term_id)
        if selected is None or selected.exponent(action.anchor) <= 0:
            raise ValueError("action site is stale or does not contain the anchor")
        rest = selected.with_power_delta(action.anchor, -1)
        added = tuple(rest.multiply(term) for term in replacement_terms)
        return ExpressionDelta((selected.term_id,), added)

    removed: list[bytes] = []
    added: list[LaurentMonomial] = []
    work_meter = _ExactWholeActionWorkMeter()
    replacement = SparseExpression(
        replacement_terms,
        context=expression.context,
    )
    for selected in expression.terms:
        exponent = selected.exponent(action.anchor)
        if exponent <= 0:
            continue
        work_meter.charge_selected()
        powered = _power_whole_action_replacement(
            replacement,
            exponent,
            work_meter,
        )
        work_meter.charge_output(powered.term_count)
        removed.append(selected.term_id)
        rest = selected.with_power_delta(action.anchor, -exponent)
        added.extend(
            rest.multiply(term)
            for term in powered.terms
        )
    if not removed:
        raise ValueError("whole-expression action has no matching numerator anchor")
    return ExpressionDelta(tuple(removed), tuple(added))


@observed_output('primitive_apply')
def apply_action(expression: SparseExpression, action: ActionRef) -> SparseExpression:
    return action_delta(expression, action).apply(expression)


def require_exact_bracket_context_domain(
    expression: object,
) -> SparseExpression:
    'Require every bracket label to lie inside the expression context.'

    checked = require_exact_sparse_expression(expression)
    n_particles = checked.context.n_particles
    for term in checked.terms:
        for atom, _exponent in term.powers:
            if type(atom) is Bracket and (
                atom.i > n_particles or atom.j > n_particles
            ):
                raise ValueError(
                    "bracket label lies outside the kinematic context"
                )
    return checked


def core_action_count_up_to(
    expression: SparseExpression,
    *,
    limit: int,
    rules: Sequence[str] = CORE_RULES,
    include_whole: bool = False,
) -> int:
    """Return ``min(exact action count, limit + 1)`` without enumeration."""

    expression = require_exact_bracket_context_domain(expression)
    if type(limit) is not int or limit < 0:
        raise TypeError("action-count limit must be a non-negative exact integer")
    if type(include_whole) is not bool:
        raise TypeError("include_whole must be an exact boolean")
    supplied_rules = tuple(rules)
    unknown = set(supplied_rules) - set(CORE_RULES)
    if unknown:
        raise ValueError(f"unknown core rules: {sorted(unknown)}")
    available_rules = {
        rule
        for rule in supplied_rules
        if _core_rule_is_available(expression.context, rule)
    }
    n_particles = expression.context.n_particles
    if type(n_particles) is not int or n_particles < 2:
        raise TypeError("particle count must be an exact integer at least two")

    cap = limit + 1
    other_count = n_particles - 2
    per_site = 0

    def add_component(component: int) -> None:
        nonlocal per_site
        per_site = min(cap, per_site + min(component, cap))

    if RULE_SCHOUTEN in available_rules:
        if other_count > cap:
            add_component(cap)
        else:
            add_component(other_count * (other_count - 1) // 2)
    if RULE_MOMENTUM in available_rules:
        momentum_count = 2 * (n_particles - 1)
        add_component(momentum_count if momentum_count <= cap else cap)
    if RULE_MOMENTUM_SQUARE in available_rules:
        saturation_exponent = (cap - 1).bit_length()
        square_count = (
            cap
            if other_count >= saturation_exponent
            else 1 << other_count
        )
        add_component(square_count)

    if per_site == 0:
        return 0
    term_sites = 0
    whole_anchors: set[Bracket] = set()
    for term in expression.terms:
        for atom, exponent in term.powers:
            if not isinstance(atom, Bracket) or exponent <= 0:
                continue
            term_sites = min(cap, term_sites + 1)
            if include_whole:
                whole_anchors.add(atom)

    sites = min(cap, term_sites + (len(whole_anchors) if include_whole else 0))
    if sites == 0:
        return 0
    if sites > limit // per_site:
        return cap
    return min(cap, sites * per_site)


def iter_core_actions(
    expression: SparseExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    include_whole: bool = False,
) -> Iterator[ActionRef]:
    """Lazily enumerate the complete Shih core vocabulary at actual sites."""
    expression = require_exact_bracket_context_domain(expression)
    unknown = set(rules) - set(CORE_RULES)
    if unknown:
        raise ValueError(f"unknown core rules: {sorted(unknown)}")
    available_rules = {
        rule for rule in rules if _core_rule_is_available(expression.context, rule)
    }
    n_particles = expression.context.n_particles
    whole_anchors: set[Bracket] = set()
    for term in expression.terms:
        # Every action at this term shares one coefficient-independent site
        # identity.  Computing its canonical JSON/SHA once matters on the
        # 1,651--8,250-term linear-reference family.
        term_id = term.term_id
        for atom, exponent in term.powers:
            if not isinstance(atom, Bracket) or exponent <= 0:
                continue
            other = tuple(
                label for label in range(1, n_particles + 1)
                if label not in {atom.i, atom.j}
            )
            if RULE_SCHOUTEN in available_rules:
                for pk, pl in combinations(other, 2):
                    count_native_work('candidate')
                    yield ActionRef(RULE_SCHOUTEN, atom, (pk, pl), term_id)
            if RULE_MOMENTUM in available_rules:
                for pout1 in (atom.i, atom.j):
                    for pout2 in (pout1, *other):
                        count_native_work('candidate')
                        yield ActionRef(RULE_MOMENTUM, atom, (pout1, pout2), term_id)
            if RULE_MOMENTUM_SQUARE in available_rules:
                for subset_size in range(len(other) + 1):
                    for subset in combinations(other, subset_size):
                        count_native_work('candidate')
                        yield ActionRef(RULE_MOMENTUM_SQUARE, atom, subset, term_id)
            whole_anchors.add(atom)

    if include_whole:
        for atom in sorted(whole_anchors):
            other = tuple(
                label for label in range(1, n_particles + 1)
                if label not in {atom.i, atom.j}
            )
            if RULE_SCHOUTEN in available_rules:
                for pk, pl in combinations(other, 2):
                    count_native_work('candidate')
                    yield ActionRef(RULE_SCHOUTEN, atom, (pk, pl), None, "whole")
            if RULE_MOMENTUM in available_rules:
                for pout1 in (atom.i, atom.j):
                    for pout2 in (pout1, *other):
                        count_native_work('candidate')
                        yield ActionRef(RULE_MOMENTUM, atom, (pout1, pout2), None, "whole")
            if RULE_MOMENTUM_SQUARE in available_rules:
                for subset_size in range(len(other) + 1):
                    for subset in combinations(other, subset_size):
                        count_native_work('candidate')
                        yield ActionRef(
                            RULE_MOMENTUM_SQUARE, atom, subset, None, "whole"
                        )


def core_actions(
    expression: SparseExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    include_whole: bool = False,
) -> Tuple[ActionRef, ...]:
    return tuple(
        iter_core_actions(
            expression, rules=rules, include_whole=include_whole
        )
    )


apply_action_ref = apply_action


__all__ = [
    "SHIH_CORE_RULESET",
    "FRONTEND_RULESET",
    "RULE_SCHOUTEN",
    "RULE_MOMENTUM",
    "RULE_MOMENTUM_SQUARE",
    "CORE_RULES",
    "RULESET_VERSION",
    "MAX_ACTION_REPLACEMENT_TERMS",
    "MAX_WHOLE_ACTION_POWER_MULTIPLICATIONS",
    "MAX_WHOLE_ACTION_RAW_TERM_PRODUCTS",
    "MAX_WHOLE_ACTION_POWER_INTERMEDIATE_TERMS",
    "MAX_WHOLE_ACTION_SELECTED_TERMS",
    "MAX_WHOLE_ACTION_OUTPUT_TERMS",
    "ExactIdentityPowerBudgetExceeded",
    "ExactIdentityRHSBudgetExceeded",
    "ActionRef",
    "bracket_expression",
    "schouten_zero",
    "schouten_replacement",
    "momentum_conservation_zero",
    "momentum_replacement",
    "momentum_square_expansion",
    "momentum_sum_normal_form",
    "momentum_square_normal_form",
    "momentum_square_partition_zero",
    "momentum_square_replacement",
    "dot_product_expansion",
    "dot_product_normal_form",
    "chain_expansion",
    "chain_normal_form",
    "trace_expansion",
    "epsilon4_expansion",
    "epsilon4_square_expansion",
    "lower_atom",
    "lower_frontend",
    "action_replacement",
    "action_replacement_term_count",
    "action_delta",
    "apply_action",
    "apply_action_ref",
    "require_exact_bracket_context_domain",
    "core_action_count_up_to",
    "iter_core_actions",
    "core_actions",
]
