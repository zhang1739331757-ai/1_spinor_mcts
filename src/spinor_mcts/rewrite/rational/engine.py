'Exact rational action domains and transitions, independent of search and models.'
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import tanh
from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import LaurentMonomial
from spinor_mcts.core.ir import NodeKey
from spinor_mcts.core.ir import SparseExpression
from spinor_mcts.core.rational.ir import DenominatorFactor
from spinor_mcts.core.rational.ir import RATIONAL_CANONICALIZATION_VERSION
from spinor_mcts.core.rational.ir import RATIONAL_IR_VERSION
from spinor_mcts.core.rational.ir import RationalBlock
from spinor_mcts.core.rational.ir import RationalBudgetExceeded
from spinor_mcts.core.rational.ir import RationalComplexity
from spinor_mcts.core.rational.ir import RationalExpression
from spinor_mcts.core.rational.ir import RationalIRBudget
from spinor_mcts.core.rational.ir import _add_laurent
from spinor_mcts.core.rational.ir import _canonical_bytes
from spinor_mcts.core.rational.ir import _capped_power
from spinor_mcts.core.rational.ir import _expression_atom_count
from spinor_mcts.core.rational.ir import _gaussian_laurent_term_count
from spinor_mcts.core.rational.ir import _multiply_laurent
from spinor_mcts.core.rational.ir import _power_laurent
from spinor_mcts.core.rational.ir import _snapshot_rational_expression
from spinor_mcts.core.rational.ir import _validate_rational_state_budget
from spinor_mcts.rewrite.identities import ActionRef
from spinor_mcts.rewrite.identities import CORE_RULES
from spinor_mcts.rewrite.identities import RULE_MOMENTUM
from spinor_mcts.rewrite.identities import RULE_MOMENTUM_SQUARE
from spinor_mcts.rewrite.identities import RULE_SCHOUTEN
from spinor_mcts.rewrite.identities import SHIH_CORE_RULESET
from spinor_mcts.rewrite.identities import apply_action
from spinor_mcts.rewrite.identities import iter_core_actions
from spinor_mcts.rewrite.rational.candidate_budget import CoreTermActionBudgetProfile
from typing import Iterator
from typing import Literal
from typing import Sequence
from typing import Tuple
import math
import weakref


@dataclass(frozen=True)
class RationalCandidateSet:
    """Ordered rational descriptors; duplicate identities are rejected."""

    actions: Tuple[RationalSearchAction, ...]

    def __post_init__(self) -> None:
        if type(self.actions) is not tuple:
            raise TypeError("actions must be an exact tuple")
        if any(type(action) not in (RationalActionRef, RationalCoalesceActionRef) for action in self.actions):
            raise TypeError("rational candidates must have exact descriptor types")
        if len(set(self.fingerprints)) != len(self.actions):
            raise ValueError("duplicate rational candidate fingerprint")

    @property
    def fingerprints(self) -> Tuple[bytes, ...]:
        return tuple(action.fingerprint for action in self.actions)

    def index(self, fingerprint: bytes) -> int:
        return self.fingerprints.index(fingerprint)

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)


@dataclass(frozen=True)
class RationalTransition:
    """Exact successor and target-blind episode outcome, with no search import."""

    state: RationalExpression
    reward: float
    done: bool
    success: bool
    truncated: bool = False

    def __post_init__(self) -> None:
        if type(self.state) is not RationalExpression:
            raise TypeError("transition state must be a RationalExpression")
        if type(self.reward) is not float or not math.isfinite(self.reward):
            raise TypeError("transition reward must be a finite float")
        if any(type(value) is not bool for value in (self.done, self.success, self.truncated)):
            raise TypeError("transition outcomes must be exact booleans")
        if self.done != (self.success or self.truncated) or (self.success and self.truncated):
            raise ValueError("inconsistent transition outcomes")

    @property
    def terminal_reason(self) -> str | None:
        return "solved" if self.success else "horizon" if self.truncated else None


RATIONAL_ACTION_VERSION = "spinor-factorized-rational-action-v3"


RATIONAL_RULESET_VERSION = f"{SHIH_CORE_RULESET}+factorized-rational-blocks-v3"


RULE_RATIONAL_COALESCE = "rational.coalesce_lcm"


def _core_replacement_term_count(
    expression: SparseExpression,
    action: ActionRef,
) -> int:
    """Exact small rule-RHS term count without constructing that RHS."""

    if action.rule_id == RULE_SCHOUTEN:
        return 2
    if action.rule_id == RULE_MOMENTUM:
        pout1, pout2 = action.params
        in_arg = (
            action.anchor.j
            if pout1 == action.anchor.i
            else action.anchor.i
        )
        excluded = {in_arg, pout1, pout2}
        return expression.context.n_particles - len(excluded)
    if action.rule_id == RULE_MOMENTUM_SQUARE:
        lhs_size = 2 + len(action.params)
        rhs_size = expression.context.n_particles - lhs_size
        return math.comb(rhs_size, 2) + math.comb(lhs_size, 2) - 1
    raise ValueError(f"unknown core rule: {action.rule_id}")


class _CoreActionBudgetProfile:
    """Conservative no-materialization bounds for one core carrier."""

    def __init__(self, expression: SparseExpression) -> None:
        self.expression = expression
        self.terms_by_id = {term.term_id: term for term in expression.terms}
        self.total_atoms = _expression_atom_count(expression)

    @staticmethod
    def _term_atoms(term: LaurentMonomial) -> int:
        return sum(abs(exponent) for _atom, exponent in term.powers)

    @staticmethod
    def _rest_max_exponent(
        term: LaurentMonomial,
        anchor: Bracket,
        removed_power: int,
    ) -> int:
        maximum = 0
        for atom, exponent in term.powers:
            adjusted = exponent - removed_power if atom == anchor else exponent
            maximum = max(maximum, abs(adjusted))
        return maximum

    def fits(self, action: ActionRef, budget: RationalIRBudget) -> bool:
        replacement_terms = _core_replacement_term_count(self.expression, action)
        term_cap = min(
            budget.max_product_term_bound,
            budget.max_polynomial_terms,
        )
        atom_cap = min(
            budget.max_product_atom_bound,
            budget.max_polynomial_atoms,
        )

        if action.scope == "term":
            if action.term_id is None:
                return False
            selected = self.terms_by_id.get(action.term_id)
            if selected is None:
                return False
            exponent = selected.exponent(action.anchor)
            if exponent <= 0:
                return False
            selections = ((selected, 1, exponent - 1),)
        else:
            selections = tuple(
                (term, term.exponent(action.anchor), 0)
                for term in self.expression.terms
                if term.exponent(action.anchor) > 0
            )
            if not selections:
                return False
            if any(power > budget.max_polynomial_power for _term, power, _ in selections):
                return False

        selected_atoms = sum(self._term_atoms(term) for term, _power, _ in selections)
        selected_ids = {term.term_id for term, _power, _ in selections}
        retained_terms = tuple(
            term
            for term in self.expression.terms
            if term.term_id not in selected_ids
        )
        if any(
            abs(exponent) > budget.max_atom_exponent
            for term in retained_terms
            for _atom, exponent in term.powers
        ):
            return False
        output_terms = self.expression.term_count - len(selections)
        output_atoms = self.total_atoms - selected_atoms
        raw_coefficient_count = len(retained_terms)
        raw_numerator_bits = sum(
            abs(term.coefficient.numerator).bit_length()
            for term in retained_terms
        )
        raw_denominator_bits = sum(
            term.coefficient.denominator.bit_length()
            for term in retained_terms
        )

        def coefficient_bound() -> int:
            if not raw_coefficient_count:
                return 0
            if raw_coefficient_count == 1:
                return raw_numerator_bits + raw_denominator_bits
            # Treat every uncollected RHS sequence as one rational occurrence.
            # For any later partition into colliding monomial groups, a
            # product common denominator gives this safe global storage bound;
            # exact GCD reduction can only lower it.
            return (
                raw_numerator_bits
                + 2 * raw_denominator_bits
                + raw_coefficient_count
            )

        if (
            output_terms > term_cap
            or output_atoms > atom_cap
            or coefficient_bound() > budget.max_coefficient_bits
        ):
            return False

        for term, replacement_power, remaining_anchor_power in selections:
            sequence_count = _capped_power(
                replacement_terms,
                replacement_power,
                term_cap,
            )
            if sequence_count > term_cap - output_terms:
                return False
            output_terms += sequence_count
            if not sequence_count:
                continue

            rest_atoms = self._term_atoms(term) - (
                term.exponent(action.anchor) - remaining_anchor_power
            )
            atoms_per_sequence = rest_atoms + 3 * replacement_power
            if atoms_per_sequence and sequence_count > (
                atom_cap - output_atoms
            ) // atoms_per_sequence:
                return False
            output_atoms += sequence_count * atoms_per_sequence

            if (
                self._rest_max_exponent(
                    term,
                    action.anchor,
                    term.exponent(action.anchor) - remaining_anchor_power,
                )
                + replacement_power
                > budget.max_atom_exponent
            ):
                return False

            numerator_bits = abs(term.coefficient.numerator).bit_length()
            denominator_bits = term.coefficient.denominator.bit_length()
            if numerator_bits and sequence_count > (
                budget.max_coefficient_bits - raw_numerator_bits
            ) // numerator_bits:
                return False
            raw_numerator_bits += sequence_count * numerator_bits
            if denominator_bits and sequence_count > (
                budget.max_coefficient_bits - raw_denominator_bits
            ) // denominator_bits:
                return False
            raw_denominator_bits += sequence_count * denominator_bits
            raw_coefficient_count += sequence_count
            if coefficient_bound() > budget.max_coefficient_bits:
                return False
        return True


RationalTarget = Literal["numerator", "denominator"]


RationalTerminalMode = Literal[
    "block_local",
    "single_block",
    "laurent_monomial",
]


@dataclass(frozen=True)
class RationalActionRef:
    """One core action anchored to a canonical rational block component."""

    block_denominator_digest: bytes
    target: RationalTarget
    source_component_digest: bytes
    core_action: ActionRef
    denominator_factor_digest: bytes | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.block_denominator_digest, bytes)
            or len(self.block_denominator_digest) != 32
        ):
            raise ValueError("block denominator digest must contain 32 bytes")
        if self.target not in {"numerator", "denominator"}:
            raise ValueError("unknown rational action target")
        if (
            not isinstance(self.source_component_digest, bytes)
            or len(self.source_component_digest) != 32
        ):
            raise ValueError("source component digest must contain 32 bytes")
        if not isinstance(self.core_action, ActionRef):
            raise TypeError("core_action must be an ActionRef")
        if self.target == "numerator":
            if self.denominator_factor_digest is not None:
                raise ValueError("numerator action cannot name a denominator factor")
        elif (
            not isinstance(self.denominator_factor_digest, bytes)
            or len(self.denominator_factor_digest) != 32
        ):
            raise ValueError("denominator action needs a 32-byte factor digest")

    @property
    def rule_id(self) -> str:
        return self.core_action.rule_id

    @property
    def record(self) -> list[object]:
        return [
            RATIONAL_ACTION_VERSION,
            self.block_denominator_digest.hex(),
            self.target,
            self.source_component_digest.hex(),
            None
            if self.denominator_factor_digest is None
            else self.denominator_factor_digest.hex(),
            self.core_action.record,
        ]

    @property
    def fingerprint(self) -> bytes:
        return sha256(_canonical_bytes(self.record)).digest()


@dataclass(frozen=True)
class RationalCoalesceActionRef:
    """Pairwise local-LCM action bound to two complete canonical blocks."""

    block_digests: Tuple[bytes, bytes]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.block_digests, tuple)
            or len(self.block_digests) != 2
            or any(
                not isinstance(digest, bytes) or len(digest) != 32
                for digest in self.block_digests
            )
        ):
            raise ValueError("coalesce action needs two 32-byte block digests")
        ordered = tuple(sorted(self.block_digests))
        if ordered[0] == ordered[1]:
            raise ValueError("coalesce action needs two distinct blocks")
        object.__setattr__(self, "block_digests", ordered)

    @property
    def rule_id(self) -> str:
        return RULE_RATIONAL_COALESCE

    @property
    def target(self) -> Literal["coalesce"]:
        return "coalesce"

    @property
    def record(self) -> list[object]:
        return [
            RATIONAL_ACTION_VERSION,
            RULE_RATIONAL_COALESCE,
            [digest.hex() for digest in self.block_digests],
        ]

    @property
    def fingerprint(self) -> bytes:
        return sha256(_canonical_bytes(self.record)).digest()


RationalSearchAction = RationalActionRef | RationalCoalesceActionRef


_AUTHENTICATED_CANDIDATE_DOMAIN_CONSTRUCTION_KEY = object()


_AUTHENTICATED_CANDIDATE_DOMAIN_VERSION = (
    "rational-environment-complete-fresh-candidate-domain-v1"
)


def _candidate_domain_digest(
    actions: Sequence[RationalSearchAction],
) -> bytes:
    'Commit to one complete ordered rational action stream.'

    digest = sha256()
    digest.update(_AUTHENTICATED_CANDIDATE_DOMAIN_VERSION.encode("ascii"))
    for action in actions:
        if not isinstance(action, (RationalActionRef, RationalCoalesceActionRef)):
            raise TypeError(
                "authenticated candidate domains require rational search actions"
            )
        encoded = _canonical_bytes(action.record)
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    digest.update(len(actions).to_bytes(8, "big"))
    return digest.digest()


class _AuthenticatedRationalCandidateDomain:
    'Opaque, in-process proof of one complete fresh candidate enumeration.'

    __slots__ = (
        "__weakref__",
        "_actions",
        "_domain_digest",
        "_owner",
        "_ruleset_version",
        "_state_canonical_bytes",
        "_state_digest",
    )

    def __init__(
        self,
        construction_key: object,
        *,
        owner: object,
        state: RationalExpression,
        ruleset_version: str,
        actions: Sequence[RationalSearchAction],
    ) -> None:
        if construction_key is not _AUTHENTICATED_CANDIDATE_DOMAIN_CONSTRUCTION_KEY:
            raise TypeError(
                "authenticated rational candidate-domain construction is private"
            )
        frozen = tuple(actions)
        fingerprints = tuple(action.fingerprint for action in frozen)
        if len(fingerprints) != len(set(fingerprints)):
            raise RuntimeError(
                "authenticated rational candidate domain repeats fingerprints"
            )
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_state_digest", state.digest)
        object.__setattr__(
            self,
            "_state_canonical_bytes",
            state.canonical_bytes,
        )
        object.__setattr__(self, "_ruleset_version", ruleset_version)
        object.__setattr__(self, "_actions", frozen)
        object.__setattr__(
            self,
            "_domain_digest",
            _candidate_domain_digest(frozen),
        )

    def __setattr__(self, name: str, value: object) -> None:
        del name, value
        raise AttributeError("authenticated rational candidate domains are immutable")

    @property
    def actions(self) -> Tuple[RationalSearchAction, ...]:
        return self._actions

    @property
    def candidate_count(self) -> int:
        return len(self._actions)

    @property
    def state_digest(self) -> bytes:
        return self._state_digest

    @property
    def domain_digest(self) -> bytes:
        return self._domain_digest

    def __repr__(self) -> str:
        return (
            "<authenticated rational candidate domain "
            f"count={self.candidate_count} "
            f"digest={self.domain_digest.hex()[:16]}...>"
        )


@dataclass(frozen=True)
class _IssuedRationalCandidateDomainSeal:
    """Environment-side authority for one ephemeral issued token."""

    state_digest: bytes
    state_canonical_bytes: bytes
    ruleset_version: str
    actions: Tuple[RationalSearchAction, ...]
    domain_digest: bytes


@dataclass(frozen=True)
class _RawLaurentProfile:
    """Conservative pre-materialization size of an expanded Laurent sum."""

    terms: int
    atoms: int
    numerator_bits: int
    denominator_bits: int
    max_abs_exponent: int

    @classmethod
    def of(cls, expression: SparseExpression) -> "_RawLaurentProfile":
        return cls(
            expression.term_count,
            _expression_atom_count(expression),
            sum(
                abs(term.coefficient.numerator).bit_length()
                for term in expression.terms
            ),
            sum(
                term.coefficient.denominator.bit_length()
                for term in expression.terms
            ),
            max(
                (
                    abs(exponent)
                    for term in expression.terms
                    for _atom, exponent in term.powers
                ),
                default=0,
            ),
        )


@dataclass(frozen=True)
class _CoalescePlan:
    denominator: Tuple[DenominatorFactor, ...]
    left_missing: Tuple[DenominatorFactor, ...]
    right_missing: Tuple[DenominatorFactor, ...]


def _bounded_add(left: int, right: int, cap: int) -> int | None:
    if left > cap - right:
        return None
    return left + right


def _bounded_multiply(left: int, right: int, cap: int) -> int | None:
    if left and right > cap // left:
        return None
    return left * right


def _multiply_profile(
    left: _RawLaurentProfile,
    right: _RawLaurentProfile,
    budget: RationalIRBudget,
) -> _RawLaurentProfile | None:
    term_cap = min(budget.max_product_term_bound, budget.max_polynomial_terms)
    atom_cap = min(budget.max_product_atom_bound, budget.max_polynomial_atoms)
    coefficient_cap = budget.max_coefficient_bits
    terms = _bounded_multiply(left.terms, right.terms, term_cap)
    if terms is None:
        return None
    first_atoms = _bounded_multiply(right.terms, left.atoms, atom_cap)
    second_atoms = _bounded_multiply(left.terms, right.atoms, atom_cap)
    if first_atoms is None or second_atoms is None:
        return None
    atoms = _bounded_add(first_atoms, second_atoms, atom_cap)
    if atoms is None:
        return None

    first_numerator = _bounded_multiply(
        right.terms,
        left.numerator_bits,
        coefficient_cap,
    )
    second_numerator = _bounded_multiply(
        left.terms,
        right.numerator_bits,
        coefficient_cap,
    )
    first_denominator = _bounded_multiply(
        right.terms,
        left.denominator_bits,
        coefficient_cap,
    )
    second_denominator = _bounded_multiply(
        left.terms,
        right.denominator_bits,
        coefficient_cap,
    )
    if any(
        value is None
        for value in (
            first_numerator,
            second_numerator,
            first_denominator,
            second_denominator,
        )
    ):
        return None
    numerator_bits = _bounded_add(
        first_numerator,
        second_numerator,
        coefficient_cap,
    )
    denominator_bits = _bounded_add(
        first_denominator,
        second_denominator,
        coefficient_cap,
    )
    if numerator_bits is None or denominator_bits is None:
        return None
    max_abs_exponent = left.max_abs_exponent + right.max_abs_exponent
    if max_abs_exponent > budget.max_atom_exponent:
        return None
    return _RawLaurentProfile(
        terms,
        atoms,
        numerator_bits,
        denominator_bits,
        max_abs_exponent,
    )


def _scaled_coalesce_profile(
    numerator: SparseExpression,
    missing: Tuple[DenominatorFactor, ...],
    budget: RationalIRBudget,
) -> _RawLaurentProfile | None:
    profile = _RawLaurentProfile.of(numerator)
    for factor in missing:
        if factor.exponent > budget.max_polynomial_power:
            return None
        factor_profile = _RawLaurentProfile.of(factor.polynomial)
        for _ in range(factor.exponent):
            updated = _multiply_profile(profile, factor_profile, budget)
            if updated is None:
                return None
            profile = updated
    return profile


def _coalesce_sum_profile_fits(
    left: _RawLaurentProfile,
    right: _RawLaurentProfile,
    budget: RationalIRBudget,
) -> bool:
    term_cap = min(budget.max_product_term_bound, budget.max_polynomial_terms)
    atom_cap = min(budget.max_product_atom_bound, budget.max_polynomial_atoms)
    terms = _bounded_add(left.terms, right.terms, term_cap)
    atoms = _bounded_add(left.atoms, right.atoms, atom_cap)
    numerator_bits = _bounded_add(
        left.numerator_bits,
        right.numerator_bits,
        budget.max_coefficient_bits,
    )
    denominator_bits = _bounded_add(
        left.denominator_bits,
        right.denominator_bits,
        budget.max_coefficient_bits,
    )
    if any(
        value is None
        for value in (terms, atoms, numerator_bits, denominator_bits)
    ):
        return False
    # If every raw product row collided, exact rational collection is bounded
    # by one product denominator per row plus one finite carry per row.  This
    # is intentionally conservative and is evaluated before arithmetic.
    carry = _bounded_multiply(
        terms,
        max(terms.bit_length(), 1),
        budget.max_coefficient_bits,
    )
    doubled_denominator = _bounded_multiply(
        2,
        denominator_bits,
        budget.max_coefficient_bits,
    )
    if carry is None or doubled_denominator is None:
        return False
    coefficient_bound = _bounded_add(
        numerator_bits,
        doubled_denominator,
        budget.max_coefficient_bits,
    )
    if coefficient_bound is None:
        return False
    coefficient_bound = _bounded_add(
        coefficient_bound,
        carry,
        budget.max_coefficient_bits,
    )
    return coefficient_bound is not None


def _coalesce_plan(
    left: RationalBlock,
    right: RationalBlock,
    budget: RationalIRBudget,
) -> _CoalescePlan | None:
    """Return a deterministic local LCM plan only when raw bounds fit."""

    factors: dict[
        bytes,
        tuple[SparseExpression, int, int],
    ] = {}
    for side, block in enumerate((left, right)):
        for factor in block.denominator:
            previous = factors.get(factor.digest)
            if previous is None:
                exponents = [0, 0]
                exponents[side] = factor.exponent
                factors[factor.digest] = (
                    factor.polynomial,
                    exponents[0],
                    exponents[1],
                )
                continue
            polynomial, left_exponent, right_exponent = previous
            if polynomial != factor.polynomial:
                raise RuntimeError(
                    "SHA-256 collision between denominator factor polynomials"
                )
            if side == 0:
                left_exponent = factor.exponent
            else:
                right_exponent = factor.exponent
            factors[factor.digest] = (
                polynomial,
                left_exponent,
                right_exponent,
            )

    ordered = sorted(
        factors.values(),
        key=lambda item: item[0].canonical_bytes,
    )
    if len(ordered) > budget.max_factors_per_block:
        return None
    denominator = []
    left_missing = []
    right_missing = []
    total_exponent = 0
    for polynomial, left_exponent, right_exponent in ordered:
        exponent = max(left_exponent, right_exponent)
        if exponent > budget.max_factor_exponent:
            return None
        total_exponent += exponent
        if total_exponent > budget.max_total_factor_exponent:
            return None
        denominator.append(DenominatorFactor(polynomial, exponent))
        if exponent > left_exponent:
            left_missing.append(
                DenominatorFactor(polynomial, exponent - left_exponent)
            )
        if exponent > right_exponent:
            right_missing.append(
                DenominatorFactor(polynomial, exponent - right_exponent)
            )

    frozen_left_missing = tuple(left_missing)
    frozen_right_missing = tuple(right_missing)
    left_profile = _scaled_coalesce_profile(
        left.numerator,
        frozen_left_missing,
        budget,
    )
    right_profile = _scaled_coalesce_profile(
        right.numerator,
        frozen_right_missing,
        budget,
    )
    if (
        left_profile is None
        or right_profile is None
        or not _coalesce_sum_profile_fits(left_profile, right_profile, budget)
    ):
        return None
    return _CoalescePlan(
        tuple(denominator),
        frozen_left_missing,
        frozen_right_missing,
    )


def _multiply_missing_factors(
    numerator: SparseExpression,
    missing: Tuple[DenominatorFactor, ...],
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    result = numerator
    for factor in missing:
        powered = _power_laurent(
            factor.polynomial,
            factor.exponent,
            budget,
            where,
        )
        result = _multiply_laurent(result, powered, budget, where)
    return result


def _coalesce_blocks(
    left: RationalBlock,
    right: RationalBlock,
    plan: _CoalescePlan,
    budget: RationalIRBudget,
) -> RationalBlock:
    left_numerator = _multiply_missing_factors(
        left.numerator,
        plan.left_missing,
        budget,
        "left local-LCM numerator",
    )
    right_numerator = _multiply_missing_factors(
        right.numerator,
        plan.right_missing,
        budget,
        "right local-LCM numerator",
    )
    numerator = _add_laurent(
        left_numerator,
        right_numerator,
        budget,
        "local-LCM numerator sum",
    )
    return RationalBlock(numerator, plan.denominator, budget=budget)


def _coalesce_successor(
    state: RationalExpression,
    left: RationalBlock,
    right: RationalBlock,
    plan: _CoalescePlan,
    budget: RationalIRBudget,
) -> RationalExpression:
    'Materialize the complete exact child, including fixed-point merging.'

    updated = _coalesce_blocks(left, right, plan, budget)
    selected_digests = {left.digest, right.digest}
    replacement_blocks = [
        block for block in state.blocks if block.digest not in selected_digests
    ]
    if not updated.numerator.is_zero:
        replacement_blocks.append(updated)
    return RationalExpression(
        replacement_blocks,
        context=state.context,
        budget=budget,
    )


class RationalRewriteEngine:
    'SparseMCTS-compatible exact environment over rational block sums.'

    _IMMUTABLE_CONFIGURATION_FIELDS = frozenset(
        {
            "max_steps",
            "rules",
            "ruleset_version",
            "include_whole_actions",
            "rewrite_denominators",
            "coalesce_blocks",
            "terminal_mode",
            "budget",
            "step_penalty",
            "improvement_scale",
            "success_bonus",
            "failure_penalty",
        }
    )

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._IMMUTABLE_CONFIGURATION_FIELDS and hasattr(self, name):
            raise AttributeError(
                f"RationalRewriteEngine configuration {name!r} is immutable"
            )
        object.__setattr__(self, name, value)

    def __init__(
        self,
        *,
        max_steps: int = 128,
        rules: Sequence[str] = CORE_RULES,
        include_whole_actions: bool = False,
        rewrite_denominators: bool = False,
        coalesce_blocks: bool = False,
        terminal_mode: RationalTerminalMode = "block_local",
        budget: RationalIRBudget | None = None,
        step_penalty: float = 0.005,
        improvement_scale: float = 0.25,
        success_bonus: float = 0.75,
        failure_penalty: float = 0.20,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        frozen_rules = tuple(rules)
        if (
            not frozen_rules
            or len(set(frozen_rules)) != len(frozen_rules)
            or not set(frozen_rules).issubset(CORE_RULES)
        ):
            raise ValueError("rules must be an ordered unique subset of CORE_RULES")
        if not isinstance(include_whole_actions, bool):
            raise TypeError("include_whole_actions must be boolean")
        if not isinstance(rewrite_denominators, bool):
            raise TypeError("rewrite_denominators must be boolean")
        if not isinstance(coalesce_blocks, bool):
            raise TypeError("coalesce_blocks must be boolean")
        if terminal_mode not in {
            "block_local",
            "single_block",
            "laurent_monomial",
        }:
            raise ValueError(
                "terminal_mode must be 'block_local', 'single_block', "
                "or 'laurent_monomial'"
            )
        numeric_configuration = {
            "step_penalty": step_penalty,
            "improvement_scale": improvement_scale,
            "success_bonus": success_bonus,
            "failure_penalty": failure_penalty,
        }
        for name, value in numeric_configuration.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite real number")
        active_budget = budget if budget is not None else RationalIRBudget()
        if not isinstance(active_budget, RationalIRBudget):
            raise TypeError("budget must be a RationalIRBudget")
        self.max_steps = max_steps
        self.rules = frozen_rules
        self.include_whole_actions = include_whole_actions
        self.rewrite_denominators = rewrite_denominators
        self.coalesce_blocks = coalesce_blocks
        self.terminal_mode = terminal_mode
        self.budget = active_budget
        self.step_penalty = float(step_penalty)
        self.improvement_scale = float(improvement_scale)
        self.success_bonus = float(success_bonus)
        self.failure_penalty = float(failure_penalty)
        # Complete-domain batch execution is intentionally available only to
        # ephemeral capabilities issued by this exact environment instance.
        # It is not configuration and therefore is not part of ruleset_version.
        self._candidate_domain_owner = object()
        self._issued_candidate_domains: weakref.WeakKeyDictionary[
            _AuthenticatedRationalCandidateDomain,
            _IssuedRationalCandidateDomainSeal,
        ] = weakref.WeakKeyDictionary()
        configuration_record = {
            "schema": "spinor-factorized-rational-environment-v3",
            "rational_ir": RATIONAL_IR_VERSION,
            "canonicalization": RATIONAL_CANONICALIZATION_VERSION,
            "action": RATIONAL_ACTION_VERSION,
            "base_ruleset": RATIONAL_RULESET_VERSION,
            "rules": list(frozen_rules),
            "include_whole_actions": include_whole_actions,
            "rewrite_denominators": rewrite_denominators,
            "coalesce_blocks": coalesce_blocks,
            "terminal_mode": terminal_mode,
            "max_steps": max_steps,
            "budget": active_budget.record,
            "rewards_hex": {
                name: float(value).hex()
                for name, value in numeric_configuration.items()
            },
        }
        self.ruleset_version = (
            RATIONAL_RULESET_VERSION
            + ":environment-sha256:"
            + sha256(_canonical_bytes(configuration_record)).hexdigest()
        )

    def snapshot_state(self, state: RationalExpression) -> RationalExpression:
        "Rebuild detached state and reject stale nested or derived caches."

        return _snapshot_rational_expression(state, budget=self.budget)

    def prepare_for_search(self, state: RationalExpression) -> RationalExpression:
        _validate_rational_state_budget(state, self.budget, "search root")
        return state

    def is_solved(self, state: RationalExpression) -> bool:
        _validate_rational_state_budget(state, self.budget, "solved-state")
        if state.is_zero:
            return True
        local_monomials = all(
            _gaussian_laurent_term_count(block.numerator) <= 1
            for block in state.blocks
        )
        if self.terminal_mode == "block_local":
            return local_monomials
        if state.block_count != 1 or not local_monomials:
            return False
        if self.terminal_mode == "single_block":
            return True
        return not state.blocks[0].denominator

    def node_key(self, state: RationalExpression, remaining_steps: int) -> NodeKey:
        _validate_rational_state_budget(state, self.budget, "node-key state")
        return NodeKey(state.digest, remaining_steps, self.ruleset_version)

    def state_key(self, state: RationalExpression, remaining_steps: int) -> NodeKey:
        return self.node_key(state, remaining_steps)

    def candidates(self, state: RationalExpression) -> RationalCandidateSet:
        _validate_rational_state_budget(state, self.budget, "candidate state")
        if self.is_solved(state):
            return RationalCandidateSet(())
        actions = []
        for block in state.blocks:
            block_digest = block.denominator_digest
            numerator_term_budget_profile = CoreTermActionBudgetProfile(
                block.numerator,
                self.budget,
                replacement_term_count=_core_replacement_term_count,
            )
            numerator_generic_budget_profile = None
            for action in iter_core_actions(
                block.numerator,
                rules=self.rules,
                include_whole=self.include_whole_actions,
            ):
                if action.scope == "term":
                    fits_budget = numerator_term_budget_profile.fits(action)
                else:
                    if numerator_generic_budget_profile is None:
                        numerator_generic_budget_profile = _CoreActionBudgetProfile(
                            block.numerator
                        )
                    fits_budget = numerator_generic_budget_profile.fits(
                        action,
                        self.budget,
                    )
                if not fits_budget:
                    continue
                actions.append(
                    RationalActionRef(
                        block_digest,
                        "numerator",
                        block.numerator.digest,
                        action,
                    )
                )
                if len(actions) > self.budget.max_candidate_actions:
                    raise RationalBudgetExceeded("rational candidate cap exceeded")
            if self.rewrite_denominators:
                for factor in block.denominator:
                    denominator_budget_profile = _CoreActionBudgetProfile(
                        factor.polynomial
                    )
                    for action in iter_core_actions(
                        factor.polynomial,
                        rules=self.rules,
                        include_whole=self.include_whole_actions,
                    ):
                        # Denominator rewrites are an opt-in development path.
                        # Unlike numerator descriptors, they need this eager
                        # exact guard: a structurally nonzero formal factor can
                        # be an identity-zero polynomial in the spinor
                        # quotient, and exposing its zero-producing rewrite as
                        # legal would make MCTS materialization raise.
                        if not denominator_budget_profile.fits(action, self.budget):
                            continue
                        if apply_action(factor.polynomial, action).is_zero:
                            continue
                        actions.append(
                            RationalActionRef(
                                block_digest,
                                "denominator",
                                factor.polynomial.digest,
                                action,
                                factor.digest,
                            )
                        )
                        if len(actions) > self.budget.max_candidate_actions:
                            raise RationalBudgetExceeded(
                                "rational candidate cap exceeded"
                            )
        if self.coalesce_blocks and state.block_count >= 2:
            pair_count = state.block_count * (state.block_count - 1) // 2
            if pair_count > self.budget.max_coalesce_pairs:
                raise RationalBudgetExceeded(
                    "rational coalesce pair cap exceeded"
                )
            for left, right in combinations(state.blocks, 2):
                plan = _coalesce_plan(left, right, self.budget)
                if plan is None:
                    continue
                actions.append(
                    RationalCoalesceActionRef((left.digest, right.digest))
                )
                if len(actions) > self.budget.max_candidate_actions:
                    raise RationalBudgetExceeded(
                        "rational candidate cap exceeded"
                    )
        fingerprints = tuple(action.fingerprint for action in actions)
        if len(fingerprints) != len(set(fingerprints)):
            raise RuntimeError("duplicate rational action fingerprint generated")
        return RationalCandidateSet(tuple(actions))

    def authenticate_complete_candidate_domain(
        self,
        state: RationalExpression,
    ) -> _AuthenticatedRationalCandidateDomain:
        'Freshly enumerate and bind the complete ordered action domain once.'

        if not isinstance(state, RationalExpression):
            raise TypeError("state must be a RationalExpression")
        _validate_rational_state_budget(
            state,
            self.budget,
            "candidate-domain authentication state",
        )
        actions = tuple(self.candidates(state).actions)
        domain = _AuthenticatedRationalCandidateDomain(
            _AUTHENTICATED_CANDIDATE_DOMAIN_CONSTRUCTION_KEY,
            owner=self._candidate_domain_owner,
            state=state,
            ruleset_version=self.ruleset_version,
            actions=actions,
        )
        self._issued_candidate_domains[domain] = _IssuedRationalCandidateDomainSeal(
            state.digest,
            state.canonical_bytes,
            self.ruleset_version,
            domain.actions,
            domain.domain_digest,
        )
        return domain

    def _validate_authenticated_candidate_domain(
        self,
        state: RationalExpression,
        domain: object,
    ) -> _IssuedRationalCandidateDomainSeal:
        """Validate the whole token before the first resolved transition."""

        if type(domain) is not _AuthenticatedRationalCandidateDomain:
            raise TypeError(
                "domain must be an authenticated complete candidate-domain token"
            )
        authenticated = domain
        seal = self._issued_candidate_domains.get(authenticated)
        if seal is None:
            raise ValueError(
                "authenticated candidate domain was not issued by this environment"
            )
        if authenticated._owner is not self._candidate_domain_owner:
            raise ValueError(
                "authenticated candidate domain belongs to another environment"
            )
        if (
            authenticated._ruleset_version != self.ruleset_version
            or authenticated._ruleset_version != seal.ruleset_version
        ):
            raise ValueError("authenticated candidate domain ruleset is stale")
        if (
            authenticated._state_digest != seal.state_digest
            or authenticated._state_canonical_bytes != seal.state_canonical_bytes
            or seal.state_digest != state.digest
            or seal.state_canonical_bytes != state.canonical_bytes
        ):
            raise ValueError("authenticated candidate domain state is stale")
        if len(seal.actions) > self.budget.max_candidate_actions:
            raise RationalBudgetExceeded(
                "authenticated rational candidate domain exceeds candidate cap"
            )
        # The environment-side seal, rather than caller-visible token fields,
        # is authoritative.  Recompute canonical records before any action so
        # changing both token actions and its digest cannot manufacture a new
        # complete domain.  This is a capability integrity boundary, not a
        # security sandbox against arbitrary code which mutates private server
        # registry state in the same process.
        if any(
            not isinstance(action, (RationalActionRef, RationalCoalesceActionRef))
            for action in authenticated._actions
        ):
            raise ValueError("authenticated candidate domain differs from its seal")
        if (
            authenticated._actions is not seal.actions
            or authenticated._domain_digest != seal.domain_digest
            or _candidate_domain_digest(seal.actions) != seal.domain_digest
        ):
            raise ValueError("authenticated candidate domain differs from its seal")
        fingerprints = tuple(
            action.fingerprint for action in seal.actions
        )
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("authenticated candidate domain repeats actions")
        return seal

    def authenticated_candidate_domain_actions(
        self,
        state: RationalExpression,
        domain: object,
    ) -> Tuple[RationalSearchAction, ...]:
        """Return the complete tuple only after validating its opaque token."""

        if not isinstance(state, RationalExpression):
            raise TypeError("state must be a RationalExpression")
        _validate_rational_state_budget(
            state,
            self.budget,
            "authenticated candidate-domain inspection state",
        )
        return self._validate_authenticated_candidate_domain(
            state,
            domain,
        ).actions

    def iter_authenticated_candidate_domain_transitions(
        self,
        state: RationalExpression,
        domain: object,
        *,
        step: int = 0,
    ) -> Iterator[RationalTransition]:
        'Stream resolved successors after one complete-domain validation.'

        if not isinstance(state, RationalExpression):
            raise TypeError("state must be a RationalExpression")
        if not 0 <= step < self.max_steps:
            raise ValueError("invalid episode step")
        _validate_rational_state_budget(
            state,
            self.budget,
            "authenticated candidate-domain transition state",
        )
        actions = self._validate_authenticated_candidate_domain(
            state,
            domain,
        ).actions
        return (
            self._transition_resolved(state, action, step=step)
            for action in actions
        )

    def transition(
        self,
        state: RationalExpression,
        action: RationalSearchAction,
        *,
        step: int = 0,
    ) -> RationalTransition:
        if not isinstance(state, RationalExpression):
            raise TypeError("state must be a RationalExpression")
        if not isinstance(action, (RationalActionRef, RationalCoalesceActionRef)):
            raise TypeError("action must be a rational search action")
        if not 0 <= step < self.max_steps:
            raise ValueError("invalid episode step")
        _validate_rational_state_budget(state, self.budget, "transition state")
        # Re-resolve from the current dynamic vocabulary, rather than merely
        # trusting source digests.  This binds replay to rules, whole-action
        # scope and the denominator-rewrite policy as well as to state bytes.
        legal_matches = [
            candidate
            for candidate in self.candidates(state)
            if candidate.fingerprint == action.fingerprint
            and candidate.record == action.record
        ]
        if len(legal_matches) != 1:
            raise ValueError("rational action is not legal in this environment")
        action = legal_matches[0]
        return self._transition_resolved(state, action, step=step)

    def _transition_resolved(
        self,
        state: RationalExpression,
        action: RationalSearchAction,
        *,
        step: int,
    ) -> RationalTransition:
        """Execute one action already resolved in this exact fresh domain."""

        if isinstance(action, RationalCoalesceActionRef):
            selected_blocks = tuple(
                block for block in state.blocks if block.digest in action.block_digests
            )
            if (
                len(selected_blocks) != 2
                or tuple(sorted(block.digest for block in selected_blocks))
                != action.block_digests
            ):
                raise ValueError("rational coalesce action blocks are stale or ambiguous")
            plan = _coalesce_plan(
                selected_blocks[0],
                selected_blocks[1],
                self.budget,
            )
            if plan is None:
                raise RationalBudgetExceeded(
                    "rational coalesce action exceeds pre-execution budget"
                )
            next_state = _coalesce_successor(
                state,
                selected_blocks[0],
                selected_blocks[1],
                plan,
                self.budget,
            )
        else:
            matches = [
                block
                for block in state.blocks
                if block.denominator_digest == action.block_denominator_digest
            ]
            if len(matches) != 1:
                raise ValueError("rational action block is stale or ambiguous")
            selected = matches[0]
            replacement_blocks = [
                block for block in state.blocks if block is not selected
            ]

            if action.target == "numerator":
                if selected.numerator.digest != action.source_component_digest:
                    raise ValueError("rational numerator action source is stale")
                if not _CoreActionBudgetProfile(selected.numerator).fits(
                    action.core_action,
                    self.budget,
                ):
                    raise RationalBudgetExceeded(
                        "rational numerator action exceeds pre-execution budget"
                    )
                numerator = apply_action(selected.numerator, action.core_action)
                updated = RationalBlock(
                    numerator,
                    selected.denominator,
                    budget=self.budget,
                )
            else:
                factor_matches = [
                    factor
                    for factor in selected.denominator
                    if factor.digest == action.denominator_factor_digest
                ]
                if len(factor_matches) != 1:
                    raise ValueError(
                        "rational denominator action is stale or ambiguous"
                    )
                chosen_factor = factor_matches[0]
                if chosen_factor.polynomial.digest != action.source_component_digest:
                    raise ValueError("rational denominator action source is stale")
                if not _CoreActionBudgetProfile(chosen_factor.polynomial).fits(
                    action.core_action,
                    self.budget,
                ):
                    raise RationalBudgetExceeded(
                        "rational denominator action exceeds pre-execution budget"
                    )
                polynomial = apply_action(
                    chosen_factor.polynomial,
                    action.core_action,
                )
                if polynomial.is_zero:
                    raise ZeroDivisionError(
                        "exact rewrite exposed a zero denominator polynomial"
                    )
                factors = tuple(
                    DenominatorFactor(polynomial, factor.exponent)
                    if factor is chosen_factor
                    else factor
                    for factor in selected.denominator
                )
                updated = RationalBlock(
                    selected.numerator,
                    factors,
                    budget=self.budget,
                )
            if not updated.numerator.is_zero:
                replacement_blocks.append(updated)
            next_state = RationalExpression(
                replacement_blocks,
                context=state.context,
                budget=self.budget,
            )

        old_cost = RationalComplexity.of(state).scalar
        new_cost = RationalComplexity.of(next_state).scalar
        relative_improvement = (old_cost - new_cost) / max(old_cost, 1.0)
        dense = self.improvement_scale * tanh(relative_improvement) - self.step_penalty
        success = self.is_solved(next_state)
        truncated = step + 1 >= self.max_steps and not success
        reward = (
            dense
            + (self.success_bonus if success else 0.0)
            - (self.failure_penalty if truncated else 0.0)
        )
        return RationalTransition(
            next_state,
            float(reward),
            success or truncated,
            success,
            truncated,
        )
