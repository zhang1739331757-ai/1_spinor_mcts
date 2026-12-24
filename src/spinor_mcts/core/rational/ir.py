'Exact factorized rational block sums with the frozen v1/v2 canonical format.'
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from hashlib import sha256
from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import Atom
from spinor_mcts.core.ir import I
from spinor_mcts.core.ir import ImaginaryUnit
from spinor_mcts.core.ir import KinematicContext
from spinor_mcts.core.ir import LaurentMonomial
from spinor_mcts.core.ir import SparseExpression
from spinor_mcts.core.ir import atom_sort_key
from spinor_mcts.core.snapshots import snapshot_sparse_expression
from spinor_mcts.runtime.rational_work_observer import count_rational_work
from typing import Iterable
from typing import Mapping
from typing import Tuple
import json
import math


RATIONAL_IR_VERSION = "spinor-factorized-rational-block-sum-v1"


RATIONAL_CANONICALIZATION_VERSION = "spinor-factorized-rational-c14n-v2"


POLYNOMIAL_FACTOR_VERSION = "spinor-rational-polynomial-factor-v1"


RATIONAL_OPTIMIZATION_VERSION = "rational-single-pass-incremental-division-v1"
_rational_optimization = ContextVar("spinor_rational_optimization_v1", default=None)


@contextmanager
def use_rational_optimization_v1(*, single_pass=True, incremental_division=True):
    'Opt into exact implementation reuse without changing canonical formats.'
    if type(single_pass) is not bool or type(incremental_division) is not bool:
        raise TypeError("rational optimization switches must be booleans")
    token = _rational_optimization.set((single_pass, incremental_division))
    try:
        yield RATIONAL_OPTIMIZATION_VERSION
    finally:
        _rational_optimization.reset(token)


RATIONAL_BATCH_MERGE_VERSION = "rational-bounded-batch-merge-v1"
_rational_batch_merge = ContextVar("spinor_rational_batch_merge_v1", default=False)


@contextmanager
def use_rational_batch_merge_v1():
    'Explicit bounded batch construction; default wire/runtime stay unchanged.'
    token = _rational_batch_merge.set(True)
    try:
        yield RATIONAL_BATCH_MERGE_VERSION
    finally:
        _rational_batch_merge.reset(token)


def rational_single_pass_enabled():
    options = _rational_optimization.get()
    return options is not None and options[0]


class RationalBudgetExceeded(ValueError):
    """A conservative preflight or an exact result crossed an explicit cap."""


class RationalCanonicalInputError(ValueError):
    """External rational JSON is malformed, ambiguous, or non-canonical."""


class UnsupportedRationalizationError(ValueError):
    """A typed multi-term denominator is outside the conservative v1 bridge."""


@dataclass(frozen=True)
class RationalIRBudget:
    """Independent structural, arithmetic, candidate, and parser caps."""

    max_source_terms: int = 16_384
    max_source_power_entries: int = 2_000_000
    max_blocks: int = 16_384
    max_block_products: int = 1_000_000
    max_factors_per_block: int = 256
    max_factor_exponent: int = 256
    max_total_factor_exponent: int = 4_096
    max_polynomial_power: int = 256
    max_polynomial_terms: int = 65_536
    max_polynomial_atoms: int = 4_000_000
    max_coefficient_bits: int = 4_000_000
    max_product_term_bound: int = 2_000_000
    max_product_atom_bound: int = 16_000_000
    max_division_steps: int = 1_000_000
    max_canonicalization_rounds: int = 1_024
    max_coalesce_pairs: int = 100_000
    max_candidate_actions: int = 1_000_000
    max_json_bytes: int = 16 * 1024 * 1024
    max_json_depth: int = 64
    max_json_structural_tokens: int = 2_000_000
    max_integer_bits: int = 4_096
    max_particles: int = 256
    max_atom_exponent: int = 256

    def __post_init__(self) -> None:
        for name, value in self.record.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def record(self) -> dict[str, int]:
        return {
            name: getattr(self, name)
            for name in (
                "max_source_terms",
                "max_source_power_entries",
                "max_blocks",
                "max_block_products",
                "max_factors_per_block",
                "max_factor_exponent",
                "max_total_factor_exponent",
                "max_polynomial_power",
                "max_polynomial_terms",
                "max_polynomial_atoms",
                "max_coefficient_bits",
                "max_product_term_bound",
                "max_product_atom_bound",
                "max_division_steps",
                "max_canonicalization_rounds",
                "max_coalesce_pairs",
                "max_candidate_actions",
                "max_json_bytes",
                "max_json_depth",
                "max_json_structural_tokens",
                "max_integer_bits",
                "max_particles",
                "max_atom_exponent",
            )
        }


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sparse_record(expression: SparseExpression) -> dict[str, object]:
    value = json.loads(expression.canonical_bytes)
    if not isinstance(value, dict):
        raise AssertionError("SparseExpression canonical record must be an object")
    return value


def _validate_context_contract(context: KinematicContext, where: str) -> None:
    'Reject the loose bool/float equality seam in the frozen typed core.'

    if not isinstance(context, KinematicContext):
        raise TypeError(f"{where} context must be a KinematicContext")
    if type(context.n_particles) is not int:
        raise TypeError(f"{where} n_particles must be an integer, not bool/float")
    if type(context.massless) is not bool:
        raise TypeError(f"{where} massless must be boolean")
    if type(context.total_momentum_zero) is not bool:
        raise TypeError(f"{where} total_momentum_zero must be boolean")
    if type(context.dimension) is not int:
        raise TypeError(f"{where} dimension must be an integer, not bool/float")
    if type(context.metric) is not str:
        raise TypeError(f"{where} metric must be a string")
    if type(context.epsilon0123) is not int:
        raise TypeError(f"{where} epsilon0123 must be an integer, not bool/float")


def _expression_atom_count(expression: SparseExpression) -> int:
    return sum(
        abs(exponent)
        for term in expression.terms
        for _atom, exponent in term.powers
    )


def _polynomial_coefficient_bits(expression: SparseExpression) -> int:
    return sum(
        term.coefficient.numerator.bit_length()
        + term.coefficient.denominator.bit_length()
        for term in expression.terms
    )


def _gaussian_laurent_term_count(expression: SparseExpression) -> int:
    """Count Laurent monomials over Q(i), not real/I carrier rows."""

    return len(
        {
            tuple(
                (atom, exponent)
                for atom, exponent in term.powers
                if not isinstance(atom, ImaginaryUnit)
            )
            for term in expression.terms
        }
    )


def _validate_laurent_numerator(
    expression: SparseExpression,
    budget: RationalIRBudget,
    where: str,
    *,
    nonzero: bool = False,
) -> None:
    if not isinstance(expression, SparseExpression):
        raise TypeError(f"{where} must be a SparseExpression")
    _validate_context_contract(expression.context, where)
    if nonzero and expression.is_zero:
        raise ZeroDivisionError(f"{where} must be a nonzero polynomial")
    if not expression.is_bracket_only:
        raise ValueError(f"{where} must be a bracket Laurent expression over Q(I)")
    for term in expression.terms:
        for atom, exponent in term.powers:
            count_rational_work('validate')
            if not isinstance(atom, (Bracket, ImaginaryUnit)):
                raise ValueError(f"{where} contains a non-Laurent atom")
            if isinstance(atom, Bracket) and (
                type(atom.i) is not int
                or type(atom.j) is not int
                or not 1 <= atom.i < atom.j <= expression.context.n_particles
            ):
                raise TypeError(
                    f"{where} bracket labels must be strict in-range integers"
                )
            if abs(exponent) > budget.max_atom_exponent:
                raise RationalBudgetExceeded(
                    f"{where} absolute atom exponent exceeds max_atom_exponent"
                )
    if expression.term_count > budget.max_polynomial_terms:
        raise RationalBudgetExceeded(
            f"{where} exceeds max_polynomial_terms"
        )
    if _expression_atom_count(expression) > budget.max_polynomial_atoms:
        raise RationalBudgetExceeded(
            f"{where} exceeds max_polynomial_atoms"
        )
    if _polynomial_coefficient_bits(expression) > budget.max_coefficient_bits:
        raise RationalBudgetExceeded(
            f"{where} exceeds max_coefficient_bits"
        )


def _validate_denominator_polynomial(
    expression: SparseExpression,
    budget: RationalIRBudget,
    where: str,
    *,
    nonzero: bool = True,
) -> None:
    _validate_laurent_numerator(
        expression,
        budget,
        where,
        nonzero=nonzero,
    )
    if any(
        exponent < 0
        for term in expression.terms
        for _atom, exponent in term.powers
    ):
        raise ValueError(f"{where} is not a polynomial after GCF extraction")


def _add_laurent(
    left: SparseExpression,
    right: SparseExpression,
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    if left.context != right.context:
        raise ValueError("cannot add polynomials with different contexts")
    term_bound = left.term_count + right.term_count
    if term_bound > min(
        budget.max_product_term_bound,
        budget.max_polynomial_terms,
    ):
        raise RationalBudgetExceeded(f"{where} addition term bound exceeded")
    atom_bound = _expression_atom_count(left) + _expression_atom_count(right)
    if atom_bound > min(
        budget.max_product_atom_bound,
        budget.max_polynomial_atoms,
    ):
        raise RationalBudgetExceeded(f"{where} addition atom bound exceeded")
    count_rational_work('laurent_add', term_bound + atom_bound)
    result = left.add(right)
    _validate_laurent_numerator(result, budget, where)
    return result


def _batch_sum_checked_laurent(expressions, budget):
    'Sum same-construction authenticated block numerators in one native IR.'
    if not expressions:
        raise ValueError("empty checked numerator group")
    context = expressions[0].context
    if any(value.context != context for value in expressions):
        raise ValueError("batch numerator contexts differ")
    if sum(value.term_count for value in expressions) > min(
            budget.max_product_term_bound, budget.max_polynomial_terms):
        raise RationalBudgetExceeded("batch merge source term bound exceeded")
    if sum(_expression_atom_count(value) for value in expressions) > min(
            budget.max_product_atom_bound, budget.max_polynomial_atoms):
        raise RationalBudgetExceeded("batch merge source atom bound exceeded")
    combined = {}
    coefficient_bits = 0
    for value in expressions:
        for term in value.terms:
            count_rational_work('laurent_add', 1 + len(term.powers))
            previous = combined.get(term.powers)
            if previous is not None:
                coefficient_bits -= previous.numerator.bit_length() + previous.denominator.bit_length()
            coefficient = (previous or Fraction(0)) + term.coefficient
            if coefficient:
                combined[term.powers] = coefficient
                coefficient_bits += coefficient.numerator.bit_length() + coefficient.denominator.bit_length()
            else:
                combined.pop(term.powers, None)
            if coefficient_bits > budget.max_coefficient_bits:
                raise RationalBudgetExceeded("batch merge coefficient prefix bound exceeded")
    result = SparseExpression(
        (LaurentMonomial(coefficient, powers) for powers, coefficient in combined.items()),
        context=context,
    )
    _validate_laurent_numerator(result, budget, "batch equal-denominator merge")
    return result


def _multiply_laurent(
    left: SparseExpression,
    right: SparseExpression,
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    if left.context != right.context:
        raise ValueError("cannot multiply polynomials with different contexts")
    term_bound = left.term_count * right.term_count
    if term_bound > min(
        budget.max_product_term_bound,
        budget.max_polynomial_terms,
    ):
        raise RationalBudgetExceeded(f"{where} product term bound exceeded")
    atom_bound = (
        right.term_count * _expression_atom_count(left)
        + left.term_count * _expression_atom_count(right)
    )
    if atom_bound > min(
        budget.max_product_atom_bound,
        budget.max_polynomial_atoms,
    ):
        raise RationalBudgetExceeded(f"{where} product atom bound exceeded")
    count_rational_work('laurent_product', term_bound + atom_bound)
    result = left.multiply(right)
    _validate_laurent_numerator(result, budget, where)
    return result


def _power_laurent(
    expression: SparseExpression,
    exponent: int,
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    if (
        isinstance(exponent, bool)
        or not isinstance(exponent, int)
        or not 0 <= exponent <= budget.max_polynomial_power
    ):
        raise RationalBudgetExceeded(
            f"{where} exponent lies outside max_polynomial_power"
        )
    result = SparseExpression.one(expression.context)
    base = expression
    power = exponent
    while power:
        if power & 1:
            result = _multiply_laurent(result, base, budget, where)
        power //= 2
        if power:
            base = _multiply_laurent(base, base, budget, where)
    return result


def _scale_laurent(
    expression: SparseExpression,
    coefficient: Fraction,
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    # Canonical monic factors often request multiplication by exactly one.
    # Reuse the checked polynomial within the existing single-pass scope;
    # validate even this identity operation under the caller's current budget.
    # Do not use equality alone: bool/float scalars must not enter this path.
    if (rational_single_pass_enabled() and type(coefficient) is Fraction
            and coefficient == Fraction(1)):
        _validate_laurent_numerator(expression, budget, where)
        return expression
    count_rational_work('laurent_scale', expression.term_count)
    result = expression.scale(coefficient)
    _validate_laurent_numerator(result, budget, where)
    return result


def _leading_gaussian_coefficient(
    expression: SparseExpression,
) -> tuple[Fraction, Fraction]:
    "Return the first bracket monomial's exact ``real + imag*I`` scalar."

    grouped: dict[
        tuple[tuple[Atom, int], ...],
        tuple[Fraction, Fraction],
    ] = {}
    for term in expression.terms:
        count_rational_work('gaussian_map', 1 + len(term.powers))
        bracket_powers = tuple(
            (atom, exponent)
            for atom, exponent in term.powers
            if not isinstance(atom, ImaginaryUnit)
        )
        real, imag = grouped.get(
            bracket_powers,
            (Fraction(0), Fraction(0)),
        )
        is_imaginary = any(
            isinstance(atom, ImaginaryUnit)
            for atom, _exponent in term.powers
        )
        grouped[bracket_powers] = (
            real if is_imaginary else real + term.coefficient,
            imag + term.coefficient if is_imaginary else imag,
        )
    if not grouped:
        raise ZeroDivisionError("zero polynomial has no leading coefficient")

    def order_key(powers: tuple[tuple[Atom, int], ...]) -> str:
        return json.dumps(
            LaurentMonomial(Fraction(1), powers).powers_record,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    leading = grouped[min(grouped, key=order_key)]
    if leading == (Fraction(0), Fraction(0)):
        raise AssertionError("canonical sparse polynomial has a zero leading scalar")
    return leading


def _inverse_gaussian(
    scalar: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction]:
    count_rational_work('gaussian_inverse')
    real, imag = scalar
    norm = real * real + imag * imag
    if not norm:
        raise ZeroDivisionError("cannot invert the zero Gaussian rational")
    return real / norm, -imag / norm


def _multiply_gaussian(
    left: tuple[Fraction, Fraction],
    right: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction]:
    count_rational_work('gaussian_product')
    a, b = left
    c, d = right
    return a * c - b * d, a * d + b * c


def _power_gaussian(
    scalar: tuple[Fraction, Fraction],
    exponent: int,
) -> tuple[Fraction, Fraction]:
    result = (Fraction(1), Fraction(0))
    base = scalar
    power = exponent
    while power:
        if power & 1:
            result = _multiply_gaussian(result, base)
        power //= 2
        if power:
            base = _multiply_gaussian(base, base)
    return result


def _gaussian_expression(
    context: KinematicContext,
    scalar: tuple[Fraction, Fraction],
) -> SparseExpression:
    real, imag = scalar
    terms = []
    if real:
        terms.append(LaurentMonomial(real))
    if imag:
        terms.append(LaurentMonomial.from_mapping(imag, {I: 1}))
    return SparseExpression(terms, context=context)


def _gaussian_power_coefficient_bit_bound(
    scalar: tuple[Fraction, Fraction],
    exponent: int,
) -> int:
    'Cheap conservative storage bound for ``scalar**(-exponent)``.'

    real, imag = scalar
    nonzero = tuple(value for value in (real, imag) if value)
    if len(nonzero) == 1:
        value = nonzero[0]
        if abs(value) == 1:
            return 2
        return exponent * (
            abs(value.numerator).bit_length()
            + value.denominator.bit_length()
        )
    input_bits = sum(
        abs(value.numerator).bit_length() + value.denominator.bit_length()
        for value in nonzero
    )
    # Common-denominator formation, a^2+b^2, inversion and repeated Gaussian
    # products are all covered by this deliberately loose linear-in-power
    # bound.  Reduction can only make the stored Fractions smaller.
    inverse_component_bound = 4 * input_bits + 4
    return exponent * (2 * inverse_component_bound + 2)


def _preflight_gaussian_normalization(
    primitive: SparseExpression,
    numerator: SparseExpression,
    leading: tuple[Fraction, Fraction],
    exponent: int,
    budget: RationalIRBudget,
    where: str,
) -> None:
    nonzero_components = tuple(value for value in leading if value)
    gaussian_unit = (
        len(nonzero_components) == 1
        and abs(nonzero_components[0]) == 1
    )

    def scaled_bound(expression: SparseExpression, power: int) -> int:
        current = _polynomial_coefficient_bits(expression)
        if gaussian_unit:
            # Multiplication by +/-1 or +/-I changes only sign/carrier side.
            return current
        scalar_bits = _gaussian_power_coefficient_bit_bound(leading, power)
        carrier_multiplier = 1 if len(nonzero_components) == 1 else 2
        # A two-component Gaussian scalar can split every real/I carrier row
        # in two.  Pairwise collection and Fraction reduction only decrease
        # this deliberately conservative storage bound.
        return (
            carrier_multiplier * current
            + carrier_multiplier
            * expression.term_count
            * (scalar_bits + 1)
        )

    monic_bound = scaled_bound(primitive, 1)
    numerator_bound = scaled_bound(numerator, exponent)
    if max(monic_bound, numerator_bound) > budget.max_coefficient_bits:
        raise RationalBudgetExceeded(
            f"{where} Gaussian scalar normalization exceeds "
            "max_coefficient_bits preflight"
        )


def _scale_gaussian_laurent(
    expression: SparseExpression,
    scalar: tuple[Fraction, Fraction],
    budget: RationalIRBudget,
    where: str,
) -> SparseExpression:
    real, imag = scalar
    if not imag:
        return _scale_laurent(expression, real, budget, where)
    return _multiply_laurent(
        expression,
        _gaussian_expression(expression.context, scalar),
        budget,
        where,
    )


GaussianRational = tuple[Fraction, Fraction]


BracketPowers = tuple[tuple[Bracket, int], ...]


def _gaussian_coefficient_map(
    expression: SparseExpression,
) -> dict[BracketPowers, GaussianRational]:
    """View a bracket Laurent expression as a polynomial over Q(i)."""

    result: dict[BracketPowers, GaussianRational] = {}
    for term in expression.terms:
        count_rational_work('gaussian_map', 1 + len(term.powers))
        powers = tuple(
            (atom, exponent)
            for atom, exponent in term.powers
            if isinstance(atom, Bracket)
        )
        imaginary = any(
            isinstance(atom, ImaginaryUnit)
            for atom, _exponent in term.powers
        )
        real, imag = result.get(powers, (Fraction(0), Fraction(0)))
        coefficient = term.coefficient
        result[powers] = (
            real if imaginary else real + coefficient,
            imag + coefficient if imaginary else imag,
        )
    return {
        powers: coefficient
        for powers, coefficient in result.items()
        if coefficient != (Fraction(0), Fraction(0))
    }


def _gaussian_add(
    left: GaussianRational,
    right: GaussianRational,
) -> GaussianRational:
    count_rational_work('gaussian_add')
    return left[0] + right[0], left[1] + right[1]


def _gaussian_subtract(
    left: GaussianRational,
    right: GaussianRational,
) -> GaussianRational:
    count_rational_work('gaussian_subtract')
    return left[0] - right[0], left[1] - right[1]


def _gaussian_divide(
    left: GaussianRational,
    right: GaussianRational,
) -> GaussianRational:
    return _multiply_gaussian(left, _inverse_gaussian(right))


def _powers_from_mapping(values: Mapping[Bracket, int]) -> BracketPowers:
    return tuple(
        sorted(
            ((atom, exponent) for atom, exponent in values.items() if exponent),
            key=lambda item: atom_sort_key(item[0]),
        )
    )


def _sparse_from_gaussian_map(
    coefficients: Mapping[BracketPowers, GaussianRational],
    context: KinematicContext,
) -> SparseExpression:
    terms = []
    for powers, (real, imag) in coefficients.items():
        count_rational_work('materialize', 1 + len(powers))
        if real:
            terms.append(LaurentMonomial(real, powers))
        if imag:
            terms.append(
                LaurentMonomial(
                    imag,
                    powers + ((I, 1),),
                )
            )
    return SparseExpression(terms, context=context)


def _gaussian_entry_usage(powers, coefficient):
    real, imag = coefficient
    degree = sum(abs(exponent) for exponent in powers)
    raw_terms = atoms = coefficient_bits = 0
    for part, imaginary in ((real, False), (imag, True)):
        if part:
            raw_terms += 1
            atoms += degree + int(imaginary)
            coefficient_bits += abs(part.numerator).bit_length() + part.denominator.bit_length()
    return raw_terms, atoms, coefficient_bits


def _gaussian_work_usage(coefficients):
    totals = [0, 0, 0]
    for powers, coefficient in coefficients.items():
        item = _gaussian_entry_usage(powers, coefficient)
        for index in range(3):
            totals[index] += item[index]
    return totals


def _adjust_gaussian_usage(totals, powers, previous, current):
    old = _gaussian_entry_usage(powers, previous)
    new = _gaussian_entry_usage(powers, current)
    for index in range(3):
        totals[index] += new[index] - old[index]


def _validate_gaussian_usage(usage, budget, where):
    raw_terms, atoms, coefficient_bits = usage
    if raw_terms > budget.max_polynomial_terms:
        raise RationalBudgetExceeded(f"{where} exceeds max_polynomial_terms")
    if atoms > min(budget.max_polynomial_atoms, budget.max_product_atom_bound):
        raise RationalBudgetExceeded(f"{where} exceeds polynomial atom budget")
    if coefficient_bits > budget.max_coefficient_bits:
        raise RationalBudgetExceeded(f"{where} exceeds max_coefficient_bits")


def _validate_gaussian_work_map(
    coefficients: Mapping[tuple[int, ...], GaussianRational],
    budget: RationalIRBudget,
    where: str,
) -> None:
    raw_terms = 0
    atoms = 0
    coefficient_bits = 0
    for powers, (real, imag) in coefficients.items():
        degree = sum(abs(exponent) for exponent in powers)
        for coefficient, imaginary in ((real, False), (imag, True)):
            if not coefficient:
                continue
            raw_terms += 1
            atoms += degree + int(imaginary)
            coefficient_bits += (
                abs(coefficient.numerator).bit_length()
                + coefficient.denominator.bit_length()
            )
    if raw_terms > budget.max_polynomial_terms:
        raise RationalBudgetExceeded(
            f"{where} exceeds max_polynomial_terms"
        )
    if atoms > min(
        budget.max_polynomial_atoms,
        budget.max_product_atom_bound,
    ):
        raise RationalBudgetExceeded(
            f"{where} exceeds polynomial atom budget"
        )
    if coefficient_bits > budget.max_coefficient_bits:
        raise RationalBudgetExceeded(
            f"{where} exceeds max_coefficient_bits"
        )


def _exact_laurent_quotient(
    dividend: SparseExpression,
    divisor: SparseExpression,
    budget: RationalIRBudget,
    *,
    remaining_steps: int,
) -> tuple[SparseExpression | None, int]:
    'Return the exact Q(i) Laurent quotient, or ``None`` when not divisible.'

    if divisor.is_zero:
        raise ZeroDivisionError("cannot divide by the zero polynomial")
    if remaining_steps < 1:
        raise RationalBudgetExceeded("exact division step budget exhausted")
    dividend_map = _gaussian_coefficient_map(dividend)
    divisor_map = _gaussian_coefficient_map(divisor)
    if not dividend_map:
        return SparseExpression.zero(dividend.context), 0
    atoms = tuple(
        sorted(
            {
                atom
                for coefficients in (dividend_map, divisor_map)
                for powers in coefficients
                for atom, _exponent in powers
            },
            key=atom_sort_key,
        )
    )
    atom_indices = {atom: index for index, atom in enumerate(atoms)}

    def vector(powers: BracketPowers) -> tuple[int, ...]:
        result = [0] * len(atoms)
        for atom, exponent in powers:
            result[atom_indices[atom]] = exponent
        return tuple(result)

    raw_dividend = {vector(powers): value for powers, value in dividend_map.items()}
    raw_divisor = {vector(powers): value for powers, value in divisor_map.items()}
    min_dividend = tuple(
        min((powers[index] for powers in raw_dividend), default=0)
        for index in range(len(atoms))
    )
    # Canonical factors are monomial-GCF-free, so each variable has divisor
    # valuation zero.  Laurent divisibility therefore becomes ordinary
    # polynomial divisibility after removing only the dividend's valuations.
    shift = tuple(max(0, -minimum) for minimum in min_dividend)
    working: dict[tuple[int, ...], GaussianRational] = {
        tuple(exponent + delta for exponent, delta in zip(powers, shift)): coefficient
        for powers, coefficient in raw_dividend.items()
    }
    divisor_vectors = dict(raw_divisor)
    quotient: dict[tuple[int, ...], GaussianRational] = {}
    _validate_gaussian_work_map(working, budget, "shifted division dividend")
    _validate_gaussian_work_map(divisor_vectors, budget, "division divisor")

    def order_key(powers: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        return sum(powers), powers

    divisor_lead = max(divisor_vectors, key=order_key)
    divisor_lead_coefficient = divisor_vectors[divisor_lead]
    steps = 0
    zero = (Fraction(0), Fraction(0))
    options = _rational_optimization.get()
    incremental = options is not None and options[1]
    working_usage = _gaussian_work_usage(working) if incremental else None
    quotient_usage = [0, 0, 0] if incremental else None
    while working:
        count_rational_work('division_step', 1 + len(working) + len(atoms))
        steps += 1
        if steps > remaining_steps:
            raise RationalBudgetExceeded("exact division step budget exceeded")
        lead = max(working, key=order_key)
        if any(left < right for left, right in zip(lead, divisor_lead)):
            return None, steps
        quotient_monomial = tuple(
            left - right for left, right in zip(lead, divisor_lead)
        )
        quotient_coefficient = _gaussian_divide(
            working[lead],
            divisor_lead_coefficient,
        )
        previous_quotient = quotient.get(quotient_monomial, zero)
        combined = _gaussian_add(previous_quotient, quotient_coefficient)
        if incremental:
            _adjust_gaussian_usage(quotient_usage, quotient_monomial, previous_quotient, combined)
        if combined == zero:
            quotient.pop(quotient_monomial, None)
        else:
            quotient[quotient_monomial] = combined
        for divisor_monomial, divisor_coefficient in divisor_vectors.items():
            product_monomial = tuple(
                left + right
                for left, right in zip(quotient_monomial, divisor_monomial)
            )
            product_coefficient = _multiply_gaussian(
                quotient_coefficient,
                divisor_coefficient,
            )
            previous_remainder = working.get(product_monomial, zero)
            remainder_coefficient = _gaussian_subtract(previous_remainder, product_coefficient)
            if incremental:
                _adjust_gaussian_usage(working_usage, product_monomial, previous_remainder, remainder_coefficient)
            if remainder_coefficient == zero:
                working.pop(product_monomial, None)
            else:
                working[product_monomial] = remainder_coefficient
        # Keep the original admission points: a complete subtraction step,
        # then remainder before quotient. Intermediate coefficients may cancel.
        if incremental:
            _validate_gaussian_usage(working_usage, budget, "division remainder")
            _validate_gaussian_usage(quotient_usage, budget, "division quotient")
        else:
            _validate_gaussian_work_map(working, budget, "division remainder")
            _validate_gaussian_work_map(quotient, budget, "division quotient")

    quotient_map: dict[BracketPowers, GaussianRational] = {}
    for powers, coefficient in quotient.items():
        laurent_powers = tuple(
            exponent - delta for exponent, delta in zip(powers, shift)
        )
        canonical_powers = _powers_from_mapping(
            {
                atom: exponent
                for atom, exponent in zip(atoms, laurent_powers)
                if exponent
            }
        )
        quotient_map[canonical_powers] = _gaussian_add(
            quotient_map.get(canonical_powers, zero),
            coefficient,
        )
    result = _sparse_from_gaussian_map(quotient_map, dividend.context)
    _validate_laurent_numerator(result, budget, "exact Laurent quotient")
    verified = _multiply_laurent(
        result,
        divisor,
        budget,
        "exact quotient multiply-back verification",
    )
    if verified != dividend:
        raise AssertionError("zero-remainder quotient failed exact multiply-back")
    return result, steps


def _cancel_exact_denominator_factors(
    numerator: SparseExpression,
    factors: Tuple[DenominatorFactor, ...],
    budget: RationalIRBudget,
) -> tuple[SparseExpression, Tuple[DenominatorFactor, ...]]:
    """Cancel only factors certified by exact division and multiply-back."""

    remaining_steps = budget.max_division_steps
    retained = []
    current = numerator
    for factor in factors:
        exponent = factor.exponent
        while exponent:
            quotient, used_steps = _exact_laurent_quotient(
                current,
                factor.polynomial,
                budget,
                remaining_steps=remaining_steps,
            )
            remaining_steps -= used_steps
            if quotient is None:
                break
            current = quotient
            exponent -= 1
        if exponent:
            retained.append(DenominatorFactor(factor.polynomial, exponent))
    return current, tuple(retained)


def _capped_power(base: int, exponent: int, cap: int) -> int:
    """Return ``base**exponent`` or ``cap + 1`` without a huge integer."""

    result = 1
    factor = base
    power = exponent
    while power:
        if power & 1:
            if factor and result > cap // factor:
                return cap + 1
            result *= factor
        power //= 2
        if power:
            if factor and factor > cap // factor:
                factor = cap + 1
            else:
                factor *= factor
            if factor > cap:
                factor = cap + 1
    return result


@dataclass(frozen=True)
class DenominatorFactor:
    'One nonzero raw Laurent factor and its positive multiplicity.'

    polynomial: SparseExpression
    exponent: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.polynomial, SparseExpression):
            raise TypeError("factor polynomial must be a SparseExpression")
        if self.polynomial.is_zero:
            raise ZeroDivisionError("denominator factor must be nonzero")
        if (
            isinstance(self.exponent, bool)
            or not isinstance(self.exponent, int)
            or self.exponent < 1
        ):
            raise ValueError("denominator factor exponent must be positive")

    @property
    def record(self) -> dict[str, object]:
        return {
            "polynomial": _sparse_record(self.polynomial),
            "exponent": self.exponent,
        }

    @property
    def digest(self) -> bytes:
        return sha256(
            _canonical_bytes(
                {
                    "schema": POLYNOMIAL_FACTOR_VERSION,
                    "coefficient_field": "Q(i)",
                    "monomial_order": "spinor-atom-record-lexicographic",
                    "polynomial": _sparse_record(self.polynomial),
                }
            )
        ).digest()


def _common_monomial_powers(
    expression: SparseExpression,
) -> Tuple[Tuple[Atom, int], ...]:
    atoms = {
        atom
        for term in expression.terms
        for atom, _exponent in term.powers
    }
    common = []
    for atom in atoms:
        exponent = min(term.exponent(atom) for term in expression.terms)
        if exponent:
            common.append((atom, exponent))
    return tuple(sorted(common, key=lambda item: atom_sort_key(item[0])))


def _remove_common_monomial(
    expression: SparseExpression,
    common: Tuple[Tuple[Atom, int], ...],
) -> SparseExpression:
    if not common:
        return expression
    return SparseExpression(
        (
            LaurentMonomial(
                term.coefficient,
                term.powers
                + tuple((atom, -exponent) for atom, exponent in common),
            )
            for term in expression.terms
        ),
        context=expression.context,
    )


class RationalBlock:
    'One bracket-Laurent numerator over a canonical formal denominator.'

    __slots__ = (
        "numerator",
        "denominator",
        "budget",
        "_denominator_key_bytes",
        "_canonical_bytes",
        "_digest",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("RationalBlock is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        numerator: SparseExpression,
        denominator: Iterable[DenominatorFactor] = (),
        *,
        budget: RationalIRBudget | None = None,
    ) -> None:
        budget = budget or RationalIRBudget()
        _validate_laurent_numerator(numerator, budget, "block numerator")
        raw_factors = tuple(denominator)
        if len(raw_factors) > budget.max_factors_per_block:
            raise RationalBudgetExceeded("raw denominator factor count exceeded")

        raw_total_exponent = 0
        for index, factor in enumerate(raw_factors):
            if not isinstance(factor, DenominatorFactor):
                raise TypeError("denominator entries must be DenominatorFactor objects")
            if factor.polynomial.context != numerator.context:
                raise ValueError("numerator and denominator contexts differ")
            if factor.exponent > budget.max_factor_exponent:
                raise RationalBudgetExceeded("factor exponent exceeded")
            raw_total_exponent += factor.exponent
            if raw_total_exponent > budget.max_total_factor_exponent:
                raise RationalBudgetExceeded(
                    "raw total denominator factor exponent exceeded"
                )
            _validate_laurent_numerator(
                factor.polynomial,
                budget,
                f"raw denominator factor {index}",
                nonzero=True,
            )

        scaled_numerator = numerator
        normalized: dict[bytes, tuple[SparseExpression, int]] = {}
        for index, factor in enumerate(raw_factors):
            common = _common_monomial_powers(factor.polynomial)
            primitive = _remove_common_monomial(factor.polynomial, common)
            _validate_denominator_polynomial(
                primitive,
                budget,
                f"GCF-free denominator factor {index}",
            )
            if common:
                inverse_gcf = SparseExpression(
                    (
                        LaurentMonomial(
                            Fraction(1),
                            tuple(
                                (atom, -exponent * factor.exponent)
                                for atom, exponent in common
                            ),
                        ),
                    ),
                    context=numerator.context,
                )
                scaled_numerator = _multiply_laurent(
                    scaled_numerator,
                    inverse_gcf,
                    budget,
                    "GCF-normalized block numerator",
                )
            leading = _leading_gaussian_coefficient(primitive)
            _preflight_gaussian_normalization(
                primitive,
                scaled_numerator,
                leading,
                factor.exponent,
                budget,
                f"denominator factor {index}",
            )
            inverse_leading = _inverse_gaussian(leading)
            monic = _scale_gaussian_laurent(
                primitive,
                inverse_leading,
                budget,
                f"normalized denominator factor {index}",
            )
            _validate_denominator_polynomial(
                monic,
                budget,
                f"canonical denominator factor {index}",
            )
            # N/(c F)^e == (N c^-e)/F^e.  This removes the full Q(i)
            # scalar ambiguity after its monomial GCF has moved upstairs.
            scaled_numerator = _scale_gaussian_laurent(
                scaled_numerator,
                _power_gaussian(inverse_leading, factor.exponent),
                budget,
                "scalar-normalized block numerator",
            )
            if monic == SparseExpression.one(numerator.context):
                continue
            key = monic.canonical_bytes
            previous = normalized.get(key)
            combined_exponent = factor.exponent + (0 if previous is None else previous[1])
            if combined_exponent > budget.max_factor_exponent:
                raise RationalBudgetExceeded("merged factor exponent exceeded")
            normalized[key] = (monic, combined_exponent)

        if scaled_numerator.is_zero:
            factors: Tuple[DenominatorFactor, ...] = ()
        else:
            factors = tuple(
                DenominatorFactor(polynomial, exponent)
                for _key, (polynomial, exponent) in sorted(normalized.items())
            )
        if len(factors) > budget.max_factors_per_block:
            raise RationalBudgetExceeded("canonical denominator factor count exceeded")
        if sum(factor.exponent for factor in factors) > budget.max_total_factor_exponent:
            raise RationalBudgetExceeded("total denominator factor exponent exceeded")
        if factors:
            scaled_numerator, factors = _cancel_exact_denominator_factors(
                scaled_numerator,
                factors,
                budget,
            )
            _validate_laurent_numerator(
                scaled_numerator,
                budget,
                "factor-cancelled block numerator",
                nonzero=True,
            )

        self.numerator = scaled_numerator
        self.denominator = factors
        self.budget = budget
        self._denominator_key_bytes: bytes | None = None
        self._canonical_bytes: bytes | None = None
        self._digest: bytes | None = None

    @property
    def context(self) -> KinematicContext:
        return self.numerator.context

    @property
    def denominator_record(self) -> list[dict[str, object]]:
        return [factor.record for factor in self.denominator]

    @property
    def denominator_key_bytes(self) -> bytes:
        if self._denominator_key_bytes is None:
            object.__setattr__(
                self,
                "_denominator_key_bytes",
                _canonical_bytes(self.denominator_record),
            )
        return self._denominator_key_bytes

    @property
    def denominator_digest(self) -> bytes:
        return sha256(self.denominator_key_bytes).digest()

    @property
    def record(self) -> dict[str, object]:
        return {
            "numerator": _sparse_record(self.numerator),
            "denominator": self.denominator_record,
        }

    @property
    def canonical_bytes(self) -> bytes:
        if self._canonical_bytes is None:
            object.__setattr__(self, "_canonical_bytes", _canonical_bytes(self.record))
        return self._canonical_bytes

    @property
    def digest(self) -> bytes:
        if self._digest is None:
            object.__setattr__(self, "_digest", sha256(self.canonical_bytes).digest())
        return self._digest

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RationalBlock) and (
            self.canonical_bytes == other.canonical_bytes
        )

    def __hash__(self) -> int:
        return hash(self.canonical_bytes)


class RationalExpression:
    """Canonical sparse sum of local factorized-denominator blocks."""

    __slots__ = ("context", "blocks", "budget", "_canonical_bytes", "_digest")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("RationalExpression is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        blocks: Iterable[RationalBlock] = (),
        *,
        context: KinematicContext,
        budget: RationalIRBudget | None = None,
    ) -> None:
        if not isinstance(context, KinematicContext):
            raise TypeError("context must be a KinematicContext")
        _validate_context_contract(context, "rational expression")
        budget = budget or RationalIRBudget()
        raw_blocks = tuple(blocks)
        if len(raw_blocks) > budget.max_source_terms:
            raise RationalBudgetExceeded("raw block count exceeds max_source_terms")

        checked_blocks = []
        for block in raw_blocks:
            if not isinstance(block, RationalBlock):
                raise TypeError("blocks must contain RationalBlock objects")
            if block.context != context:
                raise ValueError("rational block context differs from expression context")
            checked = RationalBlock(
                block.numerator,
                block.denominator,
                budget=budget,
            )
            if checked.numerator.is_zero:
                continue
            checked_blocks.append(checked)

        self._initialize_from_checked_blocks(checked_blocks, context, budget)

    @classmethod
    def from_components(cls, components, *, context, budget=None):
        'Construct raw numerator/factor pairs, authenticating each exactly once.'
        _validate_context_contract(context, "rational expression")
        active = budget or RationalIRBudget()
        raw = tuple(components)
        if len(raw) > active.max_source_terms:
            raise RationalBudgetExceeded("raw block count exceeds max_source_terms")
        checked = []
        for numerator, denominator in raw:
            block = RationalBlock(numerator, denominator, budget=active)
            if block.context != context:
                raise ValueError("rational block context differs from expression context")
            if not block.numerator.is_zero:
                checked.append(block)
        result = cls.__new__(cls)
        result._initialize_from_checked_blocks(checked, context, active)
        return result

    def _initialize_from_checked_blocks(self, checked_blocks, context, budget):
        """Private same-call construction continuation, never a decode flag."""
        # Merging equal denominators can expose a factor in their summed
        # numerator.  Cancelling that factor may move the resulting block onto
        # a denominator key that already exists, so grouping must reach a
        # fixed point.  Every non-final round has a duplicate output key and
        # therefore strictly reduces the block count.
        canonical_blocks = sorted(
            checked_blocks,
            key=lambda block: (
                block.denominator_key_bytes,
                block.numerator.canonical_bytes,
            ),
        )
        canonicalization_round = 0
        while canonical_blocks:
            canonicalization_round += 1
            if canonicalization_round > budget.max_canonicalization_rounds:
                raise RationalBudgetExceeded(
                    "rational canonicalization round budget exceeded"
                )
            grouped: dict[
                bytes,
                tuple[Tuple[DenominatorFactor, ...], SparseExpression, RationalBlock | None],
            ] = {}
            if _rational_batch_merge.get():
                buckets = {}
                for block in canonical_blocks:
                    key = block.denominator_key_bytes
                    if key not in buckets:
                        buckets[key] = (block.denominator, [block.numerator], block)
                    else:
                        buckets[key][1].append(block.numerator)
                grouped = {
                    key: (denominator,
                          numerators[0] if len(numerators) == 1 else
                          _batch_sum_checked_laurent(numerators, budget),
                          first if len(numerators) == 1 else None)
                    for key, (denominator, numerators, first) in buckets.items()
                }
            else:
                for block in canonical_blocks:
                    key = block.denominator_key_bytes
                    previous = grouped.get(key)
                    if previous is None:
                        grouped[key] = (block.denominator, block.numerator, block)
                    else:
                        numerator = _add_laurent(
                            previous[1],
                            block.numerator,
                            budget,
                            "equal-denominator block merge",
                        )
                        grouped[key] = (previous[0], numerator, None)
            # A singleton is already normalized in this same construction;
            # reusing it never trusts a caller-owned RationalBlock or cache.
            next_blocks = [
                existing if rational_single_pass_enabled() and existing is not None
                else RationalBlock(numerator, denominator, budget=budget)
                for _key, (denominator, numerator, existing) in sorted(grouped.items())
                if not numerator.is_zero
            ]
            next_keys = [block.denominator_key_bytes for block in next_blocks]
            if len(set(next_keys)) == len(next_keys):
                canonical_blocks = sorted(
                    next_blocks,
                    key=lambda block: block.denominator_key_bytes,
                )
                break
            if len(next_blocks) >= len(canonical_blocks):
                raise AssertionError(
                    "rational denominator fixed point failed to reduce"
                )
            canonical_blocks = next_blocks
        if len(canonical_blocks) > budget.max_blocks:
            raise RationalBudgetExceeded("canonical block count exceeds max_blocks")

        self.context = context
        self.blocks = tuple(canonical_blocks)
        self.budget = budget
        self._canonical_bytes: bytes | None = None
        self._digest: bytes | None = None

    @classmethod
    def zero(
        cls,
        context: KinematicContext,
        *,
        budget: RationalIRBudget | None = None,
    ) -> "RationalExpression":
        return cls((), context=context, budget=budget)

    @classmethod
    def from_polynomial(
        cls,
        polynomial: SparseExpression,
        *,
        budget: RationalIRBudget | None = None,
    ) -> "RationalExpression":
        active = budget or RationalIRBudget()
        return cls(
            (RationalBlock(polynomial, budget=active),),
            context=polynomial.context,
            budget=active,
        )

    @property
    def is_structurally_zero(self) -> bool:
        'Whether canonical block merging left no numerator blocks.'

        return not self.blocks

    @property
    def is_zero(self) -> bool:
        """Compatibility spelling for :attr:`is_structurally_zero`."""

        return self.is_structurally_zero

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    def _require_same_context(self, other: "RationalExpression") -> None:
        if not isinstance(other, RationalExpression):
            raise TypeError("other must be a RationalExpression")
        if self.context != other.context:
            raise ValueError("cannot combine rational expressions with different contexts")

    def add(
        self,
        other: "RationalExpression",
        *,
        budget: RationalIRBudget | None = None,
    ) -> "RationalExpression":
        self._require_same_context(other)
        active = budget or self.budget
        return RationalExpression(
            self.blocks + other.blocks,
            context=self.context,
            budget=active,
        )

    def multiply(
        self,
        other: "RationalExpression",
        *,
        budget: RationalIRBudget | None = None,
    ) -> "RationalExpression":
        self._require_same_context(other)
        active = budget or self.budget
        if self.is_zero or other.is_zero:
            return RationalExpression.zero(self.context, budget=active)
        if self.block_count * other.block_count > active.max_block_products:
            raise RationalBudgetExceeded("rational block product bound exceeded")
        products = []
        for left in self.blocks:
            for right in other.blocks:
                numerator = _multiply_laurent(
                    left.numerator,
                    right.numerator,
                    active,
                    "rational block numerator product",
                )
                products.append(
                    RationalBlock(
                        numerator,
                        left.denominator + right.denominator,
                        budget=active,
                    )
                )
        return RationalExpression(products, context=self.context, budget=active)

    def scale(
        self,
        coefficient: int | Fraction,
        *,
        budget: RationalIRBudget | None = None,
    ) -> "RationalExpression":
        active = budget or self.budget
        scalar = Fraction(coefficient)
        if not scalar:
            return RationalExpression.zero(self.context, budget=active)
        return RationalExpression(
            (
                RationalBlock(
                    _scale_laurent(
                        block.numerator,
                        scalar,
                        active,
                        "scaled rational numerator",
                    ),
                    block.denominator,
                    budget=active,
                )
                for block in self.blocks
            ),
            context=self.context,
            budget=active,
        )

    def evaluate_exact(self, point):
        'Evaluate the represented rational function at one exact point.'

        from spinor_mcts.core.kinematics_exact import (
            ExactKinematics,
            evaluate_laurent,
        )

        if not isinstance(point, ExactKinematics):
            raise TypeError("point must be an ExactKinematics object")
        if point.n_particles != self.context.n_particles:
            raise ValueError("exact point and rational context particle counts differ")
        if not self.context.massless or self.context.metric != "+---":
            raise ValueError("exact rational evaluation requires massless +--- context")

        total = Fraction(0)
        for block in self.blocks:
            value = evaluate_laurent(block.numerator, point)
            for factor in block.denominator:
                denominator = evaluate_laurent(factor.polynomial, point)
                if denominator == 0:
                    raise ZeroDivisionError(
                        "exact kinematics hit a polynomial denominator pole"
                    )
                value /= denominator ** factor.exponent
            total += value
        return total

    @property
    def record(self) -> dict[str, object]:
        return {
            "ir": RATIONAL_IR_VERSION,
            "canonicalization": RATIONAL_CANONICALIZATION_VERSION,
            "context": self.context.record(),
            "blocks": [block.record for block in self.blocks],
        }

    @property
    def canonical_bytes(self) -> bytes:
        if self._canonical_bytes is None:
            object.__setattr__(self, "_canonical_bytes", _canonical_bytes(self.record))
        return self._canonical_bytes

    @property
    def digest(self) -> bytes:
        if self._digest is None:
            object.__setattr__(self, "_digest", sha256(self.canonical_bytes).digest())
        return self._digest

    @property
    def digest_hex(self) -> str:
        return self.digest.hex()

    def detached_snapshot(self) -> "RationalExpression":
        "Return a cache-authenticated deep snapshot for generic MCTS wrappers."

        return _snapshot_rational_expression(self, budget=self.budget)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RationalExpression) and (
            self.canonical_bytes == other.canonical_bytes
        )

    def __hash__(self) -> int:
        return hash(self.canonical_bytes)


@dataclass(frozen=True, order=True)
class RationalComplexity:
    blocks: int
    numerator_terms: int
    denominator_terms: int
    numerator_atoms: int
    denominator_atoms: int
    coefficient_bits: int

    @classmethod
    def of(cls, expression: RationalExpression) -> "RationalComplexity":
        return cls(
            expression.block_count,
            sum(
                _gaussian_laurent_term_count(block.numerator)
                for block in expression.blocks
            ),
            sum(
                _gaussian_laurent_term_count(factor.polynomial) * factor.exponent
                for block in expression.blocks
                for factor in block.denominator
            ),
            sum(
                _expression_atom_count(block.numerator)
                for block in expression.blocks
            ),
            sum(
                _expression_atom_count(factor.polynomial) * factor.exponent
                for block in expression.blocks
                for factor in block.denominator
            ),
            sum(
                _polynomial_coefficient_bits(block.numerator)
                for block in expression.blocks
            )
            + sum(
                _polynomial_coefficient_bits(factor.polynomial) * factor.exponent
                for block in expression.blocks
                for factor in block.denominator
            ),
        )

    @property
    def scalar(self) -> float:
        return (
            16.0 * self.blocks
            + 8.0 * self.numerator_terms
            + 2.0 * self.denominator_terms
            + self.numerator_atoms
            + self.denominator_atoms
            + 0.05 * self.coefficient_bits
        )


def _validate_rational_state_budget(
    state: RationalExpression,
    budget: RationalIRBudget,
    where: str,
) -> None:
    "Revalidate a canonical state under an environment's own budget."

    if not isinstance(state, RationalExpression):
        raise TypeError("state must be a RationalExpression")
    if state.context.n_particles > budget.max_particles:
        raise RationalBudgetExceeded(f"{where} exceeds max_particles")
    if state.block_count > min(budget.max_source_terms, budget.max_blocks):
        raise RationalBudgetExceeded(f"{where} block count exceeds budget")
    for block_index, block in enumerate(state.blocks):
        _validate_laurent_numerator(
            block.numerator,
            budget,
            f"{where} block {block_index} numerator",
            nonzero=True,
        )
        if len(block.denominator) > budget.max_factors_per_block:
            raise RationalBudgetExceeded(
                f"{where} block {block_index} factor count exceeds budget"
            )
        total_exponent = 0
        for factor_index, factor in enumerate(block.denominator):
            if factor.exponent > budget.max_factor_exponent:
                raise RationalBudgetExceeded(
                    f"{where} block {block_index} factor exponent exceeds budget"
                )
            total_exponent += factor.exponent
            if total_exponent > budget.max_total_factor_exponent:
                raise RationalBudgetExceeded(
                    f"{where} block {block_index} total factor exponent exceeds budget"
                )
            _validate_denominator_polynomial(
                factor.polynomial,
                budget,
                f"{where} block {block_index} factor {factor_index}",
            )


def _snapshot_rational_expression(
    state: RationalExpression,
    *,
    budget: RationalIRBudget,
) -> RationalExpression:
    # Validate every live sparse field and every derived rational cache before
    # parsing canonical bytes into detached storage.
    if not isinstance(state, RationalExpression):
        raise TypeError("state must be a RationalExpression")
    if not isinstance(budget, RationalIRBudget):
        raise TypeError("snapshot budget must be a RationalIRBudget")
    _validate_rational_state_budget(state, budget, "snapshot state")
    _validate_context_contract(state.context, "snapshot state")
    live_blocks = []
    owned_blocks = []
    for block in state.blocks:
        numerator = snapshot_sparse_expression(block.numerator)
        denominator = []
        owned_factors = []
        for factor in block.denominator:
            polynomial = snapshot_sparse_expression(factor.polynomial)
            owned_factors.append(DenominatorFactor(polynomial, factor.exponent))
            denominator.append(
                {
                    "polynomial": _sparse_record(polynomial),
                    "exponent": factor.exponent,
                }
            )
        live_block = {
            "numerator": _sparse_record(numerator),
            "denominator": denominator,
        }
        fresh_denominator_key = _canonical_bytes(denominator)
        fresh_block_canonical = _canonical_bytes(live_block)
        if (
            fresh_denominator_key != block.denominator_key_bytes
            or fresh_block_canonical != block.canonical_bytes
            or sha256(fresh_block_canonical).digest() != block.digest
        ):
            raise ValueError(
                "rational block has stale canonical bytes or digest"
            )
        live_blocks.append(live_block)
        owned_blocks.append(RationalBlock(numerator, owned_factors, budget=budget))
    fresh_canonical = _canonical_bytes(
        {
            "ir": RATIONAL_IR_VERSION,
            "canonicalization": RATIONAL_CANONICALIZATION_VERSION,
            "context": state.context.record(),
            "blocks": live_blocks,
        }
    )
    if (
        fresh_canonical != state.canonical_bytes
        or sha256(fresh_canonical).digest() != state.digest
    ):
        raise ValueError("rational state has stale canonical bytes or digest")
    _validate_snapshot_carrier(fresh_canonical, budget)
    owned_context = KinematicContext(
        n_particles=state.context.n_particles,
        massless=state.context.massless,
        total_momentum_zero=state.context.total_momentum_zero,
        dimension=state.context.dimension,
        metric=state.context.metric,
        epsilon0123=state.context.epsilon0123,
    )
    owned = RationalExpression(owned_blocks, context=owned_context, budget=budget)
    if owned is state or owned.canonical_bytes != fresh_canonical:
        raise RuntimeError("rational state snapshot is not detached and exact")
    return owned


def _validate_snapshot_carrier(raw: bytes, budget: RationalIRBudget) -> None:
    if not 1 <= len(raw) <= budget.max_json_bytes:
        raise RationalBudgetExceeded("rational JSON byte limit exceeded")
    depth = 0
    tokens = 0
    in_string = False
    escaped = False
    for character in raw.decode("ascii"):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            tokens += 1
            if depth > budget.max_json_depth:
                raise RationalCanonicalInputError("JSON depth limit exceeded")
        elif character in "]}":
            depth -= 1
            tokens += 1
        elif character in ",:":
            tokens += 1
        if tokens > budget.max_json_structural_tokens:
            raise RationalCanonicalInputError("JSON structural-token limit exceeded")
    def integer(token: str) -> int:
        if len(token.lstrip("-")) > math.ceil(budget.max_integer_bits * math.log10(2)) + 1:
            raise RationalBudgetExceeded("JSON integer digit bound exceeded")
        value = int(token)
        if value.bit_length() > budget.max_integer_bits:
            raise RationalBudgetExceeded("JSON integer bit bound exceeded")
        return value
    json.loads(raw, parse_int=integer)
