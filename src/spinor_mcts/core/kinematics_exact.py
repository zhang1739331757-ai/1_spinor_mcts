'Exact massless spinor-helicity phase-space points.'
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
import random
from typing import Any, Iterable, Mapping, Sequence, Tuple


Rational = Fraction


@dataclass(frozen=True, eq=False)
class GaussianRational:
    """An exact ``real + imag*I`` scalar used by parity-odd certificates."""

    real: Rational = Fraction(0)
    imag: Rational = Fraction(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "real", Fraction(self.real))
        object.__setattr__(self, "imag", Fraction(self.imag))

    @staticmethod
    def _coerce(value: Any) -> "GaussianRational | NotImplemented":
        if isinstance(value, GaussianRational):
            return value
        if isinstance(value, (int, Fraction)):
            return GaussianRational(Fraction(value), 0)
        return NotImplemented

    def __bool__(self) -> bool:
        return bool(self.real or self.imag)

    def __eq__(self, other: object) -> bool:
        coerced = self._coerce(other)
        if coerced is NotImplemented:
            return False
        return self.real == coerced.real and self.imag == coerced.imag

    def __hash__(self) -> int:
        return hash(self.real) if not self.imag else hash((self.real, self.imag))

    def __neg__(self) -> "GaussianRational":
        return GaussianRational(-self.real, -self.imag)

    def __add__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return GaussianRational(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __sub__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return GaussianRational(self.real - other.real, self.imag - other.imag)

    def __rsub__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other - self

    def __mul__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return GaussianRational(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )

    __rmul__ = __mul__

    @property
    def norm(self) -> Rational:
        return self.real * self.real + self.imag * self.imag

    def __truediv__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        denominator = other.norm
        if denominator == 0:
            raise ZeroDivisionError("division by zero Gaussian rational")
        return GaussianRational(
            (self.real * other.real + self.imag * other.imag) / denominator,
            (self.imag * other.real - self.real * other.imag) / denominator,
        )

    def __rtruediv__(self, other: Any) -> "GaussianRational | NotImplemented":
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other / self

    def __pow__(self, exponent: int) -> "GaussianRational":
        exponent = int(exponent)
        if exponent < 0:
            return GaussianRational(1) / (self ** -exponent)
        result = GaussianRational(1)
        base = self
        while exponent:
            if exponent & 1:
                result = result * base
            exponent //= 2
            if exponent:
                base = base * base
        return result

    def __complex__(self) -> complex:
        return complex(float(self.real), float(self.imag))


ExactScalar = Rational | GaussianRational
Spinor = Tuple[Rational, Rational]
Matrix2 = Tuple[Tuple[Rational, Rational], Tuple[Rational, Rational]]
FourVector = Tuple[GaussianRational, GaussianRational, GaussianRational, GaussianRational]


def _det(left: Spinor, right: Spinor) -> Rational:
    return left[0] * right[1] - left[1] * right[0]


def _zero_matrix() -> list[list[Rational]]:
    return [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]


def _freeze_matrix(matrix: Sequence[Sequence[Rational]]) -> Matrix2:
    return (
        (Fraction(matrix[0][0]), Fraction(matrix[0][1])),
        (Fraction(matrix[1][0]), Fraction(matrix[1][1])),
    )


@dataclass(frozen=True)
class ExactKinematics:
    """A rational massless phase-space point with one-based particle labels."""

    lambdas: Tuple[Spinor, ...]
    tildes: Tuple[Spinor, ...]

    def __post_init__(self) -> None:
        if len(self.lambdas) != len(self.tildes):
            raise ValueError("angle and square spinor collections must have equal length")
        if len(self.lambdas) < 2:
            raise ValueError("at least two particles are required")

        normalized_lambdas = tuple(
            (Fraction(spinor[0]), Fraction(spinor[1])) for spinor in self.lambdas
        )
        normalized_tildes = tuple(
            (Fraction(spinor[0]), Fraction(spinor[1])) for spinor in self.tildes
        )
        if any(spinor == (0, 0) for spinor in normalized_lambdas + normalized_tildes):
            raise ValueError("external spinors must be nonzero")
        object.__setattr__(self, "lambdas", normalized_lambdas)
        object.__setattr__(self, "tildes", normalized_tildes)

    @property
    def n_particles(self) -> int:
        return len(self.lambdas)

    @property
    def angle_spinors(self) -> Tuple[Spinor, ...]:
        """Alias with terminology matching the bracket type."""

        return self.lambdas

    @property
    def square_spinors(self) -> Tuple[Spinor, ...]:
        """Alias with terminology matching the bracket type."""

        return self.tildes

    def _spinor(self, spinors: Tuple[Spinor, ...], particle: int) -> Spinor:
        if not 1 <= particle <= self.n_particles:
            raise IndexError(
                f"particle label {particle} is outside 1..{self.n_particles}"
            )
        return spinors[particle - 1]

    def angle(self, left: int, right: int) -> Rational:
        'Return the exact S@M angle bracket ``<left right>``.'

        return -_det(
            self._spinor(self.lambdas, left),
            self._spinor(self.lambdas, right),
        )

    def square(self, left: int, right: int) -> Rational:
        """Return the exact square bracket ``[left right]``."""

        return _det(
            self._spinor(self.tildes, left),
            self._spinor(self.tildes, right),
        )

    def bracket(self, kind: Any, left: int, right: int) -> Rational:
        """Evaluate an angle/square kind token used by either symbolic IR."""

        normalized = _normalize_bracket_kind(kind)
        if normalized == "a":
            return self.angle(left, right)
        return self.square(left, right)

    def momentum(self, particle: int) -> Matrix2:
        """Return ``|particle><particle|`` as a rank-one bispinor matrix."""

        angle = self._spinor(self.lambdas, particle)
        square = self._spinor(self.tildes, particle)
        return (
            (angle[0] * square[0], angle[0] * square[1]),
            (angle[1] * square[0], angle[1] * square[1]),
        )

    def four_vector(self, particle: int) -> FourVector:
        'Return exact ``(p0,p1,p2,p3)`` in the ``+---`` sigma basis.'
        momentum = self.momentum(particle)
        upper_left, upper_right = momentum[0]
        lower_left, lower_right = momentum[1]
        return (
            GaussianRational((upper_left + lower_right) / 2),
            GaussianRational((upper_right + lower_left) / 2),
            GaussianRational(0, (upper_right - lower_left) / 2),
            GaussianRational((upper_left - lower_right) / 2),
        )

    def epsilon4(
        self, labels: Sequence[int], *, epsilon0123: int = 1
    ) -> GaussianRational:
        r"""Evaluate ``epsilon(p_i,p_j,p_k,p_l)`` as a 4x4 determinant."""
        labels = tuple(int(label) for label in labels)
        if len(labels) != 4 or len(set(labels)) != 4:
            raise ValueError("epsilon contraction needs four distinct labels")
        if epsilon0123 not in {-1, 1}:
            raise ValueError("epsilon0123 must be +/-1")
        vectors = tuple(self.four_vector(label) for label in labels)
        determinant = GaussianRational()
        for permutation in permutations(range(4)):
            inversions = sum(
                permutation[left] > permutation[right]
                for left in range(4)
                for right in range(left + 1, 4)
            )
            product = GaussianRational(-1 if inversions % 2 else 1)
            for row in range(4):
                product *= vectors[row][permutation[row]]
            determinant += product
        return epsilon0123 * determinant

    def momentum_residual(self) -> Matrix2:
        """Return the exact matrix ``sum_i |i><i|`` (zero for this point)."""

        residual = _zero_matrix()
        for particle in range(1, self.n_particles + 1):
            momentum = self.momentum(particle)
            for row in range(2):
                for column in range(2):
                    residual[row][column] += momentum[row][column]
        return _freeze_matrix(residual)

    def is_massless(self, particle: int) -> bool:
        """Check ``det(p_i) == 0`` exactly."""

        momentum = self.momentum(particle)
        return (
            momentum[0][0] * momentum[1][1]
            - momentum[0][1] * momentum[1][0]
            == 0
        )


def generate_exact_kinematics(
    n_particles: int,
    seed: int = 0,
    *,
    component_bound: int = 9,
    max_attempts: int = 1_000,
) -> ExactKinematics:
    'Generate a deterministic rational on-shell momentum-conserving point.'

    if n_particles < 4:
        raise ValueError("exact phase-space generation requires n_particles >= 4")
    if component_bound < 1:
        raise ValueError("component_bound must be positive")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    rng = random.Random(seed)

    def sample_nonzero_spinor() -> Spinor:
        while True:
            spinor = (
                Fraction(rng.randint(-component_bound, component_bound)),
                Fraction(rng.randint(-component_bound, component_bound)),
            )
            if spinor != (0, 0):
                return spinor

    for _ in range(max_attempts):
        lambdas = tuple(sample_nonzero_spinor() for _ in range(n_particles))
        determinant = _det(lambdas[-2], lambdas[-1])
        if determinant == 0:
            continue

        known_tildes = tuple(
            sample_nonzero_spinor() for _ in range(n_particles - 2)
        )
        remainder = _zero_matrix()
        for angle, square in zip(lambdas[:-2], known_tildes):
            for row in range(2):
                for column in range(2):
                    remainder[row][column] -= angle[row] * square[column]

        lambda_r, lambda_s = lambdas[-2], lambdas[-1]
        solved_r = (
            (remainder[0][0] * lambda_s[1]
             - lambda_s[0] * remainder[1][0]) / determinant,
            (remainder[0][1] * lambda_s[1]
             - lambda_s[0] * remainder[1][1]) / determinant,
        )
        solved_s = (
            (lambda_r[0] * remainder[1][0]
             - remainder[0][0] * lambda_r[1]) / determinant,
            (lambda_r[0] * remainder[1][1]
             - remainder[0][1] * lambda_r[1]) / determinant,
        )
        if solved_r == (0, 0) or solved_s == (0, 0):
            continue

        point = ExactKinematics(
            lambdas,
            known_tildes + (solved_r, solved_s),
        )
        if point.momentum_residual() != ((0, 0), (0, 0)):
            raise AssertionError("internal exact momentum solver produced a residual")
        return point

    raise RuntimeError(
        f"could not sample non-degenerate {n_particles}-particle kinematics "
        f"after {max_attempts} attempts"
    )


def momentum_residual(point: ExactKinematics) -> Matrix2:
    """Functional alias for callers that do not use object methods."""

    return point.momentum_residual()


def epsilon4_value(
    point: ExactKinematics,
    labels: Sequence[int],
    *,
    epsilon0123: int = 1,
) -> GaussianRational:
    """Functional exact Levi-Civita oracle for callers not using methods."""
    return point.epsilon4(labels, epsilon0123=epsilon0123)


def _normalize_bracket_kind(kind: Any) -> str:
    if hasattr(kind, "value"):
        kind = kind.value
    token = str(kind).strip().lower()
    if token in {"a", "angle", "<", "angle_bracket", "anglebracket"}:
        return "a"
    if token in {"s", "square", "[", "square_bracket", "squarebracket"}:
        return "s"
    raise ValueError(f"unknown spinor bracket kind: {kind!r}")


def _bracket_parts(bracket: Any) -> tuple[Any, int, int]:
    if isinstance(bracket, tuple) and len(bracket) == 3:
        kind, left, right = bracket
        return kind, int(left), int(right)

    kind = getattr(bracket, "kind", None)
    if kind is None:
        class_name = type(bracket).__name__.lower()
        if "angle" in class_name:
            kind = "a"
        elif "square" in class_name:
            kind = "s"
    left = getattr(bracket, "i", getattr(bracket, "left", None))
    right = getattr(bracket, "j", getattr(bracket, "right", None))
    if kind is None or left is None or right is None:
        raise TypeError(f"object is not a recognizable spinor bracket: {bracket!r}")
    return kind, int(left), int(right)


def bracket_value(bracket: Any, point: ExactKinematics) -> Rational:
    """Evaluate a bracket object (or ``(kind, i, j)`` tuple) exactly."""

    kind, left, right = _bracket_parts(bracket)
    return point.bracket(kind, left, right)


def _as_fraction(value: Any) -> Rational:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    numerator = getattr(value, "numerator", None)
    denominator = getattr(value, "denominator", None)
    if isinstance(numerator, int) and isinstance(denominator, int):
        return Fraction(numerator, denominator)
    raise TypeError(f"coefficient is not an exact rational: {value!r}")


def _power_value(base: ExactScalar, exponent: int, factor: Any) -> ExactScalar:
    if exponent < 0 and base == 0:
        raise ZeroDivisionError(f"Laurent expression has a pole at {factor!r}")
    return base ** exponent


def evaluate_factor(factor: Any, point: ExactKinematics) -> ExactScalar:
    """Evaluate one bracket factor, including optional ``base/exponent`` IR."""

    if hasattr(factor, "base") and hasattr(factor, "exponent"):
        base = evaluate_factor(factor.base, point)
        return _power_value(base, int(factor.exponent), factor.base)
    # Kept duck-typed so this independent oracle can still evaluate legacy IR
    # without importing the rewrite registry.
    if type(factor).__name__ == "ImaginaryUnit":
        return GaussianRational(0, 1)
    return bracket_value(factor, point)


def evaluate_monomial(monomial: Any, point: ExactKinematics) -> ExactScalar:
    """Evaluate a product represented by repeated factors or integer powers."""

    if monomial is None:
        return Fraction(1)
    if isinstance(monomial, int):
        return Fraction(monomial)

    powers = getattr(monomial, "powers", None)
    if callable(powers):
        powers = powers()
    if powers is not None:
        entries = powers.items() if isinstance(powers, Mapping) else powers
        value = Fraction(1)
        for factor, exponent in entries:
            factor_value = evaluate_factor(factor, point)
            value *= _power_value(factor_value, int(exponent), factor)
        return value

    if isinstance(monomial, Mapping):
        value = Fraction(1)
        for factor, exponent in monomial.items():
            factor_value = evaluate_factor(factor, point)
            value *= _power_value(factor_value, int(exponent), factor)
        return value

    factors = getattr(monomial, "factors", monomial)
    if isinstance(factors, tuple) and len(factors) == 3 and isinstance(factors[0], str):
        factors = (factors,)
    try:
        iterator: Iterable[Any] = iter(factors)
    except TypeError:
        iterator = (factors,)

    value = Fraction(1)
    for factor in iterator:
        if (
            isinstance(factor, tuple)
            and len(factor) == 2
            and isinstance(factor[1], int)
        ):
            base, exponent = factor
            base_value = evaluate_factor(base, point)
            value *= _power_value(base_value, exponent, base)
        else:
            value *= evaluate_factor(factor, point)
    return value


def _iter_terms(expression: Any) -> Iterable[tuple[Rational, Any]]:
    terms = getattr(expression, "terms", None)
    if callable(terms):
        terms = terms()
    if terms is None:
        coefficients = getattr(expression, "coefficients", None)
        if callable(coefficients):
            terms = coefficients()
        elif isinstance(expression, Mapping):
            terms = expression
        else:
            raise TypeError("expression does not expose terms or coefficients")

    if isinstance(terms, Mapping):
        for monomial, coefficient in terms.items():
            yield _as_fraction(coefficient), monomial
        return

    for term in terms:
        coefficient = getattr(term, "coefficient", getattr(term, "coeff", None))
        monomial = getattr(term, "monomial", getattr(term, "product", None))
        if coefficient is None and isinstance(term, tuple) and len(term) == 2:
            coefficient, monomial = term
        if coefficient is None:
            raise TypeError(f"term does not expose an exact coefficient: {term!r}")
        if monomial is None:
            # LaurentMonomial stores its signed factor map directly on the
            # term, rather than behind a legacy ``monomial`` wrapper.
            monomial = term if hasattr(term, "powers") else getattr(term, "factors", ())
        yield _as_fraction(coefficient), monomial


def evaluate_laurent(expression: Any, point: ExactKinematics) -> ExactScalar:
    'Evaluate a sparse rational/Laurent bracket expression exactly.'

    value = sum(
        (coefficient * evaluate_monomial(monomial, point)
         for coefficient, monomial in _iter_terms(expression)),
        Fraction(0),
    )
    denominator = getattr(expression, "denominator", None)
    if denominator is not None:
        denominator_value = evaluate_monomial(denominator, point)
        if denominator_value == 0:
            raise ZeroDivisionError("Laurent expression has a denominator pole")
        value /= denominator_value
    return value


# Short aliases make migration from the approximate evaluator unambiguous.
generate = generate_exact_kinematics
evaluate = evaluate_laurent


__all__ = [
    "ExactKinematics",
    "ExactScalar",
    "FourVector",
    "GaussianRational",
    "Matrix2",
    "Rational",
    "Spinor",
    "bracket_value",
    "evaluate",
    "evaluate_factor",
    "evaluate_laurent",
    "evaluate_monomial",
    "epsilon4_value",
    "generate",
    "generate_exact_kinematics",
    "momentum_residual",
]
