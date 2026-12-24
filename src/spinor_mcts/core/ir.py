'Versioned sparse Laurent IR for large spinor-helicity expressions.'
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from typing import Dict, Iterable, Iterator, Mapping, Sequence, Tuple, TypeAlias

from .algebra import Bracket, Expression, Monomial, Term
from .exact_types import (
    require_exact_bytes,
    require_exact_int,
    require_exact_label,
    require_exact_labels,
    require_exact_rational,
    require_exact_str,
    validate_kinematic_context_fields,
)


IR_VERSION = "spinor-laurent-v1"
CANONICALIZATION_VERSION = "spinor-laurent-c14n-v1"


def _canonical_momentum_sum(labels: Iterable[int]) -> Tuple[int, ...]:
    'Canonicalize one unit-coefficient momentum sum without changing it.'

    labels = require_exact_labels(labels, "momentum labels")
    if len(labels) != len(set(labels)):
        raise ValueError(
            "duplicate labels in a momentum sum are unsupported; "
            "weighted momenta require a weighted momentum-sum type"
        )
    return tuple(sorted(labels))


@dataclass(frozen=True)
class KinematicContext:
    """Physical assumptions that make rewrite identities valid."""

    n_particles: int
    massless: bool = True
    total_momentum_zero: bool = True
    dimension: int = 4
    metric: str = "+---"
    epsilon0123: int = 1

    def __post_init__(self) -> None:
        validate_kinematic_context_fields(
            n_particles=self.n_particles,
            massless=self.massless,
            total_momentum_zero=self.total_momentum_zero,
            dimension=self.dimension,
            metric=self.metric,
            epsilon0123=self.epsilon0123,
        )
        if self.n_particles < 2:
            raise ValueError("n_particles must be at least two")
        if self.dimension != 4:
            raise ValueError("spinor-helicity IR currently requires four dimensions")
        if self.metric not in {"+---", "-+++"}:
            raise ValueError("unsupported metric convention")
        if self.epsilon0123 not in {-1, 1}:
            raise ValueError("epsilon0123 must be +/-1")

    def record(self) -> list[object]:
        self.__post_init__()
        return [
            self.n_particles,
            self.massless,
            self.total_momentum_zero,
            self.dimension,
            self.metric,
            self.epsilon0123,
        ]

def require_exact_kinematic_context(context: object) -> "KinematicContext":
    """Revalidate one exact context, including a reflectively mutated object."""

    if type(context) is not KinematicContext:
        raise TypeError("context must have exact type KinematicContext")
    context.__post_init__()
    return context



@dataclass(frozen=True)
class MomentumSquare:
    """The invariant ``(sum(labels))^2`` (Mandelstam for two labels)."""

    labels: Tuple[int, ...]

    def __post_init__(self) -> None:
        labels = _canonical_momentum_sum(self.labels)
        if not labels:
            raise ValueError("momentum square needs at least one momentum")
        if any(label <= 0 for label in labels):
            raise ValueError("momentum labels are one-indexed positive integers")
        object.__setattr__(self, "labels", labels)

    def __str__(self) -> str:
        return "s{" + ",".join(map(str, self.labels)) + "}"


Mandelstam = MomentumSquare


@dataclass(frozen=True)
class DotProduct:
    """Dot product of two momentum sums, symmetric in its two arguments."""

    left: Tuple[int, ...]
    right: Tuple[int, ...]

    def __post_init__(self) -> None:
        left = _canonical_momentum_sum(self.left)
        right = _canonical_momentum_sum(self.right)
        if not left or not right:
            raise ValueError("dot product momentum sums may not be empty")
        if any(label <= 0 for label in left + right):
            raise ValueError("momentum labels are one-indexed positive integers")
        if right < left:
            left, right = right, left
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)

    def __str__(self) -> str:
        return f"P{self.left}.P{self.right}"


@dataclass(frozen=True)
class SpinorChain:
    'A typed spinor sandwich with ordered momentum-sum insertions.'

    left_kind: str
    left: int
    insertions: Tuple[Tuple[int, ...], ...]
    right: int

    def __post_init__(self) -> None:
        require_exact_str(self.left_kind, "spinor-chain left kind")
        if self.left_kind not in {"a", "s"}:
            raise ValueError("left_kind must be a (angle) or s (square)")
        require_exact_label(self.left, "spinor-chain left label")
        require_exact_label(self.right, "spinor-chain right label")
        insertions = tuple(
            _canonical_momentum_sum(momentum_sum)
            for momentum_sum in self.insertions
        )
        if not insertions or any(not momentum_sum for momentum_sum in insertions):
            raise ValueError("a spinor chain needs non-empty momentum insertions")
        if any(label <= 0 for momentum_sum in insertions for label in momentum_sum):
            raise ValueError("momentum labels are one-indexed positive integers")
        object.__setattr__(self, "insertions", insertions)

    @property
    def right_kind(self) -> str:
        return self.left_kind if len(self.insertions) % 2 == 0 else (
            "s" if self.left_kind == "a" else "a"
        )

    def __str__(self) -> str:
        opening, closing = ("<", ">") if self.left_kind == "a" else ("[", "]")
        insertions = " ".join(
            "P{" + ",".join(map(str, momentum_sum)) + "}"
            for momentum_sum in self.insertions
        )
        return f"{opening}{self.left}|{insertions}|{self.right}{closing}"


@dataclass(frozen=True)
class SpinorTrace:
    """Kinematic Dirac/chiral trace; deliberately distinct from color trace."""

    chirality: str
    labels: Tuple[int, ...]

    def __post_init__(self) -> None:
        require_exact_str(self.chirality, "trace chirality")
        if self.chirality not in {"+", "-", "dirac", "gamma5"}:
            raise ValueError("chirality must be +, -, dirac, or gamma5")
        labels = require_exact_labels(self.labels, "trace labels")
        if not labels:
            raise ValueError("trace labels are one-indexed positive integers")
        # Dirac traces admit every cyclic rotation.  With a fixed chiral
        # projector, an odd rotation swaps +/-; for gamma5 it can introduce a
        # sign.  Even rotations are coefficient-free and therefore safe here.
        if self.chirality == "dirac":
            offsets = range(len(labels))
        elif len(labels) % 2 == 0:
            offsets = range(0, len(labels), 2)
        else:
            offsets = (0,)
        rotations = [labels[index:] + labels[:index] for index in offsets]
        object.__setattr__(self, "labels", min(rotations))

    def __str__(self) -> str:
        suffix = self.chirality if self.chirality != "dirac" else ""
        return f"tr{suffix}({','.join(map(str, self.labels))})"


@dataclass(frozen=True)
class Epsilon4:
    """Canonical Levi-Civita contraction of four momentum labels."""

    labels: Tuple[int, int, int, int]

    def __post_init__(self) -> None:
        if type(self.labels) is not tuple:
            raise TypeError("Epsilon4 labels must be an exact tuple")
        labels = require_exact_labels(self.labels, "epsilon labels")
        if len(labels) != 4 or tuple(sorted(labels)) != labels or len(set(labels)) != 4:
            raise ValueError("Epsilon4 must be canonical with four sorted distinct labels")

    @staticmethod
    def make(labels: Sequence[int]) -> tuple[int, "Epsilon4 | None"]:
        labels = require_exact_labels(labels, "epsilon labels")
        if len(labels) != 4:
            raise ValueError("epsilon contraction needs exactly four labels")
        if len(set(labels)) != 4:
            return 0, None
        inversions = sum(
            labels[left] > labels[right]
            for left in range(4)
            for right in range(left + 1, 4)
        )
        return (-1 if inversions % 2 else 1), Epsilon4(tuple(sorted(labels)))

    def __str__(self) -> str:
        return f"eps({','.join(map(str, self.labels))})"


@dataclass(frozen=True)
class ImaginaryUnit:
    'Exact scalar field generator satisfying ``I**2 == -1``.'

    def __str__(self) -> str:
        return "I"


I = ImaginaryUnit()


Atom: TypeAlias = (
    Bracket
    | MomentumSquare
    | DotProduct
    | SpinorChain
    | SpinorTrace
    | Epsilon4
    | ImaginaryUnit
)
def _require_exact_tuple(value: object, name: str) -> tuple[object, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{name} must be an exact tuple")
    return value


def require_exact_atom(atom: object) -> Atom:
    """Validate one canonical atom without mutating the supplied object."""

    if type(atom) is Bracket:
        atom.__post_init__()
    elif type(atom) is MomentumSquare:
        _require_exact_tuple(atom.labels, "momentum-square labels")
        canonical = MomentumSquare(atom.labels)
        if canonical.labels != atom.labels:
            raise ValueError("momentum-square atom is not canonical")
    elif type(atom) is DotProduct:
        _require_exact_tuple(atom.left, "dot left labels")
        _require_exact_tuple(atom.right, "dot right labels")
        canonical = DotProduct(atom.left, atom.right)
        if canonical.left != atom.left or canonical.right != atom.right:
            raise ValueError("dot-product atom is not canonical")
    elif type(atom) is SpinorChain:
        _require_exact_tuple(atom.insertions, "spinor-chain insertions")
        for insertion in atom.insertions:
            _require_exact_tuple(insertion, "spinor-chain insertion")
        canonical = SpinorChain(
            atom.left_kind,
            atom.left,
            atom.insertions,
            atom.right,
        )
        if (
            canonical.left_kind != atom.left_kind
            or canonical.left != atom.left
            or canonical.insertions != atom.insertions
            or canonical.right != atom.right
        ):
            raise ValueError("spinor-chain atom is not canonical")
    elif type(atom) is SpinorTrace:
        _require_exact_tuple(atom.labels, "trace labels")
        canonical = SpinorTrace(atom.chirality, atom.labels)
        if canonical.chirality != atom.chirality or canonical.labels != atom.labels:
            raise ValueError("spinor-trace atom is not canonical")
    elif type(atom) is Epsilon4:
        atom.__post_init__()
    elif type(atom) is ImaginaryUnit:
        pass
    else:
        raise TypeError(f"unsupported atom: {type(atom)!r}")
    return atom




def atom_record(atom: Atom) -> list[object]:
    require_exact_atom(atom)
    if type(atom) is Bracket:
        return ["bracket", atom.kind, atom.i, atom.j]
    if type(atom) is MomentumSquare:
        return ["momentum_square", *atom.labels]
    if type(atom) is DotProduct:
        return ["dot", list(atom.left), list(atom.right)]
    if type(atom) is SpinorChain:
        return [
            "chain",
            atom.left_kind,
            atom.left,
            [list(momentum_sum) for momentum_sum in atom.insertions],
            atom.right,
        ]
    if type(atom) is SpinorTrace:
        return ["trace", atom.chirality, *atom.labels]
    if type(atom) is Epsilon4:
        return ["epsilon4", *atom.labels]
    if type(atom) is ImaginaryUnit:
        return ["imaginary_unit"]
    raise TypeError(f"unsupported atom: {type(atom)!r}")


_BRACKET_SORT_KEY_CACHE_SIZE = 4_096


def _validate_bracket_sort_key_fields(kind: str, left: int, right: int) -> None:
    'Validate a scalar cache key before it reaches ``functools``.'

    require_exact_str(kind, "bracket kind")
    require_exact_label(left, "bracket left label")
    require_exact_label(right, "bracket right label")
    if kind not in {"a", "s"} or left >= right:
        raise ValueError("Bracket must be canonical: kind in {a,s}, i < j")


def _build_bracket_sort_key_cache():
    """Return a checked scalar-key LRU for canonical bracket JSON strings."""

    # A temporary module hotpatch must not poison persistent cache values.
    json_dumps = json.dumps

    @lru_cache(maxsize=_BRACKET_SORT_KEY_CACHE_SIZE, typed=True)
    def cached(kind: str, left: int, right: int) -> str:
        # Defense in depth for diagnostics which reflect into this closure.
        # Ordinary callers can reach the LRU only through ``checked``.
        _validate_bracket_sort_key_fields(kind, left, right)
        return json_dumps(
            ["bracket", kind, left, right],
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def checked(kind: str, left: int, right: int) -> str:
        _validate_bracket_sort_key_fields(kind, left, right)
        return cached(kind, left, right)

    checked.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    checked.cache_info = cached.cache_info  # type: ignore[attr-defined]
    return checked


_bracket_sort_key_from_fields = _build_bracket_sort_key_cache()
del _build_bracket_sort_key_cache


def _validated_atom_record_and_sort_key(
    atom: Atom,
) -> tuple[list[object], str]:
    'Return one fresh atom record and its byte-identical canonical key.'

    if type(atom) is Bracket:
        # The checked scalar-key path performs the full Bracket invariant
        # check on every lookup. Snapshot first, then validate those exact
        # fields once; atom_record would redundantly validate them first.
        record = ["bracket", atom.kind, atom.i, atom.j]
        sort_key = _bracket_sort_key_from_fields(
            record[1],
            record[2],
            record[3],
        )
        return record, sort_key
    record = atom_record(atom)
    return (
        record,
        json.dumps(record, separators=(",", ":"), ensure_ascii=True),
    )


def atom_sort_key(atom: Atom) -> str:
    _record, sort_key = _validated_atom_record_and_sort_key(atom)
    return sort_key


atom_payload = atom_record


Powers: TypeAlias = Tuple[Tuple[Atom, int], ...]


@dataclass(frozen=True)
class LaurentMonomial:
    coefficient: Fraction = Fraction(1)
    powers: Powers = ()

    def __post_init__(self) -> None:
        if type(self) is not LaurentMonomial:
            raise TypeError("monomial must have exact type LaurentMonomial")
        _require_exact_tuple(self.powers, "monomial powers")
        coefficient = require_exact_rational(self.coefficient, "monomial coefficient")
        combined: Dict[Atom, int] = {}
        imaginary_exponent = 0
        for index, pair in enumerate(self.powers):
            if type(pair) is not tuple:
                raise TypeError(f"monomial powers[{index}] must be an exact tuple")
            if len(pair) != 2:
                raise ValueError(f"monomial powers[{index}] must contain atom and exponent")
            atom, exponent = pair
            require_exact_atom(atom)
            exponent = require_exact_int(exponent, f"monomial powers[{index}] exponent")
            if type(atom) is ImaginaryUnit:
                imaginary_exponent += exponent
                continue
            combined[atom] = combined.get(atom, 0) + exponent
        # I**e = (-1)**floor(e/2) I**(e mod 2), including negative e.
        # Using divmod makes I**-1 -> -I and I**-2 -> -1 exact as well.
        imaginary_pairs, imaginary_remainder = divmod(imaginary_exponent, 2)
        if imaginary_pairs % 2:
            coefficient = -coefficient
        if imaginary_remainder:
            combined[I] = 1
        powers = tuple(
            sorted(
                ((atom, exponent) for atom, exponent in combined.items() if exponent),
                key=lambda item: atom_sort_key(item[0]),
            )
        )
        object.__setattr__(self, "coefficient", coefficient)
        object.__setattr__(self, "powers", powers)

    @classmethod
    def from_mapping(
        cls, coefficient: int | Fraction, powers: Mapping[Atom, int]
    ) -> "LaurentMonomial":
        return cls(require_exact_rational(coefficient, "monomial coefficient"), tuple(powers.items()))

    @classmethod
    def from_factors(
        cls,
        coefficient: int | Fraction,
        numerator: Iterable[Atom] = (),
        denominator: Iterable[Atom] = (),
    ) -> "LaurentMonomial":
        return cls(
            require_exact_rational(coefficient, "monomial coefficient"),
            tuple((atom, 1) for atom in numerator)
            + tuple((atom, -1) for atom in denominator),
        )

    @property
    def power_map(self) -> Dict[Atom, int]:
        require_exact_laurent_monomial(self)
        return dict(self.powers)

    @property
    def key(self) -> Powers:
        require_exact_laurent_monomial(self)
        return self.powers

    def exponent(self, atom: Atom) -> int:
        require_exact_laurent_monomial(self)
        require_exact_atom(atom)
        return dict(self.powers).get(atom, 0)

    def multiply(self, other: "LaurentMonomial") -> "LaurentMonomial":
        require_exact_laurent_monomial(self)
        require_exact_laurent_monomial(other)
        return LaurentMonomial(
            self.coefficient * other.coefficient,
            self.powers + other.powers,
        )

    def scale(self, coefficient: int | Fraction) -> "LaurentMonomial":
        require_exact_laurent_monomial(self)
        factor = require_exact_rational(coefficient, "monomial scale")
        return LaurentMonomial(self.coefficient * factor, self.powers)

    def with_coefficient(self, coefficient: int | Fraction) -> "LaurentMonomial":
        require_exact_laurent_monomial(self)
        exact = require_exact_rational(coefficient, "monomial coefficient")
        return LaurentMonomial(exact, self.powers)

    def with_power_delta(self, atom: Atom, delta: int) -> "LaurentMonomial":
        require_exact_laurent_monomial(self)
        require_exact_atom(atom)
        exact_delta = require_exact_int(delta, "monomial power delta")
        return LaurentMonomial(self.coefficient, self.powers + ((atom, exact_delta),))

    def multiply_atom(self, atom: Atom, exponent: int = 1) -> "LaurentMonomial":
        return self.with_power_delta(atom, exponent)

    @property
    def powers_record(self) -> list[object]:
        return _validated_laurent_monomial_record(self)[2]

    @property
    def record(self) -> list[object]:
        return _validated_laurent_monomial_record(self)

    @property
    def term_id(self) -> bytes:
        # Site identity follows the canonical monomial, not its coefficient.
        # Combining an unrelated like term may change the coefficient but must
        # not invalidate a persisted ActionRef for this rewrite site.
        payload = json.dumps(self.powers_record, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(payload).digest()

    @property
    def site_id(self) -> bytes:
        """Stable rewrite-site identity independent of coefficient and term order."""
        payload = json.dumps(self.powers_record, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(payload).digest()

    def __str__(self) -> str:
        factors = []
        for atom, exponent in self.powers:
            factors.append(str(atom) if exponent == 1 else f"{atom}^{exponent}")
        body = " ".join(factors) or "1"
        return f"{self.coefficient}*{body}"


def _validated_laurent_monomial_record(monomial: object) -> list[object]:
    """Validate one stored canonical monomial and return its exact record."""
    if type(monomial) is not LaurentMonomial:
        raise TypeError("monomial must have exact type LaurentMonomial")
    if type(monomial.coefficient) is not Fraction:
        raise TypeError("stored monomial coefficient must have exact type Fraction")
    _require_exact_tuple(monomial.powers, "monomial powers")
    power_records: list[object] = []
    previous_key: str | None = None
    for index, pair in enumerate(monomial.powers):
        if type(pair) is not tuple:
            raise TypeError(f"monomial powers[{index}] must be an exact tuple")
        if len(pair) != 2:
            raise ValueError(f"monomial powers[{index}] must contain atom and exponent")
        atom, exponent = pair
        atom_payload, sort_key = _validated_atom_record_and_sort_key(atom)
        exponent = require_exact_int(exponent, f"monomial powers[{index}] exponent")
        if exponent == 0:
            raise ValueError("stored monomial powers may not contain zero exponents")
        if type(atom) is ImaginaryUnit and exponent != 1:
            raise ValueError("stored imaginary-unit exponent must be canonical")
        if previous_key is not None and sort_key <= previous_key:
            raise ValueError("stored monomial powers must be sorted and unique")
        previous_key = sort_key
        power_records.append([atom_payload, exponent])
    return [monomial.coefficient.numerator, monomial.coefficient.denominator, power_records]


def require_exact_laurent_monomial(monomial: object) -> LaurentMonomial:
    """Validate an exact canonical monomial without repairing its fields."""
    _validated_laurent_monomial_record(monomial)
    return monomial


def _require_exact_term_ids(values: Iterable[object], name: str) -> tuple[bytes, ...]:
    try:
        result = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be iterable") from error
    for index, value in enumerate(result):
        require_exact_bytes(value, f"{name}[{index}]", length=32)
    return result


class SparseExpression:
    """Canonical unordered sparse sum of exact Laurent monomials."""

    def __init__(
        self,
        terms: Iterable[LaurentMonomial] = (),
        *,
        context: KinematicContext,
    ) -> None:
        require_exact_kinematic_context(context)
        combined: Dict[Powers, Fraction] = {}
        for term in terms:
            _validated_laurent_monomial_record(term)
            if term.coefficient:
                combined[term.powers] = combined.get(term.powers, Fraction(0)) + term.coefficient
        self.context = context
        self._terms = tuple(
            LaurentMonomial(coefficient, powers)
            for powers, coefficient in sorted(
                combined.items(),
                key=lambda item: json.dumps(
                    [[atom_record(atom), exponent] for atom, exponent in item[0]],
                    separators=(",", ":"),
                ),
            )
            if coefficient
        )
        self._canonical_bytes: bytes | None = None
        self._digest: bytes | None = None
        # Rewrite actions carry the stable Laurent-site digest.  Large YM5
        # closure scans resolve hundreds of thousands of actions against the
        # same immutable expression, so a linear scan here would turn one
        # otherwise local lookup into an accidental O(actions * terms)
        # bottleneck.  Build the exact index lazily to keep construction cheap
        # for expressions which never execute a term-scoped action.
        self._term_id_index: Dict[bytes, LaurentMonomial] | None = None

    @classmethod
    def one(cls, context: KinematicContext) -> "SparseExpression":
        return cls((LaurentMonomial(),), context=context)

    @classmethod
    def zero(cls, context: KinematicContext) -> "SparseExpression":
        return cls((), context=context)

    @classmethod
    def from_terms(
        cls, terms: Iterable[LaurentMonomial], context: KinematicContext
    ) -> "SparseExpression":
        return cls(terms, context=context)

    @property
    def terms(self) -> Tuple[LaurentMonomial, ...]:
        return self._terms

    @property
    def term_count(self) -> int:
        return len(self._terms)

    @property
    def is_zero(self) -> bool:
        return not self._terms

    @property
    def is_bracket_only(self) -> bool:
        """Whether the expression is a bracket normal form over Q(I)."""
        require_exact_sparse_expression(self)
        return all(
            type(atom) in {Bracket, ImaginaryUnit}
            for term in self.terms
            for atom, _ in term.powers
        )

    @property
    def atom_count(self) -> int:
        return sum(sum(abs(exponent) for _, exponent in term.powers) for term in self._terms)

    @property
    def complexity(self) -> tuple[int, int, int, int]:
        positive = sum(
            max(exponent, 0) for term in self.terms for _, exponent in term.powers
        )
        negative = sum(
            max(-exponent, 0) for term in self.terms for _, exponent in term.powers
        )
        coefficient_bits = sum(
            term.coefficient.numerator.bit_length()
            + term.coefficient.denominator.bit_length()
            for term in self.terms
        )
        return self.term_count, positive, negative, coefficient_bits

    def add(self, other: "SparseExpression") -> "SparseExpression":
        self._require_same_context(other)
        return SparseExpression(self.terms + other.terms, context=self.context)

    def scale(self, coefficient: int | Fraction) -> "SparseExpression":
        require_exact_sparse_expression(self)
        exact = require_exact_rational(coefficient, "expression scale")
        return SparseExpression(
            (term.scale(exact) for term in self.terms), context=self.context
        )

    def multiply(self, other: "SparseExpression") -> "SparseExpression":
        self._require_same_context(other)
        return SparseExpression(
            (left.multiply(right) for left in self.terms for right in other.terms),
            context=self.context,
        )

    def power(self, exponent: int) -> "SparseExpression":
        require_exact_sparse_expression(self)
        exponent = require_exact_int(exponent, "expression power")
        if exponent < 0:
            raise ValueError("expression power must be non-negative")
        result = SparseExpression.one(self.context)
        base = self
        power = exponent
        while power:
            if power & 1:
                result = result.multiply(base)
            power //= 2
            if power:
                base = base.multiply(base)
        return result

    def without_term_ids(self, term_ids: Iterable[bytes]) -> "SparseExpression":
        require_exact_sparse_expression(self)
        removed = set(_require_exact_term_ids(term_ids, "removed term ids"))
        return SparseExpression(
            (term for term in self.terms if term.term_id not in removed),
            context=self.context,
        )

    def replace_terms(
        self, removed_term_ids: Iterable[bytes], added_terms: Iterable[LaurentMonomial]
    ) -> "SparseExpression":
        require_exact_sparse_expression(self)
        removed = set(_require_exact_term_ids(removed_term_ids, "removed term ids"))
        retained = (term for term in self.terms if term.term_id not in removed)
        return SparseExpression((*retained, *tuple(added_terms)), context=self.context)

    def term_by_id(self, term_id: bytes) -> LaurentMonomial | None:
        term_id = require_exact_bytes(term_id, "term id", length=32)
        require_exact_sparse_expression(self)
        if self._term_id_index is None:
            self._term_id_index = {
                term.term_id: term
                for term in self.terms
            }
        return self._term_id_index.get(term_id)

    def select_terms(self, indices: Sequence[int]) -> "SparseExpression":
        require_exact_sparse_expression(self)
        exact_indices = tuple(indices)
        for ordinal, index in enumerate(exact_indices):
            require_exact_int(index, f"term indices[{ordinal}]")
        return SparseExpression(
            (self.terms[index] for index in exact_indices), context=self.context
        )

    def term_by_site_id(self, site_id: bytes) -> LaurentMonomial | None:
        # ``term_id`` and ``site_id`` deliberately share the same
        # coefficient-independent digest contract.
        return self.term_by_id(site_id)

    def _require_same_context(self, other: "SparseExpression") -> None:
        require_exact_sparse_expression(self)
        if type(other) is not SparseExpression:
            raise TypeError("other expression must have exact type SparseExpression")
        require_exact_sparse_expression(other)
        if self.context != other.context:
            raise ValueError("cannot combine expressions with different kinematic contexts")

    @property
    def canonical_bytes(self) -> bytes:
        _, fresh = _validate_sparse_expression_and_fresh_bytes(self)
        if self._canonical_bytes is None:
            self._canonical_bytes = fresh
        return fresh

    @property
    def digest(self) -> bytes:
        canonical_bytes = self.canonical_bytes
        if self._digest is None:
            self._digest = hashlib.sha256(canonical_bytes).digest()
        return self._digest

    @property
    def key(self) -> str:
        return self.digest.hex()

    @property
    def digest_hex(self) -> str:
        return self.digest.hex()

    def __iter__(self) -> Iterator[LaurentMonomial]:
        return iter(self.terms)

    def __hash__(self) -> int:
        require_exact_sparse_expression(self)
        return hash((self.context, self.terms))

    def __eq__(self, other: object) -> bool:
        require_exact_sparse_expression(self)
        if type(other) is not SparseExpression:
            return False
        require_exact_sparse_expression(other)
        return (
            self.context == other.context
            and self.terms == other.terms
        )

    def __str__(self) -> str:
        return " + ".join(map(str, self.terms)) if self.terms else "0"

def _fresh_canonical_bytes(
    expression: SparseExpression,
    term_records: Sequence[list[object]] | None = None,
) -> bytes:
    if term_records is None:
        term_records = [term.record for term in expression.terms]
    record = {
        "ir": IR_VERSION,
        "canonicalization": CANONICALIZATION_VERSION,
        "context": expression.context.record(),
        "terms": term_records,
    }
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _validate_sparse_expression_and_fresh_bytes(
    expression: object,
) -> tuple[SparseExpression, bytes]:
    """Validate current source fields and compare every populated cache."""

    if type(expression) is not SparseExpression:
        raise TypeError("expression must have exact type SparseExpression")
    require_exact_kinematic_context(expression.context)
    if type(expression._terms) is not tuple:
        raise TypeError("expression terms must be an exact tuple")
    term_records: list[list[object]] = []
    previous_key: str | None = None
    for term in expression._terms:
        term_record = _validated_laurent_monomial_record(term)
        if not term.coefficient:
            raise ValueError("stored sparse-expression terms must be nonzero")
        sort_key = json.dumps(term_record[2], separators=(",", ":"))
        if previous_key is not None and sort_key <= previous_key:
            raise ValueError("stored sparse-expression terms must be sorted and unique")
        previous_key = sort_key
        term_records.append(term_record)
    if expression._term_id_index is not None:
        if type(expression._term_id_index) is not dict:
            raise TypeError("term-id index must have exact type dict")
        current_index = {term.term_id: term for term in expression._terms}
        if set(expression._term_id_index) != set(current_index) or any(
            expression._term_id_index[term_id] is not current_index[term_id]
            for term_id in current_index
        ):
            raise ValueError("cached term-id index does not match current terms")

    fresh = _fresh_canonical_bytes(expression, term_records)
    if expression._canonical_bytes is not None:
        if type(expression._canonical_bytes) is not bytes:
            raise TypeError("cached canonical bytes must have exact type bytes")
        if expression._canonical_bytes != fresh:
            raise ValueError(
                "stale canonical bytes or digest: cached canonical bytes do not "
                "match current expression"
            )
    fresh_digest = hashlib.sha256(fresh).digest()
    if expression._digest is not None:
        if type(expression._digest) is not bytes:
            raise TypeError("cached expression digest must have exact type bytes")
        if expression._digest != fresh_digest:
            raise ValueError(
                "stale canonical bytes or digest: cached expression digest does not "
                "match current expression"
            )
    return expression, fresh



def require_exact_sparse_expression(expression: object) -> SparseExpression:
    """Validate source fields without trusting or repairing populated caches."""

    validated, _fresh = _validate_sparse_expression_and_fresh_bytes(expression)
    return validated


@dataclass(frozen=True)
class ExpressionDelta:
    """Compact, auditable local update used by dynamic rewrite actions."""

    removed_term_ids: Tuple[bytes, ...]
    added_terms: Tuple[LaurentMonomial, ...]

    def __post_init__(self) -> None:
        if type(self) is not ExpressionDelta:
            raise TypeError("delta must have exact type ExpressionDelta")
        _require_exact_tuple(self.removed_term_ids, "delta removed term ids")
        _require_exact_tuple(self.added_terms, "delta added terms")
        for index, term_id in enumerate(self.removed_term_ids):
            require_exact_bytes(term_id, f"delta removed term ids[{index}]", length=32)
        if len(set(self.removed_term_ids)) != len(self.removed_term_ids):
            raise ValueError("delta removed term ids must be unique")
        for term in self.added_terms:
            require_exact_laurent_monomial(term)

    def apply(self, expression: SparseExpression) -> SparseExpression:
        self.__post_init__()
        require_exact_sparse_expression(expression)
        missing = [
            term_id for term_id in self.removed_term_ids
            if expression.term_by_id(term_id) is None
        ]
        if missing:
            raise ValueError("delta references terms absent from this expression")
        return expression.replace_terms(self.removed_term_ids, self.added_terms)


@dataclass(frozen=True)
class NodeKey:
    """Compact horizon- and ruleset-aware transposition key."""

    expression_digest: bytes
    remaining_steps: int
    ruleset_version: str

    def __post_init__(self) -> None:
        if type(self) is not NodeKey:
            raise TypeError("node key must have exact type NodeKey")
        require_exact_bytes(self.expression_digest, "expression digest", length=32)
        remaining_steps = require_exact_int(self.remaining_steps, "remaining steps")
        if remaining_steps < 0:
            raise ValueError("remaining steps must be non-negative")
        if remaining_steps > 2**64 - 1:
            raise ValueError("remaining steps must fit in unsigned 64 bits")
        ruleset_version = require_exact_str(self.ruleset_version, "ruleset version")
        if not ruleset_version:
            raise ValueError("ruleset_version cannot be empty")
        try:
            ruleset_version.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("ruleset_version must be valid UTF-8") from error

    def __hash__(self) -> int:
        NodeKey.__post_init__(self)
        return hash((self.expression_digest, self.remaining_steps, self.ruleset_version))

    def __eq__(self, other: object) -> bool:
        # Python gives a subclass on the right-hand side priority for reflected
        # rich comparison.  Check ``self`` explicitly so a hostile subclass
        # cannot override ``__post_init__`` and compare equal to an exact key.
        if type(self) is not NodeKey:
            return False
        NodeKey.__post_init__(self)
        if type(other) is not NodeKey:
            return False
        NodeKey.__post_init__(other)
        return (
            self.expression_digest == other.expression_digest
            and self.remaining_steps == other.remaining_steps
            and self.ruleset_version == other.ruleset_version
        )

    @classmethod
    def of(
        cls,
        expression: SparseExpression,
        remaining_steps: int,
        ruleset_version: str,
    ) -> "NodeKey":
        return cls(expression.digest, remaining_steps, ruleset_version)

    @property
    def digest(self) -> bytes:
        NodeKey.__post_init__(self)
        payload = (
            self.expression_digest
            + self.remaining_steps.to_bytes(8, "big", signed=False)
            + self.ruleset_version.encode("utf-8")
        )
        return hashlib.sha256(payload).digest()


def from_legacy(expression: Expression, context: KinematicContext) -> SparseExpression:
    """Losslessly lower a legacy common-denominator expression semantically."""
    denominator_powers: Dict[Bracket, int] = {}
    for factor in expression.denominator.factors:
        denominator_powers[factor] = denominator_powers.get(factor, 0) - 1
    terms = []
    for term in expression.terms:
        powers = dict(denominator_powers)
        for factor in term.monomial.factors:
            powers[factor] = powers.get(factor, 0) + 1
        terms.append(LaurentMonomial.from_mapping(term.coefficient, powers))
    return SparseExpression(terms, context=context)


def to_legacy(expression: SparseExpression) -> Expression:
    """Convert bracket-only integer Laurent terms to a common denominator."""
    if not expression.terms:
        return Expression()
    for term in expression.terms:
        if term.coefficient.denominator != 1:
            raise ValueError("legacy IR cannot represent rational coefficients")
        if any(not isinstance(atom, Bracket) for atom, _ in term.powers):
            raise ValueError("legacy IR only supports angle/square brackets")

    atoms = {
        atom for term in expression.terms for atom, _ in term.powers
        if isinstance(atom, Bracket)
    }
    denominator_exponents = {
        atom: max(0, -min(term.exponent(atom) for term in expression.terms))
        for atom in atoms
    }
    denominator = Monomial(tuple(
        atom
        for atom in sorted(atoms)
        for _ in range(denominator_exponents[atom])
    ))
    terms = []
    for term in expression.terms:
        factors = []
        for atom in sorted(atoms):
            exponent = term.exponent(atom) + denominator_exponents[atom]
            if exponent < 0:
                raise AssertionError("common denominator construction failed")
            factors.extend((atom,) * exponent)
        terms.append(Term(term.coefficient.numerator, Monomial(tuple(factors))))
    return Expression(terms, denominator)


SparseExpressionV3 = SparseExpression


__all__ = [
    "IR_VERSION",
    "CANONICALIZATION_VERSION",
    "KinematicContext",
    "require_exact_kinematic_context",
    "MomentumSquare",
    "Mandelstam",
    "DotProduct",
    "SpinorChain",
    "SpinorTrace",
    "Epsilon4",
    "ImaginaryUnit",
    "I",
    "Atom",
    "require_exact_atom",
    "atom_record",
    "atom_payload",
    "atom_sort_key",
    "LaurentMonomial",
    "require_exact_laurent_monomial",
    "SparseExpression",
    "require_exact_sparse_expression",
    "SparseExpressionV3",
    "ExpressionDelta",
    "NodeKey",
    "from_legacy",
    "to_legacy",
]
