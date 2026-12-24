"""Immutable symbolic data structures for massless spinor brackets.

The canonical objects ``<i j>`` and ``[i j]`` are antisymmetric.  Expressions
are sparse integer polynomials.  This deliberately small S@M-like layer is
enough to demonstrate Schouten-driven search without a CAS dependency.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

from .exact_types import require_exact_label, require_exact_str


@dataclass(frozen=True, order=True)
class Bracket:
    kind: str  # "a" (angle) or "s" (square)
    i: int
    j: int

    def __post_init__(self) -> None:
        require_exact_str(self.kind, "bracket kind")
        require_exact_label(self.i, "bracket left label")
        require_exact_label(self.j, "bracket right label")
        if self.kind not in {"a", "s"} or self.i >= self.j:
            raise ValueError("Bracket must be canonical: kind in {a,s}, i < j")

    @staticmethod
    def make(kind: str, i: int, j: int) -> Tuple[int, "Bracket | None"]:
        require_exact_str(kind, "bracket kind")
        require_exact_label(i, "bracket left label")
        require_exact_label(j, "bracket right label")
        if kind not in {"a", "s"}:
            raise ValueError("bracket kind must be a or s")
        if i == j:
            return 0, None
        return (1, Bracket(kind, i, j)) if i < j else (-1, Bracket(kind, j, i))

    def __str__(self) -> str:
        return f"<{self.i} {self.j}>" if self.kind == "a" else f"[{self.i} {self.j}]"


@dataclass(frozen=True)
class Monomial:
    factors: Tuple[Bracket, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "factors", tuple(sorted(self.factors)))

    def multiply(self, *factors: Bracket) -> "Monomial":
        return Monomial(self.factors + tuple(factors))

    def remove_pair(self, x: Bracket, y: Bracket) -> "Monomial | None":
        fs = list(self.factors)
        try:
            fs.remove(x); fs.remove(y)
        except ValueError:
            return None
        return Monomial(tuple(fs))

    def remove_one(self, factor: Bracket) -> "Monomial | None":
        fs = list(self.factors)
        try: fs.remove(factor)
        except ValueError: return None
        return Monomial(tuple(fs))

    def remove_many(self, factors: Iterable[Bracket]) -> "Monomial | None":
        """Remove a factor multiset, returning ``None`` when it is absent."""
        fs = list(self.factors)
        try:
            for factor in factors:
                fs.remove(factor)
        except ValueError:
            return None
        return Monomial(tuple(fs))

    def power_of(self, factor: Bracket) -> int:
        return self.factors.count(factor)

    def __str__(self) -> str:
        return " ".join(map(str, self.factors)) or "1"


@dataclass(frozen=True)
class Term:
    coefficient: int
    monomial: Monomial


class Expression:
    """Canonical sparse sum; equality and hashing are structural."""
    def __init__(self, terms: Iterable[Term] = (), denominator: Monomial | None = None) -> None:
        acc: Dict[Monomial, int] = {}
        for term in terms:
            acc[term.monomial] = acc.get(term.monomial, 0) + term.coefficient
        self._items = tuple(sorted(((m, c) for m, c in acc.items() if c), key=lambda x: x[0].factors))
        self.denominator = denominator or Monomial()

    @classmethod
    def from_mapping(cls, values: Mapping[Monomial, int], denominator: Monomial | None = None) -> "Expression":
        return cls((Term(c, m) for m, c in values.items()), denominator)

    @classmethod
    def from_key(cls, key: str) -> "Expression":
        """Parse the canonical, stable hash representation emitted by ``key``."""
        numerator, separator, raw_denominator = key.partition("//")
        if not separator: raise ValueError("expression key is missing // denominator separator")

        def parse_factor(raw: str) -> Bracket:
            if not raw or raw[0] not in {"a", "s"}: raise ValueError(f"bad bracket token: {raw!r}")
            i, j = (int(value) for value in raw[1:].split("."))
            return Bracket(raw[0], i, j)

        terms = []
        if numerator != "0":
            for raw_term in numerator.split("|"):
                coefficient, _, raw_factors = raw_term.partition(":")
                factors = tuple(parse_factor(raw) for raw in raw_factors.split(",") if raw)
                terms.append(Term(int(coefficient), Monomial(factors)))
        denominator = Monomial(tuple(parse_factor(raw) for raw in raw_denominator.split(",") if raw))
        result = cls(terms, denominator)
        if result.key != key: raise ValueError("expression key is not canonical")
        return result

    @property
    def terms(self) -> Tuple[Term, ...]:
        return tuple(Term(c, m) for m, c in self._items)

    @property
    def complexity(self) -> int:
        return len(self._items) + sum(len(m.factors) for m, _ in self._items) + len(self.denominator.factors)

    @property
    def key(self) -> str:
        numerator = "|".join(f"{c}:{','.join(f'{b.kind}{b.i}.{b.j}' for b in m.factors)}" for m, c in self._items) or "0"
        denominator = ",".join(f"{b.kind}{b.i}.{b.j}" for b in self.denominator.factors)
        return f"{numerator}//{denominator}"

    def coefficients(self) -> Dict[Monomial, int]:
        return dict(self._items)

    def __hash__(self) -> int: return hash((self._items, self.denominator))
    def __eq__(self, other: object) -> bool: return isinstance(other, Expression) and self._items == other._items and self.denominator == other.denominator
    def __str__(self) -> str:
        if not self._items: return "0"
        chunks = []
        for m, c in self._items:
            sign = "+" if c > 0 and chunks else ""
            chunks.append(f"{sign}{c}*{m}")
        numerator = " ".join(chunks)
        return numerator if not self.denominator.factors else f"({numerator})/({self.denominator})"


__all__ = ["Bracket", "Monomial", "Term", "Expression"]
