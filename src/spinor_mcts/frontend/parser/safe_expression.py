'Non-executable parser for Shih-style ``ab(i,j)``/``sb(i,j)`` expressions. Full notes: docs/native_support_packaging_notes_v1.md.'
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

from ...core.algebra import Bracket
from ...core.ir import KinematicContext, LaurentMonomial, SparseExpression


class SafeExpressionParseError(ValueError):
    """Strict syntax, resource-limit or unsupported-rational error."""


@dataclass(frozen=True)
class ParseLimits:
    n_particles: int = 5
    max_bytes: int = 64 * 1024 * 1024
    max_tokens: int = 5_000_000
    max_terms: int = 16_384
    max_atoms: int = 2_000_000
    max_abs_exponent: int = 256
    max_integer_bits: int = 4096

    def __post_init__(self) -> None:
        for name in (
            "n_particles",
            "max_bytes",
            "max_tokens",
            "max_terms",
            "max_atoms",
            "max_abs_exponent",
            "max_integer_bits",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    offset: int


def _tokenize(text: str, limits: ParseLimits) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    index = 0
    size = len(text)
    while index < size:
        character = text[index]
        if character.isspace():
            index += 1
            continue
        start = index
        if character.isdigit():
            index += 1
            while index < size and text[index].isdigit():
                index += 1
            tokens.append(_Token("INT", text[start:index], start))
        elif character.isalpha() or character == "_":
            index += 1
            while index < size and (text[index].isalnum() or text[index] == "_"):
                index += 1
            identifier = text[start:index]
            if identifier not in {"ab", "sb"}:
                raise SafeExpressionParseError(
                    f"unsupported identifier {identifier!r} at offset {start}"
                )
            tokens.append(_Token("ID", identifier, start))
        elif text.startswith("**", index):
            tokens.append(_Token("POW", "**", start))
            index += 2
        elif character in "+-*/^(),":
            kind = "POW" if character == "^" else character
            tokens.append(_Token(kind, character, start))
            index += 1
        else:
            raise SafeExpressionParseError(
                f"forbidden character {character!r} at offset {start}"
            )
        if len(tokens) > limits.max_tokens:
            raise SafeExpressionParseError("token count exceeds configured limit")
    tokens.append(_Token("EOF", "", size))
    return tuple(tokens)


class _Parser:
    def __init__(self, text: str, limits: ParseLimits) -> None:
        self.limits = limits
        self.context = KinematicContext(limits.n_particles)
        self.tokens = _tokenize(text, limits)
        self.index = 0

    @property
    def token(self) -> _Token:
        return self.tokens[self.index]

    def _accept(self, kind: str) -> _Token | None:
        if self.token.kind != kind:
            return None
        token = self.token
        self.index += 1
        return token

    def _expect(self, kind: str) -> _Token:
        token = self._accept(kind)
        if token is None:
            raise SafeExpressionParseError(
                f"expected {kind!r} at offset {self.token.offset}, "
                f"found {self.token.text or self.token.kind!r}"
            )
        return token

    def _bounded(self, expression: SparseExpression) -> SparseExpression:
        if expression.term_count > self.limits.max_terms:
            raise SafeExpressionParseError("expanded term count exceeds configured limit")
        if expression.atom_count > self.limits.max_atoms:
            raise SafeExpressionParseError("expanded atom count exceeds configured limit")
        return expression

    def parse(self) -> SparseExpression:
        expression = self._sum()
        self._expect("EOF")
        return self._bounded(expression)

    def _sum(self) -> SparseExpression:
        value = self._product()
        while self.token.kind in {"+", "-"}:
            operation = self.token.kind
            self.index += 1
            right = self._product()
            value = value.add(right if operation == "+" else right.scale(-1))
            value = self._bounded(value)
        return value

    def _product(self) -> SparseExpression:
        value = self._unary()
        while self.token.kind in {"*", "/"}:
            operation = self.token.kind
            self.index += 1
            right = self._unary()
            if operation == "*":
                value = value.multiply(right)
            else:
                value = value.multiply(self._monomial_inverse(right))
            value = self._bounded(value)
        return value

    def _unary(self) -> SparseExpression:
        if self._accept("+") is not None:
            return self._unary()
        if self._accept("-") is not None:
            return self._unary().scale(-1)
        return self._power()

    def _power(self) -> SparseExpression:
        base = self._primary()
        if self._accept("POW") is None:
            return base
        if self._accept("-") is not None:
            sign = -1
        else:
            sign = 1
            self._accept("+")
        exponent_token = self._expect("INT")
        exponent = sign * self._integer(exponent_token)
        if abs(exponent) > self.limits.max_abs_exponent:
            raise SafeExpressionParseError("power exceeds configured exponent limit")
        if exponent < 0:
            return self._positive_power(self._monomial_inverse(base), -exponent)
        return self._positive_power(base, exponent)

    def _positive_power(
        self, base: SparseExpression, exponent: int
    ) -> SparseExpression:
        result = SparseExpression.one(self.context)
        current = base
        power = exponent
        while power:
            if power & 1:
                result = self._bounded(result.multiply(current))
            power //= 2
            if power:
                current = self._bounded(current.multiply(current))
        return result

    def _primary(self) -> SparseExpression:
        if self.token.kind == "INT":
            value = self._integer(self._expect("INT"))
            return SparseExpression(
                (LaurentMonomial(Fraction(value)),), context=self.context
            )
        if self.token.kind == "ID":
            name = self._expect("ID").text
            self._expect("(")
            left = self._integer(self._expect("INT"))
            self._expect(",")
            right = self._integer(self._expect("INT"))
            self._expect(")")
            for label in (left, right):
                if not 1 <= label <= self.limits.n_particles:
                    raise SafeExpressionParseError(
                        f"particle label {label} is outside 1..{self.limits.n_particles}"
                    )
            sign, bracket = Bracket.make("a" if name == "ab" else "s", left, right)
            if bracket is None:
                return SparseExpression.zero(self.context)
            return SparseExpression(
                (LaurentMonomial.from_mapping(sign, {bracket: 1}),),
                context=self.context,
            )
        if self._accept("(") is not None:
            value = self._sum()
            self._expect(")")
            return value
        raise SafeExpressionParseError(
            f"expected integer, bracket or '(' at offset {self.token.offset}"
        )

    def _integer(self, token: _Token) -> int:
        value = int(token.text)
        if value.bit_length() > self.limits.max_integer_bits:
            raise SafeExpressionParseError("integer exceeds configured bit limit")
        return value

    def _monomial_inverse(self, value: SparseExpression) -> SparseExpression:
        if value.term_count != 1:
            raise SafeExpressionParseError(
                "division/negative power requires a single Laurent monomial; "
                "rationalize polynomial denominators before import"
            )
        term = value.terms[0]
        if not term.coefficient:
            raise SafeExpressionParseError("division by zero")
        inverse = LaurentMonomial(
            Fraction(term.coefficient.denominator, term.coefficient.numerator),
            tuple((atom, -exponent) for atom, exponent in term.powers),
        )
        return SparseExpression((inverse,), context=self.context)


def parse_bracket_expression(
    source: str | bytes,
    *,
    limits: ParseLimits | None = None,
) -> SparseExpression:
    """Parse a bounded string/UTF-8 byte sequence without executing syntax."""

    limits = limits or ParseLimits()
    if isinstance(source, bytes):
        raw = source
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise SafeExpressionParseError("input is not strict UTF-8") from error
    elif isinstance(source, str):
        text = source
        raw = text.encode("utf-8")
    else:
        raise TypeError("source must be str or bytes")
    if not raw or len(raw) > limits.max_bytes:
        raise SafeExpressionParseError(
            f"input size must be in 1..{limits.max_bytes} bytes"
        )
    return _Parser(text, limits).parse()


def load_bracket_expression(
    path: str | Path,
    *,
    limits: ParseLimits | None = None,
) -> SparseExpression:
    """Read one stable file and parse it through the non-executable grammar."""

    limits = limits or ParseLimits()
    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as error:
        raise SafeExpressionParseError(f"cannot stat expression: {source}") from error
    if not 1 <= size <= limits.max_bytes:
        raise SafeExpressionParseError(
            f"input size must be in 1..{limits.max_bytes} bytes"
        )
    try:
        raw = source.read_bytes()
    except OSError as error:
        raise SafeExpressionParseError(f"cannot read expression: {source}") from error
    if len(raw) != size:
        raise SafeExpressionParseError("expression changed while it was being read")
    return parse_bracket_expression(raw, limits=limits)


__all__ = [
    "ParseLimits",
    "SafeExpressionParseError",
    "load_bracket_expression",
    "parse_bracket_expression",
]
