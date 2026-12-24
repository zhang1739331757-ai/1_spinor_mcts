"""Bounded, target-blind five-point normalization on an exact eight-variable chart.

This experimental whole-expression option is deliberately not registered with
MCTS. Polynomial work is its own cost domain. A result is usable only after a
fresh polynomial cross-product check; budget/representation failures preserve
the source. No numerical samples, PT formula, oracle or model are used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import heapq
import json
import math
import time

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import LaurentMonomial, SparseExpression, require_exact_sparse_expression
from spinor_mcts.frontend.lowering.typed_adapter import expression_from_canonical_json


VERSION = "five-point-eight-variable-chart-v1"
CERTIFICATE_VERSION = "five-point-chart-identity-certificate-v1"
WORK_VERSION = "bounded-exact-sparse-polynomial-work-v1"
SELECTION_VERSION = "input-denominator-multiplicity-disjoint-pairs-v1"
ZERO = (0,) * 8
PAIRS = tuple(combinations(range(1, 6), 2))
BRACKETS = tuple(Bracket(kind, *pair) for kind in ("a", "s") for pair in PAIRS)


class _Stop(Exception):
    pass


class _Unsupported(Exception):
    pass


@dataclass(frozen=True)
class ChartLimits:
    max_input_terms: int = 512
    max_bracket_exponent: int = 128
    max_coordinate_exponent: int = 256
    max_total_degree: int = 512
    max_polynomial_terms: int = 20000
    max_pair_products: int = 2000000
    max_coefficient_bits: int = 4096
    max_operations: int = 8000000
    max_division_steps: int = 100000
    max_extracted_factors: int = 1024
    max_certificate_bytes: int = 2000000
    max_wall_seconds: float = 10.0

    def __post_init__(self):
        caps = dict(max_input_terms=4096, max_bracket_exponent=512,
                    max_coordinate_exponent=2048, max_total_degree=4096,
                    max_polynomial_terms=200000, max_pair_products=100000000,
                    max_coefficient_bits=16384, max_operations=400000000,
                    max_division_steps=2000000, max_extracted_factors=8192,
                    max_certificate_bytes=16000000)
        for name, cap in caps.items():
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= cap:
                raise ValueError(f"invalid bounded limit: {name}")
        if (type(self.max_wall_seconds) not in (int, float)
                or not math.isfinite(self.max_wall_seconds)
                or not 0 < self.max_wall_seconds <= 600):
            raise ValueError("invalid bounded limit: max_wall_seconds")


@dataclass(frozen=True)
class ChartSpec:
    angle_pair: tuple[int, int] = (2, 5)
    square_pair: tuple[int, int] = (1, 3)

    def __post_init__(self):
        for pair in (self.angle_pair, self.square_pair):
            if (type(pair) is not tuple or len(pair) != 2
                    or any(type(i) is not int for i in pair) or pair not in PAIRS):
                raise ValueError("chart pivots must be canonical five-point pairs")
        if set(self.angle_pair) & set(self.square_pair):
            raise ValueError("chart pivot pairs must be disjoint")

    def record(self):
        free = [i for i in range(1, 6) if i not in self.angle_pair]
        other = next(i for i in free if i not in self.square_pair)
        variables = [f"lambda_{i}_{component}" for i in free for component in (0, 1)]
        variables += [f"tilde_{other}_{component}" for component in (0, 1)]
        return dict(angle_pair=list(self.angle_pair), square_pair=list(self.square_pair),
                    variables=variables)


@dataclass(frozen=True)
class ChartResult:
    status: str
    reason: str
    source: SparseExpression
    candidate: SparseExpression
    certificate: dict | None
    work: dict

    @property
    def verified(self):
        return self.status == "verified"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _digest(value):
    return sha256(_canonical(value)).hexdigest()


class _Budget:
    def __init__(self, limits):
        self.limits = limits
        self.started = time.monotonic()
        self.pairs = self.operations = self.divisions = self.factors = 0
        self.peak_support = self.peak_bits = self.peak_degree = 0

    def tick(self, amount=1):
        self.operations += amount
        if self.operations > self.limits.max_operations:
            raise _Stop("max_operations")
        if time.monotonic() - self.started > self.limits.max_wall_seconds:
            raise _Stop("max_wall_seconds")

    def pair(self):
        self.pairs += 1
        if self.pairs > self.limits.max_pair_products:
            raise _Stop("max_pair_products")
        self.tick()

    def coeff(self, value):
        self.tick()
        bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
        self.peak_bits = max(self.peak_bits, bits)
        if bits > self.limits.max_coefficient_bits:
            raise _Stop("max_coefficient_bits")
        return value

    def monomial(self, powers):
        self.tick()
        degree = sum(powers)
        if max(powers, default=0) > self.limits.max_coordinate_exponent:
            raise _Stop("max_coordinate_exponent")
        self.peak_degree = max(self.peak_degree, degree)
        if degree > self.limits.max_total_degree:
            raise _Stop("max_total_degree")

    def support(self, poly):
        self.tick()
        self.peak_support = max(self.peak_support, len(poly))
        if len(poly) > self.limits.max_polynomial_terms:
            raise _Stop("max_polynomial_terms")

    def record(self):
        return dict(schema=WORK_VERSION, monomial_pair_products=self.pairs,
                    operations=self.operations, division_steps=self.divisions,
                    extracted_factors=self.factors, peak_polynomial_support=self.peak_support,
                    peak_coefficient_bits=self.peak_bits, peak_total_degree=self.peak_degree,
                    wall_seconds=time.monotonic() - self.started,
                    native_mcts_actions=0, native_shared_ledger_charged=False)


def _put(out, powers, value, budget):
    budget.monomial(powers)
    previous = out.get(powers)
    if previous is None:
        # Internal coefficient maps contain exact rationals, never None.
        # Reuse an immutable Fraction instead of constructing zero and adding
        # it. Keep historical coercion for other incoming numeric types.
        if type(value) is not Fraction:
            value = Fraction(0) + value
    else:
        value = previous + value
    value = budget.coeff(value)
    if value:
        out[powers] = value
    else:
        out.pop(powers, None)
    budget.support(out)


def _constant(value=1):
    value = Fraction(value)
    return {ZERO: value} if value else {}


def _variable(index):
    return {tuple(int(i == index) for i in range(8)): Fraction(1)}


def _add(left, right, budget, sign=1):
    out = dict(left)
    for powers, coeff in right.items():
        _put(out, powers, sign * coeff, budget)
    budget.support(out)
    return out


def _scale(poly, factor, budget):
    out = {}
    for powers, coeff in poly.items():
        budget.pair()
        _put(out, powers, budget.coeff(coeff * factor), budget)
    return out


def _mul(left, right, budget):
    out = {}
    for a, ca in left.items():
        for b, cb in right.items():
            budget.pair()
            powers = tuple(x + y for x, y in zip(a, b))
            _put(out, powers, budget.coeff(ca * cb), budget)
    return out


def _pow(poly, exponent, budget):
    if type(exponent) is not int or exponent < 0:
        raise ValueError("polynomial exponent must be nonnegative")
    out = _constant()
    while exponent:
        budget.tick()
        if exponent & 1:
            out = _mul(out, poly, budget)
        exponent >>= 1
        if exponent:
            poly = _mul(poly, poly, budget)
    return out


def _lead(poly):
    # Graded lexicographic order: every successful nonconstant division lowers
    # total degree, and exact single-divisor division needs no guessed terms.
    return max(poly, key=lambda powers: (sum(powers), powers))


class _LeadingHeap:
    """Bounded lazy graded-lex index; coefficients remain in the polynomial."""

    def __init__(self, poly):
        self._rebuild(poly)

    @staticmethod
    def _key(powers):
        return (-sum(powers), tuple(-x for x in powers), powers)

    def _rebuild(self, poly):
        self.heap = [self._key(m) for m in poly]
        heapq.heapify(self.heap)
        self.queued = set(poly)

    def changed(self, powers, poly):
        if powers in poly and powers not in self.queued:
            heapq.heappush(self.heap, self._key(powers))
            self.queued.add(powers)
        if len(self.heap) > 2 * len(poly) + 1024:
            self._rebuild(poly)

    def lead(self, poly):
        while self.heap:
            powers = self.heap[0][2]
            if powers in poly:
                return powers
            heapq.heappop(self.heap)
            self.queued.remove(powers)
        raise ValueError("empty leading-term heap")


def _exact_divide(numerator, divisor, budget, *, leading_mode=None):
    # Experimental opt-in only. Arithmetic order, charges and multiply-back
    # verification are identical; existing callers keep the scan algorithm.
    if leading_mode is None:
        leading_mode = getattr(budget, "polynomial_division_mode", "scan-v1")
    if leading_mode not in ("scan-v1", "heap-grlex-v1"):
        raise ValueError("unknown exact-division leading mode")
    if not divisor:
        raise ValueError("zero polynomial divisor")
    pending, quotient = dict(numerator), {}
    lead_d = _lead(divisor)
    index = _LeadingHeap(pending) if leading_mode == "heap-grlex-v1" else None
    while pending:
        budget.tick()
        budget.divisions += 1
        if budget.divisions > budget.limits.max_division_steps:
            raise _Stop("max_division_steps")
        lead_p = index.lead(pending) if index is not None else _lead(pending)
        powers = tuple(a - b for a, b in zip(lead_p, lead_d))
        if min(powers) < 0:
            return None
        coeff = budget.coeff(pending[lead_p] / divisor[lead_d])
        _put(quotient, powers, coeff, budget)
        for m, c in divisor.items():
            budget.pair()
            product_powers = tuple(a + b for a, b in zip(m, powers))
            _put(pending, product_powers, budget.coeff(-coeff * c), budget)
            if index is not None:
                index.changed(product_powers, pending)
    if _mul(quotient, divisor, budget) != numerator:
        raise ValueError("exact quotient multiply-back differs")
    return quotient


def _grade(expression, budget):
    if type(expression) is not SparseExpression:
        raise TypeError("requires exact SparseExpression")
    if expression.term_count > budget.limits.max_input_terms:
        raise _Stop("max_input_terms")
    require_exact_sparse_expression(expression)
    c = expression.context
    if (c.n_particles != 5 or c.dimension != 4 or not c.massless
            or not c.total_momentum_zero or c.metric != "+---" or c.epsilon0123 != 1):
        raise _Unsupported("requires native massless momentum-conserving five-point context")
    if expression.term_count > budget.limits.max_input_terms:
        raise _Stop("max_input_terms")
    grades = set()
    for term in expression.terms:
        budget.coeff(term.coefficient)
        a = s = 0
        for bracket, exponent in term.powers:
            budget.tick()
            if type(bracket) is not Bracket or bracket not in BRACKETS:
                raise _Unsupported("requires rational bracket-only expression")
            if abs(exponent) > budget.limits.max_bracket_exponent:
                raise _Stop("max_bracket_exponent")
            if bracket.kind == "a":
                a += exponent
            else:
                s += exponent
        grades.add((a, s))
    if len(grades) > 1:
        raise _Unsupported("angle and square degrees must each be termwise uniform")
    return next(iter(grades), (0, 0))


def select_chart(source):
    """Choose disjoint pivots using only source denominator multiplicities."""
    counts = {b: 0 for b in BRACKETS}
    for term in source.terms:
        for b, e in term.powers:
            if b in counts and e < 0:
                counts[b] -= e
    choices = []
    for a in PAIRS:
        for s in PAIRS:
            if not set(a) & set(s):
                ca, cs = counts[Bracket("a", *a)], counts[Bracket("s", *s)]
                choices.append((-(ca + cs), -min(ca, cs), a, s))
    _, _, a, s = min(choices)
    return ChartSpec(a, s)


def _chart_images(spec, budget):
    """Fix two independent GL(2) frames, then solve momentum polynomially."""
    p, q = spec.angle_pair
    r, s = spec.square_pair
    free = tuple(i for i in range(1, 6) if i not in (p, q))
    other = next(i for i in free if i not in (r, s))
    lam = {p: (_constant(), {}), q: ({}, _constant())}
    lam.update({i: (_variable(2*k), _variable(2*k+1)) for k, i in enumerate(free)})
    tilde = {r: (_constant(), {}), s: ({}, _constant()),
             other: (_variable(6), _variable(7))}
    for removed, row in ((p, 0), (q, 1)):
        components = []
        for col in (0, 1):
            value = {}
            for i in free:
                value = _add(value, _mul(lam[i][row], tilde[i][col], budget), budget, -1)
            components.append(value)
        tilde[removed] = tuple(components)
    images = {}
    for bracket in BRACKETS:
        vectors = lam if bracket.kind == "a" else tilde
        u, v = vectors[bracket.i], vectors[bracket.j]
        det = _add(_mul(u[0], v[1], budget), _mul(u[1], v[0], budget), budget, -1)
        images[bracket] = _scale(det, -1, budget) if bracket.kind == "a" else det
        if not images[bracket]:
            raise ValueError("chart unexpectedly annihilated a generic bracket")
    return images


def _chart_fraction(expression, images, budget):
    denominator_powers = {b: 0 for b in BRACKETS}
    for term in expression.terms:
        for b, exponent in term.powers:
            denominator_powers[b] = max(denominator_powers[b], -exponent)
    denominator = _constant()
    for b, exponent in denominator_powers.items():
        if exponent:
            denominator = _mul(denominator, _pow(images[b], exponent, budget), budget)
    numerator = {}
    for term in expression.terms:
        powers = dict(term.powers)
        value = _constant(term.coefficient)
        for b in BRACKETS:
            exponent = powers.get(b, 0) + denominator_powers[b]
            if exponent:
                value = _mul(value, _pow(images[b], exponent, budget), budget)
        numerator = _add(numerator, value, budget)
    if not denominator:
        raise ValueError("generic denominator became the zero polynomial")
    return numerator, denominator, denominator_powers


def _reconstruct(source, grade, spec, images, numerator, denominator_powers, budget):
    if not numerator:
        return SparseExpression.zero(source.context)
    angle, square = Bracket("a", *spec.angle_pair), Bracket("s", *spec.square_pair)
    remaining = numerator
    powers = {b: -e for b, e in denominator_powers.items() if b not in (angle, square)}
    for b in BRACKETS:
        if b in (angle, square):
            continue
        while remaining and set(remaining) != {ZERO}:
            quotient = _exact_divide(remaining, images[b], budget)
            if quotient is None:
                break
            budget.factors += 1
            if budget.factors > budget.limits.max_extracted_factors:
                raise _Stop("max_extracted_factors")
            remaining = quotient
            powers[b] += 1
    if set(remaining) != {ZERO}:
        raise _Unsupported("nonconstant coordinate remainder after bounded bracket extraction")
    powers[angle] = grade[0] - sum(e for b, e in powers.items() if b.kind == "a")
    powers[square] = grade[1] - sum(e for b, e in powers.items() if b.kind == "s")
    if any(abs(e) > budget.limits.max_bracket_exponent for e in powers.values()):
        raise _Stop("max_bracket_exponent")
    # a_pq maps to -1; its common-denominator constant must also be restored.
    sign = -1 if (powers[angle] + denominator_powers[angle]) % 2 else 1
    coeff = budget.coeff(sign * remaining[ZERO])
    return SparseExpression((LaurentMonomial.from_mapping(coeff, powers),), context=source.context)


def _domain(spec, source, candidate):
    denominators = sorted({(b.kind, b.i, b.j) for expr in (source, candidate)
                           for term in expr.terms for b, e in term.powers if e < 0})
    return dict(scope="generic-complex-momentum-conserving-rational-identity",
                angle_convention="negative-undotted-determinant",
                square_convention="positive-dotted-determinant",
                nonzero_chart_pivots=[["a", *spec.angle_pair], ["s", *spec.square_pair]],
                nonzero_input_and_output_denominator_brackets=[list(b) for b in denominators],
                singular_boundary_values_certified=False)


def _expression_record(expression):
    return json.loads(expression.canonical_bytes)


def _certificate(source, candidate, grade, spec, selection, limits):
    body = dict(schema=CERTIFICATE_VERSION, algorithm=VERSION,
                source=_expression_record(source), source_digest=source.digest_hex,
                candidate=_expression_record(candidate), candidate_digest=candidate.digest_hex,
                grade=list(grade), chart=spec.record(), chart_selection=selection,
                domain=_domain(spec, source, candidate), limits=asdict(limits))
    return {**body, "digest": _digest(body)}


def _decode_expression(record, budget):
    # Bound native decoder inputs before constructing any IR object.
    if type(record) is not dict or set(record) != {"canonicalization", "context", "ir", "terms"}:
        raise ValueError("invalid expression record")
    terms = record["terms"]
    if type(terms) is not list or len(terms) > budget.limits.max_input_terms:
        raise ValueError("expression record term bound")
    for term in terms:
        budget.tick()
        if type(term) is not list or len(term) != 3:
            raise ValueError("invalid monomial record")
        for coeff in term[:2]:
            if type(coeff) is not int or abs(coeff).bit_length() > budget.limits.max_coefficient_bits:
                raise ValueError("invalid or oversized coefficient")
        if term[1] <= 0 or type(term[2]) is not list or len(term[2]) > 20:
            raise ValueError("invalid powers record")
        for pair in term[2]:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("invalid atom power")
            atom, exponent = pair
            if (type(atom) is not list or len(atom) != 4 or atom[0] != "bracket"
                    or atom[1] not in ("a", "s") or any(type(i) is not int for i in atom[2:])
                    or tuple(atom[2:]) not in PAIRS or type(exponent) is not int
                    or abs(exponent) > budget.limits.max_bracket_exponent):
                raise ValueError("invalid bracket-only power")
    expression = expression_from_canonical_json(_canonical(record))
    if _expression_record(expression) != record:
        raise ValueError("noncanonical expression record")
    return expression


def _verify_body(body, budget):
    fields = {"schema", "algorithm", "source", "source_digest", "candidate", "candidate_digest",
              "grade", "chart", "chart_selection", "domain", "limits", "digest"}
    if (type(body) is not dict or set(body) != fields or body["schema"] != CERTIFICATE_VERSION
            or body["algorithm"] != VERSION):
        raise ValueError("unsupported chart certificate contract")
    if body["digest"] != _digest({k: v for k, v in body.items() if k != "digest"}):
        raise ValueError("chart certificate digest differs")
    source, candidate = (_decode_expression(body[name], budget) for name in ("source", "candidate"))
    grade, candidate_grade = _grade(source, budget), _grade(candidate, budget)
    if candidate.term_count > 1 or source.context != candidate.context:
        raise ValueError("certificate output must be a native monomial or zero in the same context")
    if (type(body["grade"]) is not list or len(body["grade"]) != 2
            or any(type(v) is not int for v in body["grade"])
            or body["grade"] != list(grade) or (not candidate.is_zero and candidate_grade != grade)
            or body["source_digest"] != source.digest_hex or body["candidate_digest"] != candidate.digest_hex):
        raise ValueError("certificate source/candidate grade or digest differs")
    chart = body["chart"]
    if type(chart) is not dict or set(chart) != {"angle_pair", "square_pair", "variables"}:
        raise ValueError("invalid chart record")
    if any(type(chart[k]) is not list for k in chart):
        raise ValueError("invalid chart pair record")
    spec = ChartSpec(tuple(chart["angle_pair"]), tuple(chart["square_pair"]))
    if chart != spec.record():
        raise ValueError("chart variable order differs")
    if body["chart_selection"] == SELECTION_VERSION:
        if spec != select_chart(source):
            raise ValueError("input-only chart selection differs")
    elif body["chart_selection"] != "explicit-disjoint-pivots-v1":
        raise ValueError("unsupported chart selection")
    if _canonical(body["domain"]) != _canonical(_domain(spec, source, candidate)):
        raise ValueError("generic chart domain differs")
    # Fresh dictionary, common denominators, source numerator and candidate
    # numerator: no normalized polynomial or discovery quotient is trusted.
    images = _chart_images(spec, budget)
    p, d, _ = _chart_fraction(source, images, budget)
    q, e, _ = _chart_fraction(candidate, images, budget)
    residual = _add(_mul(p, e, budget), _mul(q, d, budget), budget, -1)
    if residual:
        raise ValueError("fresh exact polynomial cross-product is nonzero")
    budget.tick()
    return source, candidate


def _plain_document(value, budget):
    # Bound a caller-supplied dict before serialization; reject cycles by depth.
    pending = [(value, 0)]
    nodes = 0
    node_cap = min(500000, budget.limits.max_certificate_bytes)
    while pending:
        node, depth = pending.pop()
        budget.tick()
        nodes += 1
        if depth > 16 or nodes > node_cap:
            raise ValueError("bounded JSON tree exceeded")
        kind = type(node)
        if kind in (dict, list):
            if len(node) > node_cap or len(pending) + len(node) > node_cap:
                raise ValueError("bounded JSON container exceeded")
            if kind is dict:
                if any(type(key) is not str or len(key) > 128 for key in node):
                    raise ValueError("invalid plain JSON object key")
                pending.extend((child, depth + 1) for child in node.values())
            else:
                pending.extend((child, depth + 1) for child in node)
        elif kind is str:
            if len(node) > budget.limits.max_certificate_bytes:
                raise ValueError("bounded JSON string exceeded")
        elif kind is int:
            if abs(node).bit_length() > max(64, budget.limits.max_coefficient_bits):
                raise ValueError("bounded JSON integer exceeded")
        elif kind is float:
            if not math.isfinite(node):
                raise ValueError("nonfinite plain JSON number")
        elif kind not in (bool, type(None)):
            raise ValueError("certificate must contain only plain JSON values")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def verify_chart_certificate(document, *, limits=None):
    """Fresh exact verification; malformed/false documents raise ValueError.

    Resource exhaustion raises ValueError with a censored reason, never True.
    The caller's limits cannot be enlarged by the certificate's budget claims.
    """
    limits = ChartLimits() if limits is None else limits
    if type(limits) is not ChartLimits:
        raise TypeError("requires exact ChartLimits")
    budget = _Budget(limits)
    try:
        if type(document) is dict:
            _plain_document(document, budget)
            raw = _canonical(document)
        elif type(document) is str:
            if len(document) > limits.max_certificate_bytes:
                raise ValueError("certificate byte bound")
            raw = document.encode("utf-8")
        elif type(document) is bytes:
            raw = document
        else:
            raise ValueError("certificate must be plain JSON")
        if len(raw) > limits.max_certificate_bytes:
            raise ValueError("certificate byte bound")
        body = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        _plain_document(body, budget)
        claimed = ChartLimits(**body["limits"])
        limits = ChartLimits(**{key: min(value, getattr(claimed, key)) for key, value in asdict(limits).items()})
        if len(raw) > limits.max_certificate_bytes:
            raise ValueError("certificate claimed byte bound")
        budget.limits = limits
        budget.tick()
        source, candidate = _verify_body(body, budget)
    except (_Stop, _Unsupported) as exc:
        raise ValueError(f"chart verification censored or unsupported: {exc}") from exc
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed bounded chart certificate") from exc
    receipt = dict(verified=True, certificate_digest=body["digest"], source_digest=source.digest_hex,
                   candidate_digest=candidate.digest_hex, domain=body["domain"])
    try:
        budget.tick()
    except _Stop as exc:
        raise ValueError(f"chart verification censored: {exc}") from exc
    receipt["work"] = budget.record()
    return receipt


def normalize_spinor_chart(source, *, limits=None, chart=None):
    """Attempt one target-blind monomial/zero reconstruction, including proof.

    On unsupported input, incomplete reconstruction or a resource guard,
    ``candidate is source`` and ``certificate is None``. This is a bounded
    feasibility option, not a complete rational normal-form algorithm.
    """
    limits = ChartLimits() if limits is None else limits
    if type(limits) is not ChartLimits or (chart is not None and type(chart) is not ChartSpec):
        raise TypeError("requires exact ChartLimits and ChartSpec")
    budget = _Budget(limits)
    try:
        grade = _grade(source, budget)
        spec = select_chart(source) if chart is None else chart
        selection = SELECTION_VERSION if chart is None else "explicit-disjoint-pivots-v1"
        images = _chart_images(spec, budget)
        numerator, _, denominator_powers = _chart_fraction(source, images, budget)
        candidate = _reconstruct(source, grade, spec, images, numerator, denominator_powers, budget)
        _grade(candidate, budget)
        certificate = _certificate(source, candidate, grade, spec, selection, limits)
        if len(_canonical(certificate)) > limits.max_certificate_bytes:
            raise _Stop("max_certificate_bytes")
        _verify_body(certificate, budget)
        budget.tick()
        return ChartResult("verified", "fresh exact identity on declared generic patch",
                           source, candidate, certificate, budget.record())
    except _Stop as exc:
        return ChartResult("censored", str(exc), source, source, None, budget.record())
    except _Unsupported as exc:
        return ChartResult("unsupported", str(exc), source, source, None, budget.record())
    except ValueError as exc:
        return ChartResult("unsupported", f"invalid input or exact verification failed: {exc}",
                           source, source, None, budget.record())


__all__ = ["VERSION", "CERTIFICATE_VERSION", "WORK_VERSION", "SELECTION_VERSION",
           "ChartLimits", "ChartSpec", "ChartResult", "select_chart",
           "normalize_spinor_chart", "verify_chart_certificate"]
