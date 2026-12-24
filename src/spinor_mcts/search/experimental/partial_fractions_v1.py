"""Bounded exact partial fractions in one coordinate over a rational function field.

Experimental algebra kernel, not an admitted search action. Uses only the supplied
numerator/factors. All factors depending on the chosen coordinate must be linear;
repeated and proportional factors are merged over the coefficient field. Other
coordinates remain symbolic, including nonconstant leading coefficients. A result
is a proposal until independently cross-multiplied (and, for native expressions,
freshly proved on the original chart/domain by the caller).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb

from . import general_spinor_chart_v2_2 as chart

VERSION = 'bounded-exact-coordinate-partial-fractions-v1'


@dataclass(frozen=True)
class PartialFractionLimits:
    max_factors: int = 32
    max_multiplicity: int = 16
    max_univariate_degree: int = 64
    max_output_blocks: int = 128

    def __post_init__(self):
        for name, cap in [('max_factors', 64), ('max_multiplicity', 64),
                          ('max_univariate_degree', 256), ('max_output_blocks', 512)]:
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= cap:
                raise ValueError('invalid partial fraction limit: ' + name)


@dataclass(frozen=True)
class CoordinateFraction:
    numerator: dict
    factors: tuple  # (polynomial, positive exponent); not a serialized proof


@dataclass(frozen=True)
class PartialFractionResult:
    version: str
    axis: int
    terms: tuple[CoordinateFraction, ...]
    pole_multiplicities: tuple[int, ...]
    polynomial_degree: int
    # Leading coefficients/resultants divided by during construction. These
    # remain explicit even when subsequent exact cancellations remove them.
    nonzero_assumptions: tuple[dict, ...]


def _validate_poly(poly, dimension, work):
    if type(poly) is not dict:
        raise TypeError('polynomial must be an exact dict')
    work.support(poly)
    result = {}
    for powers, value in poly.items():
        work.tick()
        if (type(powers) is not tuple or len(powers) != dimension
                or any(type(p) is not int or p < 0 for p in powers)):
            raise ValueError('invalid polynomial monomial')
        if type(value) not in (int, Fraction) or not value:
            raise ValueError('requires nonzero exact rational coefficients')
        work.monomial(powers)
        result[powers] = work.coeff(Fraction(value))
    return result


def _key(poly):
    return tuple(sorted(poly.items()))


class _Field:
    def __init__(self, dimension, work, limits):
        self.dimension, self.work, self.limits = dimension, work, limits
        self.zero_key = (0,) * dimension
        self.assumptions = {}

    def constant(self, value=1):
        self.work.tick()
        return CoordinateFraction({self.zero_key: self.work.coeff(Fraction(value))} if value else {}, ())

    def power_poly(self, p, exponent):
        result = {self.zero_key: Fraction(1)}
        while exponent:
            self.work.tick()
            if exponent & 1:
                result = chart._mul(result, p, self.work)
            exponent >>= 1
            if exponent:
                p = chart._mul(p, p, self.work)
        return result

    def make(self, numerator, factors=()):
        """Normalize scalar/monomial factors and cancel exact whole divisors."""
        w = self.work
        if len(factors) > self.limits.max_factors * 2:
            raise chart._Stop('partial_fraction_factor_count')
        n, denominator = dict(numerator), {}
        def insert(p, exponent):
            if p == {self.zero_key: Fraction(1)}:
                return
            key = _key(p)
            count = denominator.get(key, (None, 0))[1] + exponent
            if count > self.limits.max_univariate_degree:
                raise chart._Stop('partial_fraction_factor_power')
            denominator[key] = (p, count)
            if len(denominator) > self.limits.max_factors:
                raise chart._Stop('partial_fraction_factor_count')
        for poly, exponent in factors:
            w.tick()
            if not poly:
                raise ValueError('zero denominator polynomial')
            lead = poly[chart._poly._lead(poly)]
            n = chart._scale(n, w.coeff(lead ** -exponent), w)
            p = chart._scale(poly, 1 / lead, w)
            shift = tuple(min(m[j] for m in p) for j in range(self.dimension))
            for j, power in enumerate(shift):
                w.tick()
                if power:
                    insert({tuple(int(i == j) for i in range(self.dimension)): Fraction(1)}, power * exponent)
            p = {tuple(a-b for a, b in zip(m, shift)): c for m, c in p.items()}
            insert(p, exponent)
        if not n:
            return self.constant(0)
        remaining = []
        for key in sorted(denominator):
            p, exponent = denominator[key]
            while exponent:
                q = chart._divide(n, p, w)
                if q is None:
                    break
                n, exponent = q, exponent - 1
            if exponent:
                remaining.append((p, exponent))
        return CoordinateFraction(n, tuple(remaining))

    def add(self, left, right, sign=1):
        self.work.tick()
        common = {}
        maps = []
        for value in (left, right):
            mapping = {_key(p): (p, exponent) for p, exponent in value.factors}
            maps.append(mapping)
            for key, (p, exponent) in mapping.items():
                common[key] = (p, max(exponent, common.get(key, (None, 0))[1]))
        numerators = []
        for value, mapping in zip((left, right), maps):
            n = value.numerator
            for key, (p, exponent) in sorted(common.items()):
                delta = exponent - mapping.get(key, (None, 0))[1]
                if delta:
                    n = chart._mul(n, self.power_poly(p, delta), self.work)
            numerators.append(n)
        return self.make(chart._add(*numerators, self.work, sign), tuple(common.values()))

    def multiply(self, left, right):
        return self.make(chart._mul(left.numerator, right.numerator, self.work), left.factors + right.factors)

    def inverse(self, value):
        if not value.numerator:
            raise ValueError('zero coefficient-field divisor')
        self.assumptions[_key(value.numerator)] = dict(value.numerator)
        numerator = {self.zero_key: Fraction(1)}
        for p, exponent in value.factors:
            numerator = chart._mul(numerator, self.power_poly(p, exponent), self.work)
        return self.make(numerator, ((value.numerator, 1),))

    def power(self, value, exponent):
        result = self.constant()
        while exponent:
            self.work.tick()
            if exponent & 1:
                result = self.multiply(result, value)
            exponent >>= 1
            if exponent:
                value = self.multiply(value, value)
        return result


def _coefficients(poly, axis, field):
    rows = {}
    for monomial, value in poly.items():
        field.work.tick()
        exponent = monomial[axis]
        if exponent > field.limits.max_univariate_degree:
            raise chart._Stop('partial_fraction_degree')
        key = tuple(0 if j == axis else p for j, p in enumerate(monomial))
        rows.setdefault(exponent, {})[key] = value
    return [field.make(rows.get(i, {})) for i in range(max(rows, default=0) + 1)]


def _trim(values):
    while values and not values[-1].numerator:
        values.pop()
    return values


def _convolve(a, b, field, cap):
    if not a or not b:
        return []
    out = [field.constant(0) for _ in range(min(len(a) + len(b) - 1, cap))]
    for i, left in enumerate(a):
        for j, right in enumerate(b[:max(0, cap-i)]):
            field.work.tick()
            out[i+j] = field.add(out[i+j], field.multiply(left, right))
    return _trim(out)


def decompose_linear_factors(numerator, factors, *, axis, dimension, work, limits=None):
    """Exact partial fraction proposal; rejects unsupported nonlinear factors.

    ``work`` is the existing chart budget/lease counter, shared with the caller.
    No new time/work allowance is created. Censoring propagates; no partial
    decomposition is returned as a completed result.
    """
    limits = limits or PartialFractionLimits()
    if type(limits) is not PartialFractionLimits:
        raise TypeError('requires partial fraction limits')
    if type(dimension) is not int or not 1 <= dimension <= 14:
        raise ValueError('invalid coordinate dimension')
    if type(axis) is not int or not 0 <= axis < dimension:
        raise ValueError('invalid partial fraction axis')
    if type(factors) not in (list, tuple) or len(factors) > limits.max_factors:
        raise ValueError('invalid denominator factor collection')
    field = _Field(dimension, work, limits)
    numerator = _validate_poly(numerator, dimension, work)
    scale = field.constant()
    poles = []  # (normalized root constant r in x+r, original poly, a, multiplicity)
    for raw_poly, multiplicity in factors:
        work.tick()
        if type(multiplicity) is not int or not 1 <= multiplicity <= limits.max_multiplicity:
            raise ValueError('invalid denominator multiplicity')
        poly = _validate_poly(raw_poly, dimension, work)
        if not poly:
            raise ValueError('zero denominator polynomial')
        c = _coefficients(poly, axis, field)
        if len(c) == 1:
            scale = field.multiply(scale, field.power(field.inverse(c[0]), multiplicity))
            continue
        if len(c) != 2:
            raise chart._Unsupported('denominator nonlinear in selected coordinate')
        a, b = c[1], c[0]
        inverse_a = field.inverse(a)
        root = field.multiply(b, inverse_a)
        scale = field.multiply(scale, field.power(inverse_a, multiplicity))
        for index, (old_root, old_poly, old_a, count) in enumerate(poles):
            if not field.add(root, old_root, -1).numerator:
                count += multiplicity
                if count > limits.max_multiplicity:
                    raise chart._Stop('partial_fraction_merged_multiplicity')
                poles[index] = (old_root, old_poly, old_a, count)
                break
        else:
            poles.append((root, poly, a, multiplicity))
    degree = sum(p[3] for p in poles)
    if degree > limits.max_univariate_degree:
        raise chart._Stop('partial_fraction_degree')
    n = _trim([field.multiply(c, scale) for c in _coefficients(numerator, axis, field)])
    denominator = [field.constant()]
    for root, _, _, multiplicity in poles:
        for _ in range(multiplicity):
            denominator = _convolve(denominator, [root, field.constant()], field, degree+1)
    # Monic univariate long division over Q(other coordinates).
    quotient = [field.constant(0) for _ in range(max(0, len(n)-degree))]
    while n and len(n) >= len(denominator):
        work.tick()
        offset = len(n)-len(denominator)
        lead = n[-1]  # denominator leading coefficient is exactly one
        quotient[offset] = lead
        for i, coefficient in enumerate(denominator):
            n[offset+i] = field.add(n[offset+i], field.multiply(lead, coefficient), -1)
        _trim(n)
    _trim(quotient)
    terms = []
    def append(value, extra=(), power=0):
        if not value.numerator:
            return
        poly = {}
        for monomial, coefficient in value.numerator.items():
            shifted = tuple(p+power if j == axis else p for j, p in enumerate(monomial))
            work.monomial(shifted)
            poly[shifted] = coefficient
        term = field.make(poly, value.factors + extra)
        if term.numerator:
            terms.append(term)
            if len(terms) > limits.max_output_blocks:
                raise chart._Stop('partial_fraction_output_blocks')
    for power, value in enumerate(quotient):
        append(value, power=power)
    for index, (root, poly, a, multiplicity) in enumerate(poles):
        negative_root = field.multiply(field.constant(-1), root)
        powers = [field.constant()]
        for _ in range(max(0, len(n)-1)):
            powers.append(field.multiply(powers[-1], negative_root))
        series_n = [field.constant(0) for _ in range(multiplicity)]
        for d, coefficient in enumerate(n):
            for j in range(min(d+1, multiplicity)):
                value = field.multiply(coefficient, field.multiply(field.constant(comb(d,j)), powers[d-j]))
                series_n[j] = field.add(series_n[j], value)
        series_d = [field.constant()]
        for other, (other_root, _, _, count) in enumerate(poles):
            if other == index:
                continue
            delta = field.add(other_root, root, -1)
            for _ in range(count):
                series_d = _convolve(series_d, [delta, field.constant()], field, multiplicity)
        inverse0 = field.inverse(series_d[0])
        inverse = [inverse0]
        for j in range(1, multiplicity):
            coefficient = field.constant(0)
            for k in range(1, min(j+1, len(series_d))):
                coefficient = field.add(coefficient, field.multiply(series_d[k], inverse[j-k]))
            inverse.append(field.multiply(field.constant(-1), field.multiply(inverse0, coefficient)))
        series = _convolve(series_n, inverse, field, multiplicity)
        for j, residue in enumerate(series):
            power = multiplicity-j
            # monic pole x+r=L/a; restore original polynomial L and a**power.
            append(field.multiply(residue, field.power(a, power)), ((poly, power),))
    work.tick()
    return PartialFractionResult(VERSION, axis, tuple(terms), tuple(p[3] for p in poles),
                                 len(quotient)-1, tuple(field.assumptions[k] for k in sorted(field.assumptions)))


def verify_coordinate_identity(numerator, factors, terms, *, dimension, work, limits=None, leading_rejection=False, diagnostics=None):
    """Fresh exact polynomial cross multiplication, independent of decomposition.

    This verifies the coordinate rational identity only. It does not certify the
    original spinor input, its chart domain, provenance, timing or search claims.
    """
    if type(leading_rejection) is not bool:
        raise ValueError('leading_rejection must be boolean')
    limits = limits or PartialFractionLimits()
    if type(dimension) is not int or not 1 <= dimension <= 14:
        raise ValueError('invalid coordinate dimension')
    if type(terms) not in (tuple, list) or len(terms) > limits.max_output_blocks:
        raise ValueError('invalid identity output blocks')
    field = _Field(dimension, work, limits)
    source = _validate_poly(numerator, dimension, work)
    def factor_map(rows):
        if type(rows) not in (tuple, list) or len(rows) > limits.max_factors:
            raise ValueError('invalid identity denominator factors')
        mapping = {}
        for p, exponent in rows:
            if type(exponent) is not int or not 1 <= exponent <= limits.max_univariate_degree:
                raise ValueError('invalid identity denominator exponent')
            p = _validate_poly(p, dimension, work)
            if not p:
                raise ValueError('zero identity denominator')
            key = _key(p)
            count = exponent + mapping.get(key, (None, 0))[1]
            if count > limits.max_univariate_degree:
                raise chart._Stop('partial_fraction_proof_factor_power')
            mapping[key] = (p, count)
        return mapping
    # A product of the maximum multiplicities of byte-identical factors is a
    # valid common denominator even without polynomial factorization/GCD.
    # Revalidate every operand; share no residue/series/division caches.
    rows = [(source, factor_map(factors), 1)]
    for term in terms:
        if type(term) is not CoordinateFraction:
            raise TypeError('requires exact coordinate fraction')
        rows.append((_validate_poly(term.numerator, dimension, work), factor_map(term.factors), -1))
    common = {}
    for _, mapping, _ in rows:
        for key, (p, exponent) in mapping.items():
            work.tick()
            common[key] = (p, max(exponent, common.get(key, (None, 0))[1]))
            if len(common) > limits.max_factors:
                raise chart._Stop('partial_fraction_proof_factor_count')
    if leading_rejection:
        # A nonzero coefficient at the largest product-leading monomial
        # disproves equality. If it cancels, lower terms remain unknown.
        largest = None
        leading_coefficient = Fraction(0)
        factor_leads = {}
        for key, (p, _) in common.items():
            work.tick(len(p) * dimension)
            monomial = chart._poly._lead(p)
            factor_leads[key] = (monomial, p[monomial])
        for n, mapping, sign in rows:
            if not n:
                continue
            work.tick(len(n) * dimension)
            leading = chart._poly._lead(n)
            powers = list(leading)
            coefficient = work.coeff(sign * n[leading])
            for key, (_, exponent) in common.items():
                missing = exponent - mapping.get(key, (None, 0))[1]
                if missing:
                    monomial, value = factor_leads[key]
                    powers = [a + missing*b for a,b in zip(powers, monomial)]
                    coefficient = work.coeff(coefficient * value**missing)
            work.monomial(tuple(powers))
            order = (sum(powers), tuple(powers))
            if largest is None or order > largest:
                largest, leading_coefficient = order, coefficient
            elif order == largest:
                leading_coefficient = work.coeff(leading_coefficient + coefficient)
        if diagnostics is not None:
            diagnostics['leading_checks'] = diagnostics.get('leading_checks', 0) + 1
        if leading_coefficient:
            if diagnostics is not None:
                diagnostics['leading_rejections'] = diagnostics.get('leading_rejections', 0) + 1
            return False
    difference = {}
    for n, mapping, sign in rows:
        for key, (p, exponent) in sorted(common.items()):
            missing = exponent - mapping.get(key, (None, 0))[1]
            if missing:
                n = chart._mul(n, field.power_poly(p, missing), work)
        difference = chart._add(difference, n, work, sign)
    work.tick()
    return not difference
