"""Exact chart fractions with session-local polynomial IDs and pole scheduling."""
from collections import defaultdict
from fractions import Fraction
import time

from flint import fmpz_mpoly
from flint.utils.flint_exceptions import DomainError

from spinor_mcts.evaluation.loop_minor_factored import Factored
from .chart_arithmetic import DenominatorGrouped


class PoleByPole(DenominatorGrouped):
    """Store the numerator as a lazy product and the denominator as irreducible poles.

    Positive powers may hold opaque polynomials. Negative powers always refer
    to irreducibles. Only inversion needs to factor an opaque numerator.
    """

    @classmethod
    def fresh_context(cls):
        session = super().fresh_context()
        session.factor_index = defaultdict(list)
        session.decompositions = {}
        session.last_progress = 0.0
        session.work = 0
        session.telemetry = dict(peak_terms=0, pole_groups=0, pole_groups_reduced=0,
                                 exact_divisions=0, cancellations=0, factorizations=0,
                                 factored_input_terms=0, largest_factored_polynomial=0,
                                 peak_summands=0)
        return session

    @classmethod
    def bounded(cls, poly):
        terms = len(poly)
        cls.telemetry['peak_terms'] = max(cls.telemetry['peak_terms'], terms)
        cls.work += 1
        if cls.work % 256 == 0:
            cls.publish_progress()
        if terms > cls.maximum_terms:
            cls.publish_progress(force=True)
            raise RuntimeError(f'factored polynomial capacity: {terms} terms exceeds {cls.maximum_terms}')
        return poly

    @classmethod
    def publish_progress(cls, *, force=False):
        started = time.monotonic()
        if getattr(cls, 'progress', None) and (force or started - cls.last_progress >= 1):
            cls.progress('pole_sum', node=getattr(cls, 'current_node', None))
            cls.last_progress = started

    @classmethod
    def intern(cls, poly):
        # FLINT polynomials are unhashable. For large opaque numerators avoid
        # copying their support into Python just to index them.
        key = (len(poly), int(poly.leading_coefficient()), tuple(poly.degrees()))
        matching = cls.factor_index[key]
        for idx in matching:
            if cls.factors[idx] == poly:
                return idx
        idx = len(cls.factors)
        cls.factors[idx] = poly
        matching.append(idx)
        return idx

    @classmethod
    def irreducibles(cls, idx):
        if idx not in cls.decompositions:
            poly = cls.factors[idx]
            cls.telemetry['factorizations'] += 1
            cls.telemetry['factored_input_terms'] += len(poly)
            cls.telemetry['largest_factored_polynomial'] = max(len(poly), cls.telemetry['largest_factored_polynomial'])
            c, factors = poly.factor()
            parts = {}
            for f, exp in factors:
                index = cls.intern(f)
                cls.decompositions[index] = (1, {index: 1})
                parts[index] = int(exp)
            cls.decompositions[idx] = int(c), parts
        return cls.decompositions[idx]

    def __init__(self, value, denominator=1):
        cls = type(self)
        if isinstance(value, fmpz_mpoly):
            cls.context = value.context()
            self.scalar, self.powers = self.polynomial_parts(value, factor_small=True)
        elif isinstance(value, cls):
            self.scalar, self.powers = value.scalar, dict(value.powers)
        else:
            self.scalar, self.powers = Fraction(value), {}
        if denominator != 1:
            quotient = self * cls(denominator)**-1
            self.scalar, self.powers = quotient.scalar, quotient.powers

    @classmethod
    def polynomial_parts(cls, poly, *, factor_small):
        cls.bounded(poly)
        if poly.is_constant():
            return Fraction(int(poly.leading_coefficient()) if poly else 0), {}
        content, primitive = poly.primitive()
        if primitive.leading_coefficient() < 0:
            content, primitive = -content, -primitive
        idx = cls.intern(primitive)
        if factor_small and len(poly) <= 64:
            c, factors = cls.irreducibles(idx)
            return Fraction(int(content) * c), factors.copy()
        return Fraction(int(content)), {idx: 1}

    def __pow__(self, exp):
        if exp >= 0:
            return super().__pow__(exp)
        cls = type(self)
        if not self.scalar:
            raise ZeroDivisionError('identically zero chart denominator')
        scalar = self.scalar**exp
        powers = defaultdict(int)
        for idx, power in self.powers.items():
            p = exp * power
            if p < 0:
                content, factors = cls.irreducibles(idx)
                scalar *= Fraction(content)**p
                for factor, exponent in factors.items():
                    powers[factor] += p * exponent
            else:
                powers[idx] += p
        return cls.build(scalar, powers)

    @classmethod
    def reduce_polynomial(cls, numerator, powers, priority=()):
        poles = sorted((idx for idx in powers if powers[idx] < 0),
                       key=lambda idx: (idx not in priority, len(cls.factors[idx]), idx))
        degrees = numerator.degrees()
        for idx in poles:
            factor = cls.factors[idx]
            factor_degrees = factor.degrees()
            while powers[idx] < 0 and all(a >= b for a, b in zip(degrees, factor_degrees)):
                cls.telemetry['exact_divisions'] += 1
                try:
                    quotient = numerator / factor
                except DomainError:
                    break
                numerator = cls.bounded(quotient)
                degrees = numerator.degrees()
                powers[idx] += 1
                cls.telemetry['cancellations'] += 1
        return numerator

    @classmethod
    def finish_sum(cls, summed, denominator, common, priority=()):
        if not summed:
            return cls(0)
        powers = dict(common)
        summed = cls.reduce_polynomial(summed, powers, priority)
        content, residual = cls.polynomial_parts(summed, factor_small=True)
        for idx, exp in residual.items():
            powers[idx] = powers.get(idx, 0) + exp
        return cls.build(content / denominator, powers).cross_cancel()

    def cross_cancel(self, discard_history=False):
        cls = type(self)
        # Shared factors cancel in the power map. Test each opaque positive
        # polynomial independently instead of expanding their full product.
        powers = {idx: exp for idx, exp in self.powers.items() if exp < 0}
        if not powers:
            return self
        scalar = self.scalar
        positives = defaultdict(int)
        for idx, exp in self.powers.items():
            if exp <= 0:
                continue
            if cls.decompositions.get(idx) == (1, {idx: 1}):
                positives[idx] += exp
                continue
            poly = cls.factors[idx]
            for copy in range(exp):
                reduced = cls.reduce_polynomial(poly, powers)
                content, residual = cls.polynomial_parts(reduced, factor_small=False)
                scalar *= content
                for key, count in residual.items():
                    positives[key] += count
                if reduced == poly or not any(p < 0 for p in powers.values()):
                    positives[idx] += exp - copy - 1
                    break
        powers.update({idx: powers.get(idx, 0) + exp for idx, exp in positives.items()})
        return cls.build(scalar, powers)

    def __add__(self, other):
        other = self.coerce(other)
        if not self.scalar or not other.scalar:
            return self if self.scalar else other
        return type(self)._bulk_sum([self, other], priority={
            k for k in self.powers.keys() | other.powers.keys()
            if self.powers.get(k, 0) != other.powers.get(k, 0)
        })

    __radd__ = __add__

    @classmethod
    def sum_many(cls, values):
        grouped = defaultdict(Fraction)
        for value in values:
            if value.scalar:
                grouped[tuple(sorted(value.powers.items()))] += value.scalar
        values = [cls.build(scalar, powers) for powers, scalar in grouped.items() if scalar]
        cls.telemetry['peak_summands'] = max(cls.telemetry['peak_summands'], len(values))
        if len(values) >= 30:
            cls.publish_progress()
        if len(values) < 2:
            return values[0] if values else cls(0)
        if len(values) == 2:
            return values[0] + values[1]
        denominator_groups = defaultdict(list)
        for value in values:
            signature = tuple(sorted((idx, exp) for idx, exp in value.powers.items() if exp < 0))
            denominator_groups[signature].append(value)
        values = []
        for group in denominator_groups.values():
            if len(group) < 3:
                values.extend(group)
                continue
            try:
                merged = cls._bulk_sum(group)
            except RuntimeError as exc:
                if not str(exc).startswith('factored polynomial capacity:'):
                    raise
                values.extend(group)
            else:
                if merged.scalar:
                    values.append(merged)
        # A pole which occurs only once at the highest order offers no group to
        # merge. Re-evaluate the schedule whenever an actual pole drops.
        while len(values) > 2:
            occurrences = defaultdict(list)
            for position, term in enumerate(values):
                for idx, exp in term.powers.items():
                    if exp < 0:
                        occurrences[idx].append((exp, position))
            for idx, carriers in sorted(occurrences.items(), key=lambda item: (
                len(item[1]), -sum(cls.factors[item[0]].degrees()), item[0]
            )):
                highest = min(exp for exp, _ in carriers)
                positions = {pos for exp, pos in carriers if exp == highest}
                if len(positions) == 1 or len(positions) == len(values):
                    continue
                cls.telemetry['pole_groups'] += 1
                try:
                    merged = cls._bulk_sum([value for pos, value in enumerate(values) if pos in positions], priority={idx})
                except RuntimeError as exc:
                    if not str(exc).startswith('factored polynomial capacity:'):
                        raise
                    continue
                if merged.scalar and merged.powers.get(idx, 0) <= highest:
                    continue
                cls.telemetry['pole_groups_reduced'] += 1
                values = [value for pos, value in enumerate(values) if pos not in positions]
                if merged.scalar:
                    values.append(merged)
                break
            else:
                break
        if len(values) <= 96:
            try:
                return cls._bulk_sum(values)
            except RuntimeError as exc:
                if not str(exc).startswith('factored polynomial capacity:'):
                    raise
        # Capacity is a property of the attempted expansion order. Reuse the
        # exact balanced/overlap and coefficient extraction fallback.
        return Factored.sum_many.__func__(cls, values)

    @classmethod
    def share_factor_index(cls, child):
        child.factors = cls.factors
        child.factor_index = cls.factor_index
        child.decompositions = cls.decompositions
        child.telemetry = cls.telemetry
        child.progress = getattr(cls, 'progress', None)

    @classmethod
    def normalize_pivot(cls, value):
        for idx in value.powers:
            cls.irreducibles(idx)
