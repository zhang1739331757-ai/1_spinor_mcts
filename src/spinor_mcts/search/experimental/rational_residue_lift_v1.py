"""Input-only bounded cubic sandwich residue reconstruction for n=5/6.

A finite ansatz, not complete factorization or a helicity-formula lookup. The
input selects a scale-faithful chart and axes with two simple linear poles.
All labelled two-term sandwiches are tried. Only complete coordinate and native
identities authorize a proposal. Existing normalizers and model contracts do
not change. Native assembly charges term pairs to the shared chart lease.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from fractions import Fraction
from itertools import combinations, permutations, product
import json

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import SparseExpression, LaurentMonomial
from spinor_mcts.core.rational.ir import RationalExpression, RationalBlock, DenominatorFactor, RationalBudgetExceeded
from . import general_spinor_chart_v2_2 as g
from .partial_fractions_v1 import (
    CoordinateFraction, PartialFractionLimits, _Field, _coefficients,
    decompose_linear_factors, verify_coordinate_identity,
)

VERSION = 'input-only-cubic-sandwich-residue-lift-v1'
CERTIFICATE_VERSION = 'cubic-residue-native-identity-v1'
SELECTION_VERSION = 'two-simple-linear-poles-resultant-sandwich-support-axis-v1'
POLE_SELECTION_VERSION = 'two-native-general-poles-first-resultant-sandwich-support-axis-v1'
AXIS_SELECTIONS = {'resultant-v1': SELECTION_VERSION, 'native-general-poles-v1': POLE_SELECTION_VERSION}
ASSEMBLY_VERSION = 'bounded-native-term-pair-chart-lease-v1'
RATIO_VERSION = 'exact-primitive-cube-divisor-before-monomial-ratio-v1'


@dataclass(frozen=True)
class ReconstructionLimits:
    max_axes: int = 2
    max_candidates_per_pole: int = 16
    max_pair_tests: int = 64

    def __post_init__(self):
        for name, cap in [('max_axes', 14), ('max_candidates_per_pole', 32), ('max_pair_tests', 256)]:
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= cap:
                raise ValueError('invalid residue reconstruction limit: ' + name)


@dataclass(frozen=True)
class ResidueLiftResult:
    status: str
    reason: str
    source: object
    candidate: object
    certificate: dict | None
    work: dict
    input_rank: tuple | None
    output_rank: tuple | None

    @property
    def verified(self):
        return self.status == 'verified'


class _Native:
    def __init__(self, context, work):
        self.context, self.work = context, work
        self.pairs = 0

    def atom(self, kind, i, j):
        self.work.tick()
        sign, atom = Bracket.make(kind, i, j)
        if not sign:
            return SparseExpression.zero(self.context)
        return SparseExpression((LaurentMonomial.from_mapping(sign, {atom: 1}),), context=self.context)

    def checked(self, terms):
        self.work.tick(len(terms))
        if len(terms) > self.work.limits.max_output_terms:
            raise g._Stop('residue_native_terms')
        value = SparseExpression(terms, context=self.context)
        g._admit(value, self.work, output=True)
        return value

    def add(self, a, b):
        return self.checked((*a.terms, *b.terms))

    def multiply(self, a, b):
        # Bound temporary allocation before building a product. Every native
        # pair and coefficient is charged before execution/retention.
        if len(a.terms) * len(b.terms) > self.work.limits.max_polynomial_terms:
            raise g._Stop('residue_native_product_support')
        out = {}
        for left in a.terms:
            for right in b.terms:
                self.work.pair(); self.pairs += 1
                powers = dict(left.powers)
                for atom, exponent in right.powers:
                    self.work.tick()
                    powers[atom] = powers.get(atom, 0) + exponent
                powers = {atom: exponent for atom, exponent in powers.items() if exponent}
                if any(abs(e) > self.work.limits.max_bracket_exponent for e in powers.values()):
                    raise g._Stop('residue_native_exponent')
                key = tuple(sorted(powers.items()))
                coefficient = self.work.coeff(left.coefficient * right.coefficient)
                coefficient = self.work.coeff(out.get(key, Fraction(0)) + coefficient)
                if coefficient:
                    out[key] = coefficient
                else:
                    out.pop(key, None)
                if len(out) > self.work.limits.max_output_terms:
                    raise g._Stop('residue_native_terms')
        return self.checked(tuple(LaurentMonomial(c, powers) for powers, c in out.items()))

    def cube(self, value):
        return self.multiply(self.multiply(value, value), value)


def _primitive(p, kernel):
    w = kernel.work
    if not p:
        raise ValueError('zero primitive polynomial')
    w.tick(len(p) * kernel.dimension)
    shift = tuple(min(m[j] for m in p) for j in range(kernel.dimension))
    q = {tuple(a-b for a, b in zip(m, shift)): c for m, c in p.items()}
    lead = q[g._poly._lead(q)]
    q = g._scale(q, 1/lead, w)
    return q, shift, lead


def _dictionary(kernel, native):
    context = native.context
    def image(value):
        p, denominator = kernel.sparse_fraction(value)
        if denominator or not p:
            raise ValueError('dictionary atom is zero or nonpolynomial on chart')
        return p
    dictionary, sandwiches = [], []
    for atom in kernel.brackets:
        value = native.atom(atom.kind, atom.i, atom.j)
        dictionary.append((('bracket', atom.kind, atom.i, atom.j), value, kernel.images[atom]))
    labels = range(1, context.n_particles+1)
    for subset in combinations(labels, 3):
        value = SparseExpression.zero(context)
        for i, j in combinations(subset, 2):
            value = native.add(value, native.multiply(native.atom('a', i, j), native.atom('s', j, i)))
        dictionary.append((('invariant', subset), value, image(value)))
    for left, right in permutations(labels, 2):
        for subset in combinations([i for i in labels if i not in (left, right)], 2):
            value = SparseExpression.zero(context)
            for i in subset:
                value = native.add(value, native.multiply(native.atom('a', left, i), native.atom('s', i, right)))
            item = (('sandwich', left, subset, right), value, image(value))
            dictionary.append(item); sandwiches.append(item)
    lookup = {}
    for name, value, p in dictionary:
        q, shift, lead = _primitive(p, kernel)
        key = tuple(sorted(q.items())); order = (len(value.terms), json.dumps(name))
        if key not in lookup or order < lookup[key][0]:
            lookup[key] = (order, name, value, shift, lead)
    return lookup, sandwiches


def _axes(reduced, kernel, sandwiches, caps, *, source=None, axis_order="resultant-v1"):
    """Input-only order; no fixed variable name or reference-dependent leg set."""
    if type(axis_order) is not str or axis_order not in AXIS_SELECTIONS:
        raise ValueError('unknown residue axis order')
    w = kernel.work; ranked = []
    general_poles = set()
    if axis_order == 'native-general-poles-v1':
        if type(source) is not RationalExpression:
            raise ValueError('native general pole ordering requires source expression')
        for block in source.blocks:
            for factor in block.denominator:
                w.tick()
                p, denominator = kernel.sparse_fraction(factor.polynomial)
                if denominator or not p:
                    continue
                primitive, _, _ = _primitive(p, kernel)
                if len(primitive) > 1:
                    general_poles.add(tuple(sorted(primitive.items())))
    primitive_sandwiches = []
    for _, _, p in sandwiches:
        q, _, _ = _primitive(p, kernel)
        if set(q) != {kernel.zero}:
            primitive_sandwiches.append(q)
    for axis in range(kernel.dimension):
        w.tick()
        dependent = [(p, e) for p, e in reduced.factors if any(m[axis] for m in p)]
        if (len(dependent) != 2 or any(e != 1 or len(p) < 2 or max(m[axis] for m in p) != 1 for p, e in dependent)):
            continue
        def split(p):
            result = [{}, {}]
            for m, coefficient in p.items():
                w.tick()
                key = tuple(0 if j == axis else x for j, x in enumerate(m))
                result[m[axis]][key] = coefficient
            return result
        a0, a1 = split(dependent[0][0]); b0, b1 = split(dependent[1][0])
        resultant = g._add(g._mul(a1, b0, w), g._mul(b1, a0, w), w, -1)
        if not resultant:
            continue
        primitive, _, _ = _primitive(resultant, kernel)
        matching = any(g._divide(primitive, p, w) is not None for p in primitive_sandwiches)
        priority = ()
        if axis_order == 'native-general-poles-v1':
            count = 0
            for p, _ in dependent:
                key = tuple(sorted(_primitive(p, kernel)[0].items()))
                count += key in general_poles
            priority = (-count,)
        ranked.append((*priority, not matching, len(primitive), axis))
    return tuple(x[-1] for x in sorted(ranked)[:caps.max_axes])


def _assemble(ratio, pole, sandwich, kernel, native, lookup, *, power=3, numerator_lift=None):
    w = kernel.work; context = native.context
    if type(power) is not int or not 1 <= power <= 4:
        raise ValueError('bounded residue numerator power must be in 1..4')
    powered = sandwich
    for _ in range(power - 1):
        powered = native.multiply(powered, sandwich)
    numerator = native.multiply(kernel.lift(ratio.numerator, context) if numerator_lift is None else numerator_lift, powered)
    denominator = []
    for p, exponent in (*ratio.factors, (pole, 1)):
        w.tick()
        q, shift, lead = _primitive(p, kernel)
        key = tuple(sorted(q.items()))
        if len(p) == 1:
            term = kernel.lift(p, context).terms[0]
            unit = native.checked((LaurentMonomial.from_mapping(w.coeff(term.coefficient ** -exponent),
                    {a: -power*exponent for a, power in term.powers}),))
            numerator = native.multiply(numerator, unit)
        elif key in lookup:
            _, _, value, known_shift, known_lead = lookup[key]
            unit_shift = tuple((a-b)*exponent for a, b in zip(known_shift, shift))
            # Coordinate monomial units may have negative powers; lift them as
            # Laurent units, not as polynomial denominator factors.
            unit = kernel.lift({unit_shift: w.coeff((known_lead/lead)**exponent)}, context)
            numerator = native.multiply(numerator, unit)
            denominator.append(DenominatorFactor(value, exponent))
        else:
            denominator.append(DenominatorFactor(kernel.lift(p, context), exponent))
    budget = g._ir_budget(w.limits)
    candidate = RationalExpression((RationalBlock(numerator, denominator, budget=budget),), context=context, budget=budget)
    g._admit(candidate, w, output=True)
    return candidate


def _cube_ratio(coefficient, evaluated, field, kernel, diagnostics=None):
    """Finite ansatz restriction: cancel the complete primitive cube first.

    Avoids creating arbitrary new polynomial-cube denominators for every
    rejected dictionary entry. This is a declared subset of residue lifts,
    not a completeness assertion about all rational presentations.
    """
    w = kernel.work
    primitive, shift, lead = _primitive(evaluated.numerator, kernel)
    numerator = coefficient.numerator
    for p, exponent in evaluated.factors:
        numerator = g._mul(numerator, kernel.power(p, 3*exponent), w)
    quotient = g._divide(numerator, kernel.power(primitive, 3), w)
    if quotient is None:
        if diagnostics is not None:
            diagnostics['primitive_cube_not_divisor'] = diagnostics.get('primitive_cube_not_divisor', 0) + 1
        return None
    ratio = field.make(quotient, (*coefficient.factors, ({shift: lead}, 3)))
    if diagnostics is not None:
        key = 'monomial_ratio' if len(ratio.numerator) == 1 else 'nonmonomial_ratio'
        diagnostics[key] = diagnostics.get(key, 0) + 1
        diagnostics['max_ratio_numerator_terms'] = max(diagnostics.get('max_ratio_numerator_terms', 0), len(ratio.numerator))
    return ratio if len(ratio.numerator) == 1 else None


def _propose(source, kernel, native, caps, diagnostics, *, axis_order="resultant-v1", axis_selector=None, max_poles=2, pole_terms_provider=None, stage_observer=None, collect_ratio_diagnostics=False, candidate_pool_provider=None, coordinate_verifier=None, polynomial_pool_provider=None):
    w = kernel.work; field = _Field(kernel.dimension, w, PartialFractionLimits())
    observe = (lambda stage: None) if stage_observer is None else stage_observer
    check_identity = verify_coordinate_identity if coordinate_verifier is None else coordinate_verifier
    observe('coordinate_fraction')
    numerator, factors = kernel.fraction(source)
    observe('coordinate_reduction')
    reduced = field.make(numerator, tuple(factors.values()))
    observe('native_dictionary')
    lookup, sandwiches = _dictionary(kernel, native)
    observe('axis_selection')
    selector = _axes if axis_selector is None else axis_selector
    axes = selector(reduced, kernel, sandwiches, caps, source=source, axis_order=axis_order)
    diagnostics.update(axis_order=axis_order,dictionary_sandwiches=len(sandwiches),axes=list(axes),axes_attempted=[],pair_tests=0,ratio_tests=0)
    for axis in axes:
        w.tick(); diagnostics['axes_attempted'].append(axis)
        observe('pole_coefficients')
        if pole_terms_provider is None:
            terms = decompose_linear_factors(reduced.numerator, reduced.factors,
                        axis=axis, dimension=kernel.dimension, work=w).terms
        else:
            terms = pole_terms_provider(reduced, kernel, axis)
        pools = []; pole_pool_count = 0
        observe('dictionary_cube_matching')
        for term in terms:
            dependent = [(p,e) for p,e in term.factors if any(m[axis] for m in p)]
            if not dependent:
                if polynomial_pool_provider is not None:
                    pools.append(polynomial_pool_provider(term, kernel, native, lookup, field, diagnostics))
                continue
            pole_pool_count += 1
            if len(dependent) != 1 or dependent[0][1] != 1:
                raise g._Unsupported('residue proposal requires two simple poles')
            pole = dependent[0][0]
            coefficient = field.make(term.numerator, tuple((p,e) for p,e in term.factors if not any(m[axis] for m in p)))
            b, a = _coefficients(pole, axis, field)
            root = field.multiply(field.constant(-1), field.multiply(b, field.inverse(a)))
            if candidate_pool_provider is not None:
                pool = candidate_pool_provider(coefficient, pole, root, sandwiches, kernel,
                    native, lookup, field, diagnostics)
            else:
                pool = []
                ratio_diagnostics = None
                if collect_ratio_diagnostics:
                    ratio_diagnostics = dict(axis=axis, pole_index=len(pools), zero_evaluations=0)
                    diagnostics.setdefault('ratio_rejections', []).append(ratio_diagnostics)
                for name, value, p in sandwiches:
                    w.tick(); diagnostics['ratio_tests'] += 1
                    evaluated = field.constant(0)
                    for c in reversed(_coefficients(p, axis, field)):
                        evaluated = field.add(field.multiply(evaluated, root), c)
                    if not evaluated.numerator:
                        if ratio_diagnostics is not None:
                            ratio_diagnostics['zero_evaluations'] += 1
                        continue
                    ratio = _cube_ratio(coefficient, evaluated, field, kernel, ratio_diagnostics)
                    if ratio is None:
                        continue
                    candidate = _assemble(ratio, pole, value, kernel, native, lookup)
                    if any(row[1].digest_hex == candidate.digest_hex for row in pool):
                        continue
                    coordinate = field.make(g._mul(ratio.numerator, kernel.power(p, 3), w), (*ratio.factors, (pole, 1)))
                    pool.append((name, candidate, coordinate))
                    if len(pool) > caps.max_candidates_per_pole:
                        raise g._Stop('residue_candidate_pool')
            pool.sort(key=lambda row: (g.general_complexity_rank(row[1]), row[1].digest_hex))
            pools.append(pool)
        diagnostics['pool_sizes'] = [len(p) for p in pools]
        if not 2 <= pole_pool_count <= max_poles or not all(pools):
            continue
        observe('complete_coordinate_identity')
        for choices in product(*pools):
            w.tick()
            if diagnostics['pair_tests'] >= caps.max_pair_tests:
                raise g._Stop('residue_pair_tests')
            diagnostics['pair_tests'] += 1
            if not check_identity(reduced.numerator, reduced.factors, tuple(choice[2] for choice in choices),
                            dimension=kernel.dimension, work=w):
                continue
            candidate = RationalExpression(tuple(block for choice in choices for block in choice[1].blocks), context=source.context, budget=g._ir_budget(w.limits))
            g._admit(candidate, w, output=True)
            if g.general_complexity_rank(candidate) < g.general_complexity_rank(source):
                diagnostics.update(selected_axis=axis,selected_sandwiches=[choice[0] for choice in choices])
                return candidate, axis
    raise g._Unsupported('bounded residue dictionary found no strict complete identity')


def _wrap(identity, axis, caps, *, axis_order="resultant-v1"):
    body = dict(schema=CERTIFICATE_VERSION, algorithm=VERSION, axis_selection=AXIS_SELECTIONS[axis_order],
                assembly=ASSEMBLY_VERSION, ratio_policy=RATIO_VERSION, caps=asdict(caps), axis=axis,
                source=identity['source'], candidate=identity['candidate'],
                source_digest=identity['source_digest'], candidate_digest=identity['candidate_digest'], identity=identity)
    body['digest'] = g._digest(body)
    return body


def _verify_body(body, work):
    fields = {'schema','algorithm','axis_selection','assembly','ratio_policy','caps','axis','source','candidate','source_digest','candidate_digest','identity','digest'}
    g._plain_document(body, work)
    raw = g._canonical(body)
    if len(raw) > work.limits.max_certificate_bytes:
        raise ValueError('residue certificate byte bound exceeded')
    g._bound_carrier(raw, work, certificate=True)
    if type(body) is not dict or set(body) != fields:
        raise ValueError('residue certificate fields differ')
    if (body['schema'] != CERTIFICATE_VERSION or body['algorithm'] != VERSION
            or body['axis_selection'] not in tuple(AXIS_SELECTIONS.values()) or body['assembly'] != ASSEMBLY_VERSION or body['ratio_policy'] != RATIO_VERSION
            or body['digest'] != g._digest({k:v for k,v in body.items() if k != 'digest'})):
        raise ValueError('residue certificate contract differs')
    if type(body['caps']) is not dict or set(body['caps']) != set(ReconstructionLimits.__dataclass_fields__):
        raise ValueError('residue certificate caps differ')
    ReconstructionLimits(**body['caps'])
    identity = body['identity']
    if type(identity) is not dict or identity.get('representation') != 'rational':
        raise ValueError('residue certificate requires rational identity')
    claimed = g.GeneralChartLimits(**identity['limits'])
    work.limits = g.GeneralChartLimits(**{key: min(value, getattr(claimed, key)) for key, value in asdict(work.limits).items()})
    if len(raw) > work.limits.max_certificate_bytes:
        raise ValueError('residue certificate claimed byte bound exceeded')
    g._bound_carrier(raw, work, certificate=True)
    g._plain_document(body, work)
    for name in ('source','candidate','source_digest','candidate_digest'):
        if body[name] != identity.get(name):
            raise ValueError('residue identity binding differs')
    dimension = len(identity.get('chart',{}).get('variables',[]))
    if type(body['axis']) is not int or not 0 <= body['axis'] < dimension:
        raise ValueError('residue certificate axis differs')
    if identity.get('chart_selection') != g.SELECTION_VERSION:
        raise ValueError('residue requires input-only chart selection')
    g._verify_body(identity, work)
    # The certificate authenticates the complete identity, not enumeration
    # history, optimality, historical timing or producer provenance.
    return dict(schema=CERTIFICATE_VERSION,verified=True,source_digest=body['source_digest'],
                candidate_digest=body['candidate_digest'],work=work.record())


def normalize_rational_residue(source, *, limits=None, reconstruction_limits=None, axis_order="resultant-v1"):
    limits = g.GeneralChartLimits() if limits is None else limits
    caps = ReconstructionLimits() if reconstruction_limits is None else reconstruction_limits
    if type(limits) is not g.GeneralChartLimits or type(caps) is not ReconstructionLimits:
        raise TypeError('requires exact residue limits')
    limits.__post_init__(); caps.__post_init__()
    if type(axis_order) is not str or axis_order not in AXIS_SELECTIONS:
        raise ValueError('unknown residue axis order')
    w = g._Work(limits); diagnostics = {}; input_rank = None; native = None
    try:
        if type(source) is not RationalExpression:
            raise g._Unsupported('residue reconstruction requires rational expression')
        admitted, representation = g._authenticate(source, w)
        input_rank = g.general_complexity_rank(admitted)
        kernel = g._Chart(g.select_general_chart(admitted), w); native = _Native(admitted.context, w)
        candidate, axis = _propose(admitted, kernel, native, caps, diagnostics, axis_order=axis_order)
        identity = g._certificate(admitted, candidate, representation, kernel.spec, g.SELECTION_VERSION, limits)
        certificate = _wrap(identity, axis, caps, axis_order=axis_order)
        _verify_body(certificate, w); w.tick()
        work = w.record(); work.update(residue_diagnostics=diagnostics,native_assembly_pairs=native.pairs,residue_version=VERSION)
        return ResidueLiftResult('verified','fresh complete input-only residue identity',source,candidate,certificate,work,input_rank,g.general_complexity_rank(candidate))
    except (g._Stop, RationalBudgetExceeded) as error:
        status = 'censored'; reason = str(error)
    except (g._Unsupported, ValueError, ZeroDivisionError) as error:
        status = 'unsupported'; reason = str(error)
    work = w.record(); work.update(residue_diagnostics=diagnostics,native_assembly_pairs=0 if native is None else native.pairs,residue_version=VERSION)
    return ResidueLiftResult(status,reason,source,source,None,work,input_rank,input_rank)


def verify_residue_certificate(document, *, limits=None):
    limits = g.GeneralChartLimits() if limits is None else limits
    if type(limits) is not g.GeneralChartLimits:
        raise TypeError('requires exact general chart limits')
    limits.__post_init__()
    work = g._Work(limits)
    try:
        receipt = _verify_body(document, work)
        work.tick(); receipt['work'] = work.record()
        return receipt
    except (g._Stop, RationalBudgetExceeded, g._Unsupported) as error:
        raise ValueError('residue identity verification censored: ' + str(error)) from error
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError('malformed bounded residue certificate') from error
