"""Source-only bridge to the installed bounded five/six-point exact algebra.

This module has no solver registration and accepts no target, chart, axis, old
trajectory or process-to-amplitude generator.  A verified proposal is an exact
identity on stated generic domains, not a complete path/domain acceptance.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import time

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import KinematicContext, LaurentMonomial, SparseExpression
from spinor_mcts.core.rational.ir import (
    DenominatorFactor, RationalBlock, RationalExpression, RationalIRBudget,
    RationalBudgetExceeded,
)
from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, fragment
from spinor_mcts.dataio.codecs.rational import rational_expression_from_document

SCHEMA = 'source-only-legacy-algebra-proposal-v1'
METHODS = ('general_chart', 'rational_residue', 'bracket_contractions')


class _InversePolynomial(ValueError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ConversionLimits:
    max_nodes: int = 100000
    max_terms: int = 8192
    max_products: int = 2000000
    max_blocks: int = 1024
    max_power: int = 64

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in self.__dict__.values()):
            raise ValueError('positive integer conversion limits required')


def _metadata(dag):
    return {k: v for k, v in dag.record.items() if k not in ('nodes', 'root')}


def _context(dag):
    """Prove that the declared exact row space implies total momentum zero."""
    n = len(dag.labels)
    if n not in (5, 6) or dag.constraints.references:
        raise ValueError('requires five/six physical labels without auxiliary spinors')
    rows = [list(row) for row in dag.constraints.relations]
    basis = []
    for row in rows:
        for pivot, prior in basis:
            q = row[pivot]
            row = [a-q*b for a, b in zip(row, prior)]
        pivot = next((i for i, q in enumerate(row) if q), None)
        if pivot is not None:
            q = row[pivot]
            basis.append((pivot, [a/q for a in row]))
    target = [Fraction(1)] * n
    for pivot, row in basis:
        q = target[pivot]
        target = [a-q*b for a, b in zip(target, row)]
    if any(target):
        raise ValueError('source relations do not imply total momentum conservation')
    return KinematicContext(n, total_momentum_zero=True)


def to_legacy(dag, *, limits=None, check=lambda: None):
    """Bounded exact codec; inverse sums remain polynomial denominator factors.

    Inverting a sum of rational blocks is deliberately unsupported. No chart or
    kinematic simplification is performed by this conversion.
    """
    limits = limits or ConversionLimits()
    limits.__post_init__()
    context = _context(dag)
    if len(dag.nodes) > limits.max_nodes:
        raise ExpansionLimit('legacy conversion node cap')
    budget = RationalIRBudget(max_blocks=limits.max_blocks,
        max_source_terms=limits.max_terms, max_polynomial_terms=limits.max_terms,
        max_product_term_bound=limits.max_products, max_block_products=limits.max_products)
    work = 0
    memo = {}
    polynomials = {}

    def multiply(left, right):
        nonlocal work
        check()
        work += left.term_count * right.term_count
        if work > limits.max_products:
            raise ExpansionLimit('legacy conversion product cap')
        value = SparseExpression(tuple(a.multiply(b) for a in left.terms for b in right.terms), context=context)
        if value.term_count > limits.max_terms:
            raise ExpansionLimit('legacy conversion polynomial cap')
        return value

    def constant(q):
        return SparseExpression((LaurentMonomial.from_mapping(q, {}),), context=context)

    def polynomial(i):
        check()
        if i in polynomials:
            return polynomials[i]
        node = dag.nodes[i]; kind = node['type']
        if kind == 'rational':
            value = constant(Fraction(int(node['numerator']), int(node['denominator'])))
        elif kind == 'bracket':
            a, b = (dag.labels[label] for label in node['labels'])
            value = constant(0) if a == b else SparseExpression((LaurentMonomial.from_mapping(
                1 if a < b else -1, {Bracket(node['kind'], min(a, b), max(a, b)): 1}),), context=context)
        elif kind == 'add':
            parts = [polynomial(j) for j in node['children']]
            if sum(x.term_count for x in parts) > limits.max_terms:
                raise ExpansionLimit('legacy conversion sum cap')
            value = SparseExpression(tuple(t for x in parts for t in x.terms), context=context)
        elif kind == 'multiply':
            value = constant(1)
            for j in node['children']:
                value = multiply(value, polynomial(j))
        elif kind == 'power':
            exponent = node['exponent']; base = polynomial(node['base'])
            if abs(exponent) > limits.max_power:
                raise ExpansionLimit('legacy conversion exponent cap')
            if exponent < 0:
                if base.term_count != 1:
                    raise _InversePolynomial('inverse polynomial stays a rational factor')
                term = base.terms[0]
                value = SparseExpression((LaurentMonomial.from_mapping(term.coefficient ** exponent,
                    {a: p*exponent for a, p in term.powers}),), context=context)
            else:
                value = constant(1)
                for _ in range(exponent):
                    value = multiply(value, base)
        else:
            raise ValueError('legacy algebra accepts brackets and real rational coefficients only')
        polynomials[i] = value
        return value

    def build(i):
        check()
        if i in memo:
            return memo[i]
        node = dag.nodes[i]; kind = node['type']
        try:
            value = RationalExpression.from_polynomial(polynomial(i), budget=budget)
            memo[i] = value
            return value
        except _InversePolynomial:
            pass
        if kind in ('rational', 'bracket'):
            value = RationalExpression.from_polynomial(polynomial(i), budget=budget)
        elif kind == 'add':
            blocks = tuple(b for j in node['children'] for b in build(j).blocks)
            if len(blocks) > limits.max_blocks:
                raise ExpansionLimit('legacy conversion block cap')
            value = RationalExpression(blocks, context=context, budget=budget)
        elif kind == 'multiply':
            value = RationalExpression.from_polynomial(constant(1), budget=budget)
            for j in node['children']:
                check(); value = value.multiply(build(j), budget=budget)
        elif kind == 'power':
            exponent = node['exponent']
            if abs(exponent) > limits.max_power:
                raise ExpansionLimit('legacy conversion exponent cap')
            if exponent < 0:
                value = RationalExpression((RationalBlock(constant(1),
                    (DenominatorFactor(polynomial(node['base']), -exponent),), budget=budget),),
                    context=context, budget=budget)
            else:
                value = RationalExpression.from_polynomial(constant(1), budget=budget)
                base = build(node['base'])
                for _ in range(exponent):
                    check(); value = value.multiply(base, budget=budget)
        else:
            raise ValueError('legacy algebra accepts brackets and real rational coefficients only')
        memo[i] = value
        return value

    return build(dag.root)


def from_legacy(expression, template, *, check=lambda: None):
    """Exact real IR encoding with unchanged labels, relations and references."""
    if expression.context != _context(template):
        raise ValueError('legacy expression context differs from source')
    builder = Builder()
    def sparse(value):
        terms = []
        for term in value.terms:
            check(); factors = [builder.rat(term.coefficient)]
            for atom, exponent in term.powers:
                if type(atom) is not Bracket:
                    raise ValueError('non-real/non-bracket legacy coefficient is unsupported')
                node = builder.intern(dict(type='bracket', kind=atom.kind,
                    labels=[template.constraints.labels[atom.i-1], template.constraints.labels[atom.j-1]]))
                factors.append(builder.power(node, exponent))
            terms.append(builder.mul(factors))
        return builder.add(terms)
    if type(expression) is SparseExpression:
        root = sparse(expression)
    elif type(expression) is RationalExpression:
        root = builder.add(builder.mul([sparse(block.numerator)] +
            [builder.power(sparse(f.polynomial), -f.exponent) for f in block.denominator])
            for block in expression.blocks)
    else:
        raise TypeError('exact legacy expression required')
    check()
    return builder.export(template, root)


def retained_guards(source, endpoint, original_guards, certificate):
    """Exact ordered guard set, including canceled source poles and chart pivots."""
    guards = []
    seen = set()
    def retain(value):
        dag = value if isinstance(value, CutDAG) else CutDAG(value)
        if _metadata(dag) != _metadata(source):
            raise ValueError('foreign original guard context')
        if dag.digest not in seen:
            guards.append(dag.record); seen.add(dag.digest)
    if type(original_guards) is not list:
        raise ValueError('explicit original guard list required')
    for guard in original_guards:
        retain(guard)
    for dag in (source, endpoint):
        if _metadata(dag) != _metadata(source):
            raise ValueError('changed endpoint context')
        for node in dag.nodes:
            if node['type'] == 'power' and node['exponent'] < 0:
                retain(fragment(dag, node['base']))
    identity = certificate.get('identity', certificate)
    for kind, a, b in identity['domain']['nonzero_chart_pivots']:
        builder = Builder()
        root = builder.intern(dict(type='bracket', kind=kind,
            labels=[source.constraints.labels[a-1], source.constraints.labels[b-1]]))
        retain(builder.export(source, root))
    return guards


def verify(source, endpoint, original_guards, proof, *, deadline):
    """Fresh identity replay; no candidate search, point sampling or goal read."""
    from spinor_mcts.search.experimental import general_spinor_chart_v2_2 as chart
    from spinor_mcts.search.experimental import rational_residue_lift_v1 as residue
    from spinor_egraph_mcts.projective_identity import prove
    from spinor_egraph_mcts.expressions import decode_dag
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('finite positive inherited replay deadline required')
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('legacy algebra replay deadline')
    if isinstance(proof,dict) and proof.get('method')=='bracket_contractions':
        from spinor_simplify.core.kernel import bracket_contractions
        return bracket_contractions.verify(source,endpoint,original_guards,proof,check,deadline)
    fields = {'schema', 'method', 'source', 'endpoint', 'original_guards_sha256',
              'legacy_source_digest', 'legacy_candidate_digest', 'certificate', 'retained_guards'}
    if type(proof) is not dict or set(proof) != fields or proof['schema'] != SCHEMA:
        raise ValueError('closed legacy algebra proof schema required')
    if proof['method'] not in METHODS or proof['source'] != source.digest or proof['endpoint'] != endpoint.digest:
        raise ValueError('legacy source/endpoint/method binding differs')
    if proof['original_guards_sha256'] != digest(original_guards):
        raise ValueError('legacy original guard binding differs')
    check(); before = to_legacy(source, check=check)
    certificate = proof['certificate']
    identity = certificate.get('identity', certificate)
    if identity.get('chart_selection') != chart.SELECTION_VERSION:
        raise ValueError('only current-source default chart selection is registered')
    if proof['method'] == 'rational_residue':
        from dataclasses import asdict
        if (certificate.get('axis_selection') != residue.AXIS_SELECTIONS['resultant-v1']
                or certificate.get('caps') != asdict(residue.ReconstructionLimits())):
            raise ValueError('only source-derived default residue selection/caps are registered')
    if certificate['source'] != json.loads(before.canonical_bytes) or proof['legacy_source_digest'] != before.digest_hex:
        raise ValueError('legacy certificate is not bound to the current input')
    candidate = rational_expression_from_document(certificate['candidate'])
    if candidate.digest_hex != proof['legacy_candidate_digest'] or from_legacy(candidate, source, check=check).record != endpoint.record:
        raise ValueError('legacy candidate codec binding differs')
    guards = retained_guards(source, endpoint, original_guards, certificate)
    if guards != proof['retained_guards']:
        raise ValueError('legacy retained guards differ')
    limits = chart.GeneralChartLimits(max_wall_seconds=min(600., max(.001, deadline-time.monotonic())))
    replay = (chart.verify_general_chart_certificate if proof['method'] == 'general_chart'
              else residue.verify_residue_certificate)(certificate, limits=limits)
    check()
    independent, domains = prove(source, endpoint, decode_dag(source.record)[1], check=check)
    check()
    return dict(schema='source-only-legacy-algebra-replay-v1', identity_verified=True,
        domain_certified=False, whole_selected_path_accepted=False,
        legacy_replay=replay, independent_identity=independent,
        projective_domain_sources=[dict(source=d.record, chart=c, point=p) for d,c,p in domains],
        retained_guards=guards, scope='exact identity on retained nonzero generic domains; common-domain witness remains required')


def propose(source, original_guards, *, method, deadline):
    """Bounded source-only proposal; caller separately selects and certifies it."""
    from spinor_mcts.search.experimental import general_spinor_chart_v2_2 as chart
    from spinor_mcts.search.experimental import rational_residue_lift_v1 as residue
    if method not in METHODS:
        raise ValueError('unknown source-only legacy method')
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('finite positive inherited proposal deadline required')
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('legacy algebra proposal deadline')
    try:
        if method=='bracket_contractions':
            from spinor_simplify.core.kernel import bracket_contractions
            return bracket_contractions.propose(source, original_guards, check, deadline)
        check(); before = to_legacy(source, check=check)
        limits = chart.GeneralChartLimits(max_wall_seconds=min(600., max(.001, deadline-time.monotonic())))
        # Defaults derive pivots and axis order from this input. No external
        # chart, selector, private hook, target rank or candidate is accepted.
        result = (chart.normalize_general_spinor_chart if method == 'general_chart'
                  else residue.normalize_rational_residue)(before, limits=limits)
        check()
        if not result.verified:
            return dict(status=result.status, reason=result.reason, endpoint=source.record, work=result.work)
        endpoint = from_legacy(result.candidate, source, check=check)
        proof = dict(schema=SCHEMA, method=method, source=source.digest, endpoint=endpoint.digest,
            original_guards_sha256=digest(original_guards), legacy_source_digest=before.digest_hex,
            legacy_candidate_digest=result.candidate.digest_hex, certificate=result.certificate,
            retained_guards=retained_guards(source, endpoint, original_guards, result.certificate))
        receipt = verify(source, endpoint, original_guards, proof, deadline=deadline)
        return dict(status='identity_verified_domain_pending', endpoint=endpoint.record,
                    proof=proof, replay=receipt, work=result.work)
    except (ExpansionLimit, RationalBudgetExceeded, TimeoutError) as error:
        return dict(status='censored', reason=str(error), endpoint=source.record)

