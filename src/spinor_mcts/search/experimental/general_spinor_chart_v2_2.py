"""See docs/native_chart_implementation_notes.md."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
import time

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import (LaurentMonomial, SparseExpression,
    require_exact_kinematic_context, require_exact_sparse_expression)
from spinor_mcts.core.rational.ir import (
    DenominatorFactor, RationalBlock, RationalBudgetExceeded, RationalExpression,
    RationalIRBudget,
)
from spinor_mcts.dataio.codecs.rational import rational_expression_from_canonical_json
from spinor_mcts.frontend.lowering.typed_adapter import expression_from_canonical_json
from spinor_mcts.rewrite.rank import complexity_rank
from spinor_mcts.rewrite.rational.objective import rational_macro_objective
from . import spinor_chart as _poly
from spinor_mcts.runtime.work_leases_v5 import current_work_lease_consumer,WorkLeaseExhausted

VERSION = 'five-six-point-scale-faithful-large-carrier-leased-rational-chart-v2.2'
CERTIFICATE_VERSION = 'spinor-general-chart-identity-certificate-v2.2'
WORK_VERSION = 'bounded-general-chart-leased-work-v3'
SELECTION_VERSION = 'input-denominator-multiplicity-disjoint-pairs-v2'
SUPPORT_SELECTION_VERSION = 'input-bracket-image-support-proxy-v1'
RANK_VERSION = 'native-sparse-rank-or-rational-macro-objective-v1'
GROUP_FAILURE_CONTROL_VERSION = 'skip-whole-after-heterogeneous-sparse-group-failure-v1'
LEGACY_GROUP_FAILURE_CONTROL_VERSION = 'whole-fraction-after-group-failure-v1'
DOMAIN_AUTHENTICATION_VERSION = 'bounded-live-native-record-and-cache-authentication-v1'
_Stop, _Unsupported = _poly._Stop, _poly._Unsupported
_add, _mul, _scale, _divide = _poly._add, _poly._mul, _poly._scale, _poly._exact_divide


@dataclass(frozen=True)
class GeneralChartLimits(_poly.ChartLimits):
    max_input_terms: int = 8192
    max_polynomial_terms: int = 100_000
    max_pair_products: int = 20_000_000
    max_operations: int = 80_000_000
    max_division_steps: int = 1_000_000
    max_certificate_bytes: int = 16_000_000
    max_output_terms: int = 8192
    max_total_input_terms: int = 65536
    max_blocks: int = 64
    max_denominator_factors: int = 64
    max_factor_exponent: int = 64
    max_total_factor_exponent: int = 256
    max_source_bytes: int = 16_000_000
    max_total_coefficient_bits: int = 4_000_000
    max_json_structural_tokens: int = 2_000_000
    max_json_nodes: int = 2_000_000

    def __post_init__(self):
        # Validate the unchanged polynomial contract without widening chart_v1.
        values={key:getattr(self,key) for key in _poly.ChartLimits.__dataclass_fields__}
        values['max_input_terms']=min(4096,self.max_input_terms)
        _poly.ChartLimits(**values)
        if type(self.max_input_terms) is not int or not 1<=self.max_input_terms<=8192:
            raise ValueError('invalid bounded limit: max_input_terms')
        caps = dict(max_output_terms=8192, max_total_input_terms=65536,
                    max_json_structural_tokens=2_000_000,max_json_nodes=2_000_000,
                    max_blocks=1024, max_denominator_factors=256,
                    max_factor_exponent=256, max_total_factor_exponent=4096,
                    max_source_bytes=16_000_000, max_total_coefficient_bits=64_000_000)
        for key, maximum in caps.items():
            if type(getattr(self, key)) is not int or not 1 <= getattr(self, key) <= maximum:
                raise ValueError(f'invalid bounded limit: {key}')


@dataclass(frozen=True)
class GeneralChartSpec:
    n_particles: int
    angle_pair: tuple[int, int] = (1, 2)
    square_pair: tuple[int, int] = (3, 4)

    def __post_init__(self):
        if type(self.n_particles) is not int or self.n_particles not in (5, 6):
            raise ValueError('general chart supports five or six particles')
        for pair in (self.angle_pair, self.square_pair):
            if (type(pair) is not tuple or len(pair) != 2 or
                any(type(i) is not int for i in pair) or
                not 1 <= pair[0] < pair[1] <= self.n_particles):
                raise ValueError('chart pivots must be canonical particle pairs')
        if set(self.angle_pair) & set(self.square_pair):
            raise ValueError('chart pivots must be disjoint')

    def record(self):
        self.__post_init__()
        free = [i for i in range(1, self.n_particles + 1) if i not in self.angle_pair]
        rest = [i for i in free if i not in self.square_pair]
        return dict(n_particles=self.n_particles, angle_pair=list(self.angle_pair),
                    square_pair=list(self.square_pair),
                    variables=[f'lambda_{i}_{j}' for i in free for j in (0, 1)] +
                    [f'tilde_{i}_{j}' for i in rest for j in (0, 1)] +
                    ['angle_determinant_scale', 'square_determinant_scale'])


@dataclass(frozen=True)
class GeneralChartResult:
    status: str
    reason: str
    source: SparseExpression | RationalExpression
    candidate: SparseExpression | RationalExpression
    certificate: dict | None
    work: dict
    input_rank: tuple | None
    output_rank: tuple | None

    @property
    def verified(self):
        return self.status == 'verified'


def general_complexity_rank(expression):
    """Use existing complete representation-specific objectives, never mix them."""
    if type(expression) is SparseExpression:
        return complexity_rank(expression)
    if type(expression) is RationalExpression:
        return rational_macro_objective(expression)
    raise TypeError('requires an exact native sparse or rational expression')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def _digest(value):
    return sha256(_canonical(value)).hexdigest()


def _plain_document(value, work):
    pending=[(value,0)];nodes=0;cap=work.limits.max_json_nodes
    while pending:
        value,depth=pending.pop();work.tick();nodes+=1
        work.peak_json_nodes=max(work.peak_json_nodes,nodes)
        if nodes>cap or depth>32:raise _Stop('max_json_nodes or max_json_depth')
        kind=type(value)
        if kind in (dict,list):
            if len(value)>cap or len(pending)+len(value)>cap:raise _Stop('max_json_nodes')
            if kind is dict:
                if any(type(k) is not str or len(k)>128 for k in value):raise ValueError('invalid plain JSON object key')
                pending.extend((v,depth+1) for v in value.values())
            else:pending.extend((v,depth+1) for v in value)
        elif kind is str:
            if len(value)>work.limits.max_certificate_bytes:raise _Stop('max_certificate_bytes')
        elif kind is int:
            if abs(value).bit_length()>max(64,work.limits.max_coefficient_bits):raise _Stop('max_coefficient_bits')
        elif kind is float:
            if not math.isfinite(value):raise ValueError('nonfinite plain JSON number')
        elif kind not in (bool,type(None)):raise ValueError('plain JSON values required')


def _bound_carrier(raw,work,*,certificate=False):
    from spinor_mcts.runtime.json_capacity_v5 import scan_json_carrier,JsonCapacityExceeded
    try:
        result=scan_json_carrier(raw,max_bytes=work.limits.max_certificate_bytes if certificate else work.limits.max_source_bytes,
            max_tokens=work.limits.max_json_structural_tokens)
    except JsonCapacityExceeded as error:raise _Stop(error.reason) from error
    work.peak_json_structural_tokens=max(work.peak_json_structural_tokens,result['structural_tokens'])
    return result


class _Work(_poly._Budget):
    def __init__(self, limits):
        super().__init__(limits)
        self.peak_json_nodes=self.peak_json_structural_tokens=0
        self._lease=current_work_lease_consumer()
        self.lease_tick_mode='segmented_per_operation'
        if self._lease is not None and getattr(self._lease,'uninstrumented_chart',False):
            if self._lease.legacy!='chart_operations' or limits.max_operations>self._lease.legacy_ceiling-self._lease.used['chart_operations']:
                raise ValueError('unhooked chart requires prior full-call authorization')
            self.tick=self._unhooked_tick
            self.lease_tick_mode='preauthorized_full_call_no_operation_hook'
        self.decodes = self.fresh_proofs = self.common_denominator_blocks = 0
        self.grouped_components = self.preserved_native_terms = 0
        self.formally_cancelled_proof_terms = 0
        self.heterogeneous_sparse_partitions = self.whole_fraction_attempts = 0
        self.peak_expression_coefficient_bits = 0
        self.group_failure_control = LEGACY_GROUP_FAILURE_CONTROL_VERSION
        self.strategy = 'whole-coordinate-fraction-v2'

    def _unhooked_tick(self,amount=1):
        # The complete local cap was authorized before constructing this work
        # object. No per-operation lease client callback is used in this mode.
        if type(amount) is not int or amount<0:raise ValueError('invalid work amount')
        if self.operations+amount>self.limits.max_operations:raise _Stop('max_operations')
        self.operations+=amount
        if time.monotonic()-self.started>self.limits.max_wall_seconds:raise _Stop('max_wall_seconds')

    def tick(self,amount=1):
        if type(amount) is not int or amount<0:raise ValueError('invalid work amount')
        if self.operations+amount>self.limits.max_operations:raise _Stop('max_operations')
        if self._lease is not None:
            try:self._lease.consume('chart_operations',amount)
            except WorkLeaseExhausted as error:raise _Stop(str(error)) from error
        self.operations+=amount
        if time.monotonic()-self.started>self.limits.max_wall_seconds:raise _Stop('max_wall_seconds')

    def record(self):
        result = super().record()
        result.update(schema=WORK_VERSION, lease_tick_mode=self.lease_tick_mode, peak_json_nodes=self.peak_json_nodes,
                      peak_json_structural_tokens=self.peak_json_structural_tokens,
                      source_and_candidate_decodes=self.decodes,
                      fresh_whole_expression_proofs=self.fresh_proofs,
                      common_denominator_blocks=self.common_denominator_blocks,
                      grouped_components=self.grouped_components,
                      preserved_native_terms=self.preserved_native_terms,
                      formally_cancelled_proof_terms=self.formally_cancelled_proof_terms,
                      heterogeneous_sparse_partitions=self.heterogeneous_sparse_partitions,
                      whole_fraction_attempts=self.whole_fraction_attempts,
                      group_failure_control=self.group_failure_control,
                      peak_expression_coefficient_bits=self.peak_expression_coefficient_bits,
                      proof_method='complete-native-difference-then-chart-numerator-v1',
                      reconstruction_strategy=self.strategy,
                      deadline_scope='cooperative whole-call including decode and fresh proof')
        if getattr(self, 'identity_execution_mode', None) in ('reduced-blocks-v1', 'source-reduced-v1'):
            result.update(base_proof_work_schema=result['schema'],
                          schema='bounded-general-chart-reduced-block-proof-work-v1' if self.identity_execution_mode=='reduced-blocks-v1' else 'bounded-general-chart-source-reduced-proof-work-v1',
                          proof_method='fresh-reduced-coordinate-block-identity-v1' if self.identity_execution_mode=='reduced-blocks-v1' else 'fresh-source-reduced-coordinate-identity-v1')
        if hasattr(self, 'identity_diagnostics'):
            result['identity_diagnostics'] = self.identity_diagnostics
        if hasattr(self, 'domain_authentication'):
            result['domain_source_authentication'] = self.domain_authentication
        return result


def _ir_budget(limits):
    return RationalIRBudget(max_source_terms=limits.max_total_input_terms,
        max_blocks=limits.max_blocks, max_factors_per_block=limits.max_denominator_factors,
        max_factor_exponent=limits.max_factor_exponent,
        max_total_factor_exponent=limits.max_total_factor_exponent,
        max_polynomial_terms=max(limits.max_output_terms, limits.max_input_terms),
        max_polynomial_atoms=limits.max_total_input_terms * limits.max_bracket_exponent,
        max_coefficient_bits=limits.max_total_coefficient_bits,
        max_product_term_bound=limits.max_polynomial_terms,
        max_product_atom_bound=limits.max_polynomial_terms * limits.max_bracket_exponent,
        max_division_steps=limits.max_division_steps, max_json_bytes=limits.max_source_bytes,
        max_json_depth=32, max_json_structural_tokens=limits.max_json_structural_tokens,
        max_integer_bits=limits.max_coefficient_bits, max_particles=6,
        max_atom_exponent=limits.max_bracket_exponent)


def _components(expression):
    if type(expression) is SparseExpression:
        return [(expression, 1)]
    if type(expression) is not RationalExpression:
        raise TypeError('requires exact SparseExpression or RationalExpression')
    return [(part, multiplicity) for block in expression.blocks
            for part, multiplicity in [(block.numerator, 1)] +
            [(factor.polynomial, factor.exponent) for factor in block.denominator]]


def _admit(expression, work, *, output=False):
    if type(expression) not in (SparseExpression, RationalExpression):
        raise TypeError('requires exact SparseExpression or RationalExpression')
    c, limits = expression.context, work.limits
    if (type(c.n_particles) is not int or c.n_particles not in (5, 6) or
        type(c.dimension) is not int or c.dimension != 4 or c.massless is not True or
        c.total_momentum_zero is not True or c.metric != '+---' or
        type(c.epsilon0123) is not int or c.epsilon0123 != 1):
        raise _Unsupported('requires native massless momentum-conserving five/six-point context')
    if type(expression) is RationalExpression:
        if len(expression.blocks) > limits.max_blocks:
            raise _Stop('max_blocks')
        for block in expression.blocks:
            if type(block) is not RationalBlock or block.context != c:
                raise ValueError('rational block type or context differs')
            if len(block.denominator) > limits.max_denominator_factors:
                raise _Stop('max_denominator_factors')
            if any(type(f) is not DenominatorFactor or type(f.exponent) is not int
                   or f.exponent < 1 for f in block.denominator):
                raise ValueError('invalid exact denominator factor')
            if sum(f.exponent for f in block.denominator) > limits.max_total_factor_exponent:
                raise _Stop('max_total_factor_exponent')
    total = total_coefficient_bits = 0
    for component, multiplicity in _components(expression):
        work.tick()
        if type(multiplicity) is not int or not 1 <= multiplicity <= limits.max_factor_exponent:
            raise _Stop('max_factor_exponent')
        maximum = limits.max_output_terms if output else limits.max_input_terms
        if component.term_count > maximum:
            raise _Stop('max_output_terms' if output else 'max_input_terms')
        total += component.term_count
        if total > limits.max_total_input_terms:
            raise _Stop('max_total_input_terms')
        require_exact_sparse_expression(component)
        if component.context != c:
            raise ValueError('component context differs')
        for term in component.terms:
            total_coefficient_bits += multiplicity * (abs(term.coefficient.numerator).bit_length()
                                                       + term.coefficient.denominator.bit_length())
            work.peak_expression_coefficient_bits = max(work.peak_expression_coefficient_bits, total_coefficient_bits)
            if total_coefficient_bits > limits.max_total_coefficient_bits:
                raise _Stop('max_total_coefficient_bits')
            work.coeff(term.coefficient)
            for atom, exponent in term.powers:
                work.tick()
                if type(atom) is not Bracket:
                    raise _Unsupported('general chart requires rational bracket-only coefficients and atoms')
                if abs(exponent) > limits.max_bracket_exponent:
                    raise _Stop('max_bracket_exponent')
    work.tick()


def _record(expression):
    return json.loads(expression.canonical_bytes) if type(expression) is SparseExpression else expression.record


def _decode(record, representation, work, *, output=False):
    _plain_document(record, work)
    raw = _canonical(record)
    _bound_carrier(raw,work)
    if len(raw) > work.limits.max_source_bytes:
        raise _Stop('max_source_bytes')
    work.tick()
    work.decodes += 1
    if representation == 'sparse':
        # The public adapter performs bounded canonical, scalar and label checks.
        from spinor_mcts.frontend.lowering.typed_adapter import AdapterLimits
        cap = work.limits
        limits = AdapterLimits(max_bytes=cap.max_source_bytes,
            max_terms=cap.max_output_terms if output else cap.max_input_terms,
            max_power_entries=cap.max_total_input_terms * cap.max_bracket_exponent,
            max_abs_exponent=cap.max_bracket_exponent, max_integer_bits=cap.max_coefficient_bits,
            max_particles=6, max_json_depth=32, max_json_structural_tokens=cap.max_json_structural_tokens)
        result = expression_from_canonical_json(raw, limits=limits)
    elif representation == 'rational':
        result = rational_expression_from_canonical_json(raw, budget=_ir_budget(work.limits))
    else:
        raise ValueError('unknown expression representation')
    _admit(result, work, output=output)
    if result.canonical_bytes != raw:
        raise ValueError('expression is not canonical')
    return result


def _authenticate(expression, work):
    _admit(expression, work)
    record = _record(expression)
    raw = _canonical(record)
    if raw != expression.canonical_bytes or sha256(raw).hexdigest() != expression.digest_hex:
        raise ValueError('source has stale canonical carrier or digest')
    kind = 'sparse' if type(expression) is SparseExpression else 'rational'
    return _decode(record, kind, work), kind


def _authenticate_domain_source(expression, work):
    """See docs/native_chart_implementation_notes.md."""
    if type(expression) not in (SparseExpression, RationalExpression):
        raise TypeError('requires exact SparseExpression or RationalExpression')
    require_exact_kinematic_context(expression.context)
    if type(expression) is RationalExpression:
        if type(expression.blocks) is not tuple:
            raise TypeError('rational blocks must have exact tuple type')
        for block in expression.blocks:
            if type(block) is not RationalBlock or type(block.denominator) is not tuple:
                raise TypeError('rational blocks and denominators must have exact native types')
    _admit(expression, work)
    record = _record(expression)
    _plain_document(record, work)
    raw = _canonical(record)
    _bound_carrier(raw,work)
    if len(raw) > work.limits.max_source_bytes:
        raise _Stop('max_source_bytes')

    def compare_cache(owner, canonical):
        if (type(owner.canonical_bytes) is not bytes or
            type(owner.digest) is not bytes or len(owner.digest) != 32 or
            canonical != owner.canonical_bytes or sha256(canonical).digest() != owner.digest):
            raise ValueError('source has stale canonical carrier or digest')

    if type(expression) is RationalExpression:
        for block, block_record in zip(expression.blocks, record['blocks']):
            work.tick()
            compare_cache(block, _canonical(block_record))
            if (type(block.denominator_key_bytes) is not bytes or
                block.denominator_key_bytes != _canonical(block_record['denominator'])):
                raise ValueError('source has stale denominator key bytes')
    compare_cache(expression, raw)
    work.tick()
    return expression


def select_general_chart(source):
    n = source.context.n_particles
    pairs = tuple(combinations(range(1, n + 1), 2))
    counts = {Bracket(kind, *p): 0 for kind in ('a', 's') for p in pairs}
    for component, multiplicity in _components(source):
        for term in component.terms:
            for atom, exponent in term.powers:
                if atom in counts and exponent < 0:
                    counts[atom] -= exponent * multiplicity
    choices = [(-(counts[Bracket('a', *a)] + counts[Bracket('s', *s)]), a, s)
               for a in pairs for s in pairs if not set(a) & set(s)]
    _, angle, square = min(choices)
    return GeneralChartSpec(n, angle, square)


SUPPORT_POWER_CACHE_EXECUTION_VERSION = 'source-support-power-memo-execution-v1'


class _SupportPowerMemo:
    """Bounded same-selector integer arithmetic reuse, never a proof cache."""

    MAX_ENTRIES = 256

    def __init__(self, work, cap):
        self.work, self.cap = work, cap
        self.values = {}
        self.calls = self.hits = self.evaluations = 0

    def __call__(self, a, e):
        self.calls += 1
        # Only source-admitted exponent values and 63-bit support scores enter
        # this local cache. Other inputs retain the old uncached computation.
        eligible = (type(a) is int and 0 <= a <= self.cap
                    and type(e) is int
                    and 0 <= e <= self.work.limits.max_bracket_exponent)
        key = (a, e) if eligible else None
        if eligible and key in self.values:
            # A hit still admits work/deadline before returning anything.
            self.work.tick()
            self.hits += 1
            return self.values[key]
        self.evaluations += 1
        value = 1
        while e:
            self.work.tick()
            if e & 1:
                self.work.tick()
                value = min(self.cap, value * a)
            e >>= 1
            if e:
                self.work.tick()
                a = min(self.cap, a * a)
        if eligible and len(self.values) < self.MAX_ENTRIES:
            self.values[key] = value
        return value


SOURCE_SUPPORT_FACTOR_PLAN_EXECUTION_VERSION = 'source-support-factor-plan-execution-v1'
_SUPPORT_PLAN_MAX_COMPONENTS = 4096
_SUPPORT_PLAN_MAX_TERMS = 65536
_SUPPORT_PLAN_MAX_POWER_ENTRIES = 262144
_SUPPORT_PLAN_MAX_FACTORS = 4096


def _source_support_factor_plan(components, n, work):
    """Compile bounded native term order, or explicitly use the old scorer."""
    if type(work.limits) is not GeneralChartLimits:
        return None
    limits = work.limits
    if len(components) > min(_SUPPORT_PLAN_MAX_COMPONENTS,
                             limits.max_blocks * (limits.max_denominator_factors + 1)):
        return None
    factor_ids, factors, planned = {}, [], []
    term_count = power_count = 0
    term_cap = min(_SUPPORT_PLAN_MAX_TERMS, limits.max_total_input_terms)
    power_cap = min(_SUPPORT_PLAN_MAX_POWER_ENTRIES,
                    limits.max_total_input_terms * limits.max_bracket_exponent)
    factor_cap = min(_SUPPORT_PLAN_MAX_FACTORS, n * (n - 1) * limits.max_bracket_exponent)
    for component, multiplicity in components:
        work.tick()
        if (type(component) is not SparseExpression or
                type(component.terms) is not tuple or
                type(multiplicity) is not int or
                not 1 <= multiplicity <= limits.max_factor_exponent):
            return None
        term_count += len(component.terms)
        if len(component.terms) > limits.max_input_terms or term_count > term_cap:
            return None
        terms = []
        for term in component.terms:
            work.tick()
            if type(term) is not LaurentMonomial or type(term.powers) is not tuple:
                return None
            # At most n*(n-1) distinct canonical angle/square bracket atoms.
            if len(term.powers) > n * (n - 1):
                return None
            power_count += len(term.powers)
            if power_count > power_cap:
                return None
            indices = []
            for pair in term.powers:
                work.tick()
                if type(pair) is not tuple or len(pair) != 2:
                    return None
                atom, exponent = pair
                if (type(atom) is not Bracket or type(atom.kind) is not str or
                        atom.kind not in ('a', 's') or
                        type(atom.i) is not int or type(atom.j) is not int or
                        not 1 <= atom.i < atom.j <= n or type(exponent) is not int or
                        not 1 <= abs(exponent) <= limits.max_bracket_exponent):
                    return None
                key = (atom, abs(exponent))
                index = factor_ids.get(key)
                if index is None:
                    if len(factors) >= factor_cap:
                        return None
                    index = len(factors)
                    factor_ids[key] = index
                    factors.append(key)
                indices.append(index)
            terms.append(tuple(indices))
        planned.append((multiplicity, tuple(terms)))
    return tuple(factors), tuple(planned)


def _rank_source_support_charts(source, work):
    """See docs/native_chart_implementation_notes.md."""
    components = _components(source)
    n = source.context.n_particles
    if type(n) is not int or n not in (5,6):
        raise ValueError('support selector requires five or six particles')
    cap = (1 << 63)-1
    def multiply(a,b):
        work.tick()
        return min(cap,a*b)
    power = _SupportPowerMemo(work, cap)
    plan = _source_support_factor_plan(components, n, work)
    ranked = []
    pairs = tuple(combinations(range(1,n+1),2))
    for angle in pairs:
        for square in pairs:
            work.tick()
            if set(angle) & set(square):continue
            spec = GeneralChartSpec(n,angle,square)
            kernel = _Chart(spec,work)
            supports = {atom:len(image) for atom,image in kernel.images.items()}
            total = 0; peak = 0
            if plan is None:
                # Keep prior errors and computation; charged preparation is retained.
                for component,multiplicity in components:
                    subtotal = 0
                    for term in component.terms:
                        work.tick(); bound = 1
                        for atom,exponent in term.powers:
                            bound = multiply(bound,power(supports[atom],abs(exponent)))
                        subtotal = min(cap,subtotal+bound)
                        peak = max(peak,bound)
                    total = min(cap,total+multiply(subtotal,multiplicity))
            else:
                factors, planned = plan
                values = tuple(power(supports[atom], exponent) for atom, exponent in factors)
                for multiplicity, terms in planned:
                    subtotal = 0
                    for indices in terms:
                        work.tick(); bound = 1
                        for index in indices:
                            bound = multiply(bound, values[index])
                        subtotal = min(cap,subtotal+bound)
                        peak = max(peak,bound)
                    total = min(cap,total+multiply(subtotal,multiplicity))
            ranked.append(((total,peak,angle,square),spec))
    return tuple(sorted(ranked,key=lambda row:row[0]))


def select_source_support_chart(source, work):
    return _rank_source_support_charts(source,work)[0][1]


class _Chart:
    def __init__(self, spec, work):
        spec.__post_init__()
        self.spec, self.work = spec, work
        self.dimension = 4 * spec.n_particles - 10
        self.zero = (0,) * self.dimension
        self.brackets = tuple(Bracket(kind, *pair) for kind in ('a', 's')
            for pair in combinations(range(1, spec.n_particles + 1), 2))
        self.images, self.lifts, self.power_cache = {}, [], {}
        p, q = spec.angle_pair
        r, s = spec.square_pair
        self.angle, self.square = Bracket('a', p, q), Bracket('s', r, s)
        free = [i for i in range(1, spec.n_particles + 1) if i not in (p, q)]
        rest = [i for i in free if i not in (r, s)]
        lam = {p: (self.constant(), {}), q: ({}, self.constant())}
        tilde = {r: (self.constant(), {}), s: ({}, self.constant())}
        for i in free:
            lam[i] = (self.variable(len(self.lifts)), self.variable(len(self.lifts) + 1))
            self.lifts += [self._ratio('a', q, i, -1, self.angle),
                           self._ratio('a', p, i, 1, self.angle)]
        for i in rest:
            tilde[i] = (self.variable(len(self.lifts)), self.variable(len(self.lifts) + 1))
            self.lifts += [self._ratio('s', s, i, -1, self.square),
                           self._ratio('s', r, i, 1, self.square)]
        self.lifts += [(1, {self.angle: 1}), (1, {self.square: 1})]
        for removed, row in ((p, 0), (q, 1)):
            tilde[removed] = tuple(self._negative_sum(
                [_mul(lam[i][row], tilde[i][col], work) for i in free]) for col in (0, 1))
        scale_a, scale_s = self.variable(self.dimension - 2), self.variable(self.dimension - 1)
        for atom in self.brackets:
            u, v = (lam if atom.kind == 'a' else tilde)[atom.i], (lam if atom.kind == 'a' else tilde)[atom.j]
            determinant = _add(_mul(u[0], v[1], work), _mul(u[1], v[0], work), work, -1)
            # a'=-det(lam'), a=-A*a'; both signs cancel. s=S*s'.
            self.images[atom] = _mul(determinant, scale_a if atom.kind == 'a' else scale_s, work)
            if not self.images[atom]:
                raise ValueError('chart annihilated a generic bracket')

    @staticmethod
    def _ratio(kind, i, j, sign, pivot):
        if i > j:
            i, j, sign = j, i, -sign
        powers = {Bracket(kind, i, j): 1}
        powers[pivot] = powers.get(pivot, 0) - 1
        return sign, powers

    def _negative_sum(self, values):
        result = {}
        for value in values:
            result = _add(result, value, self.work, -1)
        return result

    def constant(self, value=1):
        value = Fraction(value)
        return {self.zero: value} if value else {}

    def variable(self, index):
        return {tuple(int(i == index) for i in range(self.dimension)): Fraction(1)}

    def power(self, poly, exponent):
        if type(exponent) is not int or exponent < 0:
            raise ValueError('polynomial power must be a nonnegative integer')
        result = self.constant()
        while exponent:
            self.work.tick()
            if exponent & 1:
                result = _mul(result, poly, self.work)
            exponent >>= 1
            if exponent:
                poly = _mul(poly, poly, self.work)
        return result

    def bracket_power(self, bracket, exponent):
        key = bracket, exponent
        if key not in self.power_cache:
            self.power_cache[key] = self.power(self.images[bracket], exponent)
        return self.power_cache[key]

    def sparse_fraction(self, expression):
        den = {}
        for term in expression.terms:
            for atom, exponent in term.powers:
                if exponent < 0:
                    den[atom] = max(den.get(atom, 0), -exponent)
        numerator = {}
        for term in expression.terms:
            powers = dict(den)
            for atom, exponent in term.powers:
                powers[atom] = powers.get(atom, 0) + exponent
            value = self.constant(term.coefficient)
            for atom, exponent in sorted(powers.items()):
                if exponent:
                    value = _mul(value, self.bracket_power(atom, exponent), self.work)
            numerator = _add(numerator, value, self.work)
        return numerator, [(self.images[b], e) for b, e in sorted(den.items())]

    def factor_map(self, numerator, factors):
        result = {}
        for polynomial, exponent in factors:
            if not polynomial:
                raise _Unsupported('source denominator is identically zero on the generic chart')
            lead = polynomial[_poly._lead(polynomial)]
            monic = _scale(polynomial, 1 / lead, self.work)
            numerator = _scale(numerator, self.work.coeff(lead ** -exponent), self.work)
            if monic != self.constant():
                key = tuple(sorted(monic.items()))
                result[key] = (monic, result.get(key, (None, 0))[1] + exponent)
        return numerator, result

    def fraction(self, expression):
        if type(expression) is SparseExpression:
            return self.factor_map(*self.sparse_fraction(expression))
        return self.fraction_blocks([(block.numerator, block.denominator) for block in expression.blocks])

    def fraction_blocks(self, components):
        blocks = []
        for native_numerator, native_denominator in components:
            numerator, factors = self.sparse_fraction(native_numerator)
            for factor in native_denominator:
                polynomial, internal = self.sparse_fraction(factor.polynomial)
                if internal:
                    raise ValueError('canonical general denominator is not a polynomial')
                factors.append((polynomial, factor.exponent))
            blocks.append(self.factor_map(numerator, factors))
        common = {}
        for _, factors in blocks:
            for key, (poly, exponent) in factors.items():
                common[key] = (poly, max(exponent, common.get(key, (None, 0))[1]))
        numerator = {}
        for value, factors in blocks:
            self.work.common_denominator_blocks += 1
            for key, (poly, exponent) in sorted(common.items()):
                missing = exponent - factors.get(key, (None, 0))[1]
                if missing:
                    value = _mul(value, self.power(poly, missing), self.work)
            numerator = _add(numerator, value, self.work)
        return numerator, common

    def denominator(self, factors):
        result = self.constant()
        for poly, exponent in factors.values():
            result = _mul(result, self.power(poly, exponent), self.work)
        return result

    def lift(self, polynomial, context, extra_powers=None, unit=1):
        if len(polynomial) > self.work.limits.max_output_terms:
            raise _Stop('max_output_terms')
        terms = []
        for monomial, coefficient in sorted(polynomial.items()):
            powers = dict(extra_powers or {})
            coefficient *= unit
            for exponent, (sign, mapping) in zip(monomial, self.lifts):
                if exponent:
                    self.work.tick()
                    coefficient *= Fraction(sign) ** exponent
                    for bracket, power in mapping.items():
                        powers[bracket] = powers.get(bracket, 0) + power * exponent
            if any(abs(e) > self.work.limits.max_bracket_exponent for e in powers.values()):
                raise _Stop('max_bracket_exponent')
            terms.append(LaurentMonomial.from_mapping(self.work.coeff(coefficient), powers))
        result = SparseExpression(terms, context=context)
        self.work.tick()
        return result

    def reconstruct(self, source, numerator, factors):
        if not numerator:
            return (SparseExpression.zero(source.context) if type(source) is SparseExpression
                    else RationalExpression(context=source.context, budget=_ir_budget(self.work.limits)))
        remainder, pending = numerator, {}
        for key, (poly, multiplicity) in sorted(factors.items()):
            while multiplicity:
                quotient = _divide(remainder, poly, self.work)
                if quotient is None:
                    break
                remainder, multiplicity = quotient, multiplicity - 1
            if multiplicity:
                pending[key] = (poly, multiplicity)
        powers, unit, retained = {}, Fraction(1), []
        known = {}
        for bracket in self.brackets:
            poly = self.images[bracket]
            lead = poly[_poly._lead(poly)]
            key = tuple(sorted(_scale(poly, 1 / lead, self.work).items()))
            known.setdefault(key, (bracket, lead))
        for key, (poly, multiplicity) in pending.items():
            if key in known:
                bracket, lead = known[key]
                powers[bracket] = powers.get(bracket, 0) - multiplicity
                unit = self.work.coeff(unit * lead ** multiplicity)
            else:
                retained.append(DenominatorFactor(self.lift(poly, source.context), multiplicity))
        for bracket in [b for b in self.brackets if b not in (self.angle, self.square)] + [self.angle, self.square]:
            while remainder and set(remainder) != {self.zero}:
                quotient = _divide(remainder, self.images[bracket], self.work)
                if quotient is None:
                    break
                self.work.factors += 1
                if self.work.factors > self.work.limits.max_extracted_factors:
                    raise _Stop('max_extracted_factors')
                remainder = quotient
                powers[bracket] = powers.get(bracket, 0) + 1
        lifted = self.lift(remainder, source.context, powers, unit)
        if type(source) is SparseExpression:
            if retained:
                raise ValueError('Laurent source unexpectedly retained a general denominator')
            return lifted
        budget = _ir_budget(self.work.limits)
        candidate = RationalExpression((RationalBlock(lifted, retained, budget=budget),),
                                       context=source.context, budget=budget)
        self.work.tick()
        return candidate



def _grouped_sparse_candidate(source, kernel, work):
    """See docs/native_chart_implementation_notes.md."""
    groups = {}
    for term in source.terms:
        work.tick()
        grade = tuple(sum(exponent for bracket, exponent in term.powers if bracket.kind == kind)
                      for kind in ('a', 's'))
        groups.setdefault(grade, []).append(term)
    if len(groups) < 2:
        return source
    work.heterogeneous_sparse_partitions += 1
    terms, improved = [], False
    for _, component_terms in sorted(groups.items()):
        if len(component_terms) == 1:
            terms.extend(component_terms)
            work.preserved_native_terms += 1
            continue
        component = SparseExpression(component_terms, context=source.context)
        numerator, factors = kernel.fraction(component)
        candidate = kernel.reconstruct(component, numerator, factors)
        work.grouped_components += 1
        if complexity_rank(candidate) < complexity_rank(component):
            terms.extend(candidate.terms)
            improved = True
        else:
            terms.extend(component_terms)
            work.preserved_native_terms += len(component_terms)
    return SparseExpression(terms, context=source.context) if improved else source


def _grouped_candidate(source, kernel, work):
    if type(source) is SparseExpression:
        return _grouped_sparse_candidate(source, kernel, work)
    blocks, changed = [], False
    budget = _ir_budget(work.limits)
    for block in source.blocks:
        numerator = _grouped_sparse_candidate(block.numerator, kernel, work)
        changed = changed or numerator is not block.numerator
        blocks.append(RationalBlock(numerator, block.denominator, budget=budget))
    return RationalExpression(blocks, context=source.context, budget=budget) if changed else source


def check_general_chart_domain(source, *, limits=None):
    """See docs/native_chart_implementation_notes.md."""
    limits = GeneralChartLimits() if limits is None else limits
    if type(limits) is not GeneralChartLimits:
        raise TypeError('requires exact GeneralChartLimits')
    work, source_digest, spec, factors = _Work(limits), None, None, []
    work.strategy = 'generic-denominator-nonvanishing-only-v1'
    work.domain_authentication = DOMAIN_AUTHENTICATION_VERSION
    try:
        admitted = _authenticate_domain_source(source, work)
        source_digest = admitted.digest_hex
        spec = select_general_chart(admitted)
        if type(admitted) is RationalExpression:
            kernel = _Chart(spec, work)
            seen = set()
            for block in admitted.blocks:
                for factor in block.denominator:
                    digest = factor.polynomial.digest_hex
                    if digest in seen:
                        continue
                    seen.add(digest)
                    factors.append(digest)
                    value, denominator = kernel.sparse_fraction(factor.polynomial)
                    if denominator:
                        raise ValueError('canonical denominator factor is not a polynomial')
                    if not value:
                        return dict(status='invalid_domain', source_digest=source_digest,
                            factor_digests=factors, zero_factor_digest=digest, chart=spec.record(),
                            reason='source general denominator is identically zero on the generic chart',
                            work=work.record())
        work.tick()
        return dict(status='valid', source_digest=source_digest, factor_digests=factors,
                    chart=spec.record(), reason='all source denominators are nonzero generic polynomials',
                    work=work.record())
    except (_Stop, RationalBudgetExceeded) as exc:
        status, reason = 'censored', str(exc)
    except (_Unsupported, TypeError, ValueError, ZeroDivisionError) as exc:
        status, reason = 'unsupported', str(exc)
    return dict(status=status, source_digest=source_digest, factor_digests=factors,
                chart=None if spec is None else spec.record(), reason=reason, work=work.record())


def _domain(spec, source, candidate):
    brackets, general = set(), set()
    for expression in (source, candidate):
        for component, _ in _components(expression):
            for term in component.terms:
                brackets.update((b.kind, b.i, b.j) for b, e in term.powers if e < 0)
        if type(expression) is RationalExpression:
            general.update(_digest(_record(f.polynomial)) for block in expression.blocks for f in block.denominator)
    return dict(scope='generic-complex-massless-momentum-conserving-rational-identity',
        n_particles=spec.n_particles, dimension=4,
        angle_convention='negative-undotted-determinant', square_convention='positive-dotted-determinant',
        nonzero_chart_pivots=[['a', *spec.angle_pair], ['s', *spec.square_pair]],
        nonzero_input_and_output_denominator_brackets=[list(b) for b in sorted(brackets)],
        nonzero_general_denominator_digests=sorted(general),
        determinant_scales_retained=True, singular_boundary_values_certified=False,
        shortest_form_claimed=False)


def _certificate(source, candidate, representation, spec, selection, limits):
    body = dict(schema=CERTIFICATE_VERSION, algorithm=VERSION, representation=representation,
        source=_record(source), candidate=_record(candidate), source_digest=source.digest_hex,
        candidate_digest=candidate.digest_hex, chart=spec.record(), chart_selection=selection,
        domain=_domain(spec, source, candidate), limits=asdict(limits), rank_version=RANK_VERSION,
        input_rank=list(general_complexity_rank(source)), output_rank=list(general_complexity_rank(candidate)))
    body['digest'] = _digest(body)
    return body



def _negate(expression):
    return SparseExpression([LaurentMonomial(-term.coefficient, term.powers)
                             for term in expression.terms], context=expression.context)


def _native_difference(left, right, work):
    work.tick(left.term_count + right.term_count)
    result = SparseExpression([*left.terms, *_negate(right).terms], context=left.context)
    work.formally_cancelled_proof_terms += max(0, left.term_count + right.term_count - result.term_count)
    work.tick()
    return result


def _verify_body(body, work, *, reduced_blocks=False, source_reduced=False):
    if type(reduced_blocks) is not bool:
        raise ValueError("reduced_blocks must be boolean")
    if type(source_reduced) is not bool or (source_reduced and reduced_blocks):
        raise ValueError('invalid source-reduced proof mode')
    work.identity_execution_mode = 'source-reduced-v1' if source_reduced else "reduced-blocks-v1" if reduced_blocks else "complete-difference-v1"
    fields = {'schema', 'algorithm', 'representation', 'source', 'candidate', 'source_digest',
        'candidate_digest', 'chart', 'chart_selection', 'domain', 'limits', 'rank_version',
        'input_rank', 'output_rank', 'digest'}
    if type(body) is not dict or set(body) != fields:
        raise ValueError('general chart certificate fields differ')
    if (body['schema'] != CERTIFICATE_VERSION or body['algorithm'] != VERSION or
        body['rank_version'] != RANK_VERSION or
        _digest({k: v for k, v in body.items() if k != 'digest'}) != body['digest']):
        raise ValueError('general chart certificate version or digest differs')
    source = _decode(body['source'], body['representation'], work)
    candidate = _decode(body['candidate'], body['representation'], work, output=True)
    if source.context != candidate.context or source.digest_hex != body['source_digest'] or candidate.digest_hex != body['candidate_digest']:
        raise ValueError('general chart source/candidate/context binding differs')
    record = body['chart']
    if type(record) is not dict or set(record) != {'n_particles', 'angle_pair', 'square_pair', 'variables'}:
        raise ValueError('invalid general chart fields')
    spec = GeneralChartSpec(record['n_particles'], tuple(record['angle_pair']), tuple(record['square_pair']))
    if record != spec.record() or spec.n_particles != source.context.n_particles:
        raise ValueError('general chart particle or variable order differs')
    if body['chart_selection'] == SELECTION_VERSION:
        if spec != select_general_chart(source):
            raise ValueError('input-only chart selection differs')
    elif body['chart_selection'] == SUPPORT_SELECTION_VERSION:
        if spec != select_source_support_chart(source,work):
            raise ValueError('input-only support chart selection differs')
    elif body['chart_selection'] != 'explicit-disjoint-pivots-v2':
        raise ValueError('unknown general chart selection')
    if body['domain'] != _domain(spec, source, candidate):
        raise ValueError('general chart domain differs')
    if body['input_rank'] != list(general_complexity_rank(source)) or body['output_rank'] != list(general_complexity_rank(candidate)):
        raise ValueError('general chart complete complexity differs')
    # Fresh chart and decoded live fields, without reconstruction caches. Exact
    # native cancellation forms the COMPLETE difference before any expansion.
    # Unchanged context is not part of the remaining proof obligation. Original
    # denominators are checked first so cancelling 0/0 never invents a domain.
    chart = _Chart(spec, work)
    checked_factors = set()
    if type(source) is RationalExpression:
        for expression in (source, candidate):
            for block in expression.blocks:
                for factor in block.denominator:
                    if factor.polynomial.digest_hex in checked_factors:
                        continue
                    checked_factors.add(factor.polynomial.digest_hex)
                    value, denominator = chart.sparse_fraction(factor.polynomial)
                    if denominator or not value:
                        raise ValueError('original general denominator is zero or non-polynomial on chart')
    if type(source) is SparseExpression:
        difference = _native_difference(source, candidate, work)
        numerator, _ = chart.fraction(difference)
    elif source_reduced:
        from .partial_fractions_v1 import _Field, PartialFractionLimits, verify_coordinate_identity
        field = _Field(chart.dimension, work, PartialFractionLimits())
        diagnostic = dict(stage='source_fraction', blocks=[])
        work.identity_diagnostics = diagnostic
        n, factors = chart.fraction(source)
        diagnostic.update(stage='source_reduction', source_image_terms=len(n))
        reduced_source = field.make(n, tuple(factors.values()))
        diagnostic.update(source_reduced_terms=len(reduced_source.numerator),
                          source_reduced_factors=len(reduced_source.factors))
        terms = []
        for index, block in enumerate(candidate.blocks):
            diagnostic.update(stage='candidate_block_image', block=index)
            n, factors = chart.fraction_blocks([(block.numerator, block.denominator)])
            record = dict(index=index, image_terms=len(n), image_factors=len(factors))
            diagnostic['blocks'].append(record)
            diagnostic['stage'] = 'candidate_block_reduction'
            term = field.make(n, tuple(factors.values()))
            terms.append(term)
            record.update(reduced_terms=len(term.numerator), reduced_factors=len(term.factors))
        diagnostic.update(stage='source_to_candidate_identity', before_sum_operations=work.operations)
        equal = verify_coordinate_identity(reduced_source.numerator, reduced_source.factors,
                    tuple(terms), dimension=chart.dimension, work=work)
        diagnostic.update(stage='complete', equal=equal, after_sum_operations=work.operations)
        numerator = {} if equal else chart.constant()
    else:
        components = {}
        for expression, sign in ((source, 1), (candidate, -1)):
            for block in expression.blocks:
                key = block.denominator_key_bytes
                prior = components.get(key)
                numerator = block.numerator if prior is None else prior[0]
                if prior is None:
                    if sign < 0:
                        numerator = _native_difference(SparseExpression.zero(source.context), numerator, work)
                else:
                    numerator = (_native_difference(numerator, block.numerator, work) if sign < 0
                        else _native_difference(numerator, _negate(block.numerator), work))
                components[key] = (numerator, block.denominator)
        live_components = [pair for pair in components.values() if not pair[0].is_zero]
        if reduced_blocks:
            # A fresh independent calculation from decoded native blocks. No
            # proposal chart, quotient, residue or factor caches are reused.
            from .partial_fractions_v1 import _Field, PartialFractionLimits, verify_coordinate_identity
            field = _Field(chart.dimension, work, PartialFractionLimits())
            terms = []
            proof_diagnostics = dict(stage='block_images', blocks=[])
            work.identity_diagnostics = proof_diagnostics
            for index, component in enumerate(live_components):
                record = dict(index=index, native_terms=len(component[0].terms),
                              before_operations=work.operations)
                proof_diagnostics['blocks'].append(record)
                proof_diagnostics.update(stage='block_image', block=index)
                n, factors = chart.fraction_blocks([component])
                record.update(image_terms=len(n), image_factors=len(factors))
                proof_diagnostics['stage'] = 'block_reduction'
                reduced = field.make(n, tuple(factors.values()))
                terms.append(reduced)
                record.update(reduced_terms=len(reduced.numerator), reduced_factors=len(reduced.factors),
                              after_operations=work.operations)
            proof_diagnostics.update(stage='complete_reduced_difference', before_sum_operations=work.operations)
            equal = verify_coordinate_identity({}, (), tuple(terms), dimension=chart.dimension, work=work)
            proof_diagnostics.update(stage='complete', equal=equal, after_sum_operations=work.operations)
            numerator = {} if equal else chart.constant()
        else:
            numerator, _ = chart.fraction_blocks(live_components)
    if numerator:
        raise ValueError('fresh general chart cross-product identity failed')
    work.fresh_proofs += 1
    work.tick()
    return source, candidate


def normalize_general_spinor_chart(source, *, limits=None, chart=None,
                                   skip_whole_after_group_failure=False,
                                   chart_selection=SELECTION_VERSION):
    """See docs/native_chart_implementation_notes.md."""
    limits = GeneralChartLimits() if limits is None else limits
    if type(limits) is not GeneralChartLimits or (chart is not None and type(chart) is not GeneralChartSpec):
        raise TypeError('requires exact GeneralChartLimits and GeneralChartSpec')
    limits.__post_init__()
    if type(chart_selection) is not str or chart_selection not in (SELECTION_VERSION, SUPPORT_SELECTION_VERSION):
        raise ValueError('unknown general chart selection policy')
    if chart is not None and chart_selection != SELECTION_VERSION:
        raise ValueError('explicit chart cannot also request source support selection')
    if type(skip_whole_after_group_failure) is not bool:
        raise TypeError('skip_whole_after_group_failure must be boolean')
    work, input_rank = _Work(limits), None
    work.group_failure_control = (GROUP_FAILURE_CONTROL_VERSION if skip_whole_after_group_failure
                                  else LEGACY_GROUP_FAILURE_CONTROL_VERSION)
    try:
        admitted, representation = _authenticate(source, work)
        input_rank = general_complexity_rank(admitted)
        spec = (select_source_support_chart(admitted, work) if chart_selection == SUPPORT_SELECTION_VERSION
                else select_general_chart(admitted)) if chart is None else chart
        if spec.n_particles != admitted.context.n_particles:
            raise ValueError('explicit chart particle count differs')
        kernel = _Chart(spec, work)
        candidate = _grouped_candidate(admitted, kernel, work)
        if general_complexity_rank(candidate) < input_rank:
            work.strategy = 'bidegree-components-native-context-preservation-v1'
        elif (skip_whole_after_group_failure and type(admitted) is SparseExpression
              and work.heterogeneous_sparse_partitions):
            candidate = admitted
            work.strategy = 'heterogeneous-groups-no-progress-native-incumbent-v1'
        else:
            work.whole_fraction_attempts += 1
            numerator, factors = kernel.fraction(admitted)
            candidate = kernel.reconstruct(admitted, numerator, factors)
        _admit(candidate, work, output=True)
        certificate = _certificate(admitted, candidate, representation, spec,
            chart_selection if chart is None else 'explicit-disjoint-pivots-v2', limits)
        _plain_document(certificate, work)
        _bound_carrier(_canonical(certificate),work,certificate=True)
        if len(_canonical(certificate)) > limits.max_certificate_bytes:
            raise _Stop('max_certificate_bytes')
        _verify_body(certificate, work)
        work.tick()
        return GeneralChartResult('verified', 'fresh exact whole-expression identity on declared generic patch',
            source, candidate, certificate, work.record(), input_rank, general_complexity_rank(candidate))
    except (_Stop, RationalBudgetExceeded) as exc:
        return GeneralChartResult('censored', str(exc), source, source, None, work.record(), input_rank, input_rank)
    except (_Unsupported, ValueError, ZeroDivisionError) as exc:
        return GeneralChartResult('unsupported', str(exc), source, source, None, work.record(), input_rank, input_rank)


VERIFICATION_EXECUTION_VERSION = 'general-chart-fresh-identity-execution-v1'


def verify_general_chart_certificate(document, *, limits=None,
                                     identity_execution_mode='complete-difference-v1'):
    """Fresh exact proof; false/malformed/censored certificates raise ValueError.

    Explicit reduced execution uses the existing fresh coordinate-field proof
    paths. All modes decode the same complete source/candidate, bind the same
    domain/ranks, and share the claimed/local limits. Default execution and the
    certificate format are unchanged; no proposal caches or point checks prove
    an identity. The work receipt identifies the selected execution strategy.
    """
    if (type(identity_execution_mode) is not str or identity_execution_mode not in
            ('complete-difference-v1', 'reduced-blocks-v1', 'source-reduced-v1')):
        raise ValueError('unknown exact identity execution mode')
    limits = GeneralChartLimits() if limits is None else limits
    if type(limits) is not GeneralChartLimits:
        raise TypeError('requires exact GeneralChartLimits')
    work = _Work(limits)
    try:
        if type(document) is dict:
            _plain_document(document, work)
            raw = _canonical(document)
        elif type(document) in (str, bytes):
            raw = document.encode('utf-8') if type(document) is str else document
        else:
            raise ValueError('certificate must be plain JSON')
        if len(raw) > limits.max_certificate_bytes:
            raise ValueError('certificate byte bound exceeded')
        _bound_carrier(raw,work,certificate=True)
        body = json.loads(raw, object_pairs_hook=_poly._unique_object, parse_constant=_poly._reject_constant)
        _plain_document(body, work)
        claimed = GeneralChartLimits(**body['limits'])
        work.limits = GeneralChartLimits(**{key: min(value, getattr(claimed, key)) for key, value in asdict(limits).items()})
        if len(raw) > work.limits.max_certificate_bytes:
            raise ValueError('certificate claimed byte bound exceeded')
        _bound_carrier(raw,work,certificate=True)
        _plain_document(body,work)
        source, candidate = _verify_body(body, work,
            reduced_blocks=identity_execution_mode == 'reduced-blocks-v1',
            source_reduced=identity_execution_mode == 'source-reduced-v1')
        work.tick()
    except (_Stop, RationalBudgetExceeded, _Unsupported) as exc:
        raise ValueError(f'general chart verification censored or unsupported: {exc}') from exc
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('malformed bounded general chart certificate') from exc
    return dict(verified=True, certificate_digest=body['digest'], source_digest=source.digest_hex,
                candidate_digest=candidate.digest_hex, domain=body['domain'], work=work.record())


__all__ = ['VERSION', 'CERTIFICATE_VERSION', 'WORK_VERSION', 'RANK_VERSION',
    'VERIFICATION_EXECUTION_VERSION',
    'GROUP_FAILURE_CONTROL_VERSION', 'LEGACY_GROUP_FAILURE_CONTROL_VERSION',
    'DOMAIN_AUTHENTICATION_VERSION',
    'GeneralChartLimits', 'GeneralChartSpec', 'GeneralChartResult', 'general_complexity_rank',
    'SELECTION_VERSION', 'SUPPORT_SELECTION_VERSION',
    'select_general_chart', 'select_source_support_chart', 'check_general_chart_domain',
    'normalize_general_spinor_chart', 'verify_general_chart_certificate']
