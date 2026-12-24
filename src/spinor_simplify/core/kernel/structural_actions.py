"""Bounded, input-derived collect actions with independent local ring replay.

The catalogue is a declared finite proposal directory, not an exhaustive algebra
domain.  Candidate construction uses Native factor_view.  Certification does
not: original factor subtrees become formal Laurent atoms, and only the selected
sum is expanded.  Original and intermediate domain carriers must still be kept
by the owner/verifier; cancellation never licenses a pointwise extension.
"""
from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, factor_view, normalize, fragment
from spinor_mcts.dataio.factor_context import occurrence_node, splice_occurrence

SCHEMA = 'joint-structural-action-v1'
METHODS = ('collect_common_factor', 'collect_common_denominator')
MAX_ACTIONS = 64
MAX_POSITIONS = 16
MAX_SOURCE_NODES = 100000
MAX_OCCURRENCES = 64
MAX_VISITS = 4096
MAX_CHILDREN = 4096
MAX_TRIES = 256
MAX_REPLACEMENT_NODES = 8192
MAX_ACTION_BYTES = 1024 * 1024
MAX_CATALOG_BYTES = 8 * 1024 * 1024
MAX_FORMAL_TERMS = 512
MAX_FORMAL_PRODUCTS = 65536
MAX_COEFFICIENT_BITS = 32768
MAX_ATOM_REFINEMENTS = 256
CHECKER_VERSION = 'source-atom-refinement-v2'
FIELDS = frozenset(('kind', 'schema', 'method', 'source_digest', 'node',
                    'occurrence', 'positions', 'domain_digest',
                    'replacement', 'replacement_digest'))


class StructuralCapacity(ExpansionLimit):
    """No mathematical rejection is inferred from a resource bound."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def is_structural(action):
    return isinstance(action, dict) and action.get('kind') == 'structural'


def _children(node):
    return node.get('children', [node['base']] if node['type'] == 'power' else [])


_KEYS_CACHE = {}
_FACTOR_VIEW_CACHE = {}


def _keys(dag):
    """Exact syntactic subtree keys; never quotient by kinematic equivalence."""
    dk = dag.digest
    cached = _KEYS_CACHE.get(dk)
    if cached is not None:
        return cached
    if len(dag.nodes) > MAX_SOURCE_NODES:
        raise StructuralCapacity('structural source node capacity')
    keys = []
    for node in dag.nodes:
        item = dict(node)
        if node['type'] in ('add', 'multiply'):
            item['children'] = sorted(keys[j] for j in node['children'])
        elif node['type'] == 'power':
            item['base'] = keys[node['base']]
        keys.append(_hash(item))
    if len(_KEYS_CACHE) >= 256:
        _KEYS_CACHE.pop(next(iter(_KEYS_CACHE)))
    _KEYS_CACHE[dk] = keys
    return keys


def _metadata(dag):
    return {k: v for k, v in dag.record.items() if k not in ('nodes', 'root')}


def _inverse_keys(dag, keys):
    return sorted({keys[n['base']] for n in dag.nodes
                   if n['type'] == 'power' and n['exponent'] < 0})


def domain_digest(dag):
    """Bind complete DAG metadata and every original inverse-base syntax.

    The source digest additionally binds all nodes, parameters and coefficients.
    Packet-level guards are external to CutDAG and remain the verifier's duty.
    """
    keys = _keys(dag)
    return _hash(dict(metadata=_metadata(dag), inverse_bases=_inverse_keys(dag, keys)))


@dataclass
class _CatalogSource:
    source_digest: str
    binding: str
    normalized_digest: str
    builder: Builder
    mapping: list


def _builder_for(dag, prepared):
    if prepared is None:
        b = Builder()
        return b, b.import_dag(dag)
    # Builder never mutates interned node dictionaries. Isolate the tables for
    # each proposal to reproduce fresh-import insertion and export order.
    b = copy(prepared.builder)
    b.nodes = b.nodes.copy()
    b.scalars = b.scalars.copy()
    b.table = b.table.copy()
    return b, prepared.mapping


def _validate(dag, action, prepared=None):
    if not isinstance(action, dict) or set(action) != FIELDS:
        raise ValueError('closed structural action schema required')
    if action['kind'] != 'structural' or action['schema'] != SCHEMA:
        raise ValueError('unknown structural action schema')
    if action['method'] not in METHODS:
        raise ValueError('unknown structural method')
    if action['source_digest'] != (prepared.source_digest if prepared else dag.digest):
        raise ValueError('stale structural source')
    if action['domain_digest'] != (prepared.binding if prepared else domain_digest(dag)):
        raise ValueError('foreign structural domain')
    path, positions = action['occurrence'], action['positions']
    if (not isinstance(path, list) or len(path) > MAX_VISITS or
            any(type(i) is not int or i < 0 for i in path)):
        raise ValueError('invalid structural occurrence')
    node = occurrence_node(dag, path)
    if type(action['node']) is not int or action['node'] != node:
        raise ValueError('structural occurrence node mismatch')
    parent = dag.nodes[node]
    if parent['type'] != 'add':
        raise ValueError('structural parent must be an add')
    if (not isinstance(positions, list) or
            not 2 <= len(positions) <= MAX_POSITIONS or
            any(type(i) is not int or not 0 <= i < len(parent['children']) for i in positions) or
            positions != sorted(set(positions))):
        raise ValueError('invalid structural positions')
    if len(canonical(action).encode()) > MAX_ACTION_BYTES:
        raise StructuralCapacity('structural action byte capacity')
    replacement = CutDAG(action['replacement'])
    if len(replacement.nodes) > MAX_REPLACEMENT_NODES:
        raise StructuralCapacity('structural replacement node capacity')
    if replacement.digest != action['replacement_digest']:
        raise ValueError('structural replacement digest mismatch')
    if _metadata(replacement) != _metadata(dag):
        raise ValueError('structural replacement metadata mismatch')
    return node, path, positions, replacement


def _selected(dag, node, positions, prepared=None):
    builder, mapping = _builder_for(dag, prepared)
    root = builder.add(mapping[dag.nodes[node]['children'][p]] for p in positions)
    return builder.export(dag, root)


def _merge(dag, node, path, positions, replacement, prepared=None):
    builder, mapping = _builder_for(dag, prepared)
    local = builder.import_dag(replacement)[replacement.root]
    selected = set(positions)
    parent = builder.add([mapping[j] for p, j in enumerate(dag.nodes[node]['children'])
                          if p not in selected] + [local])
    if not path:
        return builder.export(dag, parent)
    # Splice directly along path inside the already-imported builder (O(depth) instead of re-importing dag)
    def rebuild(cur, depth):
        if depth == len(path):
            return parent
        n = dag.nodes[cur]
        pos = path[depth]
        if n['type'] == 'power':
            return builder.power(rebuild(n['base'], depth + 1), n['exponent'])
        children = [rebuild(j, depth + 1) if k == pos else mapping[j]
                    for k, j in enumerate(n['children'])]
        return builder.add(children) if n['type'] == 'add' else builder.mul(children)
    return builder.export(dag, rebuild(dag.root, 0))


def _atoms(dag, keys):
    """Original multiplicative operands only; composite operands stay opaque."""
    atoms = set()
    roots = dag.nodes[dag.root].get('children', []) if dag.nodes[dag.root]['type'] == 'add' else [dag.root]
    if len(roots) > MAX_FORMAL_TERMS:
        raise StructuralCapacity('structural local summand capacity')
    stack = list(roots)
    while stack:
        i = stack.pop()
        node = dag.nodes[i]
        if node['type'] == 'multiply':
            stack.extend(node['children'])
        elif node['type'] == 'power':
            if dag.nodes[node['base']]['type'] != 'rational':
                atoms.add(keys[node['base']])
        elif node['type'] != 'rational':
            atoms.add(keys[i])
    return atoms


class _LaurentRing:
    """One shared resource account for both sides and all source refinements."""
    def __init__(self):
        self.products = 0

    def checked(self, poly):
        result = {m: q for m, q in poly.items() if q}
        if len(result) > MAX_FORMAL_TERMS:
            raise StructuralCapacity('structural formal support capacity')
        if any(max(abs(q.numerator).bit_length(), q.denominator.bit_length()) > MAX_COEFFICIENT_BITS
               for q in result.values()):
            raise StructuralCapacity('structural coefficient capacity')
        return result

    def multiply(self, left, right):
        self.products += len(left) * len(right)
        if self.products > MAX_FORMAL_PRODUCTS:
            raise StructuralCapacity('structural formal multiplication capacity')
        output = defaultdict(Fraction)
        for a, x in left.items():
            for b, y in right.items():
                powers = dict(a)
                for key, exponent in b:
                    powers[key] = powers.get(key, 0) + exponent
                output[tuple(sorted((k, e) for k, e in powers.items() if e))] += x * y
        return self.checked(output)

    def power(self, base, exponent):
        if not base:
            if exponent < 0: raise ValueError('zero formal denominator')
            return {(): Fraction(1)} if exponent == 0 else {}
        if len(base) == 1:
            ((monomial, coefficient),) = base.items()
            if max(abs(coefficient.numerator).bit_length(), coefficient.denominator.bit_length()) * abs(exponent) > MAX_COEFFICIENT_BITS:
                raise StructuralCapacity('structural coefficient power capacity')
            return self.checked({tuple((k, e * exponent) for k, e in monomial if e * exponent): coefficient ** exponent})
        if exponent < 0:
            raise ValueError('new non-atomic formal denominator')
        result = {(): Fraction(1)}
        # A sum power is expanded only within the shared local product budget.
        while exponent:
            if exponent & 1: result = self.multiply(result, base)
            exponent //= 2
            if exponent: base = self.multiply(base, base)
        return result


def _formal(dag, atoms, ring=None):
    """Parse exact Laurent arithmetic over a strictly source-bound atom set."""
    ring = ring if ring is not None else _LaurentRing()
    keys = _keys(dag)
    memo = {}

    def visit(i):
        if i in memo:
            return memo[i]
        node = dag.nodes[i]
        kind = node['type']
        if keys[i] in atoms:
            result = {((keys[i], 1),): Fraction(1)}
        elif kind == 'rational':
            result = {(): Fraction(int(node['numerator']), int(node['denominator']))}
        elif kind == 'add':
            result = defaultdict(Fraction)
            for child in node['children']:
                for monomial, coefficient in visit(child).items():
                    result[monomial] += coefficient
        elif kind == 'multiply':
            result = {(): Fraction(1)}
            for child in node['children']:
                result = ring.multiply(result, visit(child))
        elif kind == 'power':
            result = ring.power(visit(node['base']), node['exponent'])
        else:
            raise ValueError('replacement contains a non-source formal atom')
        memo[i] = ring.checked(result)
        return memo[i]

    return visit(dag.root)


def _clear_denominators(poly, original_inverse_bases, ring):
    """Multiply by a monomial known nonzero on the original source domain.

    This does not assume that arbitrary numerator factors are nonzero. Every
    factor used here must be an original inverse base, including nested ones.
    """
    shift = {}
    for monomial in poly:
        for atom, exponent in monomial:
            if exponent < 0: shift[atom] = max(shift.get(atom, 0), -exponent)
    if not set(shift) <= original_inverse_bases:
        raise ValueError('unguarded denominator clearing in structural proof')
    if shift:
        poly = ring.multiply(poly, {tuple(sorted(shift.items())): Fraction(1)})
    return poly, shift


def _refine_difference(source, keys, atoms, difference, original_inverse_bases, ring):
    """Substitute source definitions, never a factor_view reconstruction.

    Builder may expose children of an original composite factor during legal
    add/multiply normalization. Composite atoms therefore cannot all be treated
    as independent variables. Start with the cheap formal difference, and refine
    only composite atoms that survive cancellation. Clear original guarded
    denominators before each substitution so a composite sum is never inverted
    as though it were a Laurent monomial. Reverse source topology ensures every
    substituted definition refers only to strictly earlier source nodes.
    """
    by_key = {}
    for index, key in enumerate(keys): by_key.setdefault(key, index)
    refinements, clearings, used_bases = [], [], set()
    for atom in sorted(atoms, key=lambda key: by_key[key], reverse=True):
        if not difference: break
        index = by_key[atom]
        if source.nodes[index]['type'] in ('bracket', 'parameter', 'rational'): continue
        if not any(atom in dict(monomial) for monomial in difference): continue
        if len(refinements) >= MAX_ATOM_REFINEMENTS:
            raise StructuralCapacity('structural source atom refinement capacity')
        difference, multiplier = _clear_denominators(difference, original_inverse_bases, ring)
        if multiplier:
            used_bases.update(multiplier)
            clearings.append(dict(atom_count=len(multiplier), multiplier_sha256=_hash(sorted(multiplier.items()))))
        # Removing this one key exposes its real source definition. Other
        # original factors remain opaque until their own source-ordered turn.
        body = _formal(fragment(source, index), atoms - {atom}, ring)
        refined = defaultdict(Fraction)
        for monomial, coefficient in difference.items():
            powers = dict(monomial); exponent = powers.pop(atom, 0)
            if exponent < 0: raise ValueError('negative composite exponent after guarded clearing')
            expansion = ring.power(body, exponent)
            remainder = {tuple(sorted(powers.items())): coefficient}
            for term, value in ring.multiply(remainder, expansion).items(): refined[term] += value
        difference = ring.checked(refined)
        refinements.append(dict(atom_sha256=atom, source_node=index, body_formal_support=len(body)))
    if difference:
        raise ValueError('independent structural Laurent identity mismatch')
    return dict(checker_version=CHECKER_VERSION, refinement_count=len(refinements),
                refinements=refinements, denominator_clearing_count=len(clearings),
                denominator_clearings=clearings, cleared_source_base_count=len(used_bases),
                cleared_source_bases_sha256=_hash(sorted(used_bases)),
                shared_formal_products=ring.products, local_source_digest=source.digest)


def _local_identity(dag, node, positions, replacement, local=None):
    source = _selected(dag, node, positions) if local is None else local
    source_keys = _keys(source)
    old_poles = set(_inverse_keys(source, source_keys))
    new_poles = set(_inverse_keys(replacement, _keys(replacement)))
    if not new_poles <= old_poles:
        raise ValueError('structural action introduces a denominator base')
    atoms = (_atoms(source, source_keys) | old_poles |
             {source_keys[i] for i, n in enumerate(source.nodes) if n['type'] in ('bracket', 'parameter')})
    ring = _LaurentRing()
    left, right = _formal(source, atoms, ring), _formal(replacement, atoms, ring)
    difference = defaultdict(Fraction)
    for term, value in left.items(): difference[term] += value
    for term, value in right.items(): difference[term] -= value
    difference = ring.checked(difference)
    details = _refine_difference(source, source_keys, atoms, difference, old_poles, ring)
    return len(atoms), len(left), details


def apply(dag, action):
    return _checked_apply(dag, action)


def _checked_apply(dag, action, prepared=None, local=None):
    node, path, positions, replacement = _validate(dag, action, prepared)
    _local_identity(dag, node, positions, replacement, local)
    result = _merge(dag, node, path, positions, replacement, prepared)
    if result.digest == (prepared.normalized_digest if prepared else normalize(dag).digest):
        raise ValueError('structural normalization no-op')
    return result


def independent_step(source, action, endpoint):
    """Check the submitted local identity, then independently rebuild its shell.

    Fresh catalogue membership is a separate owner/verifier obligation.  This
    checker calls neither factor_view nor apply nor the candidate enumerator.
    """
    node, path, positions, replacement = _validate(source, action)
    atom_count, support, details = _local_identity(source, node, positions, replacement)
    if _metadata(source) != _metadata(endpoint):
        raise ValueError('structural endpoint metadata mismatch')
    builder = Builder()
    original = builder.import_dag(source)
    local = builder.import_dag(replacement)[replacement.root]
    selected = set(positions)

    def rebuild(i, depth):
        current = source.nodes[i]
        if depth == len(path):
            return builder.add([original[j] for p, j in enumerate(current['children'])
                                if p not in selected] + [local])
        position = path[depth]
        if current['type'] == 'power':
            return builder.power(rebuild(current['base'], depth + 1), current['exponent'])
        children = [rebuild(j, depth + 1) if p == position else original[j]
                    for p, j in enumerate(current['children'])]
        return builder.add(children) if current['type'] == 'add' else builder.mul(children)

    expected = builder.export(source, rebuild(source.root, 0))
    if expected.digest != endpoint.digest:
        raise ValueError('independent structural occurrence endpoint mismatch')
    if endpoint.digest == normalize(source).digest:
        raise ValueError('structural normalization no-op')
    return dict(schema='joint-structural-step-v1', accepted=True, method=action['method'],
                source=source.digest, endpoint=endpoint.digest, action_sha256=_hash(action),
                domain_digest=action['domain_digest'], replacement_digest=replacement.digest,
                checker='source-bound atom definitions and guarded exact local Laurent refinement; independent occurrence shell',
                formal_atoms=atom_count, formal_support=support, retained_source_domain=True,
                new_denominator_bases=[],
                scope='intersection of original and every intermediate nonzero denominator domain', **details)


def _factor_tokens(dag, index, keys):
    factors, denominators = set(), set()
    stack = [index]
    while stack:
        i = stack.pop()
        node = dag.nodes[i]
        if node['type'] == 'multiply':
            stack.extend(node['children'])
        elif node['type'] != 'rational':
            factors.add(keys[i])
            if node['type'] == 'power' and node['exponent'] < 0:
                denominators.add(keys[node['base']])
    return factors, denominators


def _subsets(dag, node, keys):
    """Coupled support windows, then adjacent windows; bounded and target-free."""
    children = dag.nodes[node]['children']
    if len(children) > MAX_CHILDREN:
        raise StructuralCapacity('structural add child capacity')
    seen = set()

    def windows(positions):
        if len(positions) <= MAX_POSITIONS:
            if len(positions) >= 2:
                yield tuple(positions)
        else:
            for start in range(0, len(positions) - 1, MAX_POSITIONS // 2):
                yield tuple(positions[start:start + MAX_POSITIONS])

    if 2 <= len(children) <= MAX_POSITIONS:
        positions = tuple(range(len(children)))
        seen.add(positions)
        yield positions
    buckets = defaultdict(list)
    for p, child in enumerate(children):
        factors, denominators = _factor_tokens(dag, child, keys)
        for key in factors:
            buckets[('factor', key)].append(p)
        for key in denominators:
            buckets[('denominator', key)].append(p)
    for key in sorted(buckets):
        for positions in windows(buckets[key]):
            if len(positions) >= 2 and positions not in seen:
                seen.add(positions)
                yield positions
    for positions in windows(list(range(len(children)))):
        if len(positions) >= 2 and positions not in seen:
            seen.add(positions)
            yield positions
    for p in range(len(children) - 1):
        positions = (p, p + 1)
        if positions not in seen:
            seen.add(positions)
            yield positions


def catalog(dag, limit=0):
    """Return (actions, coverage).  Capacity is explicit, never negative proof."""
    if type(limit) is not int or not 0 <= limit <= MAX_ACTIONS:
        raise ValueError('structural_limit must be an integer in [0, 64]')
    coverage = dict(schema='joint-structural-catalog-v1', source=dag.digest,
                    enabled=bool(limit), action_limit=limit, action_count=0,
                    complete_algebra_domain=False, scope='bounded input-derived collect proposal directory',
                    status='disabled' if not limit else 'directory_exhausted',
                    visits=0, add_occurrences=0, proposals=0, noops=0,
                    inapplicable=0, capacity_rejections=0, reasons=[])
    if not limit:
        return [], coverage
    actions, seen, byte_count = [], set(), 0
    try:
        keys = _keys(dag)
        binding = _hash(dict(metadata=_metadata(dag), inverse_bases=_inverse_keys(dag, keys)))
        builder, mapping = _builder_for(dag, None)
        normalized = builder.export(dag,mapping[dag.root]).digest
        prepared = _CatalogSource(coverage['source'], binding, normalized, builder, mapping)
        stack = [(dag.root, [])]
        while stack:
            node, path = stack.pop()
            coverage['visits'] += 1
            if coverage['visits'] > MAX_VISITS:
                raise StructuralCapacity('structural occurrence visit capacity')
            current = dag.nodes[node]
            if current['type'] == 'add':
                coverage['add_occurrences'] += 1
                if coverage['add_occurrences'] > MAX_OCCURRENCES:
                    raise StructuralCapacity('structural add occurrence capacity')
                for positions in _subsets(dag, node, keys):
                    local = _selected(dag, node, positions, prepared)
                    for method in METHODS:
                        coverage['proposals'] += 1
                        if coverage['proposals'] > MAX_TRIES:
                            raise StructuralCapacity('structural proposal capacity')
                        try:
                            fv_key = (local.digest, method)
                            cached_fv = _FACTOR_VIEW_CACHE.get(fv_key)
                            if cached_fv is None:
                                try:
                                    replacement, _, _ = factor_view(local, local.root, method.removeprefix('collect_'))
                                    cached_fv = (replacement, None)
                                except ExpansionLimit as e:
                                    cached_fv = (None, e)
                                if len(_FACTOR_VIEW_CACHE) >= 2048:
                                    _FACTOR_VIEW_CACHE.pop(next(iter(_FACTOR_VIEW_CACHE)))
                                _FACTOR_VIEW_CACHE[fv_key] = cached_fv
                            replacement, err = cached_fv
                            if err is not None:
                                raise err
                            if len(replacement.nodes) > MAX_REPLACEMENT_NODES:
                                raise StructuralCapacity('structural replacement node capacity')
                            if replacement.digest == local.digest:
                                coverage['noops'] += 1
                                continue
                            _local_identity(dag, node, positions, replacement, local)
                            endpoint = _merge(dag, node, path, positions, replacement, prepared)
                            endpoint_digest = endpoint.digest
                            if endpoint_digest == normalized or endpoint_digest in seen:
                                coverage['noops'] += 1
                                continue
                            action = dict(kind='structural', schema=SCHEMA, method=method,
                                          source_digest=prepared.source_digest, node=node, occurrence=path,
                                          positions=list(positions), domain_digest=binding,
                                          replacement=replacement.record, replacement_digest=replacement.digest)
                            size = len(canonical(action).encode())
                            if size > MAX_ACTION_BYTES:
                                raise StructuralCapacity('structural action byte capacity')
                            if byte_count + size > MAX_CATALOG_BYTES:
                                raise StructuralCapacity('structural catalogue byte capacity')
                            byte_count += size
                            seen.add(endpoint_digest)
                            actions.append(action)
                            if len(actions) >= limit:
                                coverage['status'] = 'proposal_limit'
                                coverage['action_count'] = len(actions)
                                coverage['action_bytes'] = byte_count
                                return actions, coverage
                        except StructuralCapacity as error:
                            coverage['capacity_rejections'] += 1
                            reason = str(error)
                            if reason not in coverage['reasons']:
                                coverage['reasons'].append(reason)
                        except ExpansionLimit:
                            coverage['inapplicable'] += 1
                        except ValueError as error:
                            if str(error) == 'structural normalization no-op':
                                coverage['noops'] += 1
                            else:
                                raise
            children = _children(current)
            stack.extend((child, path + [p]) for p, child in reversed(list(enumerate(children))))
    except StructuralCapacity as error:
        coverage['status'] = 'capacity_unknown'
        coverage['reasons'].append(str(error))
    if coverage['capacity_rejections'] and coverage['status'] == 'directory_exhausted':
        coverage['status'] = 'capacity_unknown'
    coverage['action_count'] = len(actions)
    coverage['action_bytes'] = byte_count
    return actions, coverage
