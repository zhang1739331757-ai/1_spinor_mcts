"""Contract actual Laurent summands with the three-term determinant identity.

The directory is built only from the bracket alphabet of the declared DAG.
Each retained update deletes at least one summand. All multipliers use two
positive numerator factors of an existing term, so new poles are never needed.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from itertools import combinations
import json

from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, fragment, normalize

METHOD = 'bracket_contractions'
SCHEMA = 'local-schouten-contraction-v1'
CAP_STEPS = 8192
CAP_TRIALS = 1000000

_LABEL_LIMIT = ContextVar('bracket_contraction_label_limit', default=8)


@contextmanager
def regional_alphabet():
    """Keep global leg names on small Zero subexpressions of a multi-row cut."""
    token = _LABEL_LIMIT.set(12)
    try:
        yield
    finally:
        _LABEL_LIMIT.reset(token)


def _context(source):
    labels = sorted(source.labels)
    if not 4 <= len(labels) <= _LABEL_LIMIT.get() or len(source.nodes) > 30000:
        raise ExpansionLimit('bracket contraction input outside bounded alphabet/node count')
    atoms = [(kind, a, b) for kind in ('a', 's') for a,b in combinations(labels, 2)]
    numbers = {atom:i for i,atom in enumerate(atoms)}
    relations = []
    by_pair = {}
    for kind in ('a','s'):
        for legs in combinations(labels, 4):
            a,b,c,d = legs
            pairs = [(a,b,c,d), (a,c,b,d), (a,d,b,c)]
            pairs = [tuple(sorted((numbers[kind,x,y], numbers[kind,z,w]))) for x,y,z,w in pairs]
            index = len(relations)
            for slot,pair in enumerate(pairs):
                by_pair[pair] = (index, slot)
            relations.append((legs,pairs))
    return atoms, numbers, relations, by_pair


def _monomials(source, numbers, check):
    """Parse only products/powers of brackets. Composite terms remain intact."""
    zero = (0,) * len(numbers)
    rows = []
    for i,node in enumerate(source.nodes):
        if not i % 128: check()
        kind = node['type']
        row = None
        if kind == 'rational':
            row = (zero, Fraction(int(node['numerator']), int(node['denominator'])))
        elif kind == 'bracket':
            a,b = node['labels']
            if a == b: row = (zero, Fraction(0))
            else:
                key = list(zero)
                key[numbers[node['kind'],min(a,b),max(a,b)]] = 1
                row = (tuple(key), Fraction(1 if a<b else -1))
        elif kind == 'multiply' and all(rows[j] is not None for j in node['children']):
            key = list(zero)
            q = Fraction(1)
            for j in node['children']:
                powers, scale = rows[j]
                q *= scale
                for k,p in enumerate(powers):
                    key[k] += p
            row = (tuple(key), q)
        elif kind == 'power' and rows[node['base']] is not None:
            powers, scale = rows[node['base']]
            exponent = node['exponent']
            if not scale and exponent < 0:
                raise ExpansionLimit('unavailable inverse of identically zero coefficient')
            row = (tuple(p*exponent for p in powers), scale**exponent)
        if row is not None and (any(abs(p)>1024 for p in row[0]) or
                max(row[1].numerator.bit_length(), row[1].denominator.bit_length()) > 32768):
            raise ExpansionLimit('bracket contraction Laurent coefficient/exponent bound')
        rows.append(row)
    return rows


def _keys(anchor, pairs, slot):
    base = list(anchor)
    i,j = pairs[slot]
    if base[i] <= 0 or base[j] <= 0:
        raise ValueError('Schouten multiplier cannot introduce a new denominator')
    base[i] -= 1
    base[j] -= 1
    result = []
    for i,j in pairs:
        key = base.copy()
        key[i] += 1
        key[j] += 1
        result.append(tuple(key))
    return result


def _updates(poly, keys, slot):
    # [ab][cd] - [ac][bd] + [ad][bc] = 0, separately in either chirality.
    amount = poly[keys[slot]] * (-1 if slot == 1 else 1)
    old = [poly.get(k, 0) for k in keys]
    new = [old[0]-amount, old[1]+amount, old[2]-amount]
    return new, sum(bool(q) for q in old)-sum(bool(q) for q in new)


def _replace(poly, keys, new):
    for key,q in zip(keys,new):
        if q: poly[key] = q
        else: poly.pop(key, None)


def _search(poly, relations, by_pair, check, work):
    """Greedy strictly decreasing support; finish a retained prefix at the caps."""
    trace = []
    while True:
        start_count = len(poly)
        for anchor in sorted(poly):
            if anchor not in poly: continue
            positive = [i for i,p in enumerate(anchor) if p>0]
            for pair in combinations(positive,2):
                option = by_pair.get(pair)
                if option is None: continue
                work['trials'] += 1
                if not work['trials'] % 128: check()
                if work['trials'] > CAP_TRIALS or work['steps'] >= CAP_STEPS:
                    return trace
                rid, slot = option
                keys = _keys(anchor, relations[rid][1], slot)
                new, gain = _updates(poly,keys,slot)
                if gain > 0:
                    _replace(poly, keys, new)
                    trace.append([rid,slot, list(anchor)])
                    work['steps'] += 1
                    break
        if len(poly) == start_count: return trace


def _verify_updates(poly, trace, relations, atoms, check):
    # Check each recorded multiplier and use the independent formal two-spinor
    # determinant kernel. No candidate enumeration occurs in this routine.
    from spinor_egraph_mcts.certificate import _schouten
    checked = set()
    for record in trace:
        check()
        if type(record) is not list or len(record) != 3:
            raise ValueError('invalid local contraction record')
        rid,slot,raw = record
        if (type(rid) is not int or not 0<=rid<len(relations) or type(slot) is not int
                or not 0<=slot<3 or type(raw) is not list or len(raw)!=len(atoms)
                or any(type(p) is not int or abs(p)>1024 for p in raw)):
            raise ValueError('invalid contraction relation or anchor')
        legs,pairs = relations[rid]
        if rid not in checked:
            a,b,c,d = legs
            chirality = atoms[pairs[0][0]][0]
            expected = [{(chirality,a,b),(chirality,c,d)}, {(chirality,a,c),(chirality,b,d)},
                        {(chirality,a,d),(chirality,b,c)}]
            if [{atoms[x],atoms[y]} for x,y in pairs] != expected:
                raise ValueError('actual bracket pairs differ from checked determinant relation')
            _schouten(*legs)
            checked.add(rid)
        anchor = tuple(raw)
        if anchor not in poly: raise ValueError('recorded anchor absent from current sum')
        keys = _keys(anchor, pairs, slot)
        # Independent accumulation of the multiple of the checked polynomial.
        before = len(poly)
        coefficient = poly[anchor] * [1,-1,1][slot]
        for key,sign in zip(keys,[1,-1,1]):
            q = poly.get(key,0)-sign*coefficient
            if q: poly[key] = q
            else: poly.pop(key,None)
        if len(poly) >= before: raise ValueError('contraction did not decrease support')


def _encode(builder, atom_ids, poly):
    """Pull only already-shared poles or powers, preserving the Laurent support."""
    if not poly: return builder.zero
    def monomial(key, q):
        return builder.mul([builder.rat(q), *(builder.power(atom_ids[i],p) for i,p in enumerate(key) if p)])
    keys = list(poly)
    common = tuple(min(v) if min(v)>0 else max(v) if max(v)<0 else 0 for v in zip(*keys))
    residual = builder.add(monomial(tuple(x-y for x,y in zip(k,common)), q) for k,q in poly.items())
    if any(common): return builder.mul([monomial(common,1), residual])
    return residual


def _verify_laurent(dag, expected, atoms, *, deadline):
    """Check both sides of the Laurent codec with the independent metric expander."""
    from spinor_simplify.core.kernel.presentation_metric import _kernel
    atom_index = {json.dumps(list(atom),separators=(',',':')):i for i,atom in enumerate(atoms)}
    try:
        values = _kernel.laurent(dag.record, cap=8192, work_cap=2000000, deadline=deadline)
    except _kernel.MetricUnavailable as error:
        raise ExpansionLimit('local Laurent replay unavailable: '+str(error)) from error
    decoded = {}
    for monomial,q in values.items():
        powers = [0]*len(atoms)
        for token,p in monomial:
            powers[atom_index[token]] = p
        decoded[tuple(powers)] = q
    if decoded != expected: raise ValueError('independent local Laurent encoding differs')


def _transform(source, check, given=None, deadline=None):
    if given is not None and type(given) is not dict: raise ValueError('local replay map required')
    atoms, numbers, relations, by_pair = _context(source)
    source = normalize(source)
    monomials = _monomials(source,numbers,check)
    builder = Builder()
    originals = builder.import_dag(source)
    atom_ids = [builder.intern(dict(type='bracket', kind=k, labels=[a,b])) for k,a,b in atoms]
    mapped = []
    certificate = {}
    work = dict(steps=0,trials=0)
    if given is not None and sum(len(v) for v in given.values())>CAP_STEPS:
        raise ValueError('excessive contraction replay')
    for i,node in enumerate(source.nodes):
        if not i%128: check()
        kind = node['type']
        if kind == 'add':
            poly = Counter()
            opaque = []
            for j in node['children']:
                if monomials[j] is None: opaque.append(mapped[j])
                else:
                    key,q = monomials[j]
                    poly[key] += q
            poly = {k:q for k,q in poly.items() if q}
            if len(poly)>8192: raise ExpansionLimit('bounded Laurent partition capacity')
            if given is None: trace = _search(poly,relations,by_pair,check,work)
            else:
                trace = given.get(str(i),[])
                if trace:
                    local = builder.add(originals[j] for j in node['children'] if monomials[j] is not None)
                    _verify_laurent(builder.export(source,local), poly, atoms, deadline=deadline)
                _verify_updates(poly,trace,relations,atoms,check)
            if trace:
                certificate[str(i)] = trace
                encoded = _encode(builder,atom_ids,poly)
                if given is not None:
                    _verify_laurent(builder.export(source,encoded), poly, atoms, deadline=deadline)
                result = builder.add([encoded, *opaque])
            else:
                result = builder.add(mapped[j] for j in node['children'])
        elif kind == 'multiply':
            result = builder.mul(mapped[j] for j in node['children'])
        elif kind == 'power':
            base = mapped[node['base']]
            if node['exponent'] < 0 and builder.scalar(base) == 0:
                raise ExpansionLimit('contracted denominator identically zero')
            result = builder.power(base, node['exponent'])
        else: result = originals[i]
        mapped.append(result)
    if given is not None and certificate != given: raise ValueError('foreign contraction node')
    check()
    return builder.export(source,mapped[source.root]), certificate, work


def _guards(source, endpoint, original):
    guards = {CutDAG(raw).digest:raw for raw in original}
    for dag in [source,endpoint]:
        for node in dag.nodes:
            if node['type']=='power' and node['exponent']<0:
                guard = fragment(dag,node['base'])
                guards[guard.digest] = guard.record
    return [guards[key] for key in sorted(guards)]


def verify(source, endpoint, guards, proof, check, deadline):
    from spinor_simplify.core.kernel.legacy_algebra import digest
    fields = {'schema','method','source','endpoint','original_guards_sha256','retained_guards','contractions'}
    if (type(proof) is not dict or set(proof)!=fields or proof['schema']!=SCHEMA or proof['method']!=METHOD
            or proof['source']!=source.digest or proof['endpoint']!=endpoint.digest
            or proof['original_guards_sha256']!=digest(guards)):
        raise ValueError('local Schouten source/endpoint/guard binding failed')
    rebuilt, trace, _ = _transform(source,check,proof['contractions'],deadline)
    if not trace or rebuilt.record!=endpoint.record: raise ValueError('Schouten endpoint replay differs')
    retained = _guards(source,endpoint,guards)
    if retained!=proof['retained_guards']: raise ValueError('Schouten retained guard mismatch')
    return dict(identity_verified=True, retained_guards=retained, projective_domain_sources=[],
                independent_identity=dict(schema='local-schouten-contraction-replay-v1',
                    source=source.digest,endpoint=endpoint.digest,steps=sum(map(len,trace.values())),identity_verified=True))


def propose(source, guards, check, deadline):
    from spinor_simplify.core.kernel.legacy_algebra import digest
    endpoint, trace, work = _transform(source,check)
    if not trace:
        return dict(status='unchanged',reason='no strictly contracting source-derived Schouten pairs',
                    endpoint=source.record,work=work)
    proof = dict(schema=SCHEMA, method=METHOD, source=source.digest, endpoint=endpoint.digest,
                 original_guards_sha256=digest(guards), retained_guards=_guards(source,endpoint,guards), contractions=trace)
    receipt = verify(source,endpoint,guards,proof,check,deadline)
    return dict(status='identity_verified_domain_pending', endpoint=endpoint.record, proof=proof,replay=receipt,work=work)
