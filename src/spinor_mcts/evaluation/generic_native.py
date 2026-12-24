"""Source-derived inverse chart candidates, with no cut-ordering templates.

The only dictionary is the coordinate map of brackets of the current source.
An exact forward check is required by the caller before accepting a candidate.
"""
from hashlib import sha256
import json
from pathlib import Path


class NativeCapacity(RuntimeError):
    pass


def homogeneous_horner(rows,coordinates):
    """Exact P(N/D) with denominators factored outside a shared Horner DAG.

    Recursive coefficients carry their own multidegrees. Aligning these
    degrees avoids one rational denominator per expanded monomial. No label,
    topology, helicity, reference expression or fitted coefficients enter here.
    """
    from functools import lru_cache
    import sympy as s
    n=len(coordinates);numerators,denominators=zip(*(s.fraction(c) for c in coordinates))
    terms={}
    for row in rows:
        powers=tuple(row['powers'])
        if len(powers)!=n or any(type(p) is not int or p<0 for p in powers):
            raise ValueError('invalid Horner polynomial powers')
        terms[powers]=terms.get(powers,0)+int(row['coefficient'])
    zero=(0,)*n
    @lru_cache(maxsize=32768)
    def build(items):
        if not items:return s.Integer(0),zero
        bounds=tuple(max(p[i] for p,c in items) for i in range(n))
        if not any(bounds):return s.Integer(sum(c for p,c in items)),zero
        minima=tuple(min(p[i] for p,c in items) for i in range(n))
        if any(minima):
            reduced=tuple((tuple(a-b for a,b in zip(p,minima)),c) for p,c in items)
            value,_=build(reduced)
            return value*s.prod(x**e for x,e in zip(numerators,minima)),bounds
        active=[i for i,b in enumerate(bounds) if b]
        # Input-derived grouping; same deterministic rule for every polynomial.
        i=max(active,key=lambda j:(sum(p[j] for p,c in items),-len({p[j] for p,c in items}),-j))
        groups={}
        for powers,c in items:
            p=list(powers);e=p[i];p[i]=0
            groups.setdefault(e,[]).append((tuple(p),c))
        coefficients={}
        for e,group in groups.items():
            value,degree=build(tuple(sorted(group)))
            coefficients[e]=value*s.prod(denominators[j]**(bounds[j]-degree[j]) for j in range(n) if j!=i)
        exponents=sorted(coefficients,reverse=True);highest=previous=exponents[0]
        value=coefficients[highest]
        for exponent in exponents[1:]:
            value=value*numerators[i]**(previous-exponent)+coefficients[exponent]*denominators[i]**(highest-exponent)
            previous=exponent
        value*=numerators[i]**previous
        return value,bounds
    value,bounds=build(tuple(sorted((p,c) for p,c in terms.items() if c)))
    result=value/s.prod(d**e for d,e in zip(denominators,bounds))
    return result,dict(monomials=len(terms),multidegrees=list(bounds),subproblems=build.cache_info().misses,
                       version='exact-homogeneous-horner-v1')


def substitute_scales(value,replacements):
    # Generated inverse expressions contain only rational Add/Mul/Pow/Symbol
    # nodes. Simultaneous substitution of Symbol keys is exact node replacement;
    # no pattern, bound-variable or sequential substitution semantics enter.
    if all(key.is_Symbol for key in replacements):return value.xreplace(replacements)
    return value.subs(replacements,simultaneous=True)


def restore(source_path, result_path, mapping_path, output):
    import sympy as s
    from ..dataio.cut_dag import CutDAG
    from ..dataio.cut_algebra import from_sympy
    from ..dataio.cut_structure import normalize
    from ..dataio.factor_trace import atomic_json
    from .loop_chart_inverse import inverse, inverse_infinity, degrees_and_weights
    source_path, result_path, mapping_path, output = map(Path, (source_path, result_path, mapping_path, output))
    source = CutDAG.load(source_path)
    result = json.loads(result_path.read_text())
    mapping = json.loads(mapping_path.read_text())
    if result['source_sha256'] != sha256(source_path.read_bytes()).hexdigest():
        raise ValueError('inverse source binding')
    if result['certificate_sha256'] != sha256(mapping_path.read_bytes()).hexdigest():
        raise ValueError('inverse chart binding')
    if not result.get('square_gauge'):
        raise ValueError('general inverse requires actual two-spinor square coordinates')
    degrees, weights = degrees_and_weights(source.record)
    gauge = {q['value']: q['index'] - 1 for q in result['gauge']}
    infinity = mapping.get('physical_infinity_index')
    anchors = [infinity - 1, gauge[0], gauge[1]] if infinity else [gauge[0], gauge[1], gauge[-1]]
    chart = (inverse_infinity if infinity else inverse)(
        source.record['labels'], [q - 1 for q in mapping['free_columns']], anchors, degrees, weights)
    count = 0;horner_records=[]
    def polynomial(rows):
        nonlocal count
        count += 1
        if len(rows) > 200000:
            raise NativeCapacity('inverse factor exceeds generic 200000-monomial capacity')
        if len(rows)>128:
            value,record=homogeneous_horner(rows,chart['coordinates']);horner_records.append(record)
            return value
        value = s.Add(*(s.Integer(q['coefficient']) * s.prod(x ** e for x, e in zip(chart['coordinates'], q['powers'])) for q in rows))
        # Per-factor cancellation avoids expanding the whole amplitude at once.
        return s.factor(s.cancel(value))
    factored = result['factored_result']
    value = s.Rational(factored['numerator'], factored['denominator'])
    for factor in factored['factors']:
        value *= polynomial(factor['terms']) ** factor['exponent']
    value = s.factor_terms(chart['prefactor'] * value)
    value = substitute_scales(value,chart['scale_expansions'])
    endpoint = normalize(from_sympy(source, value, chart['atoms'],maximum_nodes=200000))
    if degrees_and_weights(endpoint.record) != (degrees, weights):
        raise ValueError('inverse homogeneity mismatch')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'endpoint.json', endpoint.record)
    receipt = dict(schema='generic-native-inverse-v3', source=source.digest,
                   endpoint=endpoint.digest, factors=count, anchors=anchors,
                   horner=horner_records,
                   source_only=True, cut_templates=False, forward_verification_pending=True,
                   representation='factor-preserving-homogeneous-Horner',
                   global_expansion=False,pointwise_extension_certified=False)
    atomic_json(output / 'receipt.json', receipt)
    return endpoint, receipt
