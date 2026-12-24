"""Closed nongauged minor-map codec; exact map/domain checks, not identities."""
from fractions import Fraction as Q
import hashlib,json
from pathlib import Path


def decode(node,z,*,depth=0,counter=None):
    if depth>256:raise ValueError('minor expression depth capacity')
    counter=[0] if counter is None else counter;counter[0]+=1
    if counter[0]>100000:raise ValueError('complete minor expression capacity')
    kind=node.get('type')
    fields={'integer':{'type','value'},'rational':{'type','numerator','denominator'},'z':{'type','index'},
        'add':{'type','children'},'multiply':{'type','children'},'power':{'type','base','exponent'}}
    if kind not in fields or set(node)!=fields[kind]:raise ValueError('unknown minor expression field/type')
    if kind=='z':
        i=node['index']
        if type(i) is not int or not 1<=i<=len(z):raise ValueError('minor coordinate index')
        return z[i-1]
    if kind in ('integer','rational'):
        raw=[node['value']] if kind=='integer' else [node['numerator'],node['denominator']]
        if any(type(x) not in (str,int) or len(str(x))>10000 for x in raw):raise ValueError('minor coefficient capacity')
        a=Q(int(raw[0]));return a if kind=='integer' else a/int(raw[1])
    if kind=='power':
        e=node['exponent']
        if type(e) is not int or abs(e)>1024:raise ValueError('minor exponent capacity')
        return decode(node['base'],z,depth=depth+1,counter=counter)**e
    parts=node['children']
    if not isinstance(parts,list) or not parts:raise ValueError('empty minor operation')
    values=[decode(p,z,depth=depth+1,counter=counter) for p in parts]
    if kind=='add':return sum(values)
    result=1
    for v in values:result*=v
    return result


def validate_map(record,labels,rows,*,check=lambda:None):
    import sympy as s
    fields={'schema','physical_infinity_index','input_sha256','coefficient_matrix','pivot_columns','free_columns','independent_rows','pivot_determinant','exact_momentum_map_verified'}
    if (set(record)!=fields or record['schema']!='source-only-minor-chart-map-v1'
            or record['physical_infinity_index'] is not None or record['exact_momentum_map_verified'] is not True):
        raise ValueError('unknown minor chart/gauge/field')
    n=len(labels);z=s.symbols(f'z1:{n+1}');piv=record['pivot_columns'];free=record['free_columns'];independent=record['independent_rows']
    if (any(type(i) is not int for i in [*piv,*free,*independent]) or sorted(piv+free)!=list(range(1,n+1))
            or len(set(piv+free))!=n or len(independent)!=len(piv) or len(set(independent))!=len(independent)
            or any(not 1<=i<=2*len(rows) for i in independent)):raise ValueError('complete minor partition/rows required')
    if len(record['coefficient_matrix'])!=n or any(len(r)!=len(free) for r in record['coefficient_matrix']):raise ValueError('minor map matrix dimensions')
    c=[[decode(x,z) for x in row] for row in record['coefficient_matrix']]
    for k,i in enumerate(free):
        if any(c[i-1][j]!=(1 if j==k else 0) for j in range(len(free))):raise ValueError('minor free block is not identity')
    a=[[s.Rational(str(Q(q)))*(1 if b==0 else z[i]) for i,q in enumerate(row)] for row in rows for b in (0,1)]
    for row in a:
        for j in range(len(free)):
            check()
            if s.cancel(sum(row[i]*c[i][j] for i in range(n)))!=0:raise ValueError('minor map violates a complete momentum row')
    block=s.Matrix([[a[i-1][j-1] for j in piv] for i in independent]);det=block.det() if piv else s.Integer(1)
    claimed=decode(record['pivot_determinant'],z);check()
    if det==0 or s.cancel(det-claimed)!=0:raise ValueError('minor pivot determinant differs')
    return record


def published_minor(domain,directory,dag,*,check=lambda:None):
    """Bind exact public bytes and re-audit the complete native map artifact."""
    from spinor_mcts.dataio.cut_dag import CutDAG
    from spinor_mcts.evaluation.loop_minor_certificate_audit import audit
    if any(n['type']=='parameter' for n in dag.nodes):raise ValueError('parameter-dependent minor domain unsupported')
    directory=Path(directory);source=directory/'domain-source.json';certificate=directory/'map.json'
    for path in [source,certificate]:
        if not path.resolve().is_relative_to(directory.resolve()) or path.stat().st_size>64*1024*1024:raise ValueError('minor source/map path or size')
    source_bytes=source.read_bytes();mapping=json.loads(certificate.read_bytes());body=CutDAG(json.loads(source_bytes))
    if body.record!=dag.record or mapping['input_sha256']!=hashlib.sha256(source_bytes).hexdigest():raise ValueError('minor source body/input hash differs')
    validate_map(mapping,dag.record['labels'],dag.record['relations'],check=check)
    if domain['audit']!=audit(source,certificate):raise ValueError('complete minor audit binding differs')
    check()
    return dict(schema='spinor-egraph-nongauged-minor-domain-v1',labels=dag.record['labels'],relations=dag.record['relations'],mapping=mapping)


def holds(chart,spinors):
    """Every scale, map denominator and pivot must hold at this physical point."""
    labels=chart['labels'];m=chart['mapping']
    if any(not spinors['a'][p][1] for p in labels):return False
    z=[spinors['a'][p][0]/spinors['a'][p][1] for p in labels]
    if not decode(m['pivot_determinant'],z):return False
    free=[i-1 for i in m['free_columns']];c=[[decode(x,z) for x in row] for row in m['coefficient_matrix']]
    for beta in (0,1):
        normalized=[spinors['a'][p][1]*spinors['s'][p][beta] for p in labels]
        if any(normalized[i]!=sum(c[i][j]*normalized[k] for j,k in enumerate(free)) for i in range(len(labels))):return False
    return True
