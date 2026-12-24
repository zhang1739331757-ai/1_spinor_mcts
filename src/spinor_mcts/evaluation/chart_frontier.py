"""Same-run arithmetic checkpoints, not endpoint or identity certificates."""
from fractions import Fraction
import json
import hashlib
import os
from pathlib import Path
from ..core.tool_task_v2 import digest,canonical


def _phase(engine,name):
    from contextlib import nullcontext
    if engine is None:return nullcontext()
    from .loop_minor_factored import arithmetic_phase
    return arithmetic_phase(engine,name)


def write_record(path,record,engine=None):
    """Emit the existing canonical envelope with one record serialization."""
    with _phase(engine,"frontier-encoding"):
        raw=canonical(record)
        checksum=hashlib.sha256(raw).hexdigest().encode('ascii')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with _phase(engine,'frontier-write'):
        with temporary.open('wb') as stream:
            stream.write(b'{"record":');stream.write(raw)
            stream.write(b',"sha256":"'+checksum+b'"}')
            stream.flush();os.fsync(stream.fileno())
    with _phase(engine,'frontier-commit'):temporary.replace(path)


def read_record(path):
    raw=Path(path).read_bytes()
    prefix=b'{"record":';tag=b',"sha256":"';tail=len(tag)+64+2
    if raw.startswith(prefix) and raw[-tail:-66]==tag and raw.endswith(b'"}'):
        # Native writes are already canonical: authenticate their actual bytes,
        # rather than rebuilding a second million-term object encoding.
        payload=memoryview(raw)[len(prefix):-tail]
        if hashlib.sha256(payload).hexdigest().encode('ascii')==raw[-66:-2]:
            return json.loads(raw)['record']
    # Retain semantic-hash compatibility for prior noncanonical JSON envelopes.
    wrapped=json.loads(raw);record=wrapped['record']
    if wrapped['sha256']!=digest(record):raise ValueError('frontier binding')
    return record


def save(path, binding, engine, next_node, values, weights, brackets, live, pending=()):
    indices=[i for i in range(next_node) if live[i]>=next_node]
    selected=[values[i] for i in indices]
    keys=sorted(brackets)
    all_values=selected+[brackets[k] for k in keys]+list(pending)
    from .factored_linear import extra_keys
    factor_keys=set().union(*(v.powers for v in all_values))|extra_keys(engine)
    if sum(len(engine.factors[k]) for k in factor_keys)>engine.maximum_terms:return False
    from .loop_minor_factored import arithmetic_phase
    with arithmetic_phase(engine if pending else None,'frontier-snapshot',pending=len(pending)):
        if os.environ.get('SPINOR_CHART_FRONTIER_STORAGE','legacy')=='chunks-v1':
            from .chart_objects import FactorObjects
            from .loop_minor_flint import polynomial_terms
            objects=FactorObjects(path,engine=engine if pending else None)
            cache=getattr(engine,'factor_objects',None)
            if cache is None:cache={};engine.factor_objects=cache
            def encode(key,polynomial):
                if key not in cache:cache[key]=objects.put(polynomial_terms(polynomial))
                return dict(object=cache[key])
            snapshot=engine.snapshot(all_values,factor_encoder=encode)
            snapshot['factor_storage']='same-run-polynomial-chunks-v1'
        else:snapshot=engine.snapshot(all_values)
    record=dict(schema='chart-arithmetic-frontier-v2',binding=binding,next_node=next_node,
                indices=indices,weights=weights,pending_count=len(pending),brackets=[list(k) for k in keys],state=snapshot)
    with arithmetic_phase(engine if pending else None,'frontier-publish',pending=len(pending)):
        write_record(path,record,engine=engine if pending else None)
    return True


def load(path, binding, engine, context, node_count, live):
    path=Path(path)
    if path.is_symlink():raise ValueError('frontier symlink')
    with _phase(engine,"frontier-read-decode"):record=read_record(path)
    if record['binding']!=binding:raise ValueError('frontier binding')
    next_node=record['next_node']
    if record['schema']!='chart-arithmetic-frontier-v2' or type(next_node) is not int or not 0<=next_node<=node_count:raise ValueError('frontier position')
    indices=[i for i in range(next_node) if live[i]>=next_node]
    if record['indices']!=indices or len(record['weights'])!=next_node:raise ValueError('frontier coverage')
    snapshot=record['state']
    if snapshot['configuration']!=engine.configuration():raise ValueError('frontier configuration')
    engine.context=context
    factors={}
    total_terms=0
    from .chart_objects import FactorObjects
    objects=FactorObjects(path) if snapshot.get('factor_storage')=='same-run-polynomial-chunks-v1' else None
    engine.factor_objects={}
    for row in snapshot['factors']:
        if objects is not None:
            if set(row)!={'id','object'}:raise ValueError('factor object reference')
            terms=objects.get(row['object'],maximum_terms=engine.maximum_terms)
        else:terms=row['terms']
        total_terms+=len(terms)
        if total_terms>engine.maximum_terms:raise ValueError('frontier factor term capacity')
        polynomial=context.from_dict({tuple(term['powers']):int(term['coefficient']) for term in terms})
        if not polynomial:raise ValueError('frontier zero factor')
        key=str(polynomial);engine.factors[key]=polynomial;factors[row['id']]=key
        if objects is not None:engine.factor_objects[key]=row['object']
    decoded=[engine.build(Fraction(int(row['numerator']),int(row['denominator'])),
                          {factors[i]:e for i,e in row['factors']}) for row in snapshot['terms']]
    count=record['pending_count']
    if type(count) is not int or count<0 or len(decoded)!=len(indices)+len(record['brackets'])+count:raise ValueError('frontier values')
    schedule=snapshot.get('sum_schedule')
    if count and (not isinstance(schedule,dict) or schedule.get('mode') not in ('overlap','balanced')
                  or type(schedule.get('cursor')) is not int or type(schedule.get('remaining')) is not int
                  or not 0<=schedule['cursor']<=count or not 0<=schedule['remaining']<=count
                  or schedule['cursor']+schedule['remaining']!=count and schedule['mode']=='balanced'):
        raise ValueError('frontier sum schedule')
    engine.sum_schedule=schedule
    from .factored_linear import extra_keys
    if extra_keys(engine)-set(factors.values()):raise ValueError('frontier missing coordinate factors')
    engine.linear_records=snapshot.get('linear_records',[])
    engine.pending_sum=(next_node,decoded[-count:]) if count else None
    values=[None]*next_node
    for i,v in zip(indices,decoded):values[i]=v
    brackets={tuple(k):v for k,v in zip(record['brackets'],decoded[len(indices):])}
    return next_node,values,record['weights'],brackets
