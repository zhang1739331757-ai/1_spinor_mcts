"""Source-only algebraic angle/square involution, not physical parity."""
from ..dataio.cut_dag import CutDAG

def dual(source):
    nodes=[dict(n,kind={'a':'s','s':'a'}[n['kind']]) if n['type']=='bracket' else dict(n) for n in source.nodes]
    return CutDAG(dict(source.record,nodes=nodes))

def involution(source):
    mapped=dual(source)
    if dual(mapped).record!=source.record:raise ValueError('duality involution')
    # Each signed dyadic relation transposes. Both Pluecker families exchange.
    return mapped,dict(schema='angle-square-involution-v1',source=source.digest,dual=mapped.digest,
        relations=source.record['relations'],rule='exchange both spinor factors; transpose every signed dyadic relation',
        little_group_weights='negated',degrees='exchanged',physical_parity_certified=False,
        color_roles_transformed=False)

def restore(candidate):
    return dual(candidate)
