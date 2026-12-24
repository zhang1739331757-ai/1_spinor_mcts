"""Exact DAG syntax comparison modulo commutative child order and numbering.

No ring, power, scalar, inverse, domain, or distributive identity is applied.
The shared interning arena compares full immutable constructor tuples, so
hash collisions cannot create equality. Repeated child multiplicities remain.
"""
import json

def same_commutative_syntax(left,right,check=lambda:None):
    if left.constraints!=right.constraints:return False
    arena={}
    def root(dag):
        mapping=[]
        for node in dag.nodes:
            check();kind=node['type']
            if kind in ('add','multiply'):
                children=tuple(sorted(mapping[j] for j in node['children']))
                body={k:v for k,v in node.items() if k!='children'}
            elif kind=='power':
                children=(mapping[node['base']],)
                body={k:v for k,v in node.items() if k!='base'}
            else:children=();body=node
            key=(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False),children)
            if key not in arena:arena[key]=len(arena)
            mapping.append(arena[key])
        return mapping[dag.root]
    return root(left)==root(right)
