"""Exact affine and structural partitioning without full expansion."""
from .cut_structure import Builder,normalize,fragment
from ..core.tool_task_v2 import digest

def coefficients(source):
    from ..replay.cut_structure import verify_affine
    parts=source.affine_coefficients();verify_affine(source,parts)
    return parts,dict(schema='affine-partition-v1',source=source.digest,
        coefficients={str(k):v.digest for k,v in parts.items()},verified_reconstruction=True)

def reassemble(source,parts):
    from .cut_structure import reassemble as build
    return normalize(build(source,parts))

def blocks(source):
    """Disjoint top-level summands; denominators remain factored."""
    from .factor_context import topology
    _,support=topology(source);n=source.nodes[source.root]
    ids=n['children'] if n['type']=='add' else [source.root]
    result=[]
    for position,i in enumerate(ids):
        d=fragment(source,i);den=[]
        for q in d.nodes:
            if q['type']=='power' and q['exponent']<0:den.append(fragment(d,q['base']).digest)
        relations=[r for r,row in enumerate(source.constraints.relations) if any(row[j] and label in support[i] for j,label in enumerate(source.constraints.labels))]
        result.append(dict(position=position,dag=d.record,denominators=sorted(set(den)),relations=relations))
    # Position coverage proves this partition without relying on construction-order DAG hashes.
    if [r['position'] for r in result]!=list(range(len(ids))):raise ValueError('partition coverage')
    return dict(schema='factor-block-partition-v1',source=source.digest,blocks=result,
        reconstruction=source.digest,sha256=digest(result))


def zero_coefficient_projection(source,indices):
    """Candidate preserving the source factor DAG after certified affine deletion.

    This is NOT a proof or a parameter assignment. The caller must first prove
    affinity and each removed coefficient zero, then independently check all
    retained coefficients. The original source domain remains in the receipt.
    """
    from .cut_dag import CutDAG
    indices=set(indices)
    if any(type(k) is not int or k not in range(1,6) for k in indices):raise ValueError('coefficient index')
    nodes=[dict(type='rational',numerator='0',denominator='1')
           if n['type']=='parameter' and int(n['name'][3:-1]) in indices else dict(n) for n in source.nodes]
    return normalize(CutDAG(dict(source.record,nodes=nodes)))


def coupled_blocks(source, *, maximum_block_terms=8, minimum_sum_terms=16):
    """Compile bounded additive blocks; retain every relation and occurrence.

    This only reassociates sums. Blocks need not vanish individually. The
    ordinary arithmetic frontier therefore checkpoints completed blocks and
    the final remaining sum without a second execution engine.
    """
    from collections import Counter,defaultdict
    from .cut_structure import charge
    if type(maximum_block_terms) is not int or not 2<=maximum_block_terms<=128:raise ValueError('block capacity')
    if type(minimum_sum_terms) is not int or minimum_sum_terms<maximum_block_terms:raise ValueError('block threshold')
    fingerprints=[];denominators=[];supports=[];factors=[]
    b=Builder();mapping=[];plans=[]
    for i,node in enumerate(source.nodes):
        charge();kind=node['type'];children=node.get('children',[node['base']] if kind=='power' else [])
        record=dict(node)
        if kind in ('add','multiply'):record['children']=[fingerprints[j] for j in children]
        elif kind=='power':record['base']=fingerprints[node['base']]
        fingerprints.append(digest(record))
        den=set().union(*(denominators[j] for j in children))
        if kind=='power' and node['exponent']<0:den.add(fingerprints[node['base']])
        denominators.append(den)
        support=set(node.get('labels',())).union(*(supports[j] for j in children));supports.append(support)
        fs={fingerprints[j] for j in children if source.nodes[j]['type']!='rational'} if kind=='multiply' else ({fingerprints[i]} if kind not in ('add','rational') else set())
        factors.append(fs)
        rewritten=dict(node)
        if kind in ('add','multiply'):rewritten['children']=[mapping[j] for j in children]
        elif kind=='power':rewritten['base']=mapping[node['base']]
        if kind=='add' and len(children)>=minimum_sum_terms:
            frequencies=Counter(f for j in children for f in factors[j]);buckets=defaultdict(list)
            for position,j in enumerate(children):
                charge()
                relations=tuple(r for r,row in enumerate(source.record['relations'])
                    if any(row[k] and label in supports[j] for k,label in enumerate(source.record['labels'])))
                shared=[f for f in factors[j] if frequencies[f]>1]
                common=min(shared,key=lambda f:(-frequencies[f],f)) if shared else None
                buckets[(tuple(sorted(denominators[j])),relations,common)].append(position)
            groups=[]
            for key,positions in sorted(buckets.items(),key=lambda item:item[1][0]):
                for offset in range(0,len(positions),maximum_block_terms):
                    group=positions[offset:offset+maximum_block_terms]
                    groups.append(dict(positions=group,denominators=list(key[0]),relations=list(key[1]),common_factor=key[2]))
            if sorted(p for g in groups for p in g['positions'])!=list(range(len(children))):raise ValueError('block occurrence coverage')
            if any(len(g['positions'])>1 for g in groups):
                rewritten['children']=[mapping[children[g['positions'][0]]] if len(g['positions'])==1 else
                    b.intern(dict(type='add',children=[mapping[children[p]] for p in g['positions']])) for g in groups]
                plans.append(dict(source_node=i,groups=groups))
        mapping.append(b.intern(rewritten))
    result=b.export(source,mapping[source.root])
    # Independent canonical associative reconstruction, without distribution.
    verifier=Builder()
    expected=verifier.import_dag(source)[source.root]
    actual=verifier.import_dag(result)[result.root]
    if actual!=expected:raise ValueError('block reconstruction')
    certificate=dict(schema='source-coupled-blocks-v1',source=source.digest,endpoint=result.digest,
        maximum_block_terms=maximum_block_terms,minimum_sum_terms=minimum_sum_terms,
        constraints=source.constraints.record(),groups=plans,proof='exact associative reconstruction; no block zero assumption')
    return result,dict(certificate,sha256=digest(certificate))
