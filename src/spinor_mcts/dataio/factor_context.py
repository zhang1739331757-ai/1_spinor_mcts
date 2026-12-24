"""Factor regions and signed boundary context, without global expansion."""
from collections import Counter
from .cut_dag import CutDAG


def topology(dag):
    """One parent/support index per exact DAG, bounded process-local LRU."""
    from collections import OrderedDict
    key=dag.digest
    cache=getattr(topology,'cache',None)
    if cache is None:cache=topology.cache=OrderedDict()
    if key in cache:
        cache.move_to_end(key);return cache[key]
    parents=[[] for _ in dag.nodes];support=[]
    for i,node in enumerate(dag.nodes):
        children=node.get('children',[node['base']] if node['type']=='power' else [])
        labels=set(node.get('labels',()))
        for j in children:parents[j].append(i);labels.update(support[j])
        support.append(frozenset(labels))
    result=(tuple(tuple(p) for p in parents),tuple(support))
    cache[key]=result
    while len(cache)>8:cache.popitem(last=False)
    return result


def region_environment(dag, region):
    """Affected ancestors and denominators, constructed only for a focus."""
    parents,_=topology(dag)
    if not 0<=region<len(dag.nodes):return dict(parents=[],ancestors=[],external_denominators=[],siblings=[])
    ancestors=set();frontier=list(parents[region])
    while frontier:
        i=frontier.pop()
        if i not in ancestors:ancestors.add(i);frontier.extend(parents[i])
    siblings=set()
    for i in ancestors:
        node=dag.nodes[i]
        siblings.update(j for j in node.get('children',[]) if j!=region and j not in ancestors)
    denominator=set();visited=set();frontier=list(siblings|ancestors)
    while frontier:
        i=frontier.pop()
        if i==region or i in visited:continue
        visited.add(i);node=dag.nodes[i]
        if node['type']=='power' and node['exponent']<0:denominator.add(i)
        frontier.extend(node.get('children',[node['base']] if node['type']=='power' else []))
    return dict(parents=list(parents[region]),ancestors=sorted(ancestors),
                external_denominators=sorted(denominator),siblings=sorted(siblings))


def context_record(dag, *, lazy=False):
    if lazy:
        parents,support=topology(dag)
        return dict(schema="factor-boundary-context-v2-lazy",dag=dag.digest,
                    labels=list(dag.constraints.labels),relations=dag.constraints.record()["relations"],
                    references=list(dag.constraints.references),parents=parents,
                    support=[sorted(x) for x in support],region_contexts="on-demand")
    parents = [[] for _ in dag.nodes]
    support = []
    for i, node in enumerate(dag.nodes):
        children = node.get('children', [node['base']] if node['type'] == 'power' else [])
        for j in children:
            parents[j].append(i)
        labels = set(node.get('labels', ()))
        for j in children:
            labels.update(support[j])
        support.append(labels)
    memberships = {label: [r for r, row in enumerate(dag.constraints.relations) if row[j]]
                   for j, label in enumerate(dag.constraints.labels)}
    regions = []
    for i, n in enumerate(dag.nodes):
        if n['type'] != 'add' and i != dag.root:
            continue
        ancestors = set(); frontier = list(parents[i])
        while frontier:
            p = frontier.pop()
            if p not in ancestors:
                ancestors.add(p); frontier.extend(parents[p])
        denominators = sorted(p for p in ancestors if dag.nodes[p]['type'] == 'power' and dag.nodes[p]['exponent'] < 0)
        shared = sorted(s for s in support[i] if len(memberships[s]) > 1)
        regions.append(dict(node=i, parents=parents[i], parent_types=[dag.nodes[p]['type'] for p in parents[i]],
                            labels=sorted(support[i]), shared_legs=shared, outer_denominators=denominators,
                            external_denominators=region_environment(dag,i)['external_denominators'],
                            relations=sorted({r for s in support[i] for r in memberships[s]})))
    return dict(schema='factor-boundary-context-v1', labels=list(dag.constraints.labels),
                relations=dag.constraints.record()['relations'], references=list(dag.constraints.references),
                memberships=memberships, regions=regions,
                domain_powers=[i for i, n in enumerate(dag.nodes) if n['type'] == 'power' and n['exponent'] < 0])


def load_source(path):
    import json
    from .cut_structure import normalize
    record = json.loads(__import__('pathlib').Path(path).read_bytes())
    if record.get('schema') == 'spinor-factor-dag-v1':
        return CutDAG(record)
    from ..frontend.lowering.typed_adapter import expression_from_canonical_json
    from ..core.ir import SparseExpression
    from ..core.rational.ir import RATIONAL_IR_VERSION,RationalExpression
    if record.get('ir')==RATIONAL_IR_VERSION:
        from .codecs.rational import rational_expression_from_document
        expression=rational_expression_from_document(record)
    else:expression = expression_from_canonical_json(json.dumps(record))
    n = expression.context.n_particles
    labels = [str(i) for i in range(1, n+1)]
    template = CutDAG(dict(schema='spinor-factor-dag-v1', labels=labels,
                          relations=[[1]*n] if expression.context.total_momentum_zero else [],
                          references=[], nodes=[dict(type='rational', numerator='0', denominator='1')], root=0))
    if isinstance(expression,RationalExpression):
        from .cut_structure import Builder
        b=Builder()
        def polynomial(value):
            dag=template.replace_sparse(0,SparseExpression(value.terms,context=template.context))
            return b.import_dag(dag)[dag.root]
        blocks=[]
        for block in expression.blocks:
            factors=[polynomial(block.numerator)]
            factors.extend(b.power(polynomial(f.polynomial),-f.exponent) for f in block.denominator)
            blocks.append(b.mul(factors))
        return normalize(b.export(template,b.add(blocks)))
    local = SparseExpression(expression.terms, context=template.context)
    return normalize(template.replace_sparse(0, local))



def topology_index(dag):
    """Parent-only view of the shared bounded topology index."""
    return topology(dag)[0]


def occurrence_node(dag, path):
    node=dag.root
    for position in path:
        n=dag.nodes[node];children=n.get('children',[n['base']] if n['type']=='power' else [])
        if type(position) is not int or not 0<=position<len(children):raise ValueError('invalid occurrence')
        node=children[position]
    return node

def occurrence_context(dag, path, carrier=None):
    from ..core.tool_task_v2 import digest
    node=occurrence_node(dag,path); env=region_environment(dag,node)
    _,supports=topology(dag); labels=dag.constraints.labels
    memberships={x:[i for i,row in enumerate(dag.constraints.relations) if row[j]] for j,x in enumerate(labels)}
    ancestors=set(env['ancestors'])
    common=sorted({j for i in ancestors if dag.nodes[i]['type']=='multiply'
                   for j in dag.nodes[i]['children'] if j!=node and j not in ancestors})
    c=carrier or {}
    body=dict(relation_generators=[[[x.numerator,x.denominator] for x in row] for row in dag.constraints.relations],
        shared_legs=sorted(x for x in supports[node] if len(memberships[x])>1),
        leg_roles=c.get('leg_roles'),reference_legs=c.get('reference_legs',list(dag.constraints.references)),
        color=c.get('color'),helicity=c.get('helicity'),
        external_denominators=env['external_denominators'], common_factors=common,
        parent=env['parents'],siblings=env['siblings'],region=dict(node=node,occurrence=list(path),anchor=dag.digest,
            carrier=dict(schema='direct-carrier-binding-v1',digest=digest(c),source_domain=c.get('original_poles'),
                         phase=c.get('phase'),convention=c.get('convention'),global_prefactor=c.get('global_prefactor'))))
    body['region_version']=digest(body)
    return body

def splice_occurrence(dag,path,replacement):
    """Rebuild only the selected parent path; shared siblings remain unchanged."""
    from .cut_structure import Builder
    if dag.constraints!=replacement.constraints:raise ValueError('foreign replacement context')
    occurrence_node(dag,path)
    b=Builder();original=b.import_dag(dag);r=b.import_dag(replacement)[replacement.root]
    def rebuild(node,depth):
        if depth==len(path):return r
        n=dag.nodes[node];pos=path[depth]
        if n['type']=='power':return b.power(rebuild(n['base'],depth+1),n['exponent'])
        children=[rebuild(j,depth+1) if k==pos else original[j] for k,j in enumerate(n['children'])]
        return b.add(children) if n['type']=='add' else b.mul(children)
    return b.export(dag,rebuild(dag.root,0))
