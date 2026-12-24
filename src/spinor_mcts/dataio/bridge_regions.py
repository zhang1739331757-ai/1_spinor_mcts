"""Input-only region proposals with exact whole-expression coverage."""
from ..core.ir import SparseExpression
from .cut_dag import CutDAG,ExpansionLimit
from .cut_structure import Builder,normalize
from .factor_context import region_environment
from ..rewrite.grouping import denominator_signature,little_group_weight

VERSION='input-structure-bridge-regions-v1'


def as_dag(expression,constraints):
    zero=CutDAG(dict(schema='spinor-factor-dag-v1',labels=list(constraints.labels),
                     relations=[[int(x) for x in row] for row in constraints.relations],
                     references=list(constraints.references),nodes=[dict(type='rational',numerator='0',denominator='1')],root=0))
    return zero.replace_sparse(0,expression)


def proposals(whole,*,maximum_terms=25,maximum_regions=8,policy='legacy'):
    """Proposal cap is explicit; no legal atomic action domain is truncated."""
    if policy not in ('legacy','natural-first'):
        raise ValueError('unknown region proposal policy')
    if policy=='natural-first':
        # Retain small factors even when the whole is a short Laurent sum.
        # These are overlapping alternative views, never a disjoint partition.
        local=[]
        for node,_,_,_ in whole.local_groups(maximum_terms):
            if node==whole.root:continue
            local.append((whole,node,dict(version='input-structure-bridge-regions-v2',
                kind='natural-factor-region',overlapping_alternatives=True,
                parent_context=region_environment(whole,node))))
        fallback=proposals(whole,maximum_terms=maximum_terms,maximum_regions=maximum_regions)
        seen={(a.digest,node) for a,node,_ in local}
        fallback=[item for item in fallback if (item[0].digest,item[1]) not in seen]
        # Keep at least one whole/partition alternative under a multi-region cap.
        keep=max(0,maximum_regions-1) if local and fallback and maximum_regions>1 else maximum_regions
        return (local[:keep]+fallback)[:maximum_regions]
    try:root=whole.sparse(whole.root,maximum_terms=4096,maximum_products=1000000)
    except ExpansionLimit:root=None
    if root is not None and root.term_count<=maximum_terms:
        return [(whole,whole.root,dict(version=VERSION,kind='whole',parent_context=region_environment(whole,whole.root)))]
    if root is None:
        groups=whole.local_groups(maximum_terms)
        return [(whole,node,dict(version=VERSION,kind='factor-region',parent_context=region_environment(whole,node),
                                proposal_count=len(groups),proposal_cap=maximum_regions)) for node,_,_,_ in groups[:maximum_regions]]
    # A complete disjoint partition is formed before selecting a bounded set
    # of regions. Rest terms remain in each proposal's explicit parent sum.
    terms=sorted(root.terms,key=lambda t:(little_group_weight(t,root.context.n_particles),denominator_signature(t).record,t.term_id))
    partition=[terms[i:i+maximum_terms] for i in range(0,len(terms),maximum_terms)]
    if sum(len(g) for g in partition)!=root.term_count:raise ValueError('partition coverage')
    result=[]
    for group in partition[:maximum_regions]:
        ids={t.term_id for t in group};local=SparseExpression(tuple(group),context=root.context)
        rest=SparseExpression(tuple(t for t in root.terms if t.term_id not in ids),context=root.context)
        b=Builder();local_dag=as_dag(local,whole.constraints);rest_dag=as_dag(rest,whole.constraints)
        a=b.import_dag(local_dag)[local_dag.root];r=b.import_dag(rest_dag)[rest_dag.root]
        # Preserve a temporary region boundary; normalized whole remains equal.
        top=b.intern(dict(type='add',children=[a,r]));anchor=b.export(whole,top)
        node=anchor.nodes[anchor.root]['children'][0]
        if anchor.sparse(anchor.root,4096,1000000)!=root:raise ValueError('group reassembly changed input')
        result.append((anchor,node,dict(version=VERSION,kind='complete-structural-partition',
            group_count=len(partition),group_terms=local.term_count,coverage_terms=root.term_count,
            proposal_cap=maximum_regions,parent_context=region_environment(anchor,node))))
    return result


def coupling_support(dag,check=lambda:None):
    """Syntactic factors and declared denominator bases, without expansion.

    Products and positive powers share factor support. Additive denominator
    bases remain atomic: their summands are not independent pole factors.
    These sets propose alternative regions, never independent physical objects.
    """
    factors=[];denominators=[]
    for i,n in enumerate(dag.nodes):
        check()
        children=n.get('children',[n['base']] if n['type']=='power' else [])
        if n['type']=='multiply':fs=set().union(*(factors[j] for j in children))
        elif n['type']=='power' and n['exponent']>0:fs=set(factors[n['base']])
        else:fs={i}
        ds=set().union(*(denominators[j] for j in children))
        if n['type']=='power' and n['exponent']<0:ds.update(factors[n['base']])
        factors.append(frozenset(fs));denominators.append(frozenset(ds))
    return factors,denominators


def catalog(whole, *, carrier=None, offset=0, page_size=64, maximum_occurrences=4096, maximum_visits=100000, check=lambda:None, allocation_policy='fair_source_groups_v1'):
    """Bounded source regions; reserve room for coupled additive selections.

    A truncated natural traversal or coupled list remains coverage-unknown.
    The whole expression is always retained, including a one-region request.
    """
    from .factor_context import occurrence_context,topology
    from .cut_structure import fragment
    from ..core.tool_task_v2 import digest
    if offset<0 or page_size<1 or maximum_occurrences<1 or type(maximum_visits) is not int or maximum_visits<1:raise ValueError('coverage bounds')
    if allocation_policy not in ('legacy', 'fair_source_groups_v1'):
        raise ValueError('unknown source region allocation policy')
    natural_limit = maximum_occurrences if allocation_policy == 'legacy' else max(1, (maximum_occurrences + 1)//2)
    rows=[];todo=[(whole.root,())];_,support=topology(whole)
    additive=[]
    for n in whole.nodes:
        children=n.get('children',[n['base']] if n['type']=='power' else [])
        additive.append(n['type']=='add' or any(additive[j] for j in children))
    visits=0
    while todo and len(rows)<natural_limit and visits<maximum_visits:
        check();visits+=1;node,path=todo.pop();n=whole.nodes[node]
        # All structural occurrences are available, including outer products.
        if additive[node] or not path:
            context=occurrence_context(whole,path,carrier)
            rows.append(dict(anchor=whole.digest,node=node,occurrence=list(path),
                content=fragment(whole,node).digest,context=context,version=context['region_version'],
                kind='whole' if not path else 'natural' if n['type']=='add' else 'parent-extension',
                overlapping_alternatives=True))
        children=n.get('children',[n['base']] if n['type']=='power' else [])
        todo.extend((j,path+(k,)) for k,j in reversed(list(enumerate(children))))
    complete=not todo
    stop_reason=None if complete else 'occurrence_visit_capacity' if visits>=maximum_visits and len(rows)<maximum_occurrences else 'region_capacity'
    # Structural coupling groups are selections of add-child occurrences.
    base=list(rows)
    factor_support,denominator_support=coupling_support(whole,check)
    for row in base:
        check();n=whole.nodes[row['node']]
        if n['type']!='add':continue
        children=n['children'];groups={}
        for k,j in enumerate(children):
            for f in factor_support[j]:groups.setdefault(('factor',f),set()).add(k)
            for f in denominator_support[j]:groups.setdefault(('denominator',f),set()).add(k)
            for rid,rel in enumerate(whole.constraints.relations):
                if any(rel[i] and label in support[j] for i,label in enumerate(whole.constraints.labels)):
                    groups.setdefault(('relation',rid),set()).add(k)
        selections={tuple(range(k,k+2)):[dict(kind='adjacent-merge')] for k in range(len(children)-1)}
        for (kind,key),members in sorted(groups.items()):
            if 1<len(members)<len(children):
                selections.setdefault(tuple(sorted(members)),[]).append(dict(kind=kind+'-coupled',source_key=key))
        priority={'denominator-coupled':0,'factor-coupled':1,'relation-coupled':2,'adjacent-merge':3}
        candidates=sorted(selections.items()) if allocation_policy=='legacy' else sorted(
            selections.items(), key=lambda item:(min(priority[e['kind']] for e in item[1]),len(item[0]),item[0]))
        for positions,evidence in candidates:
            if len(rows)>=maximum_occurrences:
                complete=False;stop_reason=stop_reason or 'region_capacity';break
            kind=min((e['kind'] for e in evidence),key=priority.__getitem__)
            item=dict(row,positions=list(positions),kind=kind,coupling_evidence=evidence)
            item['version']=digest(item);rows.append(item)
    if allocation_policy=='legacy':
        rows.sort(key=lambda r:(r['kind']!='natural',r['kind']=='whole',len(r.get('positions',[])),r['occurrence'],r['kind']))
    else:
        # Serve a coupled selection before an ordinary local occurrence; retain
        # the complete-expression option without letting it monopolize the
        # regional pass. Tool scan reserves its own whole-expression phase.
        whole_rows=[r for r in rows if r['kind']=='whole']
        natural_rows=sorted((r for r in rows if 'positions' not in r and r['kind']!='whole'),
                            key=lambda r:(r['kind']!='natural',r['occurrence'],r['kind']))
        coupled_rows=[r for r in rows if 'positions' in r]
        ordered=[]
        for i in range(max(len(coupled_rows),len(natural_rows))):
            if i<len(coupled_rows):ordered.append(coupled_rows[i])
            if i<len(natural_rows):ordered.append(natural_rows[i])
        rows=ordered+whole_rows
    for row in rows:row['id']=digest(row)
    return dict(schema='direct-region-catalog-v2',root=whole.digest,rows=rows[offset:offset+page_size],
        total_prepared=len(rows),offset=offset,next_offset=offset+page_size if offset+page_size<len(rows) else None,
        enumeration_complete=complete,stop_reason=stop_reason,visited_occurrences=visits,
        limits=dict(maximum_occurrences=maximum_occurrences,maximum_visits=maximum_visits),
        allocation_policy=allocation_policy,natural_occurrence_limit=natural_limit,
        prepared_natural_count=sum('positions' not in r for r in rows),
        prepared_coupled_count=sum('positions' in r for r in rows),
        coverage=digest(rows),overlap_policy='serial-versioned-replacement')


def extract_region(whole,region):
    from .factor_context import occurrence_node
    from .cut_structure import fragment,Builder
    from ..core.tool_task_v2 import digest
    if region.get('id')!=digest({k:v for k,v in region.items() if k!='id'}):raise ValueError('stale region identity')
    if whole.digest!=region['anchor']:raise ValueError('stale region root')
    node=occurrence_node(whole,region['occurrence'])
    if node!=region['node'] or fragment(whole,node).digest!=region['content']:raise ValueError('stale region content')
    if 'positions' not in region:return fragment(whole,node)
    n=whole.nodes[node];positions=region['positions']
    if n['type']!='add' or len(set(positions))!=len(positions) or any(type(k) is not int or not 0<=k<len(n['children']) for k in positions):raise ValueError('invalid region selection')
    b=Builder();m=b.import_dag(whole)
    return b.export(whole,b.add(m[n['children'][k]] for k in positions))


def merge_region(whole,region,replacement,*,carrier=None):
    from .factor_context import occurrence_context,splice_occurrence
    from .cut_structure import Builder
    extract_region(whole,region)
    if occurrence_context(whole,region['occurrence'],carrier)!=region['context']:raise ValueError('stale region context')
    if replacement.constraints!=whole.constraints:raise ValueError('replacement constraints')
    if 'positions' in region:
        b=Builder();m=b.import_dag(whole);r=b.import_dag(replacement)[replacement.root]
        children=whole.nodes[region['node']]['children'];chosen=set(region['positions'])
        replacement=b.export(whole,b.add([r]+[m[j] for k,j in enumerate(children) if k not in chosen]))
    return splice_occurrence(whole,region['occurrence'],replacement)


def selected_region(whole, selection, *, carrier=None, check=lambda:None):
    """Derive one existing catalog row without enumerating other occurrences.

    This is an explicit invocation location, never a complete-domain claim.
    Every supported additive subset must belong to the ordinary catalog.
    """
    from .factor_context import occurrence_node,occurrence_context,topology
    from .cut_structure import fragment
    from ..core.tool_task_v2 import digest
    if type(selection) is not dict or set(selection) not in ({'occurrence'},{'occurrence','positions'}):raise ValueError('closed selected region descriptor')
    path=selection['occurrence']
    if type(path) is not list or len(path)>256 or any(type(x) is not int or x<0 for x in path):raise ValueError('selected region occurrence')
    check();node=occurrence_node(whole,path);n=whole.nodes[node];local=fragment(whole,node)
    if path and not any(q['type']=='add' for q in local.nodes):raise ValueError('selected occurrence is outside ordinary additive catalog')
    context=occurrence_context(whole,path,carrier)
    row=dict(anchor=whole.digest,node=node,occurrence=path,content=local.digest,context=context,version=context['region_version'],kind='whole' if not path else 'natural' if n['type']=='add' else 'parent-extension',overlapping_alternatives=True)
    if 'positions' in selection:
        positions=selection['positions']
        if n['type']!='add' or type(positions) is not list or len(positions)<2 or any(type(x) is not int for x in positions) or positions!=sorted(set(positions)) or any(x<0 or x>=len(n['children']) for x in positions):raise ValueError('selected additive positions')
        children=n['children'];factor_support,denominator_support=coupling_support(whole,check);_,support=topology(whole);groups={}
        for k,j in enumerate(children):
            check()
            for a in factor_support[j]:groups.setdefault(('factor',a),set()).add(k)
            for a in denominator_support[j]:groups.setdefault(('denominator',a),set()).add(k)
            for rid,rel in enumerate(whole.constraints.relations):
                if any(rel[i] and label in support[j] for i,label in enumerate(whole.constraints.labels)):groups.setdefault(('relation',rid),set()).add(k)
        evidence=[dict(kind='adjacent-merge')] if len(positions)==2 and positions[1]==positions[0]+1 else []
        for (kind,key),members in sorted(groups.items()):
            if 1<len(members)<len(children) and tuple(sorted(members))==tuple(positions):evidence.append(dict(kind=kind+'-coupled',source_key=key))
        if not evidence:raise ValueError('selected subset is outside complete ordinary catalog')
        priority={'denominator-coupled':0,'factor-coupled':1,'relation-coupled':2,'adjacent-merge':3}
        row.update(positions=positions,kind=min((e['kind'] for e in evidence),key=priority.__getitem__),coupling_evidence=evidence)
        row['version']=digest(row)
    row['id']=digest(row);return row
