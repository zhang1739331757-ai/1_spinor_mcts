"""Bounded congruence checking from replayed rule instances, without egglog.

The checker admits only equalities obtained by the recorded exact rules and
ring-normalized replacement. Failure to close the finite set is not inequality.
"""
from .expressions import children,at,rebuild
from .rules import apply,local_schouten,local_momentum,local_contract,local_ring


def signed_equality_closure(equations):
    """Finite, exact inference a=b implies (-a)=(-b), including normalization.

    The caller still owns proofs of every input equation. This does not add
    arbitrary zero equations or infer any nonzero/domain condition.
    """
    from .expressions import multiply,rational
    pairs=set(equations)
    pairs.update((multiply(rational(-1),a),multiply(rational(-1),b)) for a,b in equations)
    return sorted(pairs,key=repr)


def local_replacement(local,context,action):
    if action.rule=='schouten-product-v1':
        return local_schouten(local,action.positions,action.direction)
    if action.rule=='momentum-expand-v1':return local_momentum(local,context,action)
    if action.rule=='momentum-contract-v1':return local_contract(local,context,action)
    if action.rule in ('ring-distribute-v1','ring-factor-v1'):return local_ring(local,action)
    if action.rule in ('schouten-ratio-v1','momentum-ratio-v1'):
        from .conditional_rules import ratio_replacement
        return ratio_replacement(local,context,action)
    raise ValueError('unregistered congruence premise')


def checked_step_equalities(current,context,action,prior_equalities=()):
    from .moves import EclassMove,checked_basis
    if isinstance(action,EclassMove):
        basis=checked_basis(current,context,action,prior_equalities)
        endpoint,equalities=checked_step_equalities(basis,context,action.primitive)
        return endpoint,[(current,basis),*equalities]
    endpoint=apply(current,context,action)
    path=action.path;local=at(current,path)
    replacement=local_replacement(local,context,action)
    equations=[(local,replacement)]
    for depth in reversed(range(len(path))):
        parent=at(current,path[:depth]);parts=list(children(parent))
        parts[path[depth]]=replacement
        replacement=rebuild(parent[0],parts,parent)
        equations.append((parent,replacement))
    if replacement!=endpoint:raise ValueError('normalized ancestor replay differs')
    return endpoint,equations


def verify_extraction(source,context,actions,candidate,*,maximum_nodes=100000,maximum_rounds=128):
    equations=[];current=source;known_roots={source}
    for action in actions:
        endpoint,premises=checked_step_equalities(current,context,action,equations)
        equations.extend(premises)
        current=endpoint
        known_roots.add(current)
    if candidate in known_roots:return True
    classes=congruence_classes(equations,(source,candidate),maximum_nodes=maximum_nodes,
                               maximum_rounds=maximum_rounds)
    return classes[0]==classes[1]


def congruence_classes(equations,queries,*,maximum_nodes=100000,maximum_rounds=128):
    """Close an internally checked equality set; callers must justify premises."""
    memo={};nodes=[];parents=[]
    def node(payload,args):
        if len(nodes)>=maximum_nodes:raise OverflowError('extraction proof node capacity')
        i=len(nodes);nodes.append((payload,args));parents.append(i);return i
    def insert(e):
        if e in memo:return memo[e]
        if len(nodes)>=maximum_nodes:raise OverflowError('extraction proof node capacity')
        args=tuple(insert(c) for c in children(e))
        payload=e[:1] if args else e
        if e[0]=='power':payload=(e[0],e[2])
        if e[0] in ('add','multiply'):
            i=args[0]
            for child in args[1:]:i=node(payload,(i,child))
        else:i=node(payload,args)
        memo[e]=i
        return i
    queried=[insert(q) for q in queries]
    equalities=[(insert(a),insert(b)) for a,b in equations]
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a==b:return False
        parents[max(a,b)]=min(a,b);return True
    for a,b in equalities:union(a,b)
    for _ in range(maximum_rounds):
        changed=False;table={}
        for i,(payload,args) in enumerate(nodes):
            refs=tuple(find(j) for j in args)
            if payload[0] in ('add','multiply'):refs=tuple(sorted(refs))
            signature=(payload,refs)
            if signature in table:changed=union(i,table[signature]) or changed
            else:table[signature]=i
        if not changed:return tuple(find(i) for i in queried)
    raise OverflowError('extraction proof congruence capacity')


def normalized_congruence_classes(equations,queries,*,maximum_nodes=100000,
                                  maximum_rounds=128,maximum_work=200000,check=lambda:None,witnesses=None):
    """Finite checked substitution closure through the trusted ring normalizer.

    Replacing a proved equal child can flatten/sort/combine its ancestors.
    Binary constructor congruence alone cannot always see that normalized
    result. Only expressions already present in the queried finite universe
    may be joined here; no rewrite rule or sampled identity is invoked.
    Bounds mean unavailable proof, never false equality or a shortened domain.
    """
    from .expressions import occurrences,replace,structural_size
    equations=tuple(equations);queries=tuple(queries)
    fast=congruence_classes(equations,queries,maximum_nodes=maximum_nodes,maximum_rounds=maximum_rounds)
    if len(set(fast))<=1:return fast
    values={}
    for expression in (*queries,*(e for pair in equations for e in pair)):
        for _,node in occurrences(expression,maximum_nodes,unique=True):values.setdefault(node,len(values))
        if len(values)>maximum_nodes:raise OverflowError('normalized congruence node capacity')
    universe=tuple(values);premises=list(equations);work=0
    initial=congruence_classes(premises,universe,maximum_nodes=maximum_nodes,maximum_rounds=maximum_rounds)
    groups={}
    for expression,c in zip(universe,initial):groups.setdefault(c,[]).append(expression)
    representative={c:min(members,key=lambda e:(structural_size(e),repr(e))) for c,members in groups.items()}
    canonical={e:representative[c] for e,c in zip(universe,initial)}
    memo={};active=set()
    def normalize(expression):
        nonlocal work
        if expression in memo:return memo[expression]
        if expression in active:return expression
        work+=1
        if work>maximum_work:raise OverflowError('normalized congruence substitution capacity')
        active.add(expression);parts=children(expression)
        try:result=rebuild(expression[0],[normalize(c) for c in parts],expression) if parts else expression
        except ValueError:
            # A substituted zero denominator has no defined normalized value;
            # keep this original constructor and make no such inference.
            result=expression
        seen={expression}
        while canonical.get(result,result)!=result:
            result=normalize(canonical[result])
            if result in seen:break
            seen.add(result)
        active.remove(expression);memo[expression]=result;return result
    # Bottom-up normalization can compose several already justified local
    # replacements without requiring their intermediate whole trees to have
    # appeared as queries. Every step uses only a proved class member or an
    # exact ring-normalized parent reconstruction.
    for expression in queries:
        result=normalize(expression)
        if result!=expression:premises.append((expression,result))
    combined=congruence_classes(premises,queries,maximum_nodes=maximum_nodes,maximum_rounds=maximum_rounds)
    if len(set(combined))<=1:return combined
    if len(queries)==2:
        from .prefix_ring import prove
        from .prefix_ring_certificate import verify
        witness=prove(equations,queries[0],queries[1],check=check)
        if witness is not None:
            verification=verify(equations,queries[0],queries[1],witness,check=check)
            if witnesses is not None:witnesses.append(dict(witness=witness,verification=verification))
            return (0,0)
    # All generated equalities below follow from an already proved equality
    # and one exact normalized occurrence replacement. Keep their derivation
    # internal; action/independent-checker callers reconstruct it afresh.
    for _ in range(maximum_rounds):
        classes=congruence_classes(premises,universe,maximum_nodes=maximum_nodes,maximum_rounds=maximum_rounds)
        members={}
        for expression,c in zip(universe,classes):members.setdefault(c,[]).append(expression)
        added=[]
        for whole,whole_class in zip(universe,classes):
            for path,node in occurrences(whole,maximum_nodes,unique=True):
                if not path:continue
                for replacement in members[classes[values[node]]]:
                    if replacement==node:continue
                    work+=1
                    if work>maximum_work:raise OverflowError('normalized congruence substitution capacity')
                    result=replace(whole,path,replacement)
                    index=values.get(result)
                    if index is not None and classes[index]!=whole_class:
                        added.append((whole,result))
        if not added:
            return tuple(classes[values[q]] for q in queries)
        premises.extend(added)
        result=congruence_classes(premises,queries,maximum_nodes=maximum_nodes,maximum_rounds=maximum_rounds)
        if len(set(result))<=1:return result
    raise OverflowError('normalized congruence closure capacity')
