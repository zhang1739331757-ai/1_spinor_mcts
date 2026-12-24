"""Independent named-rule checker and whole-expression domain composition.

This module never calls the search rewriter. Its trusted base is the exact
ring normalizer, two-component determinants, declared linear momentum rows,
and congruence. It does not issue an API search-return verification receipt.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import time
from .context import digest
from .expressions import (at,children,rebuild,replace,bracket,multiply,add,power,
                          rational,ZERO,decode_dag_nodes)
from .proof import congruence_classes,normalized_congruence_classes
from .normalization_cache import memoized_normalization


CHECKER='independent-named-spinor-rule-v1'


def _atom(factor):
    if factor[0]=='bracket':return factor,rational(1)
    if factor[0]=='power' and factor[1][0]=='bracket' and type(factor[2]) is int and factor[2]>0:
        return factor[1],power(factor[1],factor[2]-1)
    raise ValueError('checker requires a positive bracket factor')


def _row(context,identifier):
    rows=[r for r in context.relations if r.id==identifier]
    if len(rows)!=1:raise ValueError('checker requires the complete declared momentum generator')
    return dict(rows[0].members)


def _poly_add(a,b,scale=Fraction(1)):
    result=dict(a)
    for k,v in b.items():
        result[k]=result.get(k,Fraction(0))+scale*v
        if not result[k]:del result[k]
    return result


def _poly_mul(a,b):
    result={}
    for ka,va in a.items():
        for kb,vb in b.items():
            key=tuple(sorted(ka+kb));result[key]=result.get(key,Fraction(0))+va*vb
    return {k:v for k,v in result.items() if v}


def _det(i,j):
    # Formal two-component variables; no sampled spinors and no kinematic chart.
    if i==j:return {}
    return {tuple(sorted(((i,0),(j,1)))):Fraction(1),
            tuple(sorted(((i,1),(j,0)))):Fraction(-1)}


def _schouten(a,b,c,d):
    lhs=_poly_mul(_det(a,b),_det(c,d))
    rhs=_poly_add(_poly_mul(_det(a,c),_det(b,d)),_poly_mul(_det(a,d),_det(b,c)),Fraction(-1))
    if _poly_add(lhs,rhs,Fraction(-1)):raise ValueError('formal determinant identity failed')


def _sandwich(term,ai,si,endpoints):
    factors=term[1:] if term[0]=='multiply' else (term,)
    if any(type(i) is not int or not 0<=i<len(factors) for i in (ai,si)) or ai==si:
        raise ValueError('checker sandwich factor binding')
    angle,ar=_atom(factors[ai]);square,sr=_atom(factors[si]);a,b=endpoints
    if angle[1]!='a' or square[1]!='s':raise ValueError('checker sandwich chirality')
    pivots=[k for k in set(angle[2:]).intersection(square[2:])
            if set((a,k))==set(angle[2:]) and set((k,b))==set(square[2:])]
    if len(pivots)!=1:raise ValueError('checker sandwich momentum binding')
    k=pivots[0];coefficient=Fraction(1);rest=[ar,sr]
    for i,factor in enumerate(factors):
        if i in (ai,si):continue
        if factor[0]=='q':coefficient*=Fraction(factor[1],factor[2])
        else:rest.append(factor)
    coefficient*= (1 if (a,k)==angle[2:] else -1)*(1 if (k,b)==square[2:] else -1)
    return k,coefficient,multiply(*rest)


def replacement(local,context,action):
    """Reconstruct the justified replacement without importing rule execution."""
    if action.rule in ('schouten-ratio-v1','momentum-ratio-v1'):
        from .conditional_certificate import replacement as conditional_replacement
        return conditional_replacement(local,context,action)
    if type(action.direction) is not int or action.direction not in (0,1):raise ValueError('checker direction')
    if any(type(i) is not int for i in action.positions):raise ValueError('checker positions')
    if action.rule not in ('ring-factor-v1',) and action.factor_bindings is not None:
        raise ValueError('checker unexpected factor-group bindings')
    if action.rule!='ring-factor-v1' and action.factor_coefficient is not None:
        raise ValueError('checker unexpected factor coefficient')
    if action.rule in ('ring-distribute-v1','ring-factor-v1'):
        if action.direction or any(x is not None for x in
                (action.relation_id,action.endpoints,action.pivot,action.contraction)):
            raise ValueError('checker ring rule has unrelated bindings')
        if action.rule=='ring-distribute-v1':
            if local[0]!='multiply' or len(action.positions)!=1:raise ValueError('checker distribution shape')
            slot=action.positions[0];factors=list(local[1:])
            if not 0<=slot<len(factors) or factors[slot][0]!='add':raise ValueError('checker distribution sum')
            terms=factors.pop(slot)[1:]
            # Free-field distributivity; spectators are never expanded or inverted.
            return add(*(multiply(term,*factors) for term in terms))
        if local[0]!='add' or not action.factor_bindings:raise ValueError('checker factor shape')
        bindings=action.factor_bindings;indices=tuple(t for t,_ in bindings)
        if indices!=action.positions or indices!=tuple(sorted(set(indices))) or len(indices)<2:
            raise ValueError('checker factor term group')
        from collections import Counter
        from .context import exact
        content=exact(action.factor_coefficient)
        if not content:raise ValueError('checker zero factor coefficient')
        common=None;residuals=[];intersection=None;contents=[]
        for ti,slots in bindings:
            if type(ti) is not int or not 0<=ti<len(local)-1:raise ValueError('checker factor term')
            term=local[ti+1];factors=list(term[1:] if term[0]=='multiply' else (term,))
            if type(slots) is not tuple or not slots or slots!=tuple(sorted(set(slots))) or any(type(i) is not int or not 0<=i<len(factors) for i in slots):
                raise ValueError('checker factor occurrences')
            selected=tuple(factors[i] for i in slots)
            if any(f[0]=='q' for f in selected) or common is not None and selected!=common:raise ValueError('checker factor equality')
            common=selected;counts=Counter(f for f in factors if f[0]!='q');intersection=counts if intersection is None else intersection&counts
            q=Fraction(1)
            for f in factors:
                if f[0]=='q':q*=Fraction(f[1],f[2])
            contents.append(q)
            residuals.append(multiply(rational(1/content),*(f for i,f in enumerate(factors) if i not in slots)))
        if Counter(common)!=intersection:raise ValueError('checker incomplete common monomial')
        if content!=1 and content not in contents:raise ValueError('checker unobserved factor coefficient')
        covered=[]
        for i,term in enumerate(local[1:]):
            factors=term[1:] if term[0]=='multiply' else (term,)
            needed=Counter(common);slots=[]
            for j,f in enumerate(factors):
                if needed[f]>0:slots.append(j);needed[f]-=1
            if not any(needed.values()):covered.append((i,tuple(slots)))
        if tuple(covered)!=bindings:raise ValueError('checker maximal factor coverage')
        return add(multiply(rational(content),*common,add(*residuals)),*(term for i,term in enumerate(local[1:]) if i not in indices))
    if action.rule=='schouten-product-v1':
        if (local[0]!='multiply' or len(action.positions)!=2 or any(x is not None for x in
            (action.relation_id,action.endpoints,action.pivot,action.contraction))):raise ValueError('checker Schouten binding')
        i,j=action.positions;parts=local[1:]
        if not 0<=i<j<len(parts):raise ValueError('checker Schouten positions')
        left,lr=_atom(parts[i]);right,rr=_atom(parts[j])
        if left[1]!=right[1] or len(set(left[2:]+right[2:]))!=4:raise ValueError('checker Schouten labels')
        kind=left[1];a,b=left[2:];c,d=right[2:];_schouten(a,b,c,d)
        if action.direction:c,d=d,c
        result=add(multiply(bracket(kind,a,c),bracket(kind,b,d)),
                   multiply(rational(-1),bracket(kind,a,d),bracket(kind,b,c)))
        if action.direction:result=multiply(rational(-1),result)
        return multiply(*(f for k,f in enumerate(parts) if k not in (i,j)),lr,rr,result)
    if action.rule=='momentum-expand-v1':
        if local[0]!='multiply' or action.direction or action.contraction is not None or len(action.positions)!=2:
            raise ValueError('checker expansion binding')
        if action.endpoints is None or len(action.endpoints)!=2:raise ValueError('checker endpoints')
        a,b=action.endpoints;k=action.pivot;row=_row(context,action.relation_id)
        if not set((a,b,k))<=set(context.labels) or k not in row:raise ValueError('checker pivot')
        i,j=action.positions;parts=local[1:]
        if any(not 0<=v<len(parts) for v in (i,j)) or i==j:raise ValueError('checker expansion positions')
        angle,ar=_atom(parts[i]);square,sr=_atom(parts[j])
        if angle!=('bracket','a',*sorted((a,k))) or square!=('bracket','s',*sorted((k,b))):
            raise ValueError('checker expansion orientation')
        sign=(1 if a<k else -1)*(1 if k<b else -1)
        result=add(*(multiply(rational(-sign*c/row[k]),bracket('a',a,p),bracket('s',p,b))
                     for p,c in row.items() if p!=k))
        return multiply(*(f for n,f in enumerate(parts) if n not in (i,j)),ar,sr,result)
    if action.rule=='momentum-contract-v1':
        if local[0]!='add' or action.direction or not action.contraction or action.endpoints is None:
            raise ValueError('checker contraction binding')
        a,b=action.endpoints;k=action.pivot;row=_row(context,action.relation_id)
        if a not in context.labels or b not in context.labels or k is not None and k not in row:
            raise ValueError('checker contraction labels')
        if action.positions!=tuple(t for t,_,_ in action.contraction):raise ValueError('checker term-position binding')
        selected=set();values={};common=None
        for ti,ai,si in action.contraction:
            if type(ti) is not int or not 0<=ti<len(local)-1 or ti in selected:raise ValueError('checker selected terms')
            selected.add(ti);p,c,rest=_sandwich(local[ti+1],ai,si,(a,b))
            if p in values:raise ValueError('checker duplicate row member')
            values[p]=c
            if common is None:common=rest
            elif rest!=common:raise ValueError('checker spectator factors differ')
        if not values or set(values)!={p for p in row if p not in (a,b,k)}:
            raise ValueError('checker incomplete generator coverage')
        first=next(iter(values));scale=values[first]/row[first]
        if not scale or any(values[p]!=scale*row[p] for p in values):raise ValueError('checker row coefficients')
        result=ZERO if k is None else multiply(rational(-scale*row[k]),common,bracket('a',a,k),bracket('s',k,b))
        return add(*(f for n,f in enumerate(local[1:]) if n not in selected),result)
    raise ValueError('checker rule not registered')


def _signature(context):
    return (context.labels,context.references,
            tuple(tuple(dict(r.members).get(p,Fraction(0)) for p in context.labels) for r in context.relations))


def _guards(dag,values):
    pending=[dag['root']];seen=set();guards=[]
    while pending:
        i=pending.pop()
        if i in seen:continue
        seen.add(i);node=dag['nodes'][i]
        if node['type']=='power':
            pending.append(node['base'])
            if node['exponent']<0:guards.append((node['base'],values[node['base']]))
        else:pending.extend(node.get('children',()))
    return guards


def _nonzero_body(expr):
    if expr[0]=='q':
        if not expr[1]:raise ValueError('zero nonzero-domain assumption')
        return None
    if expr[0]=='multiply':return multiply(*(f for f in expr[1:] if f[0]!='q'))
    return expr


MAX_TRACE_ACTIONS=32


@memoized_normalization
def certify(origin_dag,source_dag,context,actions,candidate_dag,*,return_state=False,guard_definitions=None,equality_profile='ordinary-v1'):
    started=time.monotonic();ov,oc=decode_dag_nodes(origin_dag);sv,sc=decode_dag_nodes(source_dag)
    cv,cc=decode_dag_nodes(candidate_dag);source=sv[source_dag['root']];candidate=cv[candidate_dag['root']]
    if not _signature(oc)==_signature(sc)==_signature(cc)==_signature(context):raise ValueError('certificate context binding')
    if ov[origin_dag['root']]!=source:
        raise ValueError('certificate source must be codec-equivalent to original; no unverified baseline endpoint')
    guard_definitions={} if guard_definitions is None else guard_definitions
    if set(guard_definitions)!=set(context.original_guards):raise ValueError('complete original guard definitions required')
    declared=[]
    for name,guard in guard_definitions.items():
        gv,gc=decode_dag_nodes(guard)
        if _signature(gc)!=_signature(context):raise ValueError('original guard context differs')
        value=gv[guard['root']];_nonzero_body(value);declared.append(value)
        if name.startswith('conditional-nz:') and name!='conditional-nz:'+digest(_nonzero_body(value)):
            raise ValueError('conditional guard identifier and definition differ')
    if len(actions)>MAX_TRACE_ACTIONS:raise OverflowError('certificate trace depth capacity')
    from .moves import SIGNED_SCHEMA,ORDINARY_SCHEMA
    if any(getattr(a,'schema',None)==SIGNED_SCHEMA for a in actions):equality_profile='signed-congruence-v1'
    if equality_profile not in ('ordinary-v1','signed-congruence-v1'):raise ValueError('certificate equality profile')
    def close_signs():
        # Independent arithmetic inference, without invoking branch/proof closure.
        if equality_profile=='signed-congruence-v1':
            pairs=set(equations)
            for a,b in tuple(equations):pairs.add((multiply(rational(-1),a),multiply(rational(-1),b)))
            equations[:]=sorted(pairs,key=repr)
    current=source;equations=[];steps=[];roots={source};before_final=source;basis_domains=[];switches=[];basis_witnesses=[]
    for action in actions:
        if action.context_sha256!=context.sha256 or action.source_sha256!=digest(current):
            raise ValueError('certificate action source/context mismatch')
        from .moves import EclassMove
        if isinstance(action,EclassMove):
            outer=action;bv,bc=decode_dag_nodes(outer.basis_dag);basis=bv[outer.basis_dag['root']]
            if _signature(bc)!=_signature(context):raise ValueError('certificate eclass basis context differs')
            evidence=[]
            classes=normalized_congruence_classes(equations,(current,basis),witnesses=evidence)
            if evidence:basis_witnesses.append(dict(move_sha256=outer.sha256,proofs=evidence))
            if classes[0]!=classes[1]:raise ValueError('certificate eclass basis not justified by checked prefix')
            if outer.schema not in (ORDINARY_SCHEMA,SIGNED_SCHEMA):raise ValueError('certificate eclass schema')
            basis_domains.append((outer.basis_dag,bv))
            switches.append(dict(move_sha256=outer.sha256,from_sha256=digest(current),basis_sha256=digest(basis)))
            equations.append((current,basis));roots.add(basis);current=basis;action=outer.primitive
            if isinstance(action,EclassMove) or action.context_sha256!=context.sha256 or action.source_sha256!=digest(current):
                raise ValueError('certificate eclass primitive binding')
        before_final=current
        local=at(current,action.path);new=replacement(local,context,action)
        equations.append((local,new));result=new
        for depth in reversed(range(len(action.path))):
            parent=at(current,action.path[:depth]);parts=list(children(parent));parts[action.path[depth]]=result
            result=rebuild(parent[0],parts,parent);equations.append((parent,result))
        steps.append(dict(rule=action.rule,action_sha256=action.sha256,
                          context_sha256=context.sha256,primitive_generator=action.relation_id))
        current=result;roots.add(current)
        close_signs()
    old_guards=_guards(origin_dag,ov)+_guards(source_dag,sv)
    new_guards=_guards(candidate_dag,cv)+[g for dag,values in basis_domains for g in _guards(dag,values)]
    originals={_nonzero_body(e) for e in [*(e for _,e in old_guards),*declared]};originals.discard(None)
    novel={_nonzero_body(e) for _,e in new_guards};novel.discard(None);novel-=originals
    queries=[source,candidate,*originals,*novel];nonzero_witness=None
    if candidate not in roots or novel:
        classes=congruence_classes(equations,queries)
        if candidate not in roots and classes[0]!=classes[1]:raise ValueError('certificate extraction not justified')
        old_classes=set(classes[2:2+len(originals)])
        if any(c not in old_classes for c in classes[2+len(originals):]):
            from .nonzero_scalar import certify as certify_nonzero
            nonzero_witness=certify_nonzero(equations,sorted(originals,key=repr),sorted(novel,key=repr))
            if nonzero_witness is None:raise ValueError('candidate introduces an unproved nonzero-domain assumption')
    receipt=dict(schema='spinor-egraph-named-rule-certificate-v1',checker=CHECKER,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        accepted=True,scope='declared massless 4D bracket algebra on the original nonzero domain',
        origin_sha256=digest(origin_dag),source_sha256=digest(source_dag),candidate_sha256=digest(candidate_dag),
        context_sha256=context.sha256,steps=steps,
        original_nonzero_bases=sorted({i for i,_ in _guards(origin_dag,ov)}),
        declared_nonzero_guards=guard_definitions,
        domain_sources=[origin_dag,source_dag,candidate_dag],domain_nonempty=None,
        new_nonzero_assumptions=0,pointwise_extension=False,physical_certified=False,
        api_verification_accepted=None,elapsed_seconds=time.monotonic()-started)
    if nonzero_witness:receipt['rational_scalar_nonzero_witness']=nonzero_witness
    if basis_witnesses:receipt['prefix_ring_basis_witnesses']=basis_witnesses
    if switches:
        receipt['eclass_switches']=switches
        receipt['intermediate_basis_domain_sources']=[dag for dag,_ in basis_domains]
    if equality_profile=='signed-congruence-v1':receipt.update(equality_profile=equality_profile,sign_closure_independently_replayed=True)
    if return_state:return receipt,dict(before_final=before_final,candidate=candidate,equalities=equations,equality_profile=equality_profile)
    return receipt
