"""Versioned forward and exact multi-term inverse signed identities.

Inverse bindings are discovered from complete finite identity templates, not
from a teacher endpoint. A reverse edge requires its entire coefficient-bound
RHS to be present. No arbitrary subset sum oracle is used.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from functools import cached_property, lru_cache
import json
from ..core.atomic_context import canonical, digest, ACTION
from ..core.ir import LaurentMonomial, SparseExpression
from ..core.algebra import Bracket
from .constrained import actions as old_actions, apply as old_apply, RelationAction, bracket
from .identities import ActionRef
from ..runtime.atomic_budget import AtomicCapacity

@dataclass(frozen=True)
class SignedActionV2:
    payload: bytes
    @property
    def record(self):return json.loads(self.payload)
    @cached_property
    def fingerprint(self):return bytes.fromhex(digest(self.record))
    @cached_property
    def family(self):return self.record['family']

def guards(state):
    return tuple(sorted({f'{a.kind}:{a.i}:{a.j}' for t in state.terms for a,p in t.powers if p<0}))

def mono(q,pairs):
    powers={};q=Fraction(q)
    for kind,i,j in pairs:
        sign,a=bracket(kind,i,j)
        if not sign:return None
        q*=sign;powers[a]=powers.get(a,0)+1
    return LaurentMonomial.from_mapping(q,powers)

def templates(constraints,context):
    n=len(constraints.labels)
    for kind in ('a','s'):
        for i,j,k,l in combinations(range(1,n+1),4):
            terms=[mono(1,[(kind,i,j),(kind,k,l)]),mono(-1,[(kind,i,k),(kind,j,l)]),mono(1,[(kind,i,l),(kind,j,k)])]
            for pivot in range(3):
                lhs=terms[pivot];rhs=[LaurentMonomial.from_mapping(-t.coefficient,dict(t.powers)) for z,t in enumerate(terms) if z!=pivot]
                yield dict(family='schouten.'+kind,relation=None,indices=[i,j,k,l],pivot=pivot),lhs,tuple(rhs)
    for ri,row in enumerate(constraints.relations):
        for left in range(1,n+1):
            for right in range(1,n+1):
                terms=[(j,mono(c,[('a',left,j),('s',j,right)])) for j,c in enumerate(row,1) if c]
                terms=[(j,t) for j,t in terms if t is not None]
                if len(terms)<2:continue
                for pivot,lhs in terms:
                    rhs=tuple(LaurentMonomial.from_mapping(-t.coefficient,dict(t.powers)) for j,t in terms if j!=pivot)
                    yield dict(family='momentum',relation=ri,indices=[left,pivot,right],pivot=pivot),lhs,rhs

def quotient(a,b):
    powers=dict(a.powers)
    for atom,power in b.powers:powers[atom]=powers.get(atom,0)-power
    return LaurentMonomial.from_mapping(a.coefficient/b.coefficient,powers)

def replace_terms(state, removed, added):
    return SparseExpression(tuple(t for t in state.terms if t.term_id not in removed)+tuple(added),context=state.context)

def make_action(state,constraints,context_binding,**kw):
    return SignedActionV2(canonical(dict(version=ACTION,source=state.digest_hex,
        constraints=constraints.digest,context=context_binding,**kw)))

def enumerate_actions(state,constraints,context_binding,*,maximum=65536,budget=None):
    result={}
    def put(a):
        if budget:budget.check(1)
        result[a.fingerprint]=a
        if len(result)>maximum:raise AtomicCapacity('capacity_incomplete_domain')
    for a in old_actions(state,constraints):
        child=old_apply(state,a,constraints)
        family='momentum' if isinstance(a,RelationAction) else 'schouten.'+a.anchor.kind
        extra=set(guards(child))-set(guards(state))
        if isinstance(a,ActionRef):extra.add(f'{a.anchor.kind}:{min(a.params)}:{max(a.params)}')
        put(make_action(state,constraints,context_binding,family=family,direction='forward',
            native=a.record,template=None,removed=[],added=[],required_domain=sorted(extra),cost_class='one-atomic-step'))
    # Exact templates supply denominator-free pair rewrites and multi-term merges.
    by_power={tuple(t.powers):t for t in state.terms}
    for template,lhs,rhs in templates(constraints,state.context):
        for direction,pattern,replacement in [('pair-forward',(lhs,),rhs),('reverse',rhs,(lhs,))]:
            for term in state.terms:
                if budget:budget.check(1)
                rest=quotient(term,pattern[0])
                # Multipliers must not introduce poles absent from the input.
                if any(p<0 and all(t.exponent(a)>=0 for t in state.terms) for a,p in rest.powers):continue
                expected=SparseExpression(tuple(rest.multiply(t) for t in pattern),context=state.context)
                if not expected.terms:continue
                if any(by_power.get(tuple(t.powers))!=t for t in expected.terms):continue
                added=SparseExpression(tuple(rest.multiply(t) for t in replacement),context=state.context)
                removed=[t.term_id.hex() for t in expected.terms]
                child=replace_terms(state,{bytes.fromhex(x) for x in removed},added.terms)
                if child==state:continue
                put(make_action(state,constraints,context_binding,family=template['family'],direction=direction,
                    native=None,template=dict(template,rest=json.loads(SparseExpression((rest,),context=state.context).canonical_bytes)),
                    removed=removed,added=json.loads(added.canonical_bytes),required_domain=sorted(set(guards(child))-set(guards(state))),cost_class='one-atomic-step'))
    return tuple(result[k] for k in sorted(result))

def apply_atomic(state,action,constraints,context_binding):
    r=action.record
    if (r['version'],r['source'],r['constraints'],r['context'])!=(ACTION,state.digest_hex,constraints.digest,context_binding):raise ValueError('stale/foreign action')
    if r['native'] is not None:
        native=decode_native(r['native']);child=old_apply(state,native,constraints)
        family='momentum' if isinstance(native,RelationAction) else 'schouten.'+native.anchor.kind
        if r['family']!=family or r['template'] is not None or r['removed']!=[] or r['added']!=[]:raise ValueError('native metadata tamper')
        extra=set(guards(child))-set(guards(state))
        if isinstance(native,ActionRef):extra.add(f'{native.anchor.kind}:{min(native.params)}:{max(native.params)}')
        if r['direction']!='forward' or sorted(extra)!=r['required_domain']:raise ValueError('native domain/direction tamper')
        return child
    t=r['template'];rest=decode_multiplier(t['rest'],state.context)
    if r['family']!=t['family']:raise ValueError('template family tamper')
    if len(rest.terms)!=1:raise ValueError('inverse multiplier')
    for spec,lhs,rhs in templates(constraints,state.context):
        if all(t[k]==v for k,v in spec.items()):break
    else:raise ValueError('unknown identity template')
    if r['direction'] not in ('pair-forward','reverse'):raise ValueError('direction')
    pattern,replacement=((lhs,),rhs) if r['direction']=='pair-forward' else (rhs,(lhs,))
    expected=SparseExpression(tuple(rest.terms[0].multiply(x) for x in pattern),context=state.context)
    added=SparseExpression(tuple(rest.terms[0].multiply(x) for x in replacement),context=state.context)
    if r['removed']!=[x.term_id.hex() for x in expected.terms] or r['added']!=json.loads(added.canonical_bytes):raise ValueError('inverse certificate tamper')
    if any(t not in state.terms for t in expected.terms):raise ValueError('full bound RHS absent')
    child=replace_terms(state,{t.term_id for t in expected.terms},added.terms)
    if r['required_domain']!=sorted(set(guards(child))-set(guards(state))):raise ValueError('domain tamper')
    return child


def decode_native(record):
    if record[0]=='momentum.signed-pair-v1':
        result=RelationAction(record[1],record[2],bytes.fromhex(record[3]),record[4],record[5],record[6])
    else:
        if len(record)!=5 or record[1][0]!='bracket':raise ValueError('unsupported native action')
        result=ActionRef(record[0],Bracket(*record[1][1:]),tuple(record[2]),bytes.fromhex(record[3]),record[4])
    if result.record!=record:raise ValueError('noncanonical native action')
    return result


def decode_multiplier(record,context):
    terms=[]
    for numerator,denominator,powers in record['terms']:
        if type(numerator) is not int or type(denominator) is not int or denominator<=0:raise ValueError('exact multiplier coefficient')
        if any(a[0]!='bracket' or type(exponent) is not int for a,exponent in powers):raise ValueError('bracket multiplier required')
        terms.append(LaurentMonomial.from_mapping(Fraction(numerator,denominator),{Bracket(*a[1:]):exponent for a,exponent in powers}))
    result=SparseExpression(tuple(terms),context=context)
    if json.loads(result.canonical_bytes)!=record:raise ValueError('multiplier canonical binding')
    return result


def alias_key(action):
    """Proof by identical bound replacement, including guards and edge cost.

    Native actions retain identity. Template aliases only merge identical
    removed/added exact polynomials, source binding, direction and guards;
    relation row-space similarity is deliberately not used.
    """
    r=action.record
    if r['native'] is not None:return action.fingerprint.hex()
    return digest(dict(proof='identical-bound-replacement-v1',source=r['source'],
        constraints=r['constraints'],context=r['context'],direction=r['direction'],
        family=r['family'],removed=sorted(r['removed']),added=r['added'],
        required_domain=r['required_domain'],cost_class=r['cost_class']))


def bound_alias_certificate(state, action, constraints, context_binding):
    """Exact local identity proof, without parent rebuilding or tool execution.

    Signed bracket ordering, Schouten permutations and globally negated rows
    are handled by the existing exact rule executor. Only identical net deltas
    with identical domain/cost may share a representative. All original rule
    parameters and generator numbers remain in the original descriptors.
    """
    child = apply_atomic(state, action, constraints, context_binding)
    old={t.term_id.hex():t for t in state.terms}
    new={t.term_id.hex():t for t in child.terms}
    r=action.record
    proof=dict(schema='bound-local-delta-alias-v1',source=state.digest_hex,
        constraints=constraints.digest,context=context_binding,
        removed=sorted(k for k in old if k not in new or old[k]!=new[k]),
        added=json.loads(SparseExpression(tuple(new[k] for k in sorted(new) if k not in old or new[k]!=old[k]),context=state.context).canonical_bytes),
        direction=r['direction'],required_domain=r['required_domain'],cost_class=r['cost_class'])
    return dict(key=digest(proof),proof=proof,action=action.fingerprint.hex())


@lru_cache(maxsize=32)
def _indexed_template_catalog(constraints):
    # Pure identities only: never stores a task, source, successor or proof.
    return tuple(templates(constraints,None))


def enumerate_actions_preaction(state,constraints,context_binding,*,maximum=65536,budget=None):
    """indexed-v2: exact native guards by rule proof, without local apply.

    The trusted native iterator emits term-bound Schouten isolation and signed
    momentum-pair actions only. Schouten divides only by its explicit (k,l)
    bracket; that guard is unconditionally present in the reference descriptor,
    even when powers or coefficient cancellation remove the pole. Momentum
    removes positive anchors and multiplies positive brackets, so it cannot
    introduce a pole. All inverse template joins remain exact local work.
    """
    return enumerate_actions_indexed(state,constraints,context_binding,
        maximum=maximum,budget=budget,_preaction_guards=True)


def enumerate_actions_indexed(state,constraints,context_binding,*,maximum=65536,budget=None,_preaction_guards=False):
    """Exactly the reference descriptor set/order, with necessary-condition joins.

    For r = term / pattern[0], an atom absent from the source denominator
    support must have exponent(r)>=0. Intersecting these exact incidence sets
    excludes only bindings the reference rejects before constructing a child.
    Remaining RHS terms are matched in the full exact coefficient/power index.
    No prefix, heuristic, successor quality or resource-dependent filtering.
    """
    result={};original_guards=set(guards(state));singletons={}
    base=dict(version=ACTION,source=state.digest_hex,constraints=constraints.digest,context=context_binding)
    def put(**kw):
        if budget:budget.check(1)
        action=SignedActionV2(canonical(dict(base,**kw)));result[action.fingerprint]=action
        if len(result)>maximum:raise AtomicCapacity('capacity_incomplete_domain')
    for action in old_actions(state,constraints):
        if budget:budget.check()
        if _preaction_guards:
            from .identities import RULE_SCHOUTEN
            if type(action) is RelationAction:
                family='momentum';extra=set()
            elif type(action) is ActionRef and action.rule_id==RULE_SCHOUTEN and action.scope=='term':
                family='schouten.'+action.anchor.kind
                extra={f'{action.anchor.kind}:{min(action.params)}:{max(action.params)}'}
            else:
                # New rule families or scopes require a new proof, not a
                # guessed guard or silently omitted expensive action.
                raise ValueError('native preaction guard proof unavailable')
            put(family=family,direction='forward',native=action.record,template=None,removed=[],added=[],required_domain=sorted(extra),cost_class='one-atomic-step')
            continue
        # Native descriptors are term-bound (whole scope retains its reference path).
        # The only possible new poles are in the local replacement. A pole absent
        # from the input cannot cancel against an input term containing that pole.
        if isinstance(action,RelationAction) or action.scope=='term':
            if action.term_id not in singletons:
                selected=state.term_by_id(action.term_id)
                if selected is None:raise ValueError('stale native enumeration site')
                singletons[action.term_id]=SparseExpression((selected,),context=state.context)
            child=old_apply(singletons[action.term_id],action,constraints)
        else:child=old_apply(state,action,constraints)
        family='momentum' if isinstance(action,RelationAction) else 'schouten.'+action.anchor.kind
        extra=set(guards(child))-original_guards
        if isinstance(action,ActionRef):extra.add(f'{action.anchor.kind}:{min(action.params)}:{max(action.params)}')
        put(family=family,direction='forward',native=action.record,template=None,removed=[],added=[],required_domain=sorted(extra),cost_class='one-atomic-step')
    terms=state.terms;maps=[dict(t.powers) for t in terms]
    denominators={atom for t in terms for atom,power in t.powers if power<0}
    by_power={frozenset(t.powers):t for t in terms};incidence={}
    for template,lhs,rhs in _indexed_template_catalog(constraints):
        if budget:budget.check(1)
        for direction,pattern,replacement in [('pair-forward',(lhs,),rhs),('reverse',rhs,(lhs,))]:
            eligible=None
            for atom,power in pattern[0].powers:
                if atom in denominators:continue
                key=(atom,power)
                if key not in incidence:
                    incidence[key]=frozenset(i for i,m in enumerate(maps) if m.get(atom,0)>=power)
                eligible=incidence[key] if eligible is None else eligible&incidence[key]
                if not eligible:break
            if eligible is None:eligible=range(len(terms))
            for index in sorted(eligible):
                if budget:budget.check(1)
                term=terms[index];powers=maps[index].copy()
                for atom,power in pattern[0].powers:powers[atom]=powers.get(atom,0)-power
                multiplier=term.coefficient/pattern[0].coefficient
                matches=True
                for item in pattern:
                    expected_powers=powers.copy()
                    for atom,power in item.powers:expected_powers[atom]=expected_powers.get(atom,0)+power
                    found=by_power.get(frozenset((a,p) for a,p in expected_powers.items() if p))
                    if found is None or found.coefficient!=multiplier*item.coefficient:
                        matches=False;break
                if not matches:continue
                # Materialize certificate polynomials only for an exact match.
                rest=LaurentMonomial.from_mapping(multiplier,powers)
                expected=SparseExpression(tuple(rest.multiply(t) for t in pattern),context=state.context)
                added=SparseExpression(tuple(rest.multiply(t) for t in replacement),context=state.context)
                if added==expected:continue
                # A pole not in the input cannot cancel against an input term:
                # such a term would itself contain the pole. Added is canonical.
                extra=set(guards(added))-original_guards
                put(family=template['family'],direction=direction,native=None,
                    template=dict(template,rest=json.loads(SparseExpression((rest,),context=state.context).canonical_bytes)),
                    removed=[t.term_id.hex() for t in expected.terms],added=json.loads(added.canonical_bytes),
                    required_domain=sorted(extra),cost_class='one-atomic-step')
    return tuple(result[key] for key in sorted(result))


def original_generator_lifts(actions,labels,relations,references=()):
    """Lossless provenance for all declared generator occurrences.

    This is a registry, not a new runtime action contract. Each globally scaled
    original row maps to the same ratio -c_j/c_m, with its original index kept.
    Rows with the same span but different generators are never equated here.
    """
    from ..core.momentum_constraints import generator_normalization_map
    normalized=generator_normalization_map(labels,relations,references)
    inverse={}
    for row in normalized['mapping']:inverse.setdefault(row['canonical_index'],[]).append(row)
    originals=[];to_canonical={};bindings=set()
    for action in actions:
        r=action.record;relation=None
        if r['constraints']!=digest(normalized['constraints']):raise ValueError('foreign generator registry')
        bindings.add((r['source'],r['context']))
        if len(bindings)>1:raise ValueError('mixed source generator registry')
        if r['family']=='momentum':
            relation=r['native'][2] if r['native'] is not None else r['template']['relation']
        rows=[None] if relation is None else inverse.get(relation,[])
        if not rows:raise ValueError('canonical action has no declared generator')
        for row in rows:
            entry=dict(action=action.fingerprint.hex(),original_generator=row,
                       source=r['source'],constraints=r['constraints'],context=r['context'],
                       proof='identity' if row is None else 'global-row-scale-cancels-in-pivot-ratios-v1')
            identity=digest(entry);originals.append(dict(id=identity,**entry));to_canonical[identity]=action.fingerprint.hex()
    return dict(schema='original-generator-action-lifts-v1',generators=normalized,
                originals=originals,original_to_canonical=to_canonical,
                canonical_actions=[a.fingerprint.hex() for a in actions],runtime_activation=False)
