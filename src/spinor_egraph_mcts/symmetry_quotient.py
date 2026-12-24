"""Finite signed permutation groups certified on the full problem carrier.

An arbitrary permutation can be proposed. Only a proved symmetry of this
particular source AND its complete roles/vertices/relations/domain is admitted.
Reflection is checked as a signed permutation, not assumed for arbitrary data.
Orbit capacity exhaustion rejects canonicalization instead of using a prefix.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from .context import digest,Context
from .expressions import bracket,rational,multiply,add,power,children,decode_dag,decode_dag_nodes


@dataclass(frozen=True)
class SignedPermutation:
    labels: tuple
    images: tuple
    phase: int = 1

    def __post_init__(self):
        if (len(set(self.labels))!=len(self.labels) or set(self.labels)!=set(self.images)
                or len(self.labels)!=len(self.images) or type(self.phase) is not int or self.phase not in (-1,1)):
            raise ValueError('complete signed momentum permutation required')

    @property
    def mapping(self):return dict(zip(self.labels,self.images))

    def compose(self,other):
        if self.labels!=other.labels:raise ValueError('permutation universes differ')
        left=self.mapping;return type(self)(self.labels,tuple(left[p] for p in other.images),self.phase*other.phase)

    def inverse(self):
        inverse=dict(zip(self.images,self.labels))
        return type(self)(self.labels,tuple(inverse[p] for p in self.labels),self.phase)


def group_closure(labels,generators,*,maximum_order=4096):
    labels=tuple(labels);identity=SignedPermutation(labels,labels)
    if type(maximum_order) is not int or maximum_order<1:raise ValueError('positive group capacity required')
    generators=tuple(generators)
    if any(g.labels!=labels for g in generators):raise ValueError('permutation universes differ')
    elements={identity};pending=[identity]
    while pending:
        current=pending.pop()
        for generator in generators:
            value=generator.compose(current)
            if value not in elements:
                elements.add(value);pending.append(value)
                if len(elements)>maximum_order:raise OverflowError('complete signed symmetry group exceeds capacity')
    # A contradictory sign character would identify every source with zero.
    permutations={}
    for g in elements:
        if g.images in permutations and permutations[g.images]!=g.phase:
            raise ValueError('inconsistent signed symmetry character')
        permutations[g.images]=g.phase
    return tuple(sorted(elements,key=lambda g:(g.images,g.phase)))


def rename(expression,mapping):
    memo={}
    def visit(e):
        if e in memo:return memo[e]
        if e[0]=='bracket':value=bracket(e[1],mapping[e[2]],mapping[e[3]])
        elif e[0]=='power':value=power(visit(e[1]),e[2])
        elif e[0]=='add':value=add(*(visit(c) for c in children(e)))
        elif e[0]=='multiply':value=multiply(*(visit(c) for c in children(e)))
        elif e[0]=='parameter':raise ValueError('coordinate-indexed scalar needs a certified symmetry codec')
        else:value=e
        memo[e]=value;return value
    return visit(expression)


def _poly_add(a,b):
    result=dict(a)
    for k,v in b.items():
        result[k]=result.get(k,Fraction(0))+v
        if not result[k]:del result[k]
    return result


def _poly_mul(a,b,maximum_terms):
    if len(a)*len(b)>2000000:raise OverflowError('exact symmetry multiplication work capacity')
    result={}
    for (ka,va),(kb,vb) in product(a.items(),b.items()):
        key=tuple(sorted(ka+kb));result[key]=result.get(key,Fraction(0))+va*vb
        if not result[key]:del result[key]
        if len(result)>maximum_terms:raise OverflowError('exact symmetry polynomial capacity')
    return result


def formal_fraction(expression,*,maximum_terms=100000):
    """Exact rational field in formal two-component angle/square spinors."""
    one={():Fraction(1)};memo={}
    def pmul(a,b):return _poly_mul(a,b,maximum_terms)
    def visit(e):
        if e in memo:return memo[e]
        kind=e[0]
        if kind=='q':value=({():Fraction(e[1],e[2])} if e[1] else {},one)
        elif kind=='bracket':
            k,i,j=e[1:]
            value=({tuple(sorted(((k,i,0),(k,j,1)))):Fraction(1),
                    tuple(sorted(((k,i,1),(k,j,0)))):Fraction(-1)},one)
        elif kind=='power':
            if abs(e[2])>64:raise OverflowError('exact symmetry exponent capacity')
            n,d=visit(e[1]);n,d=(d,n) if e[2]<0 else (n,d)
            if not d:raise ValueError('zero formal denominator')
            nn,dd=one,one
            for _ in range(abs(e[2])):nn,dd=pmul(nn,n),pmul(dd,d)
            value=nn,dd
        elif kind in ('add','multiply'):
            n,d=({},one) if kind=='add' else (one,one)
            for c in children(e):
                cn,cd=visit(c)
                n,d=(_poly_add(pmul(n,cd),pmul(cn,d)),pmul(d,cd)) if kind=='add' else (pmul(n,cn),pmul(d,cd))
                if len(n)>maximum_terms or len(d)>maximum_terms:raise OverflowError('exact symmetry polynomial capacity')
            value=n,d
        else:raise ValueError('unsupported formal symmetry atom')
        memo[e]=value;return value
    return visit(expression)


def exact_equal(left,right,*,maximum_terms=100000):
    # Identical immutable terms need no distributive expansion. In particular,
    # the identity frame of a large, certified natural source is exact already.
    if left==right:return True
    a,b=formal_fraction(left,maximum_terms=maximum_terms);c,d=formal_fraction(right,maximum_terms=maximum_terms)
    return _poly_mul(a,d,maximum_terms)==_poly_mul(c,b,maximum_terms)


def _same_cycle(left,right):
    return len(left)==len(right) and any(left[i:]+left[:i]==right for i in range(len(left)))


def prove_nonzero_equivalence(left,right,context,*,maximum_terms=100000,check=lambda:None):
    """Prove equality up to sign on the complete declared momentum variety.

    This is sufficient for equivalence of the two nonzero assumptions. No
    random point, new denominator assumption, or producer acceptance flag is
    used. Capacity/deadline exceptions are deliberately not mapped to false.
    """
    from .momentum_ideal import prove
    from .momentum_ideal_certificate import verify
    for sign in (1,-1):
        check();target=multiply(rational(sign),right)
        if exact_equal(left,target,maximum_terms=maximum_terms):
            return dict(identity_profile='free-spinor-rational-identity-v1',phase=sign,
                        left_sha256=digest(left),right_sha256=digest(right))
    for sign in (1,-1):
        check();target=multiply(rational(sign),right)
        witness=prove(left,target,context,seconds=2,maximum_terms=maximum_terms,check=check)
        if witness is not None:
            verification=verify(left,target,context,witness,maximum_terms=maximum_terms,check=check)
            return dict(identity_profile='independent-momentum-ideal-NZ-equivalence-v1',phase=sign,
                left_sha256=digest(left),right_sha256=digest(right),
                witness=witness,verification=verification)
    return None


def carrier_automorphism(problem,generator,*,allow_reflection=False):
    """Independently check roles, complete generators and oriented vertices."""
    record=problem.record();context=Context.from_record(record['context']);mapping=generator.mapping
    if generator.labels!=context.labels:raise ValueError('symmetry problem universe differs')
    roles={m.id:m.role for m in context.momenta}
    if any(roles[p]!=roles[mapping[p]] for p in roles) or {mapping[p] for p in context.references}!=set(context.references):
        raise ValueError('symmetry changes typed external/shared/reference roles')
    relation_map={}
    for row in context.relations:
        transported={mapping[p]:q for p,q in row.members};candidates=[]
        for target in context.relations:
            rhs=dict(target.members)
            if set(transported)!=set(rhs):continue
            scales={transported[p]/rhs[p] for p in rhs}
            if len(scales)==1:candidates.append(target.id)
        if len(candidates)!=1:raise ValueError('symmetry complete generator map missing or ambiguous')
        relation_map[row.id]=candidates[0]
    if len(set(relation_map.values()))!=len(relation_map):raise ValueError('symmetry generator map not bijective')
    vertex_map={};reflections=[]
    edge=lambda e:(e['momentum_id'],e['outgoing_sign'],e['state'],e['helicity'])
    for vertex in record['vertices']:
        transported=[(mapping[e['momentum_id']],e['outgoing_sign'],e['state'],e['helicity']) for e in vertex['half_edges']]
        candidates=[]
        for target in record['vertices']:
            if target['relation_id']!=relation_map[vertex['relation_id']]:continue
            rhs=[edge(e) for e in target['half_edges']]
            if _same_cycle(transported,rhs):candidates.append((target['id'],False))
            elif allow_reflection and _same_cycle(list(reversed(transported)),rhs):candidates.append((target['id'],True))
        if len(candidates)!=1:raise ValueError('symmetry changes full helicity/oriented vertex frame')
        vertex_map[vertex['id']],reflected=candidates[0]
        if reflected:reflections.append(vertex['id'])
    if len(set(vertex_map.values()))!=len(vertex_map):raise ValueError('symmetry vertex map not bijective')
    for row in context.relations:
        target=next(r for r in context.relations if r.id==relation_map[row.id])
        if vertex_map.get(row.scope,row.scope)!=target.scope:raise ValueError('symmetry relation scope differs')
    return record,context,mapping,relation_map,vertex_map,reflections


def certify_generator(problem,generator,*,allow_reflection=False,maximum_terms=100000):
    """Derive signed source equality plus complete carrier automorphism.

    This checker first proves free spinor/rational identities. Otherwise it
    requires a bounded momentum-ideal witness and independent exact replay.
    No numerical or caller-supplied acceptance flag admits a source identity.
    """
    record,context,mapping,relation_map,vertex_map,reflections=carrier_automorphism(
        problem,generator,allow_reflection=allow_reflection)
    # Retain declared AND implicit source/guard denominator domains.
    from .certificate import _guards
    domains=[decode_dag(g)[0] for g in problem.guards.values()]
    for dag in [problem.source,*problem.guards.values()]:
        values,_=decode_dag_nodes(dag);domains.extend(e for _,e in _guards(dag,values))
    import time
    guard_deadline=time.monotonic()+10;guard_transport=[];guard_attempts=0
    def guard_check():
        if time.monotonic()>=guard_deadline:raise TimeoutError('complete symmetry guard transport allocation')
    for original in domains:
        transformed=rename(original,mapping);identity=None
        # A literally unchanged guard has its own exact identity witness. This
        # preserves every condition and avoids quadratic unrelated comparisons
        # in the identity frame of a large natural-source guard inventory.
        for target in ([original] if transformed==original else domains):
            guard_check();guard_attempts+=1
            if guard_attempts>4096:raise OverflowError('complete symmetry guard comparison allocation')
            identity=prove_nonzero_equivalence(transformed,target,context,
                maximum_terms=maximum_terms,check=guard_check)
            if identity is not None:break
        if identity is None:
            raise ValueError('symmetry does not preserve complete nonzero domain')
        guard_transport.append(dict(original_sha256=digest(original),**identity))
    source=decode_dag(problem.source)[0];image=multiply(rational(generator.phase),rename(source,mapping))
    identity_kind='exact formal two-component rational polynomial';evidence={}
    if not exact_equal(source,image,maximum_terms=maximum_terms):
        from .momentum_ideal import prove
        from .momentum_ideal_certificate import verify
        witness=prove(source,image,context,maximum_terms=maximum_terms)
        if witness is None:raise ValueError('signed source symmetry not proved')
        verification=verify(source,image,context,witness,maximum_terms=maximum_terms)
        identity_kind='independently replayed complete momentum-ideal polynomial identity'
        evidence=dict(momentum_ideal_witness=witness,momentum_ideal_verification=verification)
    return dict(schema='spinor-egraph-certified-signed-symmetry-v1',problem_sha256=problem.sha256,
        labels=list(generator.labels),images=list(generator.images),phase=generator.phase,
        relation_map=relation_map,vertex_map=vertex_map,reflected_vertices=reflections,
        source_identity=identity_kind,
        original_and_implicit_domain_preserved=True,physical_source_certified=False,
        statistics_admitted=False,nonzero_domain_transport=guard_transport,**evidence)


class CertifiedQuotient:
    def __init__(self,problem,generators,*,maximum_order=4096,allow_reflection=False,native_metric_profile='raw-invariant-v1'):
        from .orbit_event import RAW_METRIC,EVENT_METRIC
        if native_metric_profile not in (RAW_METRIC,EVENT_METRIC):raise ValueError('unknown Native orbit metric contract')
        self.native_metric_profile=native_metric_profile
        self.problem=problem
        self.elements=group_closure(problem._context.labels,generators,maximum_order=maximum_order)
        self.certificates=tuple(certify_generator(problem,g,allow_reflection=allow_reflection) for g in self.elements)

    def canonical_state(self,current,representations,equalities,*,remaining_budget,model_sha256,configuration):
        """Canonicalize the WHOLE search inventory, not a bare root e-class.

        Caller-supplied budget/configuration bindings are part of the key.
        Statistical sharing additionally requires the complete action transport
        and prior-invariance checks; this method alone does not authorize it.
        """
        variants=[]
        for g in self.elements:
            transform=lambda e:multiply(rational(g.phase),rename(e,g.mapping))
            record=dict(problem=self.problem.sha256,current=transform(current),
                representations=sorted((transform(e) for e in representations),key=repr),
                equalities=sorted(((rename(a,g.mapping),rename(b,g.mapping)) for a,b in equalities),key=repr),
                remaining_budget=remaining_budget,model_sha256=model_sha256,configuration=configuration)
            variants.append((json_key(record),record,g))
        _,record,permutation=min(variants,key=lambda v:v[0])
        return dict(key=digest(record),record=record,transport=permutation,
                    group_order=len(self.elements),statistics_admitted=False)


def parse_specification(problem,specification):
    schema=specification.get('schema') if type(specification) is dict else None
    fields={'schema','generators','maximum_order','allow_reflection'}
    if schema=='spinor-egraph-signed-symmetry-spec-v2':fields.add('native_metric_profile')
    if (type(specification) is not dict or set(specification)!=fields
            or schema not in ('spinor-egraph-signed-symmetry-spec-v1','spinor-egraph-signed-symmetry-spec-v2')
            or type(specification['maximum_order']) is not int or not 1<=specification['maximum_order']<=4096
            or type(specification['allow_reflection']) is not bool
            or type(specification['generators']) is not list or len(specification['generators'])>64):
        raise ValueError('closed bounded signed symmetry specification required')
    generators=[]
    for row in specification['generators']:
        if type(row) is not dict or set(row)!={'images','phase'} or type(row['images']) is not list:
            raise ValueError('closed signed symmetry generator required')
        generators.append(SignedPermutation(problem._context.labels,tuple(row['images']),row['phase']))
    return dict(generators=generators,maximum_order=specification['maximum_order'],
        allow_reflection=specification['allow_reflection'],
        native_metric_profile=specification.get('native_metric_profile','raw-invariant-v1'))


def from_specification(problem,specification):
    return CertifiedQuotient(problem,**parse_specification(problem,specification))


def json_key(record):
    import json
    return json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)


def symmetrize_priors(priors,action_permutations):
    """Average a full action domain, preserving multiplicities and total mass."""
    import math
    if any(type(p) not in (int,float) or not math.isfinite(p) or p<0 for p in priors):raise ValueError('finite nonnegative priors required')
    n=len(priors)
    if not action_permutations:raise ValueError('complete symmetry action required')
    for permutation in action_permutations:
        if sorted(permutation)!=list(range(n)):raise ValueError('complete action bijection required')
    if n and abs(sum(priors)-1)>1e-7:raise ValueError('normalized full priors required')
    output=[0.]*n
    for permutation in action_permutations:
        for i,j in enumerate(permutation):output[j]+=priors[i]/len(action_permutations)
    if any(abs(output[i]-output[j])>1e-10 for permutation in action_permutations for i,j in enumerate(permutation)):
        raise ValueError('action permutations are not a closed invariant group action')
    return output


def _inventory(branch,permutation):
    transform=lambda e:multiply(rational(permutation.phase),rename(e,permutation.mapping))
    # Local equality facts are transported without the global source phase.
    pairs=[tuple(sorted((rename(a,permutation.mapping),rename(b,permutation.mapping)),key=repr))
           for a,b in branch._equalities]
    return dict(current=transform(branch.current),
        representations=sorted(set(transform(e) for e in branch.representations),key=repr),
        equalities=sorted(set(pairs),key=repr))


def certify_action_quotient(branch,quotient,*,maximum_actions=512,check=lambda:None):
    """Complete, metric-preserving transition action for a node stabilizer.

    A signed source symmetry alone is insufficient. Every supplied raw action
    is expanded, independently replayed, and its ENTIRE successor inventory
    transported. Alias multiplicity and group composition are checked before
    one representative per orbit can be used by PUCT.
    """
    from .expressions import encode_dag,native_expression_cost
    from .certificate import certify
    actions=branch.matched_actions
    if len(actions)>maximum_actions:raise OverflowError('complete quotient transition audit exceeds capacity')
    identity=SignedPermutation(quotient.problem._context.labels,quotient.problem._context.labels)
    parent=json_key(_inventory(branch,identity))
    stabilizer=[g for g in quotient.elements if json_key(_inventory(branch,g))==parent]
    children=[];targets={};origin=encode_dag(branch.source,branch.context)
    for i,action in enumerate(actions):
        check();child=branch.expand_bounded(action,check)
        _,replayed=certify(origin,origin,branch.context,child.actions,encode_dag(child.current,branch.context),
                guard_definitions=branch.guard_definitions,equality_profile=branch.equality_profile,return_state=True)
        if branch.equality_profile=='signed-congruence-v1' and set(replayed['equalities'])!=set(child._equalities):
            raise ValueError('signed inventory differs from independent complete prefix replay')
        children.append(child);targets.setdefault(json_key(_inventory(child,identity)),[]).append(i)
    from .orbit_event import RAW_METRIC,EVENT_METRIC
    metric=quotient.native_metric_profile;metric_preserved=True
    permutations=[]
    for g in stabilizer:
        check();mapping=[None]*len(actions);used={}
        for i,child in enumerate(children):
            image=_inventory(child,g)
            if native_expression_cost(image['current'])!=native_expression_cost(child.current):
                metric_preserved=False
                if metric==RAW_METRIC:raise ValueError('symmetry does not preserve current Native quality metric')
            key=json_key(image);ordinal=used.get(key,0);used[key]=ordinal+1
            if key not in targets or ordinal>=len(targets[key]):
                raise ValueError('complete symmetry transition inventory does not commute')
            mapping[i]=targets[key][ordinal]
        if sorted(mapping)!=list(range(len(actions))):raise ValueError('symmetry action transport is not bijective')
        permutations.append(mapping)
    element_index={g:i for i,g in enumerate(stabilizer)}
    for gi,g in enumerate(stabilizer):
        for hi,h in enumerate(stabilizer):
            check();composite=element_index[g.compose(h)]
            if [permutations[gi][j] for j in permutations[hi]]!=permutations[composite]:
                raise ValueError('symmetry action aliases fail group composition')
    unseen=set(range(len(actions)));orbits=[]
    while unseen:
        i=min(unseen);orbit=sorted({p[i] for p in permutations});unseen.difference_update(orbit);orbits.append(orbit)
    result=dict(schema='spinor-egraph-verified-action-quotient-v1',
        problem_sha256=quotient.problem.sha256,raw_action_sha256=[a.sha256 for a in actions],
        full_group_order=len(quotient.elements),stabilizer_order=len(stabilizer),
        stabilizer_elements=[dict(images=list(g.images),phase=g.phase) for g in stabilizer],
        action_permutations=permutations,orbits=orbits,
        complete_raw_domain_preserved=True,successor_inventory_commutes=True,
        native_metric_preserved=True,independent_successor_replay=True,
        statistics_admitted=True,statistics_scope='rewrite-kernel-only',native_tool_statistics_admitted=False,
        equality_profile=branch.equality_profile,
        scope='verified rewrite-kernel node-stabilizer action orbits; Native covariance not certified; no cross-depth/state transposition sharing')
    if metric==EVENT_METRIC:
        costs=[native_expression_cost(child.current) for child in children]
        vectors=[sorted(costs[i] for i in orbit) for orbit in orbits]
        for permutation in permutations:
            for orbit,vector in zip(orbits,vectors):
                if sorted(costs[permutation[i]] for i in orbit)!=vector:
                    raise ValueError('complete successor orbit cost vector does not commute')
        result.update(schema='spinor-egraph-verified-action-quotient-v2',native_metric_preserved=metric_preserved,
            native_metric_profile=EVENT_METRIC,raw_successor_C=costs,orbit_successor_C_vectors=vectors,
            complete_orbit_event_required=True,statistics_scope='rewrite-only; requires full canonical-history orbit frontier event',
            scope='complete action and alias group transport; raw C may vary; no Native statistics without explicit full orbit event evaluator')
    return result


class QuotientPolicy:
    """Real GNN over every raw action, followed by certified orbit pooling."""
    def __init__(self,provider):self.provider=provider;self.last_binding=None
    @property
    def calls(self):return self.provider.calls
    @property
    def timeout(self):return self.provider.timeout
    @timeout.setter
    def timeout(self,value):self.provider.timeout=value
    def predict(self,branch,actions):
        from types import SimpleNamespace
        raw=getattr(branch,'raw_matched_actions',actions)
        view=SimpleNamespace(**dict(branch.__dict__,matched_actions=raw,
            equality_profile=getattr(branch,'equality_profile','ordinary-v1')))
        priors=self.provider.predict(view,raw)
        binding=getattr(branch,'quotient_binding',None)
        if binding and binding.get('statistics_admitted'):
            symmetrized=symmetrize_priors(priors,binding['action_permutations'])
            indices=[orbit[0] for orbit in binding['orbits']]
            if tuple(raw[i] for i in indices)!=tuple(actions):raise ValueError('quotient representative ordering differs')
            result=[sum(symmetrized[i] for i in orbit) for orbit in binding['orbits']]
        else:result=priors
        self.last_binding=dict(base=getattr(self.provider,'last_binding',None),quotient=binding,
            complete_raw_action_count=len(raw),quotient_action_count=len(actions),
            full_raw_gnn_inference=True,value=0)
        return result
    def accounting(self):return self.provider.accounting()
    def close(self):return self.provider.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
