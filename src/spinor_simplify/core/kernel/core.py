"""Small experimental adapters around the frozen, unchanged Native kernels."""
from spinor_simplify.core.kernel import bootstrap
from spinor_simplify.core.kernel.bootstrap import ROOT
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import hashlib, json, math, signal, time
from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import normalize
from spinor_mcts.rewrite.constrained import actions as native_actions, apply as native_apply
from spinor_mcts.rewrite.atomic_signed import decode_native

PROFILE={'schema':'demo-warm-native-closure-chart-v1','closure_seconds':1.0,
         'closure_steps':32,'closure_candidates':65536,'chart_seconds':2.0,
         'chart_scope':'existing exact five-point chart; n4/n6 use separate public-service checks',
         'objective':'verified strict reduction of whole DAG C; no global minimality claim'}

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n');tmp.replace(p)
def cost(d):return d.stats()['expanded_structure_nodes']
def sparse(d):return d.sparse(d.root,maximum_terms=256,maximum_products=100000)
def term_count(d):
    try:return sparse(d).term_count
    except (ValueError,ExpansionLimit):return None

def fraction_terms(d):
    """Upper bound on expanded fraction summands; inverse sums stay factored."""
    values=[]
    for node in d.nodes:
        kind=node['type']
        if kind=='add':v=sum(values[i] for i in node['children'])
        elif kind=='multiply':v=math.prod(values[i] for i in node['children'])
        elif kind=='power':v=values[node['base']]**node['exponent'] if node['exponent']>0 else 1
        else:v=1
        values.append(min(v,1000000))
    return values[d.root]

def measured_terms(d):
    t=term_count(d);return fraction_terms(d) if t is None else t

_DOMAINS={}
class ActionDomainCapacity(RuntimeError):
    """The declared native domain could not be enumerated within its cap.

    This is coverage-unknown for this state, never a failed algebraic identity.
    """

def _domain_copy(actions):
    # Shallow-copy outer dict + list fields on structural actions (replacement DAG record is immutable).
    return [
        dict(a, occurrence=list(a['occurrence']), positions=list(a['positions']))
        if a.get('kind') == 'structural' else a
        for a in actions
    ]


def _native_canonical(a):
    r = a['native']
    node = a['node']
    if r[0] == 'schouten.isolate':
        at = r[1]; ps = r[2]
        return f'{{"native":["schouten.isolate",["{at[0]}","{at[1]}",{at[2]},{at[3]}],[{ps[0]},{ps[1]}],"{r[3]}","{r[4]}"],"node":{node}}}'
    if r[0] == 'momentum.signed-pair-v1':
        return f'{{"native":["momentum.signed-pair-v1","{r[1]}",{r[2]},"{r[3]}",{r[4]},{r[5]},{r[6]}],"node":{node}}}'
    return canonical(a)


def _domain_record(d, maximum, structural_limit):
    """Complete declared root-Laurent action domain; no silent prefix truncation.

    Factored inputs use all existing admissible local Add groups.  The native
    domain retains its original capacity gate.  Optional structural proposals
    have a separate declared limit and are not an exhaustive algebra domain.
    """
    if type(structural_limit) is not int or not 0<=structural_limit<=64:
        raise ValueError('structural_limit must be an integer in [0, 64]')
    source_digest = d.digest
    cache_key=(source_digest,maximum,structural_limit)
    if cache_key in _DOMAINS:return _DOMAINS[cache_key]
    root_node = d.nodes[d.root]
    factored_num = None
    if root_node.get('type') == 'multiply':
        ch = root_node.get('children', [])
        add_ch = [c for c in ch if d.nodes[c].get('type') == 'add']
        has_inv = any(d.nodes[c].get('type') == 'power' and d.nodes[c].get('exponent', 0) < 0 for c in ch)
        if len(add_ch) == 1 and has_inv:
            try:
                s_num = d.sparse(add_ch[0], maximum_terms=256, maximum_products=100000)
                if s_num.term_count > 1:
                    factored_num = (add_ch[0], s_num)
            except (ValueError, ExpansionLimit):
                factored_num = None
    if factored_num is not None:
        groups = [factored_num]
    else:
        try:groups=[(d.root,sparse(d))]
        except (ValueError,ExpansionLimit):groups=[(i,s) for i,s,_,_ in d.local_groups(maximum_terms=256)]
    result=[]
    for node,s in groups:
        for a in native_actions(s,d.constraints):
            result.append({'node':node,'native':a.record})
            if len(result)>maximum:raise ActionDomainCapacity('complete_demo_action_domain_capacity')
    if not result and len(groups)==1 and groups[0][0]==d.root:
        for node,s,_,_ in d.local_groups(maximum_terms=256):
            if node==d.root:continue
            for a in native_actions(s,d.constraints):
                result.append({'node':node,'native':a.record})
                if len(result)>maximum:raise ActionDomainCapacity('complete_demo_action_domain_capacity')
    result=sorted(result,key=_native_canonical)
    native_count=len(result)
    structural_coverage={'enabled':False,'status':'disabled','action_limit':0,'action_count':0,
                         'complete_algebra_domain':False}
    if structural_limit:
        structural,structural_coverage=structural_catalog(d,structural_limit)
        result.extend(structural)
    # Full native domains may contain hundreds of thousands of actions. Bound
    # retained states, not the legal domain returned for any individual state.
    coverage=dict(schema='joint-action-domain-coverage-v1',source=source_digest,
        maximum_native_actions=maximum,structural_limit=structural_limit,
        native_action_count=native_count,structural_action_count=len(result)-native_count,
        action_count=len(result),native_declared_domain_complete=True,
        structural_catalog=structural_coverage)
    record = (tuple(result), coverage)
    while len(_DOMAINS)>=256:
        del _DOMAINS[next(iter(_DOMAINS))]
    # A deadline may interrupt at any bytecode. A single assignment publishes
    # both complete actions and their coverage, or neither.
    _DOMAINS[cache_key] = record
    return record


def domain(d,maximum=4096,*,structural_limit=0):
    return _domain_copy(_domain_record(d, maximum, structural_limit)[0])


def domain_coverage(d,maximum=4096,*,structural_limit=0):
    from copy import deepcopy
    return deepcopy(_domain_record(d, maximum, structural_limit)[1])


def domain_with_coverage(d,maximum=4096,*,structural_limit=0):
    from copy import deepcopy
    actions, coverage = _domain_record(d, maximum, structural_limit)
    return _domain_copy(actions), deepcopy(coverage)

def structural_catalog(d,limit=0):
    """Explicitly bounded source-derived proposals; not a full algebra domain."""
    from spinor_simplify.core.kernel.structural_actions import catalog
    return catalog(d,limit)

def apply(d,a):
    if 'kind' in a:
        from spinor_simplify.core.kernel.structural_actions import is_structural,apply as structural_apply
        if not is_structural(a):raise ValueError('unknown joint action kind')
        return structural_apply(d,a)
    s=d.sparse(a['node'],maximum_terms=256,maximum_products=100000)
    child=native_apply(s,decode_native(a['native']),d.constraints)
    result=normalize(d.replace_sparse(a['node'],child))
    if 'encoding_endpoint' in a:
        endpoint=CutDAG(a['encoding_endpoint'])
        if structural_key(result)!=structural_key(endpoint):raise ValueError('invalid exact serialization transport')
        result=endpoint
    return result

def structural_key(d):
    from spinor_egraph_mcts.expressions import decode_dag
    try:
        expression=('exact-laurent-ring',sparse(d).canonical_bytes)
    except (ValueError,ExpansionLimit):expression=decode_dag(d.record)[0]
    return (tuple(d.record['labels']),tuple(tuple(Fraction(x) for x in row) for row in d.record['relations']),
            tuple(d.record.get('references',[])),expression)

def inverse(d,parent,maximum=4096):
    expected=structural_key(parent)
    for a in domain(d,maximum):
        child=apply(d,a)
        if child.digest==parent.digest:return a
        if structural_key(child)==expected:
            return dict(a,encoding_endpoint=parent.record)
    return None

def poles(d):
    # Retain original and every intermediate source DAG, including canceled poles.
    return [n for n in d.nodes if n['type']=='power' and n['exponent']<0]

def independent_step(source,action,endpoint):
    """Rebuild exact sparse replacement with independent exponent arithmetic.

    The Schouten generator is also checked as a formal determinant identity by
    the separate e-graph certificate kernel. No candidate search is called here.
    """
    if 'kind' in action:
        from spinor_simplify.core.kernel.structural_actions import is_structural,independent_step as structural_check
        if not is_structural(action):raise ValueError('unknown joint action kind')
        return structural_check(source,action,endpoint)
    from collections import defaultdict
    from spinor_egraph_mcts.certificate import _schouten
    from spinor_mcts.core.algebra import Bracket
    s=source.sparse(action['node'],maximum_terms=256,maximum_products=100000)
    r=action['native'];lookup={t.term_id.hex():t for t in s.terms}
    if r[0]=='schouten.isolate':
        _,atom,params,tid,scope=r
        if scope!='term':raise ValueError('term-scoped witness required')
        _,kind,i,j=atom;c,d=params;_schouten(i,j,c,d)
        pivot=(kind,min(c,d),max(c,d));pivot_sign=1 if c<d else -1
        replacements=[(pivot_sign,[(kind,i,c),(kind,j,d)]),(-pivot_sign,[(kind,i,d),(kind,j,c)])]
        decrement=[(kind,i,j)];denominator=[pivot]
    elif r[0]=='momentum.signed-pair-v1':
        _,bound,idx,tid,left,middle,right=r
        if bound!=source.constraints.digest:raise ValueError('foreign relation')
        row=source.constraints.relations[idx];cm=row[middle-1]
        replacements=[(-Fraction(q,cm),[('a',left,p),('s',p,right)]) for p,q in enumerate(row,1) if p!=middle and q]
        decrement=[('a',left,middle),('s',middle,right)];denominator=[]
    else:raise ValueError('unregistered independent generator')
    t=lookup[tid];base={(a.kind,a.i,a.j):p for a,p in t.powers};q=t.coefficient
    for kind,i,j in decrement:
        if i>j:q=-q;i,j=j,i
        key=(kind,i,j);base[key]=base.get(key,0)-1
    for key in denominator:base[key]=base.get(key,0)-1
    terms=defaultdict(Fraction)
    for old in s.terms:
        if old.term_id.hex()!=tid:terms[tuple((a.kind,a.i,a.j,p) for a,p in old.powers)]+=old.coefficient
    for factor,pairs in replacements:
        powers=dict(base);coefficient=q*factor
        for kind,i,j in pairs:
            if i==j:coefficient=0;break
            if i>j:coefficient=-coefficient;i,j=j,i
            key=(kind,i,j);powers[key]=powers.get(key,0)+1
        key=tuple((*a,p) for a,p in sorted(powers.items()) if p)
        terms[key]+=coefficient
    from spinor_mcts.core.ir import LaurentMonomial,SparseExpression
    rebuilt=SparseExpression(tuple(LaurentMonomial.from_mapping(v,{Bracket(k,i,j):p for k,i,j,p in key}) for key,v in terms.items() if v),context=s.context)
    expected=normalize(source.replace_sparse(action['node'],rebuilt))
    if expected.digest!=endpoint.digest and structural_key(expected)!=structural_key(endpoint):raise ValueError('independent exact step mismatch')
    return {'accepted':True,'source':source.digest,'endpoint':endpoint.digest,'generator':r[0],
            'checker':'formal determinant identity plus independent exact exponent arithmetic',
            'serialization_or_free_ring_transport':expected.digest!=endpoint.digest,
            'scope':'intersection of original and all intermediate nonzero denominator domains'}

def probe(d):
    """Warm lower-level Native experiment; retains full completion semantics."""
    from spinor_mcts.evaluation.generic_closure import execute,replay
    from spinor_mcts.core.ir import KinematicContext,SparseExpression
    from spinor_mcts.search.experimental.spinor_chart import normalize_spinor_chart,verify_chart_certificate,ChartLimits
    started=time.monotonic();original=d;events=[];complete=True
    closed,proof=execute(d,seconds=PROFILE['closure_seconds'],maximum_steps=PROFILE['closure_steps'],maximum_candidates=PROFILE['closure_candidates'])
    replay(d,proof);events.append({'method':'closure','proof':proof});complete &= proof['status']=='completed'
    if cost(closed)<cost(d):d=closed
    chart_status='not_applicable'
    if len(d.labels)==5:
        try:
            local=sparse(d);tree=SparseExpression(local.terms,context=KinematicContext(5,total_momentum_zero=True))
            limits=ChartLimits(max_wall_seconds=PROFILE['chart_seconds'],max_operations=80000000,max_pair_products=20000000)
            result=normalize_spinor_chart(tree,limits=limits);chart_status=result.status
            event={'method':'chart','status':result.status,'reason':result.reason,'work':result.work if hasattr(result,'work') else result.accounting}
            if result.verified:
                verify_chart_certificate(result.certificate,limits=limits)
                candidate=normalize(d.replace_sparse(d.root,SparseExpression(result.candidate.terms,context=d.context)))
                event['certificate']=result.certificate
                if cost(candidate)<cost(d):d=candidate
            elif result.status=='censored':complete=False
            # A mathematically unsupported reconstruction is coverage-unknown.
            elif result.status=='unsupported':complete=False
            events.append(event)
        except (ValueError,ExpansionLimit) as e:complete=False;events.append({'method':'chart','status':'unsupported','reason':str(e)})
    else:complete=False
    return {'schema':'warm-native-tool-observation-v1','profile':PROFILE,'source':original.digest,
            'endpoint':d.record,'source_C':cost(original),'endpoint_C':cost(d),'source_terms':term_count(original),
            'endpoint_terms':term_count(d),'strict_gain':cost(d)<cost(original),
            'complete':bool(complete),'status':'completed' if complete else 'coverage_or_resource_unknown',
            'seconds':time.monotonic()-started,'events':events,'gnn_forwards':0,
            'global_platform_certified':False,'production_equivalent':False}
