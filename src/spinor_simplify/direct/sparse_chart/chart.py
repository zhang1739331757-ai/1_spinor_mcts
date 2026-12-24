"""Sparse exact coordinate transforms derived from the current input alone."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from functools import lru_cache
import math
import time

from flint import fmpz_mpoly_ctx
from spinor_simplify.core.dag import measure_laurent
from spinor_simplify.preprocess.infinity_elimination import (
    pull_back_chart_guards, _encoded_record, _difference_dag, validate_infinity_map)
from spinor_mcts.evaluation.loop_chart_inverse import degrees_and_weights, inverse_infinity
from spinor_mcts.evaluation.loop_minor_map import build_map
from spinor_mcts.evaluation.loop_minor_square_lift import involution, restore
from spinor_mcts.dataio.cut_algebra import from_sympy


class Capacity(RuntimeError):
    pass


def _check(end):
    if time.monotonic() > end:
        raise TimeoutError("chart time budget")


def frames(part, end=float("inf")):
    """Rank frames by an upper bound on bracket support after Cramer substitution.

    A 2r-minor expands as the sum over its bipartitions into independent
    r-minors of the signed row matrix. Infinity and zero kill parts of this sum.
    A two-spinor bracket in a solved frame is a linear combination of free
    brackets with signed 2r-minor ratios as coefficients (complementary minors).
    """
    import numpy as np
    labels=part.record["labels"]
    n=len(labels)
    if n > 12:
        raise Capacity("too many labels for symbolic chart selection")
    signed=np.array(part.record["relations"],dtype=float)
    r=len(signed)
    q=n-2*r
    if not (2 <= q <= 6 and 1 <= r <= 4):
        raise Capacity("unsupported row or free dimension")
    references={v-1 for v in part.record.get("references",())}
    signs = [i for i in range(n) if i not in references]
    basis=list(combinations(range(n),r))
    independent=[set(x) for x,d in zip(basis,np.linalg.det(signed.T[basis])) if abs(d)>1e-10]
    # A numerical rank screen here is used for scheduling only. Every chosen
    # pivot is recomputed symbolically and validated against all the rows.
    cols={}
    for left in independent:
        for right in independent:
            if left.isdisjoint(right):
                key=tuple(sorted(left|right))
                if key not in cols:
                    cols[key]=np.zeros((n,n),dtype=np.int16)
                cols[key]+=np.outer([i not in left for i in range(n)],[i not in right for i in range(n)])
    if not cols:
        raise Capacity("no independent pivots")
    pairs=list(combinations(range(n),2))
    loc={x:i for i,x in enumerate(labels)}
    key={x:i for i,x in enumerate(pairs)}
    weights=np.zeros((2,len(pairs)))
    mult=Counter({part.root:1})
    for i in range(len(part.nodes)-1,-1,-1):
        node=part.nodes[i]
        m=mult[i]
        if node["type"]=="bracket":
            pair=tuple(sorted(loc[a] for a in node["labels"]))
            if pair in key: weights[int(node["kind"]=="s"),key[pair]]+=m
        if node["type"]=="power":
            mult[node["base"]]+=abs(node["exponent"])*m*(2 if node["exponent"]<0 else 1)
        for j in node.get("children",()):mult[j]+=m
    weights = np.sqrt(weights)
    gauges=[(a,b) for a in signs for b in signs if a!=b]
    ids=tuple(np.array(gauges).T)
    sizes={k:m[ids] for k,m in cols.items()}
    direct = np.array([[0 if a in pair or b in pair else math.log(2) for pair in pairs] for a,b in gauges])
    alog=direct@weights.T
    results=[]
    for p,det in sizes.items():
        _check(end)
        free=tuple(i for i in range(n) if i not in p)
        minors=list(combinations(free,2))
        costs=np.array([[1 if (x==l or y==l or x==r or y==r) else 2 for x,y in minors] for l,r in minors])
        counts=np.zeros((len(pairs),len(minors),len(gauges)),dtype=np.int16)
        for ip,ij in enumerate(pairs):
            for im,ab in enumerate(minors):
                block=set(p+ab)
                if set(ij).issubset(block):
                    idx=tuple(sorted(block-set(ij)))
                    if idx in sizes: counts[ip,im]=sizes[idx]
        # A free bracket has no residual pivot factors.
        for pair in minors:
            counts[key[pair],minors.index(pair)]=1
        score=np.log(np.maximum(1,(counts.transpose(0,2,1)@costs.T))).transpose(1,2,0)@weights.T
        score += alog[:,None,::-1]
        score += np.log(np.maximum(1,det))[:,None,None]*np.sum(weights,axis=1)*0.3
        score[det==0]=np.inf
        for kind in (0,1):
            idx=int(np.argmin(score[:,:,kind]))
            gi,mi=divmod(idx,len(minors))
            a,b=gauges[gi];t=score[gi,mi,kind]
            if not np.isfinite(t):continue
            u,v=minors[mi]
            rem=[i for i in free if i not in (u,v)]
            c=max((i for i in signs if i not in (a,b)),key=lambda i: sum(weights[1-kind,k] for k,pair in enumerate(pairs) if i in pair))
            spec=dict(direction=("angle" if kind else "square"),infinity=a+1,anchors=[b+1,c+1],pivots=[i+1 for i in p],free=[i+1 for i in [u,v,*rem]])
            results.append((float(t),spec))
    return sorted(results,key=lambda x:x[0])


def _map(working,spec):
    if spec["direction"] not in ("angle","square"):
        raise ValueError("unsupported chart direction")
    mapping,_=build_map(_encoded_record(working),physical_infinity=spec['infinity'],pivot_columns=spec["pivots"])
    perm=[mapping['free_columns'].index(i) for i in spec["free"]]
    if sorted(perm)!=list(range(len(mapping['free_columns']))):
        raise ValueError("invalid permutation")
    mapping["free_columns"]=spec["free"]
    mapping["coefficient_matrix"]=[[row[i] for i in perm] for row in mapping["coefficient_matrix"]]
    mapping["schema"]="source-only-minor-chart-map-v2"
    mapping.pop("pivot_selection",None)
    validate_infinity_map(working,spec,mapping)
    return mapping


def engine(working, spec, mapping, end, cap=2_500_000, trace=None):
    """Integer polynomial arithmetic with exact factor cancellation."""
    from flint import fmpz_mpoly
    from spinor_mcts.evaluation.loop_minor_factored import Factored
    nl=len(working.record['labels'])
    nf=len(mapping['free_columns'])
    fixed={spec['infinity']:0,spec['anchors'][0]:0,spec['anchors'][1]:1}
    variables=[i for i in range(nl) if i+1 not in fixed]+[nl+k*nf+i for k in (0,1) for i in range(2,nf)]
    ring=fmpz_mpoly_ctx.get(tuple('x'+str(i) for i in variables))
    gens=dict(zip(variables, ring.gens()))
    peaks=[0]
    def safe(poly):
        _check(end)
        if len(poly)>cap:
            raise Capacity(f"intermediate length {len(poly)}")
        peaks[0]=max(peaks[0],len(poly))
        return poly

    class Q(Factored):
        factors={}
        context=ring
        maximum_terms=cap
        def __init__(self,n,d=1):
            if isinstance(n,fmpz_mpoly):
                safe(n)
                scalar,fac=n.factor()
                powers={}
                for x,y in fac:
                    k=str(x)
                    Q.factors[k]=x
                    powers[k]=int(y)
                self.scalar=Fraction(int(scalar))
                self.powers=powers
                if d!=1: raise ValueError("invalid coefficient")
            else:
                super().__init__(n,d)
        @classmethod
        def poly(cls,n,denom,common):
            if not n:
                return cls(0)
            if len(n)>64:
                # Premature factoring of a high-degree intermediate may be
                # much more costly than divisibility by its existing poles.
                for k,exp in sorted(common.items(),key=lambda x:len(cls.factors[x[0]])):
                    if exp>=0:continue
                    fac=cls.factors[k]
                    if len(fac)>len(n):continue
                    while common[k]<0:
                        quot,remainder=divmod(n,fac)
                        if remainder:break
                        n=quot
                        common[k]+=1
                        _check(end)
            if len(n)>192:
                unit,primitive=n.primitive()
                k=len(cls.factors)
                cls.factors[k]=primitive
                return cls.build(Fraction(int(unit),denom),{**common,k:1})
            return cls.build(Fraction(1,denom),common)*cls(n)

        @classmethod
        def sum_many(cls,values):
            vals=[v for v in values if v.scalar]
            if not vals:return cls(0)
            if len(vals)==1:return vals[0]
            _check(end)
            if len(vals)>10:
                groups={}
                for v in vals:
                    signature=frozenset((k,e) for k,e in v.powers.items() if e<0)
                    groups.setdefault(signature,[]).append(v)
                if len(groups)>1 and any(len(g)>1 for g in groups.values()):
                    return cls.poles([cls._sum(g) for g in groups.values()])
            return cls._sum(vals)
        @classmethod
        def poles(cls,values):
            live=[v for v in values if v.scalar]
            while len(live)>3:
                poles={}
                for i,v in enumerate(live):
                    for k,e in v.powers.items():
                        if e<0 and len(cls.factors[k])>=2:
                            poles.setdefault(k,[]).append(i)
                options=[]
                for k,subset in poles.items():
                    if 2<=len(subset)<=max(4,len(live)//2):
                        scores=[]
                        for i in subset:
                            v=live[i]
                            scores.append(sum(math.log(len(cls.factors[j]))*max(0,p-min(live[l].powers.get(j,0) for l in subset)) for j,p in v.powers.items() if p>0))
                        options.append((max(scores)+.65*len(subset)-2*math.log(len(cls.factors[k])),subset))
                if not options:break
                _,subset=min(options)
                value=cls._sum([live[i] for i in subset])
                live=[x for i,x in enumerate(live) if i not in subset]
                if value.scalar:live.append(value)
            return cls._sum(live)
        @classmethod
        def _sum(cls,values):
            vals=[v for v in values if v.scalar]
            if not vals:return cls(0)
            if len(vals)==1:return vals[0]
            denom=math.lcm(*(v.scalar.denominator for v in vals))
            keys=set().union(*(v.powers for v in vals))
            common={k:min(v.powers.get(k,0) for v in vals) for k in keys}
            terms=[(int(v.scalar*denom),{k:v.powers.get(k,0)-d for k,d in common.items() if v.powers.get(k,0)!=d}) for v in vals]
            def product(coeff,factors):
                out=ring.constant(coeff)
                for k,e in sorted(factors.items(),key=lambda p:-len(cls.factors[p[0]])):
                    v=cls.factors[k]
                    if len(out)*len(v)>max(120_000_000,cap*40):
                        raise Capacity("Cartesian product")
                    out=safe(out*(v**e))
                return out
            def eval_sum(rows):
                if not rows:return ring.constant(0)
                if len(rows)>=3:
                    count=Counter(k for _,p in rows for k in p)
                    k=max(count,key=lambda k:(count[k]-1)*len(cls.factors[k]),default=None)
                    if k is not None and count[k]>1:
                        groups=[[],[]]
                        for scalar,p in rows:
                            idx=int(k in p)
                            if idx:
                                p[k]-=1
                                if not p[k]:del p[k]
                            groups[idx].append((scalar,p))
                        left=eval_sum(groups[1])
                        left=safe(left*cls.factors[k]) if left else left
                        return safe(left+eval_sum(groups[0]))
                value=ring.constant(0)
                for coeff,power in rows:value=safe(value+product(coeff,power))
                return value
            return cls.poly(eval_sum(terms),denom,common)
        def __add__(self,v):return type(self).sum_many([self,type(self).coerce(v)])
        __radd__=__add__

    Q.variables=variables
    Q.peaks=peaks
    labels=working.record['labels']
    infinity=spec['infinity']-1
    zs=[Q(gens[i]) if i in gens else Q(fixed[i+1]) for i in range(nl)]
    def decode(q):
        k=q['type']
        if k=='integer':return Q(int(q['value']))
        if k=='rational':return Q(int(q['numerator']),int(q['denominator']))
        if k=='z':return zs[q['index']-1]
        if k=='power':return decode(q['base'])**q['exponent']
        if k=='add':return Q.sum_many([decode(c) for c in q['children']])
        if k=='multiply':return math.prod(map(decode,q['children']),start=Q(1))
        raise ValueError(k)
    c=[[decode(q) for q in row] for row in mapping['coefficient_matrix']]
    if not decode(mapping['pivot_determinant']).scalar:raise ValueError("degenerate chart")
    u=[Q(1),Q(0)]+[Q(gens[nl+i]) for i in range(2,nf)]
    v=[Q(0),Q(1)]+[Q(gens[nl+nf+i]) for i in range(2,nf)]
    def dot(left,right):return Q.sum_many([a*b for a,b in zip(left,right)])
    left=[dot(row,u) for row in c];right=[dot(row,v) for row in c]
    @lru_cache(maxsize=256)
    def bracket(k,i,j):
        if i==j:return Q(0)
        if k=="a": return Q(-1) if i==infinity else Q(1) if j==infinity else zs[j]-zs[i]
        return left[i]*right[j]-left[j]*right[i]
    def evaluate(dag):
        vals=[]
        for i,node in enumerate(dag.nodes):
            if i%64==0:_check(end)
            ty=node['type']
            if ty=='rational':
                ans=Q(int(node['numerator']),int(node['denominator']))
            elif ty=='bracket':ans=bracket(node['kind'],*(labels.index(k) for k in node['labels']))
            elif ty=='power':ans=vals[node['base']]**node['exponent']
            elif ty=='multiply':ans=math.prod((vals[k] for k in node['children']),start=Q(1))
            elif ty=='add':
                ans=Q.sum_many([vals[k] for k in node['children']])
                if trace and (i%10==0 or i>dag.root-3):trace(i,peaks[0],[(len(Q.factors[k]),e) for k,e in ans.powers.items()])
            else:raise ValueError("parameter-free block expected")
            vals.append(ans)
        return vals[dag.root]
    Q.bracket=staticmethod(bracket)
    return evaluate, Q


def lift(working,spec,mapping,Q,val,stop):
    """Solve for coordinate factors using the bracket images of this frame.

    Factors lacking a native single-bracket representative are reconstructed
    by the exact inverse frame. The forward proof is performed separately.
    """
    import sympy as sp
    from spinor_mcts.dataio.cut_structure import normalize
    labels=working.record['labels'];n=len(labels)
    deg,w=degrees_and_weights(working.record)
    free=[j-1 for j in mapping['free_columns']]
    anchor=[j-1 for j in (spec['infinity'],*spec['anchors'])]
    frame=inverse_infinity(labels,free,anchor,deg,w)
    h=frame['homogeneous_scales']
    scale=h[free[0]]*h[free[1]]*frame['square_basis']
    coords=[frame['coordinates'][j] for j in Q.variables]
    # The intermediate coefficient keys contain no physical information.
    # Split the surviving factors with exact multiplication checks.
    y=Q(val.scalar)
    for k,e in val.powers.items():
        _check(stop)
        po=Q.factors[k]
        if len(po)>80_000: raise Capacity("large residual")
        y=y*Q(po)**e
    known={str(g):c for g,c in zip(Q.context.gens(),coords)}
    images=[]
    for i,j in combinations(range(n),2):
        for kind in ('a','s'):
            b=Q.bracket(kind,i,j)
            if not b.scalar:continue
            key=(kind,labels[i],labels[j])
            symbol=frame['atoms'].setdefault(key,sp.Symbol(f"{kind}_{i}_{j}"))
            back=symbol*(frame['D']*frame['K']/(h[i]*h[j]) if kind=='a' else h[i]*h[j]/scale)
            images.append((b,back))
    changed=True
    while changed:
        changed=False
        for b,back in images:
            un=[k for k in b.powers if k not in known]
            if len(un)!=1 or abs(b.powers[un[0]])!=1:continue
            k=un[0]
            ratio=back/(sp.Rational(b.scalar)*sp.prod(known[j]**e for j,e in b.powers.items() if j!=k))
            known[k]=ratio**b.powers[k]
            changed=True
    out=frame['prefactor']*sp.Rational(y.scalar)
    for k,e in y.powers.items():
        if k not in known:
            _check(stop)
            po=Q.factors[k]
            if len(po)>10_000:raise Capacity("inverse support")
            # Every normalized coordinate in an infinity frame is Laurent.
            val=sp.Add(*(sp.Integer(int(c))*sp.prod(t**int(a) for a,t in zip(p,coords) if a) for p,c in po.terms()))
            known[k]=sp.factor_terms(val)
        out*=known[k]**e
    result=normalize(from_sympy(working,out,frame['atoms'],maximum_nodes=100_000))
    if degrees_and_weights(result.record)!=(deg,w):
        raise ValueError("inverse homogeneity")
    return result


def _receipt(part,working,spec,mapping):
    deg,wt=degrees_and_weights(working.record)
    return dict(prepared=part.digest,chart_body=working.digest,spec=spec,map=mapping,
                gauge=[dict(index=j,value=v) for j,v in zip(spec["anchors"],(0,1))],
                degrees=list(deg),weights=wt,zero=True)


def _oriented(part,spec):
    return involution(part)[0] if spec['direction']=="square" else part


def _prove(part,candidate,spec,stop,cap):
    # Rebuild from both input and candidate and evaluate their difference.
    # This rejects a mis-translated inverse, even if it is homogeneous.
    d=_difference_dag(part,candidate)
    orient=_oriented(d,spec)
    mapping=_map(orient,spec)
    fn,Q=engine(orient,spec,mapping,stop,cap)
    result=fn(orient)
    if result.scalar:raise ValueError("forward chart difference is nonzero")
    guards=pull_back_chart_guards(d,_receipt(d,orient,spec,mapping))
    return guards,Q.peaks[0]


def verify(part,end,proof,*,seconds=240):
    if (proof.get('schema')!="source-minor-sparse-r7" or proof.get("source")!=part.digest
        or proof.get("endpoint")!=end.digest or not isinstance(proof.get("cap"),int) or not 1<=proof['cap']<=16_000_000):
        raise ValueError("invalid chart proof binding")
    guards,_=_prove(part,end,proof["spec"],time.monotonic()+seconds,proof["cap"])
    if [g.digest for g in guards]!=proof['guards']:
        raise ValueError("guard change")
    return guards


def _trial(part,spec,stop,cap):
    working=_oriented(part,spec)
    mapping=_map(working,spec)
    fn,Q=engine(working,spec,mapping,stop,cap)
    val=fn(working)
    if not val.scalar:raise ValueError("zero residual requires parameter zero proof")
    candidate=lift(working,spec,mapping,Q,val,stop)
    if spec['direction']=="square":candidate=restore(candidate)
    n=len(measure_laurent(candidate,deadline=stop,cap=100_000,work_cap=6_000_000))
    # Verify the full candidate by exact substitution before release.
    guards,peak=_prove(part,candidate,spec,stop,cap)
    proof=dict(schema="source-minor-sparse-r7",source=part.digest,endpoint=candidate.digest,spec=spec,cap=cap,
               guards=[g.digest for g in guards],terms=n,peak=max(peak,Q.peaks[0]))
    return candidate,proof


def reduce(part,*,seconds=90,cap=5_000_000,attempts=4,diagnostic=None):
    """Attempt a supported pure current block. Return unchanged on failure."""
    if any(n["type"]=="parameter" for n in part.nodes):
        raise ValueError("a pure current coefficient is required")
    if not 1<=cap<=16_000_000:
        raise ValueError("invalid chart cap")
    stop=time.monotonic()+seconds
    try:
        ranked=frames(part,stop)
        initial=len(measure_laurent(part,deadline=stop,cap=140_000,work_cap=20_000_000))
    except (Capacity,TimeoutError,ValueError,RuntimeError,RecursionError):
        return part,None
    for _,spec in ranked[:attempts]:
        if time.monotonic()>=stop:break
        try:
            cand,receipt=_trial(part,spec,stop,cap)
            if receipt["terms"]<initial:
                return cand,receipt
        except (AssertionError,ValueError,ZeroDivisionError,RuntimeError,TimeoutError,OverflowError,RecursionError) as err:
            if diagnostic:diagnostic(str(err))
    return part,None


def _test_zero(part,spec,stop,cap):
    working=_oriented(part,spec)
    mapping=_map(working,spec)
    evaluate,Q=engine(working,spec,mapping,stop,cap)
    value=evaluate(working)
    if value.scalar:
        return None,None
    gates=pull_back_chart_guards(part,_receipt(part,working,spec,mapping))
    return dict(schema="source-minor-zero-r7",source=part.digest,spec=spec,cap=cap,
                guards=[g.digest for g in gates],peak=Q.peaks[0]),gates


def zero(part,*,seconds=90,cap=5_000_000,attempts=4,preferred=None,diagnostic=None):
    """Prove vanishing of a parameter-free coefficient. None means unresolved."""
    if any(n["type"]=="parameter" for n in part.nodes):
        raise ValueError("a pure current coefficient is required")
    if not 1<=cap<=16_000_000:
        raise ValueError("invalid chart cap")
    stop=time.monotonic()+seconds
    try:
        ranked=[spec for _,spec in frames(part,stop)]
    except (RuntimeError,TimeoutError,ValueError):
        return None
    if preferred:
        ranked=[preferred]+[s for s in ranked if s!=preferred]
    for spec in ranked[:attempts]:
        if time.monotonic()>=stop:break
        try:
            proof,_=_test_zero(part,spec,stop,cap)
            return proof
        except (AssertionError,ValueError,ZeroDivisionError,RuntimeError,TimeoutError,OverflowError,RecursionError) as err:
            if diagnostic:diagnostic(str(err))
    return None


def verify_zero(part,proof,*,seconds=240):
    if (proof.get('schema')!="source-minor-zero-r7" or proof.get("source")!=part.digest
        or type(proof.get("cap"))!=int or not 1<=proof['cap']<=16_000_000):
        raise ValueError("invalid zero proof binding")
    test,guards=_test_zero(part,proof["spec"],time.monotonic()+seconds,proof["cap"])
    if test is None or test['guards']!=proof['guards']:
        raise ValueError("unverified zero")
    return guards

