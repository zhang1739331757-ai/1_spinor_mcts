"""Project a complete coefficient by deferring unlike denominators.

The sparse lift uses only native bracket images from the current input
constraints, via exact Euclidean divisions and exact rational recombination.
"""
from __future__ import annotations

import math
from collections import Counter
import time

from spinor_simplify.core.dag import measure_laurent, normalize
from . import chart as z
from . import dictionary as native


def frontier(work,Q,stop):
    """Expand only to a sum of products of exact coordinate factors."""
    from fractions import Fraction
    labels=work.record["labels"]
    rows=work.nodes
    count=Counter()
    for node in rows:
        count.update(node.get("children",[node['base']] if node['type']=='power' else []))
    count[work.root]+=1
    live={}
    def collect(seq):
        groups=Counter()
        for v in seq:
            key=tuple(sorted(v.powers.items(),key=lambda x:str(x[0])))
            groups[key]+=v.scalar
            if len(groups)>180000:raise z.Capacity("expanded frontier")
        return [Q.build(c,dict(key)) for key,c in groups.items() if c]
    for i,node in enumerate(rows):
        if not i%64:z._check(stop)
        ty=node["type"]
        ch=node.get("children",[node["base"]] if ty=="power" else [])
        if ty=="rational":terms=[Q(Fraction(int(node["numerator"]),int(node["denominator"])))]
        elif ty=="bracket":terms=[Q.bracket(node["kind"],*(labels.index(k) for k in node["labels"]))]
        elif ty=="multiply":
            terms=[Q(1)]
            for j in sorted(ch,key=lambda x:len(live[x])):
                if len(terms)*len(live[j])>500000:raise z.Capacity("product frontier")
                terms=collect(a*b for a in terms for b in live[j])
        elif ty=="power":terms=[Q.sum_many(live[ch[0]])**node["exponent"]]
        elif ty=="add": terms=collect(t for j in ch for t in live[j])
        else:raise ValueError("unsupported term")
        for j in ch:
            count[j]-=1
            if not count[j]:del live[j]
        live[i]=terms
    Q.poles=classmethod(lambda cls,values:cls._sum(values))
    return Q.sum_many(live[work.root])


def _divide(po,atoms,stop,leaf=8):
    """Expand a multivariate polynomial in its actual bracket divisors."""
    candidates=[(k,v) for k,v in sorted(atoms.items()) if len(v)>1]
    def visit(f):
        z._check(stop)
        if not len(f):return []
        if len(f)<=leaf:
            return [((),f)]
        loss=len(f);best=None
        for k,b in candidates:
            q,r=divmod(f,b)
            score=len(q)+len(r)
            if score<loss:
                loss=score;best=k,q,r
        if not best:
            return [((),f)]
        k,q,r=best
        if q*atoms[k]+r!=f:raise ArithmeticError("inexact division")
        return [((k,)+keys,x) for keys,x in visit(q)]+visit(r)
    return visit(po)



def lift(working,spec,mapping,Q,val,stop,diagnostic=None):
    """Translate the factored result via exact divisions by frame atoms."""
    import sympy as sp
    from spinor_mcts.dataio.cut_algebra import from_sympy
    frame,known,coords=native._dictionary(working,spec,mapping,Q)
    atoms={k:Q.factors[k] for k in known if 2<=len(Q.factors[k])<=15}
    reduced=Q(val.scalar)
    for k,e in val.powers.items():
        z._check(stop)
        po=Q.factors[k]
        if len(po)>800_000:raise z.Capacity("dense residue")
        reduced=reduced*Q(po)**e
    value=frame['prefactor']*sp.Rational(reduced.scalar)
    for k,e in reduced.powers.items():
        if k not in known:
            po=Q.factors[k]
            if e<0 and len(po)>512:raise z.Capacity('dense pole')
            cells=_divide(po,atoms,stop) if e>0 else [((),po)]
            if diagnostic:diagnostic(dict(coordinate=len(po),cells=len(cells),terms=sum(len(q)for keys,q in cells)))
            if sum(len(q)for keys,q in cells)>15_000:raise z.Capacity("cost of the native image")
            translated=[]
            for keys,q in cells:
                z._check(stop)
                pieces=native._cover(q,atoms,stop,degree=1) if e>0 and 1<len(q)<=680 else [((),p,c) for p,c in native._table(q).items()]
                group=sp.Add(*(sp.Rational(c)*sp.prod(known[key]for key in ks)*
                               sp.prod(t**a for a,t in zip(p,coords) if a) for ks,p,c in pieces))
                translated.append(group*sp.prod(known[key]for key in keys))
            known[k]=sp.Add(*translated)
        value*=known[k]**e
    candidate=normalize(from_sympy(working,value,frame['atoms'],maximum_nodes=100_000))
    if z.degrees_and_weights(candidate.record)!=z.degrees_and_weights(working.record):raise ValueError("homogeneity")
    return candidate


def _same(part,candidate,spec,stop,cap,session=None):
    """Check the actual homogeneous difference on a nonsingular open chart."""
    difference=z._difference_dag(part,candidate)
    orient=z._oriented(difference,spec)
    mapping=z._map(orient,spec)
    if session is None:
        _,Q=z.engine(orient,spec,mapping,stop,cap)
        left=frontier(z._oriented(part,spec),Q,stop)
    else:
        Q,left=session
    right=frontier(z._oriented(candidate,spec),Q,stop)
    if Q._sum([left,-right]).scalar:
        raise ValueError("the independently transformed difference is not zero")
    gates=z.pull_back_chart_guards(difference,z._receipt(difference,orient,spec,mapping))
    return gates,Q.peaks[0]


def verify(part,end,proof,*,seconds=240):
    if (proof.get('schema')!='source-sparse-euclidean-r7' or proof.get("source")!=part.digest
        or proof.get("endpoint")!=end.digest or type(proof.get("cap"))!=int or not 1<=proof['cap']<=16_000_000):
        raise ValueError("invalid shift proof binding")
    gates,_=_same(part,end,proof["spec"],time.monotonic()+seconds,proof["cap"])
    if [g.digest for g in gates]!=proof["guards"]:
        raise ValueError("chart conditions changed")
    return gates


def reduce(part,*,seconds=150,cap=13_000_000,attempts=2,diagnostic=None):
    if any(n["type"]=="parameter" for n in part.nodes):
        raise ValueError("expected an authenticated constant block")
    if type(cap)!=int or not 1<=cap<=16_000_000 or type(attempts)!=int or not 1<=attempts<=24:
        raise ValueError("invalid preflight limits")
    stop=time.monotonic()+seconds
    try:
        ranked=z.frames(part,stop)
        initial=len(measure_laurent(part,deadline=stop,cap=180_000,work_cap=36_000_000))
    except (RuntimeError,ValueError,TimeoutError,RecursionError):
        return part,None
    for _,spec in ranked[:attempts]:
        if time.monotonic()>=stop:break
        try:
            working=z._oriented(part,spec)
            mapping=z._map(working,spec)
            _,Q=z.engine(working,spec,mapping,stop,cap)
            val=frontier(working,Q,stop)
            if not val.scalar:continue
            candidate=lift(working,spec,mapping,Q,val,stop,diagnostic)
            if spec["direction"]=="square":candidate=z.restore(candidate)
            n=len(measure_laurent(candidate,deadline=stop,cap=100_000,work_cap=6_000_000))
            if n>=initial:continue
            guards,peak=_same(part,candidate,spec,stop,cap,session=(Q,val))
            proof=dict(schema="source-sparse-euclidean-r7",source=part.digest,endpoint=candidate.digest,spec=spec,
                       cap=cap,guards=[g.digest for g in guards],terms=n,peak=peak)
            return candidate,proof
        except (ValueError,RuntimeError,TimeoutError,ArithmeticError,AssertionError,RecursionError) as err:
            if diagnostic:diagnostic(str(err))
    return part,None

