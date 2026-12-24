"""Express a transformed homogeneous polynomial in sparse native bracket products.

This supplementary pass uses only factors of the current source's rational
bracket images. Mathematical validity is checked by a separate forward replay
on the difference of the original and the proposed native DAG.
"""
from __future__ import annotations

from collections import Counter
import itertools
from fractions import Fraction
import time

from spinor_simplify.core.dag import measure_laurent, cost, normalize
from . import chart as z


def _dictionary(working,spec,mapping,Q):
    import sympy as sp
    labels=working.record['labels']; n=len(labels)
    deg,w=z.degrees_and_weights(working.record)
    free=[j-1 for j in mapping['free_columns']]
    anchor=[j-1 for j in (spec['infinity'],*spec['anchors'])]
    frame=z.inverse_infinity(labels,free,anchor,deg,w)
    h=frame['homogeneous_scales']
    scale=h[free[0]]*h[free[1]]*frame['square_basis']
    coords=[frame['coordinates'][j] for j in Q.variables]
    known={str(g):c for g,c in zip(Q.context.gens(),coords)}
    images=[]
    for i,j in itertools.combinations(range(n),2):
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
    return frame,known,coords


def _table(poly):
    return {tuple(int(y) for y in powers):int(c) for powers,c in poly.terms()}


def _plus(a,b):
    return tuple(map(int.__add__,a,b))


def _minus(a,b):
    return tuple(map(int.__sub__,a,b))


def _cover(po,atoms,stop,degree=2):
    """Match support shifts of coordinate products to a sparse polynomial.

    Greedy selection permits a shifted product with a few new monomials, as
    long as more old terms are canceled than are created. No physical target
    is known. Every subtraction and final remainder is exact over Q.
    """
    poly=_table(po)
    indices=sorted(atoms)
    strength=[]
    for n in range(1,degree+1):
        for q,keys in enumerate(itertools.combinations_with_replacement(indices,n)):
            if not q%128:z._check(stop)
            f=atoms[keys[0]]
            for k in keys[1:]:
                f=f*atoms[k]
            if not 2<=len(f)<=max(4,min(40,len(poly)*2)):continue
            body=_table(f)
            strength.append((keys,body))
    # Matching only a subset of terms restricts proposals, not the proof.
    # Require at least half the coordinates to be shared in the initial form.
    pivot={}
    for i,(_,a) in enumerate(strength):
        base=next(iter(a))
        for p in list(a.keys())[1:4]:
            pivot.setdefault(_minus(p,base),[]).append((i,base))
    possibilities=set()
    for x in poly:
        for y in poly:
            if x==y:continue
            for i,base in pivot.get(_minus(y,x),()):
                possibilities.add((i,_minus(x,base)))
    options=[]
    ids={e:i for i,e in enumerate(poly)}
    rev=list(poly)
    def slot(e):
        if e not in ids:
            ids[e]=len(rev)
            rev.append(e)
        return ids[e]
    for q,(i,shift) in enumerate(sorted(possibilities)):
        if not q%1024:z._check(stop)
        keys,body=strength[i]
        terms=[(_plus(x,shift),y) for x,y in body.items()]
        hits=sum(x in poly for x,y in terms)
        if hits*2<len(body)+1:continue
        options.append((keys,shift,[(slot(x),y) for x,y in terms]))
    residual={ids[p]:v for p,v in poly.items()}
    terms=[]
    while options:
        z._check(stop)
        best=None
        gain=1
        for keys,shift,entries in options:
            present=[(residual[p],a) for p,a in entries if p in residual]
            if 2*len(present)-len(entries)<=gain:continue
            factors=Counter(x//a if x%a==0 else Fraction(x,a) for x,a in present)
            c,n=factors.most_common(1)[0]
            new=n-(len(entries)-len(present))
            if new>gain:
                gain=new
                best=keys,shift,entries,c
        if not best:break
        keys,shift,entries,c=best
        terms.append((keys,shift,c))
        for p,a in entries:
            x=residual.get(p,0)-c*a
            if x:residual[p]=x
            else:residual.pop(p,None)
    return terms+[((),rev[p],v) for p,v in residual.items()]


def _lift(working,spec,mapping,Q,val,stop,degree):
    import sympy as sp
    frame,known,coords=_dictionary(working,spec,mapping,Q)
    reduced=Q(val.scalar)
    for k,e in val.powers.items():
        z._check(stop)
        reduced=reduced*Q(Q.factors[k])**e
    atoms={k:Q.factors[k] for k in known if 2<=len(Q.factors[k])<=15}
    value=frame['prefactor']*sp.Rational(reduced.scalar)
    for k,e in reduced.powers.items():
        if k not in known:
            po=Q.factors[k]
            if len(po)>380:raise z.Capacity("dense residue")
            pieces=_cover(po,atoms,stop,degree) if e>0 and len(po)>3 else [((),p,c) for p,c in _table(po).items()]
            translated=sp.Add(*(sp.Rational(c)*sp.prod(known[key] for key in ks)*
                                  sp.prod(t**a for a,t in zip(p,coords) if a) for ks,p,c in pieces))
            known[k]=sp.factor_terms(translated)
        value*=known[k]**e
    result=normalize(z.from_sympy(working,value,frame['atoms'],maximum_nodes=100_000))
    if z.degrees_and_weights(result.record)!=z.degrees_and_weights(working.record):
        raise ValueError("homogeneity")
    return result


def compact(part, *, seconds=45, degree=2, attempts=8,preferred=None,diagnostic=None):
    """Return a strictly smaller endpoint and exact proof, or the input and None."""
    stop=time.monotonic()+seconds
    if degree not in (1,2,3) or not 1<=attempts<=64:
        raise ValueError("invalid strategy budget")
    try:
        initial=len(measure_laurent(part,deadline=stop,cap=100_000,work_cap=5_000_000))
        if initial<=1 or initial>5_000:return part,None
        plans=[spec for _,spec in z.frames(part,stop)]
    except (ValueError,RuntimeError,TimeoutError,RecursionError):
        return part,None
    if preferred:
        plans=[preferred]+[s for s in plans if s!=preferred]
    best=[initial,cost(part)]
    win=(part,None)
    for spec in plans[:attempts]:
        if time.monotonic()>=stop or best[0]==1:break
        try:
            working=z._oriented(part,spec)
            mapping=z._map(working,spec)
            fn,Q=z.engine(working,spec,mapping,stop,cap=800_000)
            val=fn(working)
            if not val.scalar:continue
            cand=_lift(working,spec,mapping,Q,val,stop,degree)
            if spec["direction"]=="square":cand=z.restore(cand)
            score=[len(measure_laurent(cand,deadline=stop,cap=50_000,work_cap=5_000_000)),cost(cand)]
            if diagnostic:diagnostic(str(score))
            if score[0]>=initial or score>=best:continue
            guards,peak=z._prove(part,cand,spec,stop,800_000)
            proof=dict(schema="source-minor-sparse-r7",source=part.digest,endpoint=cand.digest,spec=spec,
                       cap=800_000,guards=[g.digest for g in guards],terms=score[0],peak=max(peak,Q.peaks[0]))
            best,win=score,(cand,proof)
        except (ValueError,RuntimeError,AssertionError,TimeoutError,OverflowError,ArithmeticError) as err:
            if diagnostic:diagnostic(str(err))
    return win

