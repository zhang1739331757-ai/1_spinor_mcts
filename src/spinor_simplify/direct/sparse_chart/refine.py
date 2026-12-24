"""Fine native re-encoding of a previously certified source using its own frame."""
from __future__ import annotations

import time
from spinor_simplify.core.dag import measure_laurent, normalize
from spinor_mcts.dataio.cut_algebra import from_sympy
from . import chart as z
from . import delayed_combine as pol
from . import dictionary as native

verify=pol.verify


def _lift(working,spec,mapping,Q,val,stop,diagnostic):
    import sympy as sp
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
            if e<0 and len(po)>512:raise z.Capacity("dense pole")
            cells=pol._divide(po,atoms,stop,leaf=2) if e>0 else [((),po)]
            if diagnostic:diagnostic(dict(coordinate=len(po),cells=len(cells),terms=sum(len(q)for keys,q in cells)))
            if sum(len(q)for keys,q in cells)>15_000:raise z.Capacity("cost of the native image")
            translated=[]
            for keys,q in cells:
                z._check(stop)
                if e>0 and 1<len(q)<=680:
                    pieces=native._cover(q,atoms,stop,degree=2 if len(q)>=12 else 1)
                else:
                    pieces=[((),p,c) for p,c in native._table(q).items()]
                group=sp.Add(*(sp.Rational(c)*sp.prod(known[key]for key in ks)*
                               sp.prod(t**a for a,t in zip(p,coords) if a) for ks,p,c in pieces))
                translated.append(group*sp.prod(known[key]for key in keys))
            known[k]=sp.Add(*translated)
        value*=known[k]**e
    candidate=normalize(from_sympy(working,value,frame['atoms'],maximum_nodes=100_000))
    if z.degrees_and_weights(candidate.record)!=z.degrees_and_weights(working.record):raise ValueError("homogeneity")
    return candidate


def reduce(part,*,seconds=150,cap=1_000_000,attempts=1,diagnostic=None):
    if any(n["type"]=="parameter" for n in part.nodes):
        raise ValueError("expected an authenticated constant block")
    if type(cap)!=int or not 1<=cap<=16_000_000 or type(attempts)!=int or not 1<=attempts<=24:
        raise ValueError("invalid limits")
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
            val=pol.frontier(working,Q,stop)
            if not val.scalar:continue
            candidate=_lift(working,spec,mapping,Q,val,stop,diagnostic)
            if spec["direction"]=="square":candidate=z.restore(candidate)
            n=len(measure_laurent(candidate,deadline=stop,cap=100_000,work_cap=6_000_000))
            if n>=initial:continue
            guards,peak=pol._same(part,candidate,spec,stop,cap,session=(Q,val))
            proof=dict(schema="source-sparse-euclidean-r7",source=part.digest,endpoint=candidate.digest,spec=spec,
                       cap=cap,guards=[g.digest for g in guards],terms=n,peak=peak)
            return candidate,proof
        except (ValueError,RuntimeError,TimeoutError,ArithmeticError,AssertionError,RecursionError) as err:
            if diagnostic:diagnostic(str(err))
    return part,None

