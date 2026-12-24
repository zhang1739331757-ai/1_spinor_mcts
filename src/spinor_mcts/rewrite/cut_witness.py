"""Bounded constructive ideal membership; exact arithmetic, no target oracle."""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from .cut_ring import Budget, RingLimit, difference, add, mul


def generators(constraints,atoms,budget):
    labels=constraints.labels
    def a(kind,i,j):
        if i==j:return {}
        x,y=labels[i-1],labels[j-1]
        return {((kind,min(x,y),max(x,y)),):Fraction(1 if x<y else -1)}
    for kind in ('a','s'):
        support=sorted({labels.index(x)+1 for atom in atoms if atom[0]==kind for x in atom[1:]})
        for i,j,k,l in combinations(support,4):
            g={}
            for p,q,r,s in ((i,j,k,l),(i,k,l,j),(i,l,j,k)):g=add(g,mul(a(kind,p,q),a(kind,r,s),budget),budget)
            yield dict(kind='schouten',bracket=kind,indices=[i,j,k,l]),g
    support=sorted({labels.index(x)+1 for atom in atoms if atom[0] in ('a','s') for x in atom[1:]})
    for r,row in enumerate(constraints.relations):
        for i in support:
            for k in support:
                g={}
                for j,c in enumerate(row,1):
                    if c:g=add(g,{m:v*c for m,v in mul(a('a',i,j),a('s',j,k),budget).items()},budget)
                if g:yield dict(kind='momentum',constraints=constraints.digest,relation=r,left=i,right=k),g


def construct(left,right,budget=None,max_degree=2,max_unknowns=1000):
    """Return polynomial multiplier witnesses; bounded incompleteness is explicit.

    Coefficients are polynomial dictionaries; dataio packages them into DAGs.
    No lower-layer dependency on dataio, SymPy, a model, or reference files.
    """
    b=budget or Budget(terms=20000,seconds=2);target,_=difference(left,right,b)
    if not target:return dict(status='proved',witness=[],operations=b.operations)
    atoms=sorted({atom for m in target for atom in m});gens=list(generators(left.constraints,atoms,b))
    # Include atoms from relations: needed to cancel nonlocal relation terms.
    atoms=sorted(set(atoms)|{a for _,g in gens for m in g for a in m})
    target_degrees={len(m) for m in target};basis={};columns=[];answer=None
    for degree in range(max_degree+1):
        if degree+2 not in target_degrees:continue
        for mon in combinations_with_replacement(atoms,degree):
            for spec,g in gens:
                b.charge();v=mul({mon:Fraction(1)},g,b)
                if not set(v)&set(target):
                    # Still retain columns needed to cancel introduced terms.
                    pass
                if len(columns)>=max_unknowns:return dict(status='unknown',reason='multiplier capacity',operations=b.operations)
                ix=len(columns);columns.append((spec,mon));w={ix:Fraction(1)}
                while v:
                    pivot=min(v)
                    if pivot not in basis:
                        q=v[pivot];v={m:c/q for m,c in v.items()};w={j:c/q for j,c in w.items()};basis[pivot]=(v,w);break
                    old,ow=basis[pivot];q=v[pivot];v=add(v,{m:-q*c for m,c in old.items()},b)
                    for j,c in ow.items():
                        b.charge();w[j]=w.get(j,Fraction(0))-q*c
                        if not w[j]:del w[j]
                remain=dict(target);solution={}
                while remain:
                    pivot=min(remain)
                    if pivot not in basis:break
                    old,ow=basis[pivot];q=remain[pivot];remain=add(remain,{m:-q*c for m,c in old.items()},b)
                    for j,c in ow.items():solution[j]=solution.get(j,Fraction(0))+q*c
                if not remain:
                    answer=solution;break
            if answer is not None:break
        if answer is not None:break
    if answer is None:return dict(status='unknown',reason='bounded multiplier span exhausted',operations=b.operations)
    grouped={}
    for j,q in answer.items():
        if not q:continue
        spec,mon=columns[j];key=tuple(sorted((k,tuple(v) if isinstance(v,list) else v) for k,v in spec.items()))
        if key not in grouped:grouped[key]=(spec,{})
        poly=grouped[key][1];poly[mon]=poly.get(mon,Fraction(0))+q
    return dict(status='proved',witness=[dict(spec=s,polynomial=p) for s,p in grouped.values()],operations=b.operations,unknowns=len(columns),max_multiplier_degree=degree)
