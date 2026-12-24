"""Bounded exact witnesses for the ideal of declared 2x2 momentum equations.

Only a complete polynomial identity is a positive result. Capacity/deadline
exhaustion and an unreduced residual never become inequality or value labels.
The independent checker uses exponent vectors and reconstructs both inputs.
"""
from fractions import Fraction
from itertools import product
import math,time
from .context import digest
from .expressions import encode_dag

SCHEMA='spinor-momentum-ideal-witness-v1'
ALGEBRA='formal-two-component-det-both-chiralities-v1'


def _compositions(total,width):
    if width==1:
        yield (total,);return
    for first in range(total+1):
        for tail in _compositions(total-first,width-1):yield (first,*tail)


def _grade(monomial,labels):
    weights={p:0 for p in labels};a=0;s=0
    for kind,p,component in monomial:
        weights[p]+=1 if kind=='a' else -1
        if kind=='a':a+=1
        else:s+=1
    return a,s,tuple(weights[p] for p in labels)


def _multipliers(grade,labels,maximum,check):
    a,s,weights=grade;a-=1;s-=1
    lower_a=[max(w,0) for w in weights];lower_s=[max(-w,0) for w in weights]
    extra=a-sum(lower_a)
    if a<0 or s<0 or extra<0 or extra!=s-sum(lower_s):return ()
    # Count the FULL multigraded domain before exporting any monomials.
    if math.comb(extra+len(labels)-1,len(labels)-1)>maximum:
        raise OverflowError('complete momentum multiplier composition capacity')
    choices=[];count=0
    for increments in _compositions(extra,len(labels)):
        check();degrees=[(k,p,low[i]+increments[i]) for k,low in [('a',lower_a),('s',lower_s)] for i,p in enumerate(labels)]
        number=math.prod(n+1 for _,_,n in degrees);count+=number
        if count>maximum:raise OverflowError('complete momentum multiplier domain capacity')
        choices.append(degrees)
    result=[]
    for degrees in choices:
        for twos in product(*(range(n+1) for _,_,n in degrees)):
            check();monomial=[]
            for (kind,p,n),n1 in zip(degrees,twos):monomial.extend([(kind,p,0)]*(n-n1)+[(kind,p,1)]*n1)
            result.append(tuple(sorted(monomial)))
    return tuple(result)


def prove(left,right,context,*,seconds=5,maximum_terms=100000,maximum_columns=8192,
          maximum_entries=500000,maximum_degree=12,check=lambda:None):
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 0<seconds<=3600:
        raise ValueError('finite momentum proof allocation required')
    if any(type(v) is not int or v<1 for v in (maximum_terms,maximum_columns,maximum_entries,maximum_degree)):
        raise ValueError('positive exact momentum capacities required')
    began=time.monotonic();external=check
    def check():
        external()
        if time.monotonic()-began>=seconds:raise TimeoutError('exact momentum witness deadline')
    from .symmetry_quotient import formal_fraction,_poly_mul,_poly_add
    an,ad=formal_fraction(left,maximum_terms=maximum_terms);bn,bd=formal_fraction(right,maximum_terms=maximum_terms)
    target=_poly_add(_poly_mul(an,bd,maximum_terms),{m:-c for m,c in _poly_mul(bn,ad,maximum_terms).items()});check()
    if any(len(m)>maximum_degree for m in target):raise OverflowError('momentum witness degree capacity')
    grades={}
    for m,c in target.items():grades.setdefault(_grade(m,context.labels),{})[m]=c
    generators=[]
    for row in context.relations:
        for ai,si in product(range(2),repeat=2):
            generators.append((row.id,ai,si,{tuple(sorted((('a',p,ai),('s',p,si)))):q for p,q in row.members}))
    answer={};columns_count=0;pivots_count=0
    for grade,piece in sorted(grades.items()):
        check()
        if not generators:return None
        multipliers=_multipliers(grade,context.labels,maximum_columns//len(generators),check)
        if not multipliers:return None
        columns_count+=len(multipliers)*len(generators)
        if columns_count>maximum_columns:raise OverflowError('complete momentum matrix column capacity')
        basis={};catalog=[];remaining=dict(piece);solution={};entries=0
        def subtract(destination,source,factor):
            for k,v in source.items():
                destination[k]=destination.get(k,Fraction(0))-factor*v
                if not destination[k]:del destination[k]
        for gi,g in enumerate(generators):
            for multiplier in multipliers:
                check();index=len(catalog);catalog.append((gi,multiplier))
                vector={tuple(sorted(multiplier+m)):q for m,q in g[3].items()};witness={index:Fraction(1)}
                while vector:
                    check();pivot=max(vector)
                    if pivot not in basis:
                        coefficient=vector[pivot];vector={m:c/coefficient for m,c in vector.items()};witness={i:c/coefficient for i,c in witness.items()}
                        entries+=len(vector)+len(witness)
                        if entries>maximum_entries:raise OverflowError('exact momentum elimination storage capacity')
                        basis[pivot]=(vector,witness);pivots_count+=1;break
                    row,rep=basis[pivot];factor=vector[pivot];subtract(vector,row,factor);subtract(witness,rep,factor)
                while remaining and max(remaining) in basis:
                    check();pivot=max(remaining);row,rep=basis[pivot];factor=remaining[pivot]
                    subtract(remaining,row,factor)
                    for i,c in rep.items():solution[i]=solution.get(i,Fraction(0))+factor*c
                if not remaining:break
            if not remaining:break
        if remaining:return None
        for index,coefficient in solution.items():
            if not coefficient:continue
            gi,monomial=catalog[index];key=generators[gi][:3]
            polynomial=answer.setdefault(key,{})
            polynomial[monomial]=polynomial.get(monomial,Fraction(0))+coefficient
    terms=[]
    for (relation,ai,si),polynomial in sorted(answer.items()):
        values=[dict(monomial=[list(v) for v in m],coefficient=str(c)) for m,c in sorted(polynomial.items()) if c]
        if values:terms.append(dict(relation_id=relation,angle_component=ai,square_component=si,multiplier=values))
    proof=dict(schema=SCHEMA,algebra=ALGEBRA,context_sha256=context.sha256,
        left_sha256=digest(encode_dag(left,context)),right_sha256=digest(encode_dag(right,context)),terms=terms)
    # Always replay the resulting COMPLETE identity with a separate implementation.
    from .momentum_ideal_certificate import verify
    verify(left,right,context,proof,seconds=max(.001,seconds-(time.monotonic()-began)),check=external)
    return proof
