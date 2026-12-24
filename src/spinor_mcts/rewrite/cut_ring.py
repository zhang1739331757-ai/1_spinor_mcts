"""Bounded rational polynomial certificates over exact bracket/parameter atoms."""
from fractions import Fraction
from dataclasses import dataclass
import time

class RingLimit(RuntimeError): pass

@dataclass
class Budget:
    limit: int = 1000000
    terms: int = 100000
    seconds: float = 5.0
    operations: int = 0
    max_bits: int = 0
    def __post_init__(self): self.deadline=time.monotonic()+self.seconds
    def charge(self,n=1):
        self.operations+=n
        if self.operations>self.limit or time.monotonic()>self.deadline:raise RingLimit("exact algebra budget")
    def check(self,p):
        if len(p)>self.terms:raise RingLimit("intermediate polynomial capacity")
        for q in p.values():self.max_bits=max(self.max_bits,q.numerator.bit_length(),q.denominator.bit_length())
        return p

def add(a,b,budget):
    budget.charge(len(b));r=dict(a)
    for m,q in b.items():
        r[m]=r.get(m,Fraction(0))+q
        if not r[m]:del r[m]
    return budget.check(r)

def mul(a,b,budget):
    budget.charge(len(a)*len(b));r={}
    for x,p in a.items():
        for y,q in b.items():
            m=tuple(sorted(x+y));r[m]=r.get(m,Fraction(0))+p*q
            if not r[m]:del r[m]
            if len(r)>budget.terms:raise RingLimit("intermediate polynomial capacity")
    return budget.check(r)

def power(p,n,b):
    r={():Fraction(1)}
    while n:
        if n&1:r=mul(r,p,b)
        n//=2
        if n:p=mul(p,p,b)
    return r

def rational(dag,budget):
    values=[];guards=[];one={():Fraction(1)}
    for n in dag.nodes:
        budget.charge();kind=n["type"]
        if kind=="rational":a={():Fraction(int(n["numerator"]),int(n["denominator"]))};a={k:v for k,v in a.items() if v};d=one
        elif kind=="bracket":
            x,y=n["labels"]; a={} if x==y else {((n["kind"],min(x,y),max(x,y)),):Fraction(1 if x<y else -1)};d=one
        elif kind=="parameter":a={(("parameter",n["name"]),):Fraction(1)};d=one
        elif kind in ("add","multiply"):
            a={} if kind=="add" else one;d=one
            for j in n["children"]:
                x,y=values[j]
                a=add(mul(a,y,budget),mul(x,d,budget),budget) if kind=="add" else mul(a,x,budget)
                d=mul(d,y,budget)
        elif kind=="power":
            a,d=values[n["base"]];ex=n["exponent"]
            if ex<0:
                if not a:raise ValueError("zero denominator")
                guards.append(a);a,d=d,a
            a=power(a,abs(ex),budget);d=power(d,abs(ex),budget)
        else:raise ValueError("unsupported ring node")
        values.append((a,d))
    return (*values[dag.root],guards)

def difference(left,right,budget):
    if left.constraints!=right.constraints:raise ValueError("constraint mismatch")
    a,b,g=rational(left,budget);c,d,h=rational(right,budget)
    return add(mul(a,d,budget),{m:-q for m,q in mul(c,b,budget).items()},budget),g+h

def prove_ring(left,right,budget=None):
    budget=budget or Budget();p,guards=difference(left,right,budget)
    if p:raise ValueError("nonzero cross difference")
    return dict(schema="cut-ring-v1",source=left.digest,endpoint=right.digest,operations=budget.operations,denominator_conditions=len(guards),domain="intersection of original and result denominator domains")

def verify_ideal(left,right,witness,budget=None):
    """Witness is a sum q_j G_j; only authenticated momentum/Schouten generators."""
    from spinor_mcts.rewrite.constrained import bracket
    budget=budget or Budget();target,_=difference(left,right,budget);total={}
    labels=left.constraints.labels
    def atom(kind,i,j):
        if i==j:return {}
        x,y=labels[i-1],labels[j-1]
        return {((kind,min(x,y),max(x,y)),):Fraction(1 if x<y else -1)}
    for entry in witness:
        kind=entry["kind"];g={}
        if kind=="momentum":
            if entry["constraints"]!=left.constraints.digest:raise ValueError("foreign ideal relation")
            r=entry["relation"];i,k=entry["left"],entry["right"]
            if not 0<=r<len(left.constraints.relations) or not all(1<=x<=len(labels) for x in (i,k)):raise ValueError("bad relation indices")
            for j,c in enumerate(left.constraints.relations[r],1):
                p=mul(atom("a",i,j),atom("s",j,k),budget)
                g=add(g,{m:q*c for m,q in p.items() if q*c},budget)
        elif kind=="schouten":
            a,b,c,d=entry["indices"];br=entry["bracket"]
            if br not in ("a","s") or not all(1<=x<=len(labels) for x in (a,b,c,d)):raise ValueError("bad Schouten")
            for i,j,k,l in ((a,b,c,d),(a,c,d,b),(a,d,b,c)):g=add(g,mul(atom(br,i,j),atom(br,k,l),budget),budget)
        else:raise ValueError("unknown ideal generator")
        coefficient=entry["coefficient"]
        if coefficient.constraints!=left.constraints:raise ValueError("coefficient context")
        q,den,guards=rational(coefficient,budget)
        if den!={():Fraction(1)} or guards:raise ValueError("polynomial witness required; localization not admitted")
        total=add(total,mul(q,g,budget),budget)
    if target!=total:raise ValueError("ideal witness does not prove cross difference")
    return True
