"""Historical N=4 known-cut algebra only. No archived expressions, no automatic dispatch."""
from dataclasses import dataclass
from functools import lru_cache
import itertools
import random

from spinor_mcts.dataio.cut_algebra import from_sympy
from spinor_mcts.evaluation.loop_chart_inverse import degrees_and_weights


# cut_check.py
def nullspace(matrix,p):
    a=[[x%p for x in row] for row in matrix];piv=[];r=0;n=len(a[0])
    for col in range(n):
        k=next((k for k in range(r,len(a)) if a[k][col]),None)
        if k is None:continue
        a[r],a[k]=a[k],a[r];inv=pow(a[r][col],-1,p);a[r]=[(x*inv)%p for x in a[r]]
        for k in range(len(a)):
            if k!=r:
                f=a[k][col];a[k]=[(x-f*y)%p for x,y in zip(a[k],a[r])]
        piv.append(col);r+=1
        if r==len(a):break
    free=[i for i in range(n) if i not in piv];basis=[]
    for j in free:
        v=[0]*n;v[j]=1
        for k,col in enumerate(piv):v[col]=-a[k][j]%p
        basis.append(v)
    return basis

def sample(constraints,p,seed):
    rng=random.Random(seed);n=len(constraints.labels);angle=[[rng.randrange(1,p) for _ in range(2)] for i in range(n)]
    matrix=[]
    for row in constraints.relations:
        for k in range(2):matrix.append([(c.numerator*pow(c.denominator,-1,p))*a[k]%p for c,a in zip(row,angle)])
    basis=nullspace(matrix,p);square=[]
    for k in range(2):
        coeff=[rng.randrange(1,p) for _ in basis];square.append([sum(x*v[i] for x,v in zip(coeff,basis))%p for i in range(n)])
    return angle,list(zip(*square)),{f'x1[{i}]':rng.randrange(1,p) for i in range(1,6)}

def evaluate(dag,angle,square,parameters,p):
    values=[]
    for node in dag.nodes:
        kind=node['type']
        if kind=='rational':v=int(node['numerator'])*pow(int(node['denominator']),-1,p)
        elif kind=='bracket':
            s=angle if node['kind']=='a' else square;i,j=(dag.labels[x]-1 for x in node['labels']);v=s[i][0]*s[j][1]-s[i][1]*s[j][0]
        elif kind=='parameter':v=parameters[node['name']]
        elif kind=='add':v=sum(values[i] for i in node['children'])
        elif kind=='multiply':
            v=1
            for i in node['children']:v=v*values[i]%p
        elif kind=='power':v=pow(values[node['base']],node['exponent'],p)
        values.append(v%p)
    return values[dag.root]


# loop_tree_numeric.py
@dataclass(frozen=True)
class Leg:
    angle: tuple
    square: tuple
    helicity: int


def bracket(a, b, kind, p):
    u, v = getattr(a, kind), getattr(b, kind)
    return (u[0]*v[1]-u[1]*v[0]) % p


def momentum(legs, p):
    return tuple(sum(l.angle[i]*l.square[j] for l in legs) % p for i in range(2) for j in range(2))


# loop_tree_cut_probe.py
def cyclic_orders(labels):
    first=min(labels)
    return [(first,)+p for p in itertools.permutations(x for x in labels if x!=first) if p<=tuple(reversed(p))]


# loop_super_tree_numeric.py
def wedge(left,right,p):
    out={}
    for a,x in left.items():
        for b,y in right.items():
            if a&b:continue
            inversions=sum((b&((1<<i)-1)).bit_count() for i in range(a.bit_length()) if a&(1<<i))
            key=a|b;out[key]=(out.get(key,0)+(-1 if inversions%2 else 1)*x*y)%p
    return {k:v for k,v in out.items() if v}


def supercharge(legs,variables,p):
    out={}
    for i,j in itertools.combinations(range(len(legs)),2):
        if variables[i] is None or variables[j] is None:continue
        a,sa=variables[i];b,sb=variables[j]
        if a==b:continue
        key=(1<<a)|(1<<b);out[key]=(out.get(key,0)+bracket(legs[i],legs[j],'angle',p)*sa*sb*(1 if a<b else -1))%p
    return out


def parke_taylor_denominator(legs,p):
    out=1
    for a,b in zip(legs,legs[1:]+legs[:1]):out=out*bracket(a,b,'angle',p)%p
    return out


def r_invariants(legs,variables,p):
    assert len(legs) in (5,6)
    twistors=[];chi=[]
    for i,l in enumerate(legs):
        bottom=tuple(sum(bracket(legs[j],l,'angle',p)*legs[j].square[k] for j in range(i))%p for k in range(2))
        twistors.append((*l.angle,*bottom));row={}
        for j in range(i):
            if variables[j] is not None:
                v,sign=variables[j];row[1<<v]=(row.get(1<<v,0)+sign*bracket(legs[j],l,'angle',p))%p
        chi.append(row)
    @lru_cache(None)
    def four(indices):
        total=0
        for perm in itertools.permutations(range(4)):
            inv=sum(perm[i]>perm[j] for i in range(4) for j in range(i+1,4));term=(-1 if inv%2 else 1)
            for i,j in enumerate(perm):term=term*twistors[indices[j]][i]%p
            total+=term
        return total%p
    result=[]
    for indices in ([(0,1,2,3,4)] if len(legs)==5 else [(0,1,2,3,4),(0,1,2,4,5),(0,2,3,4,5)]):
        linear={};denominator=1
        for k,i in enumerate(indices):
            coefficient=four(indices[k+1:]+indices[:k]);denominator=denominator*coefficient%p
            for mask,c in chi[i].items():linear[mask]=(linear.get(mask,0)+coefficient*c)%p
        result.append((linear,denominator))
    return result


# loop_super_cut_native.py
def four_bracket(indices, angle, square):
    """Sorted momentum-twistor determinant in native spinor brackets.

    square includes the outgoing-momentum signs. No momentum conservation
    is needed for this identity.
    """
    a,b,c,d=indices
    assert a<b<c<d
    W={k:angle(a,k) for k in range(a+1,b+1)}
    C={k:angle(k,c) for k in range(b+1,c)}
    D={k:angle(k,d) for k in range(b+1,d)}
    def dot(U,V):
        return sum(x*y*square(i,j) for i,x in U.items() for j,y in V.items())
    return angle(b,c)*dot(W,D)-angle(b,d)*dot(W,C)+angle(a,b)*dot(C,D)


def build(source, ordered_labels):
    import sympy as s
    labels=source.record['labels'];atoms={}
    assert labels[:10]==['l1','l2','l3','l4','l5','p1','p2','p3','p4','p5']
    assert [r[:10] for r in source.record['relations']]==[[1,1,0,0,0,1,1,0,0,0],[-1,-1,1,1,1,0,0,1,0,0],[0,0,-1,-1,-1,0,0,0,1,1]]
    assert all(not any(r[10:]) for r in source.record['relations'])
    def bracket(kind,i,j):
        if i==j:return s.Integer(0)
        sign=1 if i<j else -1;i,j=sorted((i,j));key=(kind,labels[i],labels[j])
        if key not in atoms:atoms[key]=s.Symbol(f'b_{kind}_{labels[i]}_{labels[j]}')
        return sign*atoms[key]
    A=lambda i,j:bracket('a',i,j)
    orders=[tuple(labels.index(x) for x in group) for group in ordered_labels]
    relations=source.record['relations']
    def pt(order):return s.prod(A(a,b) for a,b in zip(order,order[1:]+order[:1]))
    expressions=[];four_records=[]
    for vertex,sets in [(1,[(0,1,2,3,4),(0,1,2,4,5),(0,2,3,4,5)]),(2,[(0,1,2,3,4)])]:
        order=orders[vertex]
        @lru_cache(None)
        def sorted_four(indices):
            aa=lambda i,j:A(order[i],order[j])
            ss=lambda i,j:relations[vertex][order[i]]*relations[vertex][order[j]]*bracket('s',order[i],order[j])
            # Laplace expansion after translating the first twistor to x_a=0.
            expr=s.factor(s.expand(four_bracket(indices,aa,ss)))
            four_records.append(dict(vertex=vertex,indices=list(indices),expression=str(expr)))
            return expr
        def four(indices):
            inversions=sum(indices[i]>indices[j] for i in range(4) for j in range(i+1,4))
            return (-1 if inversions%2 else 1)*sorted_four(tuple(sorted(indices)))
        middle=order.index(3)  # l4: the only surviving chi in this projection.
        for indices in sets:
            if middle not in indices:continue
            coefficients=[four(indices[k+1:]+indices[:k]) for k in range(5)]
            numerator=coefficients[indices.index(middle)]**4
            expressions.append(s.factor(numerator/s.prod(coefficients)))
    common=(A(5,6)*A(0,1)*A(2,3)*A(3,4))**4/s.prod(pt(o) for o in orders)
    expr=s.factor_terms(common*s.Add(*expressions))
    endpoint=from_sympy(source,expr,atoms)
    assert degrees_and_weights(endpoint.record)==degrees_and_weights(source.record)
    return endpoint,dict(orders=[[labels[i] for i in o] for o in orders],four_brackets=four_records,terms=len(expressions),expression=str(expr))
