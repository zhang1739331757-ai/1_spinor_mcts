"""Source-only inverse of three-angle/two-square chart normalization.

Returns symbolic native bracket formulas. No target or model is consulted.
"""
from fractions import Fraction

def degrees_and_weights(record):
    weights=[];degrees=[];labels=record['labels']
    for q in record['nodes']:
        kind=q['type'];w=[0]*len(labels);a=s=0
        if kind=='bracket':
            a=int(q['kind']=='a');s=1-a
            for label in q['labels']:w[labels.index(label)]+=a-s
        elif kind=='power':
            a,s=[e*q['exponent'] for e in degrees[q['base']]];w=[e*q['exponent'] for e in weights[q['base']]]
        elif kind=='multiply':
            a,s=map(sum,zip(*(degrees[j] for j in q['children'])));w=list(map(sum,zip(*(weights[j] for j in q['children']))))
        elif kind=='add':
            a,s=degrees[q['children'][0]];w=weights[q['children'][0]]
            assert all(degrees[j]==(a,s) and weights[j]==w for j in q['children']), 'inhomogeneous source'
        elif kind!='rational':raise ValueError('requires parameter-free source')
        degrees.append((a,s));weights.append(w)
    return degrees[record['root']],weights[record['root']]

def inverse(labels,free,anchors,degrees,weights):
    import sympy as s
    n=len(labels);a,b,c=anchors;r,t=free[:2];assert len(set(anchors))==3 and len(set(free))==len(free)
    atoms={}
    def bracket(kind,i,j):
        if i==j:return s.Integer(0)
        sign=1 if i<j else -1;i,j=sorted((i,j));key=(kind,labels[i],labels[j])
        if key not in atoms:atoms[key]=s.Symbol(f'{kind}_{i}_{j}')
        return sign*atoms[key]
    A=lambda i,j:bracket('a',i,j);S=lambda i,j:bracket('s',i,j)
    D=2*A(a,c)*A(a,b);K=-A(c,b)
    H=[s.Symbol(f'H_{i}') for i in range(n)]
    expansions={H[i]:A(a,c)*A(i,b)+A(a,b)*A(i,c) for i in range(n)}
    H[a]=D;H[b]=A(a,b)*A(b,c);H[c]=A(a,c)*A(c,b)
    z=[s.cancel(K*A(a,i)/H[i]) for i in range(n)]
    u=[s.cancel(H[j]*S(j,t)/(H[r]*S(r,t))) for j in free]
    v=[s.cancel(H[j]*S(r,j)/(H[t]*S(r,t))) for j in free]
    angle,square=degrees;assert sum(weights)==2*(angle-square)
    prefactor=(H[r]*H[t]*S(r,t))**square*(K*D)**(-angle)*s.prod(h**w for h,w in zip(H,weights))
    return dict(D=D,K=K,square_basis=S(r,t),coordinates=z+u+v,prefactor=s.factor(prefactor),atoms=atoms,homogeneous_scales=H,scale_expansions=expansions,angle_degree=angle,square_degree=square,weights=weights,anchors=anchors,free=free)


def inverse_infinity(labels,free,anchors,degrees,weights):
    """Anchors (a,b,c) are respectively infinity, zero, one."""
    import sympy as s
    n=len(labels);a,b,c=anchors;r,t=free[:2];assert len(set(anchors))==3
    atoms={}
    def bracket(kind,i,j):
        if i==j:return s.Integer(0)
        sign=1 if i<j else -1;i,j=sorted((i,j));key=(kind,labels[i],labels[j])
        if key not in atoms:atoms[key]=s.Symbol(f'{kind}_{i}_{j}')
        return sign*atoms[key]
    A=lambda i,j:bracket('a',i,j);S=lambda i,j:bracket('s',i,j)
    D=A(b,a);K=A(c,a)/A(b,c);H=[A(i,a) if i!=a else K*D for i in range(n)]
    z=[s.cancel(K*A(b,i)/H[i]) if i!=a else s.Integer(0) for i in range(n)]
    u=[s.cancel(H[j]*S(j,t)/(H[r]*S(r,t))) for j in free]
    v=[s.cancel(H[j]*S(r,j)/(H[t]*S(r,t))) for j in free]
    angle,square=degrees;assert sum(weights)==2*(angle-square)
    prefactor=(H[r]*H[t]*S(r,t))**square*(K*D)**(-angle)*s.prod(h**w for h,w in zip(H,weights))
    return dict(D=D,K=K,square_basis=S(r,t),coordinates=z+u+v,prefactor=s.factor(prefactor),atoms=atoms,homogeneous_scales=H,scale_expansions={},angle_degree=angle,square_degree=square,weights=weights,anchors=anchors,free=free,physical_infinity_index=a+1)
