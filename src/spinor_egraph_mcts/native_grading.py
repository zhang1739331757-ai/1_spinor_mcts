"""Necessary exact grading checks for gauge-based Native restoration.

Little-group weights alone do not determine the two chiral degrees. For
example a product <12>[21]<34>[43] and a constant have equal leg weights but
different mass dimensions. This is a rejection gate, never an identity proof.
"""
from .context import digest
from .expressions import decode_dag,children


def coefficient_gradings(dag,*,maximum_entries=4096):
    expression,context=decode_dag(dag);zero=(0,)*len(context.labels);positions={p:i for i,p in enumerate(context.labels)};memo={}
    def combine(a,b):
        result={}
        for pa,grades in a.items():
            for pb,others in b.items():
                powers=dict(pa)
                for name,n in pb:powers[name]=powers.get(name,0)+n
                powers=tuple(sorted((name,n) for name,n in powers.items() if n))
                for x,y,w in grades:
                    for u,v,z in others:result.setdefault(powers,set()).add((x+u,y+v,tuple(i+j for i,j in zip(w,z))))
        if sum(map(len,result.values()))>maximum_entries:raise OverflowError('Native grading coefficient capacity')
        return result
    unit={():{(0,0,zero)}}
    def visit(e):
        if e in memo:return memo[e]
        kind=e[0]
        if kind=='q':result=unit if e[1] else {}
        elif kind=='parameter':result={((e[1],1),):{(0,0,zero)}}
        elif kind=='bracket':
            weights=list(zero);sgn=1 if e[1]=='a' else -1
            for p in e[2:]:weights[positions[p]]+=sgn
            result={():{(int(sgn==1),int(sgn==-1),tuple(weights))}}
        elif kind=='add':
            result={}
            for c in children(e):
                for p,grades in visit(c).items():result.setdefault(p,set()).update(grades)
            if sum(map(len,result.values()))>maximum_entries:raise OverflowError('Native grading sum capacity')
        elif kind=='multiply':
            result=unit
            for c in children(e):result=combine(result,visit(c))
        elif kind=='power':
            base=visit(e[1]);n=e[2]
            if n<0:
                if len(base)!=1 or len(next(iter(base.values())))!=1:raise ValueError('inhomogeneous inverse has no Native chart grading')
                params,grades=next(iter(base.items()));a,s,w=next(iter(grades))
                result={tuple((p,k*n) for p,k in params):{(a*n,s*n,tuple(k*n for k in w))}}
            else:
                result=unit
                while n:
                    if n%2:result=combine(result,base)
                    n//=2
                    if n:base=combine(base,base)
        else:raise ValueError('unsupported Native grading atom')
        memo[e]=result;return result
    return visit(expression)


def check_restoration(source,endpoint):
    before=coefficient_gradings(source);after=coefficient_gradings(endpoint)
    if any(len(grades)!=1 for grades in before.values()):raise ValueError('Native gauge restoration requires each source coefficient to have a unique chiral bidegree and leg weights')
    if any(key not in before or grades!=before[key] for key,grades in after.items()):
        raise ValueError('Native gauge restoration changes chiral bidegree or little-group weights')
    return dict(schema='spinor-egraph-Native-bigrading-admission-v1',accepted=True,
        source_sha256=digest(source),endpoint_sha256=digest(endpoint),
        source_coefficients=len(before),endpoint_coefficients=len(after),
        scope='necessary exact chiral-degree and little-group compatibility; not an identity, domain or physical certificate')


def uses_gauge_restoration(proof):
    if proof.get('kind') in ('generic-chart-v1','generic-affine-zero-v1','generic-affine-partial-v1'):return True
    if proof.get('kind')=='dual-chart-v1':return uses_gauge_restoration(proof['inner'])
    return False
