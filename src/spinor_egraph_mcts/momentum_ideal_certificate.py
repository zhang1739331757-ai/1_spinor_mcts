"""Independent exponent-vector replay of momentum ideal membership witnesses.

No search rewrites, producer polynomial routines, samples, charts, division by
spinor components, or unproved nonzero conditions enter this checker.
"""
from fractions import Fraction
from pathlib import Path
import hashlib,math,time
from .context import digest
from .expressions import encode_dag,children


def verify(left,right,context,proof,*,seconds=5,maximum_terms=100000,maximum_work=5000000,check=lambda:None):
    began=time.monotonic();external=check
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 0<seconds<=3600:
        raise ValueError('finite independent momentum proof allocation required')
    fields={'schema','algebra','context_sha256','left_sha256','right_sha256','terms'}
    if (type(proof) is not dict or set(proof)!=fields or proof['schema']!='spinor-momentum-ideal-witness-v1'
            or proof['algebra']!='formal-two-component-det-both-chiralities-v1'
            or proof['context_sha256']!=context.sha256 or proof['left_sha256']!=digest(encode_dag(left,context))
            or proof['right_sha256']!=digest(encode_dag(right,context))):raise ValueError('closed momentum witness input/context binding')
    variables=tuple((k,p,c) for k in ('a','s') for p in context.labels for c in range(2));indices={v:i for i,v in enumerate(variables)}
    zero=(0,)*len(variables);one={zero:Fraction(1)};work=0
    def check():
        external()
        if time.monotonic()-began>=seconds:raise TimeoutError('independent momentum witness deadline')
    def add(a,b,scale=Fraction(1)):
        check();result=dict(a)
        for m,c in b.items():
            result[m]=result.get(m,Fraction(0))+scale*c
            if not result[m]:del result[m]
        if len(result)>maximum_terms:raise OverflowError('independent momentum polynomial capacity')
        return result
    def mul(a,b):
        nonlocal work
        if len(a)*len(b)+work>maximum_work:raise OverflowError('independent momentum polynomial work capacity')
        result={}
        for m,c in a.items():
            check()
            for n,d in b.items():
                work+=1;e=tuple(x+y for x,y in zip(m,n));result[e]=result.get(e,Fraction(0))+c*d
                if not result[e]:del result[e]
                if len(result)>maximum_terms:raise OverflowError('independent momentum polynomial capacity')
        return result
    def var(kind,p,c):
        exponent=list(zero);exponent[indices[(kind,p,c)]]=1;return {tuple(exponent):Fraction(1)}
    def integer_power(poly,n):
        result=one
        while n:
            check()
            if n%2:result=mul(result,poly)
            n//=2
            if n:poly=mul(poly,poly)
        return result
    memo={}
    def fraction(e):
        if e in memo:return memo[e]
        check();kind=e[0]
        if kind=='q':result=({zero:Fraction(e[1],e[2])} if e[1] else {},one)
        elif kind=='bracket':
            k,p,q=e[1:];result=(add(mul(var(k,p,0),var(k,q,1)),mul(var(k,p,1),var(k,q,0)),Fraction(-1)),one)
        elif kind=='power':
            if type(e[2]) is not int or abs(e[2])>64:raise OverflowError('independent momentum power capacity')
            n,d=fraction(e[1]);n,d=(d,n) if e[2]<0 else (n,d)
            if not d:raise ValueError('independent momentum zero denominator')
            result=integer_power(n,abs(e[2])),integer_power(d,abs(e[2]))
        elif kind in ('add','multiply'):
            n,d=({},one) if kind=='add' else (one,one)
            for child in children(e):
                cn,cd=fraction(child)
                n,d=(add(mul(n,cd),mul(cn,d)),mul(d,cd)) if kind=='add' else (mul(n,cn),mul(d,cd))
            result=n,d
        else:raise ValueError('unsupported independent momentum source atom')
        memo[e]=result;return result
    ln,ld=fraction(left);rn,rd=fraction(right);residual=add(mul(ln,rd),mul(rn,ld),Fraction(-1))
    rows={r.id:r for r in context.relations};terms=proof['terms'];seen=set();cells=0
    if type(terms) is not list or len(terms)>4*len(rows):raise ValueError('complete bounded momentum coefficient list required')
    for term in terms:
        check()
        if type(term) is not dict or set(term)!={'relation_id','angle_component','square_component','multiplier'}:
            raise ValueError('closed momentum coefficient record required')
        key=(term['relation_id'],term['angle_component'],term['square_component'])
        if (type(key[0]) is not str or any(type(c) is not int or c not in (0,1) for c in key[1:])
                or key in seen or key[0] not in rows):
            raise ValueError('declared complete momentum row/component binding required')
        seen.add(key);values=term['multiplier']
        if type(values) is not list or not values:raise ValueError('nonempty exact momentum multiplier required')
        polynomial={}
        for cell in values:
            cells+=1;check()
            if cells>maximum_terms:raise OverflowError('independent momentum multiplier capacity')
            if type(cell) is not dict or set(cell)!={'monomial','coefficient'} or type(cell['coefficient']) is not str:
                raise ValueError('closed exact momentum monomial required')
            q=Fraction(cell['coefficient'])
            if not q or str(q)!=cell['coefficient']:raise ValueError('canonical nonzero rational coefficient required')
            monomial=cell['monomial']
            if type(monomial) is not list or len(monomial)>64:raise ValueError('bounded momentum monomial required')
            exponent=list(zero);previous=None
            for v in monomial:
                if (type(v) is not list or len(v)!=3 or type(v[0]) is not str or type(v[1]) is not str
                        or type(v[2]) is not int or tuple(v) not in indices or previous is not None and tuple(v)<previous):
                    raise ValueError('declared canonical formal spinor variable required')
                previous=tuple(v);exponent[indices[previous]]+=1
            exponent=tuple(exponent)
            if exponent in polynomial:raise ValueError('duplicate momentum multiplier monomial')
            polynomial[exponent]=q
        generator={}
        for p,q in rows[key[0]].members:
            generator=add(generator,mul(var('a',p,key[1]),var('s',p,key[2])),q)
        residual=add(residual,mul(polynomial,generator),Fraction(-1))
    if residual:raise ValueError('momentum ideal witness has a nonzero exact residual')
    return dict(schema='spinor-independent-momentum-ideal-verification-v1',accepted=True,
        context_sha256=context.sha256,witness_sha256=digest(proof),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_identity_reconstructed=True,complete_declared_generators_reconstructed=True,
        arithmetic='exact rational exponent-vector polynomial replay',new_nonzero_assumptions=0,
        physical_source_certified=False,scope='identity modulo declared full 2x2 momentum equations on the retained input nonzero domain',
        elapsed_seconds=time.monotonic()-began)
