"""Presentation metrics only: exact free-bracket Laurent expansion, no identities.

Non-monomial denominators are deliberately unsupported. Complexity C and DAG
nodes are separate measurements and are never substituted for missing terms.
"""
from collections import defaultdict
from fractions import Fraction
import hashlib,json,time


class MetricUnavailable(ValueError):
    pass


def laurent(dag, cap=20000, work_cap=2000000, *, factored_denominators=False,deadline=None):
    nodes=dag['nodes']; memo={}; active=set(); work=0; inspected=0
    one_frac = Fraction(1)
    def check():
        if deadline is not None and time.monotonic()>=deadline:raise MetricUnavailable('term metric wall budget exceeded')
    def bounded(p):
        if len(p)>cap: raise MetricUnavailable('expanded term capacity exceeded')
        return p
    def mul(a,b):
        nonlocal work,inspected
        work+=len(a)*len(b)
        if work>work_cap: raise MetricUnavailable('term metric work capacity exceeded')
        if not a or not b: return {}
        if len(a)==1 and a.get(())==1:return bounded(b)
        if len(b)==1 and b.get(())==1:return bounded(a)
        if len(a)==1 and len(b)==1:
            (ka,va),=a.items(); (kb,vb),=b.items()
            nv=va*vb
            if not nv: return {}
            if not ka: return {kb:nv}
            if not kb: return {ka:nv}
            la,lb=len(ka),len(kb); ia=ib=0; merged=[]
            while ia<la and ib<lb:
                ak,ap=ka[ia]; bk,bp=kb[ib]
                if ak<bk: merged.append((ak,ap)); ia+=1
                elif bk<ak: merged.append((bk,bp)); ib+=1
                else:
                    sp=ap+bp
                    if sp: merged.append((ak,sp))
                    ia+=1; ib+=1
            if ia<la: merged.extend(ka[ia:])
            if ib<lb: merged.extend(kb[ib:])
            return {tuple(merged):nv}
        out={}
        for ka,va in a.items():
            la=len(ka)
            for kb,vb in b.items():
                inspected+=1
                if not (inspected & 4095): check()
                if not ka: km=kb
                elif not kb: km=ka
                else:
                    lb=len(kb); ia=ib=0; merged=[]
                    while ia<la and ib<lb:
                        ak,ap=ka[ia]; bk,bp=kb[ib]
                        if ak<bk: merged.append((ak,ap)); ia+=1
                        elif bk<ak: merged.append((bk,bp)); ib+=1
                        else:
                            sp=ap+bp
                            if sp: merged.append((ak,sp))
                            ia+=1; ib+=1
                    if ia<la: merged.extend(ka[ia:])
                    if ib<lb: merged.extend(kb[ib:])
                    km=tuple(merged)
                prev=out.get(km)
                nv=va*vb if prev is None else prev+va*vb
                if nv: out[km]=nv
                elif prev is not None: del out[km]
            if len(out)>cap: raise MetricUnavailable('expanded term capacity exceeded')
        return out
    def visit(i):
        nonlocal work, inspected
        if i in memo:return memo[i]
        inspected+=1
        if not (inspected & 4095): check()
        if i in active:raise MetricUnavailable('cyclic DAG')
        active.add(i); n=nodes[i]; kind=n['type']
        if kind=='rational':
            q=Fraction(int(n['numerator']),int(n['denominator'])); p={():q} if q else {}
        elif kind=='bracket':
            a,b=str(n['labels'][0]),str(n['labels'][1]); sgn=1
            if a>b:a,b=b,a;sgn=-1
            p={} if a==b else {((f'["{n["kind"]}","{a}","{b}"]',1),):Fraction(sgn)}
        elif kind=='parameter':
            symbol=json.dumps(['parameter',n],sort_keys=True,separators=(',',':'))
            p={((symbol,1),):one_frac}
        elif kind=='add':
            out={}
            for ch in n['children']:
                for k,v in visit(ch).items():
                    prev=out.get(k)
                    nv=v if prev is None else prev+v
                    if nv: out[k]=nv
                    elif prev is not None: del out[k]
                if len(out)>cap: raise MetricUnavailable('expanded term capacity exceeded')
            p=out
        elif kind=='multiply':
            # Fast path: collect all single-term (monomial) factors in one pass without repeated sorting
            ch_vals=[visit(ch) for ch in n['children']]
            monomial_coeff=one_frac
            monomial_powers={}
            polys=[]
            zeroed=False
            for cv in ch_vals:
                if not cv:
                    zeroed=True; break
                if len(cv)==1:
                    (km,v),=cv.items()
                    monomial_coeff*=v
                    for tok,exp in km:
                        pe=monomial_powers.get(tok,0)+exp
                        if pe: monomial_powers[tok]=pe
                        else: monomial_powers.pop(tok,None)
                    work+=1
                else:
                    polys.append(cv)
            if zeroed or not monomial_coeff:
                p={}
            else:
                if work>work_cap: raise MetricUnavailable('term metric work capacity exceeded')
                base_mono={tuple(sorted(monomial_powers.items())):monomial_coeff} if monomial_powers else {():monomial_coeff}
                p=base_mono
                for poly in polys:
                    p=mul(p,poly)
        elif kind=='power':
            base=visit(n['base']); e=n['exponent']
            if type(e) is not int:raise MetricUnavailable('non-integer power')
            if e<0:
                if not base:raise MetricUnavailable('identically zero inverse base')
                if len(base)!=1:
                    if not factored_denominators:raise MetricUnavailable('sum denominator: expanded Laurent metric inapplicable')
                    content=next(v for k,v in sorted(base.items()))
                    normalized=[(k,str(v/content)) for k,v in sorted(base.items())]
                    token='inverse-base:'+hashlib.sha256(json.dumps(normalized,separators=(',',':')).encode()).hexdigest()
                    p={((token,e),):content**e}
                else:
                    (k,v),=base.items(); p={tuple((x,m*e) for x,m in k):v**e}
            else:
                if len(base)==1:
                    (k,v),=base.items()
                    p={():one_frac} if e==0 else {tuple((x,m*e) for x,m in k):v**e}
                else:
                    p={():one_frac}
                    while e:
                        if e&1:p=mul(p,base)
                        e//=2
                        if e:base=mul(base,base)
        else:raise MetricUnavailable('unsupported node type: '+str(kind))
        active.remove(i); memo[i]=bounded(p); return p
    check()
    res=visit(dag['root'])
    check()
    return res


def metrics(dag):
    result={'metric':'canonical-expanded-Laurent-terms-v1','dag_nodes':len(dag['nodes']),
            'laurent_terms':None,'term_status':'unknown'}
    try:
        result['laurent_terms']=len(laurent(dag));result['term_status']='exact'
    except (MetricUnavailable,KeyError,ValueError,ZeroDivisionError,OverflowError,RecursionError) as e:
        result['term_reason']=str(e)
    result.update(rational_summands=None,rational_summand_status='unknown',
        rational_summand_metric='expanded-numerator-factored-denominator-summands-v1')
    try:
        result['rational_summands']=len(laurent(dag,factored_denominators=True))
        result['rational_summand_status']='exact-presentation-count'
    except (MetricUnavailable,KeyError,ValueError,ZeroDivisionError,OverflowError,RecursionError) as e:
        result['rational_summand_reason']=str(e)
    return result


def expression_text(dag):
    """Lossless straight-line notation; bounded in DAG size, not expansion size."""
    lines=[];compact=[];compact_available=True
    for i,n in enumerate(dag['nodes']):
        kind=n['type']
        if kind=='rational':s=str(Fraction(int(n['numerator']),int(n['denominator'])))
        elif kind=='bracket':
            a,b=n['labels'];s=f'<{a} {b}>' if n['kind']=='a' else f'[{a} {b}]'
        elif kind=='parameter':s=str(n['name'])
        elif kind in ('add','multiply'):
            s=(' + ' if kind=='add' else ' * ').join('e'+str(x) for x in n['children'])
        elif kind=='power':s=f"(e{n['base']})^({n['exponent']})"
        else:s=json.dumps(n,ensure_ascii=False,sort_keys=True)
        lines.append(f'e{i} = {s}')
        if compact_available:
            if kind in ('rational','bracket','parameter'):view=s
            elif kind in ('add','multiply'):
                parts=[compact[ch] for ch in n['children']]
                if sum(map(len,parts))+3*len(parts)>12000:compact_available=False;continue
                view='('+(' + ' if kind=='add' else ' * ').join(parts)+')'
            elif kind=='power':view='('+compact[n['base']]+')^('+str(n['exponent'])+')'
            else:view=s
            if len(view)>12000:compact_available=False
            else:compact.append(view)
    header=('Expression (brackets, exact rational coefficients):\n'+compact[dag['root']]+'\n\n') if compact_available else ''
    return header+'Exact shared-expression notation:\n'+'\n'.join(lines)+f"\nExpression = e{dag['root']}\n"
