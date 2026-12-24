"""Experimental exact factor-preserving chart engine (branch-local FLINT 0.9)."""
from fractions import Fraction
import os
import math
import json,hashlib
from pathlib import Path
from contextlib import contextmanager
from flint import fmpz_mpoly,fmpz_mpoly_ctx
from spinor_mcts.evaluation import loop_minor_flint as driver

@contextmanager
def arithmetic_phase(engine, name, **fields):
    """Diagnostic events only; never an arithmetic certificate or work count."""
    report=getattr(engine,'diagnostic',None)
    if report is None:
        yield
        return
    fields=dict(node=getattr(engine,'current_node',None),depth=getattr(engine,'linear_depth',0),**fields)
    report(name,'start',fields)
    try:yield
    except BaseException:
        report(name,'interrupted',fields)
        raise
    else:report(name,'completed',fields)

class FactorSumCapacity(RuntimeError):
    def __init__(self,pending):
        super().__init__('factored polynomial capacity: preflight sum exceeds declared capacity')
        self.pending=pending

def power_term_bound(terms, exponent, limit):
    """Capped multiset bound for a commutative polynomial power.

    Products differing only by factor order give the same monomial. This is
    an upper bound even when additional exponent collisions/cancellations occur.
    """
    if exponent==0:return 1
    if terms==0:return 0
    n=terms+exponent-1;k=min(exponent,terms-1);value=1
    for j in range(1,k+1):
        value=value*(n-k+j)//j
        if value>limit:return limit+1
    return value

class Factored:
    maximum_terms=int(os.environ.get("SPINOR_CHART_MAX_TERMS","500000"))
    context=None
    factors={}
    @classmethod
    def configuration(cls):
        return dict(pair_preflight='commutative-power-bound-v2',linear_reconstruction='capacity-nested-coordinate-frontier-v6',coordinate_maximum_depth=int(os.environ.get('SPINOR_CHART_COORDINATE_DEPTH','2')),maximum_terms=cls.maximum_terms,factor_threshold=int(os.environ.get("SPINOR_CHART_FACTOR_THRESHOLD","0")),sum_order=os.environ.get("SPINOR_CHART_SUM_ORDER","balanced"),eager_cancel=os.environ.get("SPINOR_CHART_EAGER_CANCEL")=="1")
    def __init__(self,n,d=1):
        if isinstance(n,type(self)):self.scalar=n.scalar;self.powers=dict(n.powers);return
        if isinstance(n,fmpz_mpoly):
            type(self).context=n.context();threshold=int(os.environ.get('SPINOR_CHART_FACTOR_THRESHOLD','0'))
            if threshold and len(n)>threshold:
                c,primitive=n.primitive()
                if primitive.leading_coefficient()<0:c=-c;primitive=-primitive
                fs=[(primitive,1)]
            else:c,fs=n.factor()
            self.scalar=Fraction(int(c));self.powers={} 
            for f,e in fs:
                key=str(f);type(self).factors[key]=f;self.powers[key]=int(e)
        else:self.scalar=Fraction(n);self.powers={}
        if d!=1:
            other=type(self)(d)**-1;self.scalar*=other.scalar
            for key,e in other.powers.items():self.powers[key]=self.powers.get(key,0)+e
        self.clean()
    def clean(self):
        if not self.scalar:self.powers={}
        else:self.powers={k:e for k,e in self.powers.items() if e}
        return self
    @classmethod
    def build(cls,scalar,powers):
        out=cls.__new__(cls);out.scalar=Fraction(scalar);out.powers=dict(powers);return out.clean()
    @classmethod
    def coerce(cls,v):return v if isinstance(v,cls) else cls(v)
    def __mul__(self,v):
        v=self.coerce(v);powers=dict(self.powers)
        for k,e in v.powers.items():powers[k]=powers.get(k,0)+e
        return self.build(self.scalar*v.scalar,powers)
    __rmul__=__mul__
    def __neg__(self):return self.build(-self.scalar,self.powers)
    def __sub__(self,v):return self+-self.coerce(v)
    def __pow__(self,e):
        if not self.scalar and e<0:raise ZeroDivisionError('identically zero denominator')
        return self.build(self.scalar**e,{k:v*e for k,v in self.powers.items()})
    def expand(self,scalar,powers):
        ctx=type(self).context or fmpz_mpoly_ctx.get(['constant']);out=ctx.constant(scalar)
        for key,e in sorted(powers.items(),key=lambda item:len(type(self).factors[item[0]])):
            if e:out*=type(self).factors[key]**e
            if len(out)>self.maximum_terms:raise RuntimeError(f'factored polynomial capacity: {len(out)} terms at node {getattr(type(self),"current_node",None)}; limit={self.maximum_terms}')
        return out
    def addition_within_capacity(self,v):
        v=self.coerce(v)
        if not self.scalar or not v.scalar:return True
        keys=self.powers.keys()|v.powers.keys()
        common={k:min(self.powers.get(k,0),v.powers.get(k,0)) for k in keys}
        def bound(value):
            count=1
            for key,e in common.items():
                count*=power_term_bound(len(type(self).factors[key]),value.powers.get(key,0)-e,self.maximum_terms)
                if count>self.maximum_terms:return count
            return count
        return bound(self)+bound(v)<=self.maximum_terms

    def __add__(self,v):
        v=self.coerce(v)
        if not self.scalar:return v
        if not v.scalar:return self
        if not self.addition_within_capacity(v):
            raise FactorSumCapacity(type(self).snapshot([self,v]))
        keys=self.powers.keys()|v.powers.keys();common={k:min(self.powers.get(k,0),v.powers.get(k,0)) for k in keys}
        a={k:self.powers.get(k,0)-e for k,e in common.items()};b={k:v.powers.get(k,0)-e for k,e in common.items()}
        # Trace child coefficients only; ordinary small DAG arithmetic stays quiet.
        engine=type(self) if getattr(type(self),'linear_depth',0) else None
        with arithmetic_phase(engine,'left-expand'):left=self.expand(self.scalar.numerator*v.scalar.denominator,a)
        with arithmetic_phase(engine,'right-expand'):right=self.expand(v.scalar.numerator*self.scalar.denominator,b)
        with arithmetic_phase(engine,'numerator-add'):numerator=left+right
        with arithmetic_phase(engine,'numerator-factor',terms=len(numerator)):
            result=self.build(Fraction(1,self.scalar.denominator*v.scalar.denominator),common)*type(self)(numerator)
        # Deferred large numerator factorization can hide exact denominator factors.
        # Opt-in reduction prevents them accumulating across later additions.
        if os.environ.get("SPINOR_CHART_EAGER_CANCEL")=="1":
            with arithmetic_phase(engine,'cross-cancel'):return result.cross_cancel()
        return result
    __radd__=__add__
    @classmethod
    def snapshot(cls,values,*,factor_encoder=None):
        from .factored_linear import extra_keys
        keys=sorted(set().union(*(v.powers for v in values))|extra_keys(cls));ids={k:i for i,k in enumerate(keys)}
        return dict(schema='factor-pending-sum-v1',node=getattr(cls,'current_node',None),
            provenance=getattr(cls,'provenance',{}),configuration=cls.configuration(),sum_schedule=getattr(cls,'sum_schedule',None),linear_records=getattr(cls,'linear_records',[]),
            factors=[dict(id=ids[k],**(factor_encoder(k,cls.factors[k]) if factor_encoder else dict(terms=driver.polynomial_terms(cls.factors[k])))) for k in keys],
            terms=[dict(numerator=str(v.scalar.numerator),denominator=str(v.scalar.denominator),
                        factors=[[ids[k],e] for k,e in sorted(v.powers.items())]) for v in values],
            completed=False)

    @classmethod
    def fresh_context(cls):
        return type('FactoredSession',(cls,),dict(context=None,factors={},sum_checkpoint=None,pending_sum=None,sum_schedule=None,linear_depth=0,linear_maximum_depth=int(os.environ.get('SPINOR_CHART_COORDINATE_DEPTH','2')),linear_records=[],diagnostic=None,__module__=cls.__module__))

    @classmethod
    def sum_many(cls,values):
        dump=os.environ.get('SPINOR_CHART_DUMP_FINAL')
        if dump and getattr(cls,'current_node',None)==int(os.environ.get('SPINOR_CHART_DUMP_NODE','-1')):
            keys=sorted(set().union(*(v.powers.keys() for v in values)));ids={k:i for i,k in enumerate(keys)}
            record=dict(schema='exact-factor-sum-interpolation-input-v1',status='prefix_only',node=cls.current_node,provenance={**cls.provenance,'arithmetic_configuration':cls.configuration()},factors=[dict(id=ids[k],terms=driver.polynomial_terms(cls.factors[k])) for k in keys],terms=[dict(numerator=str(v.scalar.numerator),denominator=str(v.scalar.denominator),factors=[[ids[k],e] for k,e in sorted(v.powers.items())]) for v in values])
            Path(dump).write_text(json.dumps(record));raise SystemExit('captured final exact sum; whole identity not yet proved')
        pending=getattr(cls,'pending_sum',None)
        if pending is not None:
            if pending[0]!=getattr(cls,'current_node',None):raise ValueError('sum frontier node')
            values=pending[1];cls.pending_sum=None
        else:
            groups={}
            for v in values:
                key=tuple(sorted(v.powers.items()));groups[key]=groups.get(key,Fraction(0))+v.scalar
            values=[cls.build(c,dict(k)) for k,c in groups.items() if c]
            values.sort(key=lambda v:tuple((k,e) for k,e in sorted(v.powers.items()) if e<0))
            cls.sum_schedule=dict(mode='overlap' if os.environ.get('SPINOR_CHART_SUM_ORDER')=='overlap' and len(values)<=128 else 'balanced',cursor=0,remaining=len(values))
        if not values:return cls(0)
        checkpoint=getattr(cls,'sum_checkpoint',None)
        def persist(force=False):
            if checkpoint:checkpoint(values,force)
        # Each merge is a transaction on the complete remaining sum. A rejected
        # pair leaves all contributions intact and permits another legal pair.
        # A restored frontier already contains this exact remaining sum. Writing
        # it again before any merge can consume the entire continuation slice.
        # Fresh sums still checkpoint their initial state; later merges and
        # forced capacity stops keep their existing publication behavior.
        if pending is None:persist()
        while len(values)>1:
            from .factored_linear import reduce_coefficients
            if cls.sum_schedule.get('linear_split'):
                reduced=reduce_coefficients(cls,values,persist)
                if reduced is not None:
                    cls.sum_schedule.pop('linear_split',None)
                    return reduced
            schedule=cls.sum_schedule
            overlap=schedule['mode']=='overlap'
            if not overlap and schedule['remaining']<=1:
                schedule.update(cursor=0,remaining=len(values))
            cursor=schedule['cursor']
            pairs=((i,j) for i in range(len(values)) for j in range(i+1,len(values))) if overlap else [(cursor,cursor+1)]
            scores=[]
            for i,j in pairs:
                a,b=values[i],values[j];left=right=0.
                for key in a.powers.keys()|b.powers.keys():
                    delta=a.powers.get(key,0)-b.powers.get(key,0);cost=math.log(max(1,len(cls.factors[key])))
                    left+=max(delta,0)*cost;right+=max(-delta,0)*cost
                scores.append((max(left,right),left+right,i,j))
            merged=None
            for *_,i,j in sorted(scores):
                # Rejected internal probes need no polynomial serialization.
                # The complete remaining sum is sealed at the actual stop.
                if not values[i].addition_within_capacity(values[j]):
                    schedule['preflight_rejections']=schedule.get('preflight_rejections',0)+1
                    continue
                try:merged=values[i]+values[j]
                except FactorSumCapacity:continue
                except RuntimeError as error:
                    if not str(error).startswith('factored polynomial capacity:'):raise
                    continue
                schedule.pop('linear_split',None)
                values.pop(j);values.pop(i)
                if overlap:
                    if merged.scalar:values.append(merged)
                    schedule.update(cursor=0,remaining=len(values))
                else:
                    if merged.scalar:values.insert(i,merged)
                    schedule.update(cursor=i+bool(merged.scalar),remaining=schedule['remaining']-2)
                persist()
                break
            if merged is None and not overlap:
                # A capacity-rejected balanced pair may still have a legal
                # low-growth partner. Preserve the sum and seal this fallback.
                schedule.update(mode='overlap',cursor=0,remaining=len(values))
                continue
            if merged is None:
                reduced=reduce_coefficients(cls,values,persist)
                if reduced is not None:
                    schedule.pop('linear_split',None)
                    return reduced
                persist(True)
                raise FactorSumCapacity(cls.snapshot(values))
            if not values:return cls(0)
        return values[0]
    @classmethod
    def merge_pending(cls,values,i,j):
        try:return values[i]+values[j]
        except FactorSumCapacity:raise FactorSumCapacity(cls.snapshot(values)) from None

    def cross_cancel(self,discard_history=False):
        value=self
        while True:
            if discard_history:type(self).factors={k:type(self).factors[k] for k in value.powers}
            positive=[k for k,e in value.powers.items() if e>0];negative=sorted((k for k,e in value.powers.items() if e<0),key=lambda k:len(type(self).factors[k]));changed=False
            for a in positive:
                for b in negative:
                    pa,pb=type(self).factors[a],type(self).factors[b];g=pa.gcd(pb)
                    if sum(map(int,g.degrees()))==0:continue
                    ea,eb=value.powers[a],-value.powers[b];rest={k:e for k,e in value.powers.items() if k not in (a,b)}
                    value=self.build(value.scalar,rest)*type(self)(pa//g)**ea*type(self)(pb//g)**(-eb)*type(self)(g)**(ea-eb);changed=True;break
                if changed:break
            if not changed:return value
    @property
    def n(self):return self.expand(self.scalar.numerator,{k:e for k,e in self.powers.items() if e>0})
    @property
    def d(self):return self.expand(self.scalar.denominator,{k:-e for k,e in self.powers.items() if e<0})

if __name__=='__main__':
    driver.Rational=Factored.fresh_context()
    try:driver.main()
    except FactorSumCapacity as error:
        import sys
        if '--output' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--output')+1])
            path.with_suffix('.pending.json').write_text(json.dumps(error.pending))
        raise
