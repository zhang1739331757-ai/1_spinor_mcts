"""Source-only exact rational minor chart evaluated independently using FLINT."""
import argparse,hashlib,json,time,sys,os
from pathlib import Path
import flint
from flint import fmpz_mpoly
try:
    from flint import coerce_fmpz_mpolys
except ImportError:
    def coerce_fmpz_mpolys(*values):
        from flint import fmpz_mpoly_ctx
        ctx=next((v.context() for v in values if isinstance(v,fmpz_mpoly)),fmpz_mpoly_ctx.get(['constant']))
        return ctx,[v if isinstance(v,fmpz_mpoly) else ctx.constant(v) for v in values]

def polynomial_generators(n):
    if hasattr(fmpz_mpoly,'gens'):return fmpz_mpoly.gens(n)
    from flint import fmpz_mpoly_ctx
    return fmpz_mpoly_ctx.get(['v'+str(i) for i in range(n)]).gens()

def polynomial_terms(poly):
    if hasattr(poly,'terms'):return [dict(coefficient=str(c),powers=list(map(int,e))) for e,c in poly.terms()]
    return [dict(coefficient=str(poly.coefficient(i)),powers=list(map(int,poly.exponent_tuple(i)))) for i in range(len(poly))]

class Rational:
    def __init__(self,n,d=1):
        _,(n,d)=coerce_fmpz_mpolys(n,d)
        if not d:raise ZeroDivisionError('chart denominator identically zero')
        if not n:self.n,self.d=n*0,d*0+1;return
        g=n.gcd(d)
        self.n,self.d=n//g,d//g
        if sum(len(v) for v in (self.n,self.d) if hasattr(v,'exponent_tuple'))>500000:raise RuntimeError('polynomial capacity')
    @staticmethod
    def coerce(v):return v if isinstance(v,Rational) else Rational(v)
    def __add__(self,v):
        v=self.coerce(v)
        if self.d==v.d:return Rational(self.n+v.n,self.d)
        g=self.d.gcd(v.d)
        return Rational(self.n*(v.d//g)+v.n*(self.d//g),(self.d//g)*v.d)
    __radd__=__add__
    def __neg__(self):return Rational(-self.n,self.d)
    def __sub__(self,v):return self+-self.coerce(v)
    def __mul__(self,v):
        v=self.coerce(v)
        g=self.n.gcd(v.d);h=v.n.gcd(self.d)
        return Rational((self.n//g)*(v.n//h),(self.d//h)*(v.d//g))
    __rmul__=__mul__
    def __pow__(self,k):return Rational(self.n**k,self.d**k) if k>=0 else Rational(self.d**(-k),self.n**(-k))


def solve(source,certificate,output,map_source=None,angle_gauge=False,square_gauge=False,angle_gauge_indices=None,reference_infinity=False,checkpoint=None,checkpoint_binding=None):
    implementation_paths=[Path(__file__),Path(sys.modules[Rational.__module__].__file__)]
    if hasattr(Rational,'snapshot'):
        implementation_paths.extend(Path(__file__).with_name(name) for name in ('factored_linear.py','coefficient_frontier.py'))
    if checkpoint:implementation_paths.append(Path(__file__).with_name('chart_frontier.py'))
    implementation={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in implementation_paths}
    start=time.monotonic();data=json.loads(source.read_text());cert=json.loads(certificate.read_text());assert cert['input_sha256']==hashlib.sha256((map_source or source).read_bytes()).hexdigest()
    if map_source:
        origin=json.loads(map_source.read_text());assert all(data[k]==origin[k] for k in ['labels','relations','references'])
    physical_infinity=cert.get('physical_infinity_index');infinity=physical_infinity or (data['references'][0] if reference_infinity and len(data.get('references',[]))==1 else None)
    assert not (physical_infinity and reference_infinity)
    if reference_infinity:
        assert infinity is not None
        assert not any(q['type']=='bracket' and q['kind']=='s' and data['labels'][infinity-1] in q['labels'] for q in data['nodes'])
    n=len(data['labels']);f=len(cert['free_columns']);pairs=[(a,b) for a in range(1,f+1) for b in range(a+1,f+1)];gens=polynomial_generators(n+(2*f if square_gauge else len(pairs)));zs=[Rational(g) for g in gens[:n]]
    variables=['z'+str(i) for i in range(1,n+1)]
    if square_gauge:
        assert f>=2
        u=[Rational(g) for g in gens[n:n+f]];v=[Rational(g) for g in gens[n+f:]];u[0],v[0],u[1],v[1]=map(Rational,[1,0,0,1]);ms={(a,b):u[a-1]*v[b-1]-u[b-1]*v[a-1] for a,b in pairs};variables+=['u'+str(i) for i in range(1,f+1)]+['v'+str(i) for i in range(1,f+1)]
    else:ms={p:Rational(g) for p,g in zip(pairs,gens[n:])};variables+=['minor'+str(a)+'_'+str(b) for a,b in pairs]
    gauge=cert.get('angle_gauge',[])
    if angle_gauge:
        selected=angle_gauge_indices or [i for i in range(1,n+1) if i not in data.get('references',[])][-3:];assert len(set(selected))==(2 if infinity else 3) and all(1<=i<=n and i!=infinity for i in selected);gauge=[dict(index=i,value=v) for i,v in zip(selected,[0,1,-1])]
    for row in gauge:zs[row['index']-1]=Rational(row['value'])
    def decode(q):
        k=q['type']
        if k=='integer':return Rational(int(q['value']))
        if k=='rational':return Rational(int(q['numerator']),int(q['denominator']))
        if k=='z':return zs[q['index']-1]
        if k=='minor':return ms[tuple(q['indices'])]
        if k=='power':return decode(q['base'])**q['exponent']
        if k=='add':return getattr(Rational,'sum_many',lambda xs:sum(xs,Rational(0)))(list(map(decode,q['children'])))
        if k=='multiply':
            out=Rational(1)
            for v in q['children']:out=out*decode(v)
            return out
        raise ValueError(k)
    c=[[decode(q) for q in row] for row in cert['coefficient_matrix']]
    assert len(c)==n and all(len(row)==f for row in c)
    assert sorted(cert['free_columns']+cert['pivot_columns'])==list(range(1,n+1))
    for j,i in enumerate(cert['free_columns']):
        for k in range(f):assert not (c[i-1][k]-int(j==k)).n
    assert decode(cert['pivot_determinant']).n
    # Check all original signed momentum equations in this independent engine.
    for r in data['relations']:
        for j in range(f):
            assert not sum((c[i][j]*r[i]*(0 if i+1==physical_infinity else 1) for i in range(n)),Rational(0)).n
            assert not sum((c[i][j]*r[i]*(Rational(1) if i+1==physical_infinity else zs[i]) for i in range(n)),Rational(0)).n
    Rational.provenance=dict(source_file=str(source),certificate_file=str(certificate),map_source_file=str(map_source or source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),certificate_sha256=hashlib.sha256(certificate.read_bytes()).hexdigest(),variables=variables,gauge=gauge,reference_infinity=infinity if not physical_infinity else None,physical_infinity_index=physical_infinity,square_gauge=square_gauge,implementation=implementation)
    labels={x:i for i,x in enumerate(data['labels'])};vals=[];weights=[];brackets={}
    next_node=0;last_checkpoint=time.monotonic();live=list(range(len(data['nodes'])))
    for i,node in enumerate(data['nodes']):
        for j in node.get('children',[node['base']] if node['type']=='power' else []):live[j]=max(live[j],i)
    live[data['root']]=len(data['nodes'])
    if hasattr(Rational,'snapshot'):
        diagnostic_count=0
        def diagnostic(phase,event,fields):
            nonlocal diagnostic_count
            if diagnostic_count>1024:return
            if diagnostic_count==1024:phase,event,fields='event-limit','censored',{}
            diagnostic_count+=1
            print('arithmetic-phase '+json.dumps(dict(schema='chart-arithmetic-phase-v1',phase=phase,event=event,
                elapsed_seconds=time.monotonic()-start,**fields),sort_keys=True),flush=True)
        Rational.diagnostic=diagnostic
    if checkpoint:
        from ..runtime.blind_contract import require,owned
        from ..core.tool_task_v2 import digest
        from .chart_frontier import save as save_frontier,load as load_frontier
        owned(checkpoint)
        if not checkpoint_binding or not hasattr(Rational,'snapshot'):raise ValueError('frontier requires bound factored engine')
        frontier_binding=dict(run_id=require()['run_id'],request=checkpoint_binding,
            source=Rational.provenance['source_sha256'],certificate=Rational.provenance['certificate_sha256'],
            implementation=implementation,configuration=Rational.configuration(),gauge=gauge,
            square_gauge=square_gauge,reference_infinity=infinity,variables=variables)
        if checkpoint.exists():
            from .loop_minor_factored import arithmetic_phase
            with arithmetic_phase(Rational,'frontier-load',bytes=checkpoint.stat().st_size):
                next_node,vals,weights,brackets=load_frontier(checkpoint,frontier_binding,Rational,gens[0].context(),len(data['nodes']),live)
            if getattr(Rational,'pending_sum',None) and (next_node>=len(data['nodes']) or data['nodes'][next_node]['type']!='add'):raise ValueError('sum frontier is not an additive node')
            print('resumed arithmetic frontier',next_node,flush=True)
    for idx,q in enumerate(data['nodes']):
        if idx<next_node:continue
        Rational.current_node=idx
        if checkpoint:
            def checkpoint_sum(pending,force=False):
                nonlocal last_checkpoint
                if force or time.monotonic()-last_checkpoint>=5:
                    save_frontier(checkpoint,frontier_binding,Rational,idx,vals,weights,brackets,live,pending=pending)
                    last_checkpoint=time.monotonic()
            Rational.sum_checkpoint=checkpoint_sum
        k=q['type'];w=[0]*n
        if k=='rational':v=Rational(int(q['numerator']),int(q['denominator']))
        elif k=='bracket':
            i,j=[labels[x] for x in q['labels']];sgn=1 if q['kind']=='a' else -1;w[i]+=sgn;w[j]+=sgn;key=(q['kind'],i,j)
            if key not in brackets:
                brackets[key]=(Rational(-1) if i+1==infinity else Rational(1) if j+1==infinity else zs[j]-zs[i]) if sgn==1 else sum(((c[i][a-1]*c[j][b-1]-c[i][b-1]*c[j][a-1])*ms[a,b] for a,b in pairs),Rational(0))
            v=brackets[key]
        elif k=='power':v=vals[q['base']]**q['exponent'];w=[a*q['exponent'] for a in weights[q['base']]]
        elif k=='add':
            ws=[weights[j] for j in q['children']];assert all(a==ws[0] for a in ws),'not little-group homogeneous';w=ws[0];v=getattr(Rational,'sum_many',lambda xs:sum(xs,Rational(0)))([vals[j] for j in q['children']])
        elif k=='multiply':
            v=Rational(1);w=list(map(sum,zip(*(weights[j] for j in q['children']))))
            for j in q['children']:v=v*vals[j]
        else:raise ValueError(k)
        vals.append(v);weights.append(w)
        if checkpoint and (time.monotonic()-last_checkpoint>=5 or (idx+1)%256==0 or idx+1==len(data['nodes'])):
            save_frontier(checkpoint,frontier_binding,Rational,idx+1,vals,weights,brackets,live)
            last_checkpoint=time.monotonic()
        if idx%100==0:print(idx,len(data['nodes']),time.monotonic()-start,flush=True)
    node_dump=os.environ.get('SPINOR_CHART_NODE_DUMP')
    if node_dump:
        assert hasattr(Rational,'factors')
        selection=json.loads(Path(os.environ['SPINOR_CHART_NODE_SELECTION']).read_text());entries=[]
        for key,metadata in selection.items():
            value=vals[int(key)];entries.append(dict(node=int(key),metadata=metadata,numerator=str(value.scalar.numerator),denominator=str(value.scalar.denominator),factors=[dict(exponent=e,terms=polynomial_terms(Rational.factors[k])) for k,e in sorted(value.powers.items())]))
        with Path(node_dump).open('w') as stream:json.dump(dict(schema='source-context-invariant-chart-dictionary-v1',provenance=Rational.provenance,entries=entries,reference_access=False),stream)
    bracket_dump=os.environ.get('SPINOR_CHART_BRACKET_DUMP')
    if bracket_dump:
        assert hasattr(Rational,'factors'), 'bracket dictionary requires factored engine'
        entries=[]
        for (kind,i,j),value in sorted(brackets.items()):
            entries.append(dict(kind=kind,indices=[i,j],labels=[data['labels'][i],data['labels'][j]],numerator=str(value.scalar.numerator),denominator=str(value.scalar.denominator),factors=[dict(exponent=e,terms=polynomial_terms(Rational.factors[k])) for k,e in sorted(value.powers.items())]))
        with Path(bracket_dump).open('w') as stream:json.dump(dict(schema='source-context-bracket-chart-dictionary-v1',provenance=Rational.provenance,entries=entries,reference_access=False),stream)
    result=vals[data['root']];row=dict(schema='flint-independent-minor-replay-v2',engine=Rational.__module__+'.'+Rational.__name__,flint_version=flint.__version__,implementation=implementation,maximum_polynomial_terms=getattr(Rational,'maximum_terms',500000),sum_order=os.environ.get('SPINOR_CHART_SUM_ORDER','balanced'),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),certificate_sha256=hashlib.sha256(certificate.read_bytes()).hexdigest(),seconds=time.monotonic()-start,exact_coordinate_zero=not bool(result.scalar if hasattr(result,'scalar') else result.n),momentum_map_verified=True,little_group_weights=weights[data['root']],gauge=gauge,reference_infinity=infinity if not physical_infinity else None,physical_infinity_index=physical_infinity,square_gauge=square_gauge,global_lifting_accepted=False)
    
    export_expanded=True
    if hasattr(result,'scalar'):
        if result.scalar:result=result.cross_cancel(discard_history=True)
        row['factored_result']=dict(numerator=str(result.scalar.numerator),denominator=str(result.scalar.denominator),factors=[dict(exponent=e,terms=polynomial_terms(Rational.factors[k])) for k,e in sorted(result.powers.items())])
        estimates=[1,1]
        for k,e in result.powers.items():
            target=0 if e>0 else 1;estimates[target]*=len(Rational.factors[k])**abs(e)
        export_expanded=max(estimates)<=10000
    if export_expanded and sum(len(v) for v in (result.n,result.d))<=10000:
        row['rational_polynomial']={key:polynomial_terms(poly) for key,poly in [('numerator',result.n),('denominator',result.d)]}
    row['linear_reconstructions']=getattr(Rational,'linear_records',[])
    row['variables']=variables
    with output.open('w') as stream:json.dump(row,stream)
    print(json.dumps({k:v for k,v in row.items() if k not in ['rational_polynomial','factored_result']}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--map-source',type=Path);p.add_argument('--angle-gauge',action='store_true');p.add_argument('--square-gauge',action='store_true');p.add_argument('--angle-gauge-indices',type=int,nargs='+');p.add_argument('--reference-infinity',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--checkpoint-binding');a=p.parse_args();solve(a.source,a.certificate,a.output,a.map_source,a.angle_gauge,a.square_gauge,a.angle_gauge_indices,a.reference_infinity,a.checkpoint,a.checkpoint_binding)
if __name__=='__main__':main()
