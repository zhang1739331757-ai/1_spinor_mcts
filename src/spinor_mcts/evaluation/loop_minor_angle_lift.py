"""Lift a factored angle-only gauge expression by exact little-group weights."""
import argparse,json,hashlib
from pathlib import Path
import sympy as s
from spinor_mcts.dataio.cut_dag import CutDAG


def recognize_factor(factor,coordinates,gauge):
    """Dictionary derived only from current source labels and its coordinate map."""
    for i in range(len(coordinates)):
        for j in range(i+1,len(coordinates)):
            value=(coordinates[j]-coordinates[i]).subs(gauge)
            if not value.free_symbols:continue
            ratio=s.cancel(factor/value)
            if ratio.is_Rational:return i,j,ratio
    return None


def lift(source_path,result_path,output):
    d=CutDAG.load(source_path);r=json.loads(result_path.read_text());assert r['source_sha256']==hashlib.sha256(source_path.read_bytes()).hexdigest()
    from .loop_chart_inverse import degrees_and_weights
    source_degrees,source_weights=degrees_and_weights(d.record)
    if source_degrees[1]!=0:raise ValueError('angle-only lift cannot restore a nonzero square degree; use full homogeneous inverse')
    if source_weights!=r['little_group_weights']:raise ValueError('angle lift source weights differ')
    n=len(d.record['labels']);vs=s.symbols(' '.join(r['variables']));z=vs[:n];gauge={z[q['index']-1]:s.Integer(q['value']) for q in r['gauge']};assert len(gauge) in (0,3)
    p={k:sum(int(t['coefficient'])*s.prod(v**e for v,e in zip(vs,t['powers'])) for t in rows) for k,rows in r['rational_polynomial'].items()};assert not set().union(*(v.free_symbols for v in p.values())).difference(z)
    scalar=s.Rational(1);powers={};matches=[]
    for key,sign in [('numerator',1),('denominator',-1)]:
        constant,factors=s.factor_list(p[key]);scalar*=constant**sign
        for f,e in factors:
            # SymPy may return Integer exponents; the DAG codec deliberately
            # requires built-in ints. Preserve the exact integral value.
            if int(e)!=e:raise ValueError('nonintegral bracket factor exponent')
            e=int(e)
            match=recognize_factor(f,z,gauge)
            if match is None:raise ValueError(f'not a bracket factor: {f}')
            i,j,ratio=match;powers[i,j]=powers.get((i,j),0)+e*sign;scalar*=ratio**(e*sign);matches.append(dict(factor=str(f),power=e*sign,labels=[d.record['labels'][i],d.record['labels'][j]],scale=str(ratio)))
    current=[0]*n
    for (i,j),e in powers.items():current[i]+=e;current[j]+=e
    remaining=[want-have for want,have in zip(r['little_group_weights'],current)];ids=[q['index']-1 for q in r['gauge']];assert all(v==0 for i,v in enumerate(remaining) if i not in ids)
    if ids:a,b,c=ids
    else:assert not any(remaining)
    for i,j,k in ([(a,b,c),(a,c,b),(b,c,a)] if ids else []):
        e=s.Rational(remaining[i]+remaining[j]-remaining[k],2);assert e.q==1;e=int(e)
        v=(z[j]-z[i]).subs(gauge);assert v!=0
        powers[i,j]=powers.get((i,j),0)+e;scalar/=v**e
    nodes=[dict(type='rational',numerator=str(scalar.p),denominator=str(scalar.q))];children=[0]
    for (i,j),e in sorted(powers.items()):
        if not e:continue
        nodes.append(dict(type='bracket',kind='a',labels=[d.record['labels'][i],d.record['labels'][j]]));q=len(nodes)-1
        if e!=1:nodes.append(dict(type='power',base=q,exponent=e));q=len(nodes)-1
        children.append(q)
    nodes.append(dict(type='multiply',children=children));record={**d.record,'nodes':nodes,'root':len(nodes)-1};endpoint=CutDAG(record)
    final=[0]*n;gauge_expression=scalar
    for (i,j),e in powers.items():final[i]+=e;final[j]+=e;gauge_expression*=((z[j]-z[i]).subs(gauge))**e
    assert final==r['little_group_weights'];assert s.cancel(gauge_expression-p['numerator']/p['denominator'])==0
    if degrees_and_weights(endpoint.record)!=(source_degrees,source_weights):raise ValueError('angle lift loses source bidegree or little-group weights')
    output.mkdir(parents=True,exist_ok=False);(output/'endpoint.json').write_text(json.dumps(record));(output/'lift.json').write_text(json.dumps(dict(schema='homogeneous-angle-gauge-lift-v1',source_sha256=r['source_sha256'],gauge_result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),matches=matches,little_group_weights=final,angle_degree=sum(powers.values()),scalar=str(scalar),exact_gauge_identity=True,endpoint_digest=endpoint.digest,global_lifting_accepted=False),indent=2));print(endpoint.stats())


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();lift(a.source,a.result,a.output)
if __name__=='__main__':main()
