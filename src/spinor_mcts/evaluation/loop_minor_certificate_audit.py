"""Independent exact chart-map/domain audit; CAS identity is a separate claim."""
import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sympy as s


def audit(source_path, certificate_path, gauge_result_path=None):
    raw=source_path.read_bytes(); data=json.loads(raw); cert=json.loads(certificate_path.read_text())
    result=json.loads(gauge_result_path.read_text()) if gauge_result_path else None
    if result:assert result['source_sha256']==hashlib.sha256(raw).hexdigest() and result['certificate_sha256']==hashlib.sha256(certificate_path.read_bytes()).hexdigest()
    else:assert cert['input_sha256']==hashlib.sha256(raw).hexdigest()
    n=len(data['labels']); z=s.symbols(f'z1:{n+1}'); t=s.symbols(f't1:{n+1}')
    def decode(q):
        kind=q['type']
        if kind=='integer':return s.Integer(q['value'])
        if kind=='rational':return s.Rational(q['numerator'],q['denominator'])
        if kind in ('z','t'):return {'z':z,'t':t}[kind][q['index']-1]
        if kind=='minor':return s.Symbol('m'+'_'.join(map(str,q['indices'])))
        if kind=='x':return s.Symbol('x'+str(q['index']))
        if kind=='add':return s.Add(*(decode(c) for c in q['children']))
        if kind=='multiply':return s.Mul(*(decode(c) for c in q['children']))
        if kind=='power':return decode(q['base'])**q['exponent']
        raise ValueError(f'unsupported AST {kind}')
    infinity=cert.get('physical_infinity_index')
    matrix=s.Matrix([r for row in data['relations'] for r in ([v*(0 if i+1==infinity else 1) for i,v in enumerate(map(s.Rational,row))],[v*(1 if i+1==infinity else z[i]) for i,v in enumerate(map(s.Rational,row))])])
    c=s.Matrix([[decode(q) for q in row] for row in cert['coefficient_matrix']])
    gauge={z[q['index']-1]:s.Integer(q['value']) for q in result.get('gauge',[])} if result else {}
    matrix=matrix.subs(gauge);c=c.subs(gauge)
    free=[i-1 for i in cert['free_columns']]; piv=[i-1 for i in cert['pivot_columns']]; rows=[i-1 for i in cert['independent_rows']]
    assert sorted(free+piv)==list(range(n)) and len(set(free+piv))==n
    assert c.shape==(n,len(free)) and c[free,:]==s.eye(len(free))
    assert all(s.cancel(v)==0 for v in matrix*c)
    determinant=s.factor(matrix.extract(rows,piv).det())
    assert determinant!=0 and s.cancel(determinant-decode(cert['pivot_determinant']).subs(gauge))==0
    # Reconstruct physical spinors at the certificate's exact rational witness.
    zs=[gauge.get(z[i],s.prime(21+i)) for i in range(n)]; ts=[s.prime(61+i) for i in range(n)]
    cw=c.subs(dict(zip(z,zs)))
    u=s.Matrix([s.prime(102+2*i) for i in range(len(free))]); v=s.Matrix([s.prime(103+2*i) for i in range(len(free))]); 
    if result and result.get('square_gauge'):u[0],v[0],u[1],v[1]=1,0,0,1
    cu=cw*u; cv=cw*v
    labels={name:i for i,name in enumerate(data['labels'])}
    @lru_cache(None)
    def value(i):
        q=data['nodes'][i];kind=q['type']
        if kind=='rational':return Fraction(int(q['numerator']),int(q['denominator']))
        if kind=='parameter':raise ValueError('parameter in domain witness')
        if kind=='bracket':
            a,b=[labels[k] for k in q['labels']]
            infinity=cert.get('physical_infinity_index') or (result.get('reference_infinity') if result else None)
            angle=-1 if a+1==infinity else 1 if b+1==infinity else zs[b]-zs[a]
            return Fraction(ts[a]*ts[b]*angle if q['kind']=='a' else (cu[a]*cv[b]-cv[a]*cu[b])/(ts[a]*ts[b]))
        if kind=='add':return sum(value(j) for j in q['children'])
        if kind=='multiply':
            out=Fraction(1)
            for j in q['children']:out*=value(j)
            return out
        if kind=='power':return value(q['base'])**q['exponent']
        raise ValueError(kind)
    denominators=sorted({q['base'] for q in data['nodes'] if q['type']=='power' and q['exponent']<0})
    if not result and 'denominator_nodes' in cert:assert sorted(i-1 for i in cert['denominator_nodes'])==denominators
    domain=[value(i) for i in denominators]
    assert all(domain)
    # This audits a nonempty source/chart domain. It does not independently
    # recompute the large rational identity evaluated by Wolfram.
    return dict(schema='independent-minor-chart-map-audit-v1',source_sha256=hashlib.sha256(raw).hexdigest(),certificate_sha256=hashlib.sha256(certificate_path.read_bytes()).hexdigest(),exact_momentum_map_verified=True,pivot_determinant=str(determinant),free_labels=[data['labels'][i] for i in free],matrix_rank=len(piv),source_denominators=len(domain),nonempty_domain_witness_verified=True,source_denominator_values=[str(v) for v in domain],cas_result_is_zero=result['exact_coordinate_zero'] if result else (decode(cert['result'])==0 if 'result' in cert else None),cas_identity_independently_recomputed=False,global_lifting_accepted=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gauge-result',type=Path);a=p.parse_args();r=audit(a.source,a.certificate,a.gauge_result);a.output.write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='source_denominator_values'}))
if __name__=='__main__':main()
