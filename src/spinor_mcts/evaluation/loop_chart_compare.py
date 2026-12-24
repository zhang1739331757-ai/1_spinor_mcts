"""Conservative exact comparison of two already computed chart expressions.

No factorization is required: a mismatch is inconclusive, not inequality.
"""
import argparse
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path


def compare(paths):
    from flint import fmpz_mpoly_ctx
    start=time.monotonic()
    data=[json.loads(p.read_text()) for p in paths]
    settings=['variables','gauge','square_gauge','physical_infinity_index',
              'certificate_sha256','little_group_weights']
    assert all(data[0][k]==data[1][k] for k in settings), 'chart mismatch'
    ctx=fmpz_mpoly_ctx.get(['v'+str(i) for i in range(len(data[0]['variables']))])
    def canonical(d):
        r=d['factored_result'];scalar=Fraction(int(r['numerator']),int(r['denominator']));factors={}
        for q in r['factors']:
            poly=ctx.from_dict({tuple(t['powers']):int(t['coefficient']) for t in q['terms']})
            content,primitive=poly.primitive()
            assert content, 'zero factors need separate handling'
            if primitive.leading_coefficient()<0:content=-content;primitive=-primitive
            scalar*=Fraction(int(content))**q['exponent']
            if primitive==ctx.constant(1):continue
            key=str(primitive);factors[key]=factors.get(key,0)+q['exponent']
        return scalar,{k:v for k,v in factors.items() if v}
    a,b=map(canonical,data)
    return dict(schema='source-candidate-exact-chart-comparison-v1',
                bindings=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                matching_chart_settings=True,equal_canonical_factored_rational_functions=a==b,
                scalars=[str(a[0]),str(b[0])],factor_counts=[len(a[1]),len(b[1])],
                seconds=time.monotonic()-start,pointwise_domain_proven=False,
                mismatch_means='inconclusive')


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,nargs=2,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=compare(a.inputs);a.output.write_text(json.dumps(r,indent=2));print(r)


if __name__=='__main__':main()
