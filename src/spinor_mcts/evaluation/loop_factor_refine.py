"""Fully factor and replay a compacted symbolic point's remaining polynomials."""
import argparse,hashlib,json,time
from fractions import Fraction
from pathlib import Path
from flint import fmpz_mpoly_ctx
from spinor_mcts.evaluation.loop_minor_flint import polynomial_terms


def refine_record(raw,check=lambda:None,report=None):
    """The CLI's exact calculation, also callable under the parent's lease."""
    start=time.monotonic();check();d=json.loads(raw);ctx=fmpz_mpoly_ctx.get(['v'+str(i) for i in range(len(d['variables']))]);record=d['factored_result'];scalar=Fraction(int(record['numerator']),int(record['denominator']));factors={};polys={};sizes=[]
    for q in record['factors']:
        check();poly=ctx.from_dict({tuple(t['powers']):int(t['coefficient']) for t in q['terms']});content,parts=poly.factor();replayed=ctx.constant(content)
        for child,e in parts:replayed*=child**e
        assert replayed==poly
        check();scalar*=Fraction(int(content))**q['exponent']
        for child,e in parts:
            key=str(child);polys[key]=child;factors[key]=factors.get(key,0)+int(e)*q['exponent']
        sizes.append(dict(before=len(poly),after=sum(len(child) for child,_ in parts)))
        if report is not None:report(sizes[-1],time.monotonic()-start)
    d['factored_result']=dict(numerator=str(scalar.numerator),denominator=str(scalar.denominator),factors=[dict(exponent=e,terms=polynomial_terms(polys[k])) for k,e in sorted(factors.items()) if e]);d['factor_refinement']=dict(input_sha256=hashlib.sha256(raw).hexdigest(),every_factorization_multiplied_back=True,sizes=sizes,seconds=time.monotonic()-start)
    check();return d


def main():
    from ..runtime.blind_launch import startup
    from ..runtime.blind_contract import require,HISTORICAL
    if not HISTORICAL:startup();require()
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=refine_record(a.input.read_bytes(),report=lambda row,elapsed:print(row,elapsed,flush=True))
    with a.output.open('w') as f:json.dump(d,f)
if __name__=='__main__':main()
