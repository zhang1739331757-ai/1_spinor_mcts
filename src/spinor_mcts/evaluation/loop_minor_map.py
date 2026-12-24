"""Build an exact signed-momentum minor chart from source constraints only."""
import argparse,hashlib,json
from pathlib import Path
import sympy as s


def encode(v,z):
    if v.is_Integer:return dict(type='integer',value=str(v))
    if v.is_Rational:return dict(type='rational',numerator=str(v.p),denominator=str(v.q))
    if v in z:return dict(type='z',index=z.index(v)+1)
    if v.is_Add or v.is_Mul:return dict(type='add' if v.is_Add else 'multiply',children=[encode(q,z) for q in v.args])
    if v.is_Pow and v.exp.is_Integer:return dict(type='power',base=encode(v.base,z),exponent=int(v.exp))
    raise ValueError(v)


from sympy.polys.matrices import DomainMatrix

def build_map(raw,*,physical_infinity=None,pivot_columns=None):
    data=json.loads(raw);n=len(data['labels']);z=list(s.symbols(f'z1:{n+1}'))
    infinity=physical_infinity
    if infinity is not None and not (1<=infinity<=n and infinity not in data.get('references',[])):
        raise ValueError('invalid physical infinity')
    matrix=s.Matrix([r for row in data['relations'] for r in
        ([q*(0 if i+1==infinity else 1) for i,q in enumerate(map(s.Rational,row))],
         [q*(1 if i+1==infinity else z[i]) for i,q in enumerate(map(s.Rational,row))])])
    num=matrix.subs(dict(zip(z,[s.prime(21+i) for i in range(n)])))
    _,piv=num.rref();_,rows=num.T.rref()
    if pivot_columns is not None:
        requested=tuple(i-1 for i in pivot_columns)
        if len(requested)!=len(rows) or len(set(requested))!=len(requested) or any(i<0 or i>=n for i in requested):
            raise ValueError('invalid explicit pivot columns')
        piv=requested
    free=[i for i in range(n) if i not in piv]
    c=s.zeros(n,len(free))
    for j,i in enumerate(free):c[i,j]=1
    if rows:
        dm=DomainMatrix.from_Matrix(matrix)
        a=dm.extract(rows,piv);b=dm.extract(rows,free)
        numerator,denominator=a.solve_den(-b)
        domain=dm.domain
        if not denominator:raise ValueError('identically zero chart pivot')
        # Full rank follows from a nonzero r-minor and n-r independent kernel
        # columns whose free-coordinate block is denominator times identity.
        # Verify all source rows, including rows absent from sampled pivots.
        dense=[[domain.zero for _ in free] for _ in range(n)]
        numerators=numerator.to_list()
        for j,i in enumerate(free):dense[i][j]=denominator
        for j,i in enumerate(piv):dense[i]=numerators[j]
        kernel=DomainMatrix(dense,(n,len(free)),domain)
        if not (dm*kernel).is_zero_matrix:raise ValueError('full relation map failed')
        det=s.factor(domain.to_sympy(a.det()))
        if det==0:raise ValueError('identically zero chart pivot')
        field=domain.get_field()
        scale=field.one/field.convert(denominator,domain)
        solved=numerator.convert_to(field).scalarmul(scale).to_Matrix()
        for j,i in enumerate(piv):c[i,:]=solved[j,:]
    else:
        # A sampled zero rank cannot hide a nonzero symbolic source row.
        if any(v!=0 for v in matrix):raise ValueError('full relation map failed')
        det=s.Integer(1)
    record=dict(schema='source-only-minor-chart-map-v2' if infinity else 'source-only-minor-chart-map-v1',
        physical_infinity_index=infinity,input_sha256=hashlib.sha256(raw).hexdigest(),
        coefficient_matrix=[[encode(v,z) for v in row] for row in c.tolist()],
        pivot_columns=[i+1 for i in piv],free_columns=[i+1 for i in free],
        independent_rows=[i+1 for i in rows],pivot_determinant=encode(det,z),exact_momentum_map_verified=True)
    if pivot_columns is not None:record.update(schema='source-only-minor-chart-map-v3',pivot_selection='explicit-source-only')
    return record,dict(pivots=piv,free=free,determinant=str(det))

def main():
    from ..runtime.blind_launch import startup
    from ..runtime.blind_contract import require, HISTORICAL
    if not HISTORICAL:startup();require()
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--physical-infinity',type=int);p.add_argument('--pivot-columns',type=int,nargs='+');a=p.parse_args()
    record,diagnostic=build_map(a.source.read_bytes(),physical_infinity=a.physical_infinity,pivot_columns=a.pivot_columns)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(record,indent=2));print(diagnostic)
if __name__=='__main__':main()
