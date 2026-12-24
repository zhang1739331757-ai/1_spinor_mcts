"""Exact free-component chart for a complete collection of momentum rows.

The chart adds no assumptions: its determinant must already follow from
both complete nonzero conjunctions. Original rows remain in the contract.
This producer alone grants neither Native ownership nor statistics.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import lcm
from types import SimpleNamespace
from .native_predicate_codec import Field


def build(field, transformed, *, check=lambda: None):
    import sympy as s
    import flint
    labels=field.labels; rows=field.rows
    if transformed.labels!=labels or transformed.rows!=rows:
        raise ValueError('complete multirow chart carriers differ')
    # Select independent ORIGINAL rows. Elimination does not replace the
    # registered primitive generators or change their finite action domain.
    echelon=[]; selected=[]
    for index,row in enumerate(rows):
        check(); residual=list(row)
        for pivot,basis in echelon:
            q=residual[pivot]
            residual=[a-q*b for a,b in zip(residual,basis)]
        pivot=next((i for i,q in enumerate(residual) if q),None)
        if pivot is not None:
            q=residual[pivot]; echelon.append((pivot,[v/q for v in residual]));selected.append(index)
    rank=len(selected); k=2*rank; n=len(labels)
    if not rank or k>=n:
        raise ValueError('no nonsingular generic multirow momentum chart with free tildes')
    if k>10:
        raise OverflowError('complete multirow determinant arithmetic capacity')
    arithmetic=Field(labels,[[str(q) for q in row] for row in rows],check=check)
    variables=[(kind,p,i) for kind in ('a','s') for p in labels for i in (0,1)]
    position={atom:i for i,atom in enumerate(variables)}
    ctx=flint.fmpz_mpoly_ctx.get(['component_'+str(i) for i in range(len(variables))])
    factor_cache={}
    def factor_keys(polynomial):
        key=tuple(sorted(polynomial.items()))
        if key in factor_cache:return factor_cache[key]
        arithmetic.charge(1);denominator=1
        for q in polynomial.values():
            denominator=lcm(denominator,q.denominator)
            if denominator.bit_length()>32768:raise OverflowError('complete determinant coefficient capacity')
        raw={}
        for monomial,q in polynomial.items():
            powers=[0]*len(variables)
            for atom in monomial:powers[position[atom]]+=1
            raw[tuple(powers)]=q.numerator*(denominator//q.denominator)
        constant,parts=ctx.from_dict(raw).factor();rebuilt={():Q(int(constant),denominator)};keys=set();proof=[]
        for part,exponent in parts:
            check()
            if type(exponent) is not int or not 1<=exponent<=128:raise ValueError('complete positive determinant factors required')
            component={tuple(sorted(atom for atom,power in zip(variables,powers) for _ in range(power))):Q(int(q))
                       for powers,q in part.to_dict().items()}
            for _ in range(exponent):rebuilt=arithmetic.mul_poly(rebuilt,component)
            leading=component[min(component)]
            keys.add(tuple(sorted((m,q/leading) for m,q in component.items())))
            proof.append(dict(exponent=exponent,polynomial=[dict(variables=[list(a) for a in m],coefficient=str(q)) for m,q in sorted(component.items())]))
        if rebuilt!=polynomial:raise ValueError('independent determinant factor product differs')
        result=(keys,dict(content=str(Q(int(constant),denominator)),factors=proof,independent_product_residual_zero=True))
        factor_cache[key]=result;return result
    common=field.nonzero & transformed.nonzero;implied=set();common_proofs=[]
    for polynomial in sorted(common):
        keys,proof=factor_keys(dict(polynomial));implied.update(keys);common_proofs.append(proof)
    # A_(g,alpha),i = c_gi lambda_i,alpha; the two tilde components
    # solve independent linear systems with exactly this same matrix.
    A=[[arithmetic.mul(arithmetic.constant(rows[g][j]),arithmetic.variable('a',labels[j],alpha))[0]
        for j in range(n)] for g in selected for alpha in (0,1)]
    def determinant(columns):
        memo={0:{():Q(1)}}
        def minor(mask):
            if mask in memo:return memo[mask]
            arithmetic.charge(1);row=k-mask.bit_count();out={};ordinal=0
            for column in range(k):
                if not mask&(1<<column):continue
                term=arithmetic.mul_poly(A[row][columns[column]],minor(mask^(1<<column)))
                if ordinal%2:term={m:-q for m,q in term.items()}
                out=arithmetic.add_poly(out,term);ordinal+=1
            memo[mask]=out;return out
        return minor((1<<k)-1)
    pivot=None;det=None;det_proof=None;attempts=0
    for columns in combinations(range(n),k):
        arithmetic.charge(1);attempts+=1
        if attempts>1024:raise OverflowError('complete multirow chart pivot search capacity;domain remains unknown')
        candidate=determinant(columns)
        if not candidate:continue
        keys,proof=factor_keys(candidate)
        if keys<=implied:pivot=columns;det=candidate;det_proof=proof;break
    if pivot is None:raise ValueError('both complete domains must already imply a multirow chart pivot')
    lam=[list(s.symbols('lambda_'+str(i)+'_0 lambda_'+str(i)+'_1')) for i in range(n)]
    raw_atoms={('a',p,j):lam[i][j] for i,p in enumerate(labels) for j in (0,1)}
    def symbolic(poly):
        return sum((s.Rational(q.numerator,q.denominator)*s.prod(raw_atoms[a] for a in m) for m,q in poly.items()),s.Integer(0))
    matrix=s.Matrix([[symbolic(A[i][j]) for j in pivot] for i in range(k)])
    determinant_expression=symbolic(det);check()
    if s.expand(matrix.det(method='domain-ge')-determinant_expression)!=0:
        raise ValueError('independent multirow determinant residual is nonzero')
    inverse=matrix.inv(method='DM');check()
    for i in range(k):
        for j in range(k):
            check()
            if s.cancel(sum(matrix[i,q]*inverse[q,j] for q in range(k))-(1 if i==j else 0))!=0:
                raise ValueError('complete multirow inverse residual is nonzero')
    free=[j for j in range(n) if j not in pivot];tilde=[None]*n;parameters=[x for pair in lam for x in pair]
    for j in free:
        tilde[j]=list(s.symbols('tilde_'+str(j)+'_0 tilde_'+str(j)+'_1'));parameters.extend(tilde[j])
    for beta in (0,1):
        right=s.Matrix([-sum(symbolic(A[i][j])*tilde[j][beta] for j in free) for i in range(k)])
        solution=inverse*right
        for i,j in enumerate(pivot):
            if tilde[j] is None:tilde[j]=[None,None]
            tilde[j][beta]=solution[i]
    # Check EVERY original row, including duplicates/dependent generators.
    for row in rows:
        for alpha in (0,1):
            for beta in (0,1):
                check()
                residual=sum(s.Rational(q.numerator,q.denominator)*lam[i][alpha]*tilde[i][beta] for i,q in enumerate(row))
                if s.cancel(residual)!=0:raise ValueError('complete original momentum row reconstruction failed')
    required=Field(labels,[[str(q) for q in row] for row in rows],check=check);required.nz((det,required.one))
    record=dict(schema='complete-multirow-free-component-spinor-chart-v1',labels=labels,
        relations=[[str(q) for q in row] for row in rows],independent_original_rows=selected,
        pivot_columns=list(pivot),free_columns=free,parameters=list(map(str,parameters)),
        determinant_factor_proof=det_proof,common_domain_factor_proofs=common_proofs,
        complete_original_rows_reconstructed=True,independent_determinant_and_inverse_verified=True,
        all_parameters_free=True,new_nonzero_assumptions=0,pivot_search_attempts=attempts,
        arithmetic_work=arithmetic.work,domain_unknown_on_capacity=True)
    return SimpleNamespace(labels=labels,lam=lam,tilde=tilde,parameters=parameters,
        scales=[],pivot=determinant_expression,record=record),required
