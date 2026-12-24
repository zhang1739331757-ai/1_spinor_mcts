"""Source-guard rank certificates for extending generic-chart identities.

This does not make new endpoint poles pointwise evaluable. The cycle case
combines exact checks with the explicitly stated algebraic dimension argument;
it is not presented as a formal proof-assistant certificate.
"""
from functools import lru_cache
from itertools import combinations


def bracket_guards(source):
    result={}
    for i,n in enumerate(source.nodes):
        if n['type']=='power' and n['exponent']<0:
            b=source.nodes[n['base']]
            if b['type']=='bracket':result.setdefault((b['kind'],*sorted(b['labels'])),[]).append(i)
    return result


def full_rank(source):
    import sympy as s
    rows=source.record['relations'];labels=source.record['labels'];n=len(labels);guards=bracket_guards(source)
    angle_pairs={(labels.index(a),labels.index(b)) for kind,a,b in guards if kind=='a'}
    def find(remaining,used,chosen):
        if not remaining:return chosen
        for row in remaining:
            eligible=[i for i in range(n) if i not in used and rows[row][i] and all(not rows[r][i] for r in remaining if r!=row)]
            for i,j in combinations(eligible,2):
                if (i,j) not in angle_pairs and (j,i) not in angle_pairs:continue
                result=find(tuple(r for r in remaining if r!=row),used|{i,j},chosen+[(row,i,j)])
                if result is not None:return result
        return None
    chosen=find(tuple(range(len(rows))),set(),[])
    if chosen is None:return None
    x=s.symbols(f'x0:{n}');y=s.symbols(f'y0:{n}')
    matrix=s.Matrix([[c*v for c,v in zip(row,coordinate)] for row in rows for coordinate in (x,y)])
    columns=[i for row,a,b in chosen for i in (a,b)]
    determinant=s.factor(matrix[:,columns].det());product=s.prod(rows[r][a]*rows[r][b]*(x[a]*y[b]-x[b]*y[a]) for r,a,b in chosen)
    ratio=s.cancel(determinant/product)
    if not ratio.is_Rational or ratio==0:raise ValueError('rank minor product identity failed')
    return dict(schema='factor-source-guard-full-rank-v1',source=source.digest,rank=2*len(rows),columns=[i+1 for i in columns],
        determinant=str(determinant),product_scale=str(ratio),pairs=[[labels[a],labels[b]] for _,a,b in chosen],
        guard_nodes=[guards[('a',*sorted((labels[a],labels[b])))] for _,a,b in chosen],
        exact_polynomial_identity=True,source_domain_irreducible=True,
        argument='A source-guard nonzero maximal minor gives an affine kernel bundle over a nonempty irreducible angle open set; further source guards localize this domain.',
        pointwise_endpoint_evaluation_on_all_source_points_proven=False)


def cycle_strata(source):
    import sympy as s
    labels=['l1','l2','l3','l4','l5','l6','p1','p2','p3','p4','p5']
    rows=[[1,1,0,0,0,0,1,1,1,0,0],[-1,-1,-1,-1,0,0,0,0,0,0,0],
          [0,0,1,1,1,1,0,0,0,0,0],[0,0,0,0,-1,-1,0,0,0,1,1]]
    if source.record['labels']!=labels or source.record['relations']!=rows:return None
    guards=bracket_guards(source)
    required=[('a','p1','p2'),('a','l5','p4'),('s','l5','p4')]
    if any(key not in guards for key in required):return None
    groups=[[1,1,0,0,0,0,0,0,0,0,0],[0,0,-1,-1,0,0,0,0,0,0,0],
            [0,0,0,0,1,1,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,1,1]]
    relations=s.Matrix(rows)
    for a,b in zip(groups,groups[1:]):
        difference=s.Matrix([i-j for i,j in zip(a,b)])
        solution=relations.T.gauss_jordan_solve(difference)[0]
        if relations.T*solution!=difference:raise ValueError('common momentum equality')
    x=s.symbols('x0:11');y=s.symbols('y0:11');u=s.symbols('u0:11');v=s.symbols('v0:11');t=s.Symbol('t',nonzero=True)
    @lru_cache(None)
    def evaluate(i):
        q=source.nodes[i];kind=q['type']
        if kind=='rational':return s.Rational(q['numerator'],q['denominator'])
        if kind=='bracket':
            a,b=[labels.index(z) for z in q['labels']]
            lhs,rhs=(x,y) if q['kind']=='a' else (u,v)
            return lhs[a]*rhs[b]-lhs[b]*rhs[a]
        if kind=='add':return s.Add(*(evaluate(j) for j in q['children']))
        if kind=='multiply':return s.Mul(*(evaluate(j) for j in q['children']))
        if kind=='power':return evaluate(q['base'])**q['exponent']
        raise ValueError('parameter in source denominator')
    substitutions={x[10]:t*x[9],y[10]:t*y[9],u[10]:-u[9]/t,v[10]:-v[9]/t}
    zero_guard=None
    for i,q in enumerate(source.nodes):
        if q['type']=='power' and q['exponent']<0 and source.nodes[q['base']]['type']=='add':
            if s.cancel(evaluate(q['base']).subs(substitutions))==0:zero_guard=i;break
    if zero_guard is None:return None
    rank_classes=[];pairs=((0,1),(2,3),(4,5),(9,10));z=s.Symbol('z')
    for mask in range(16):
        angles=[(s.Integer(1),s.Integer(i+2)) for i in range(11)]
        angles[6]=(1,0);angles[7]=(0,1)
        for k,(a,b) in enumerate(pairs):
            angles[a]=(1,z) if mask&(1<<k) else (1,0)
            angles[b]=(2,2*z) if mask&(1<<k) else (0,1)
        matrix=s.Matrix([[row[i]*angles[i][component] for i in range(11)] for row in rows for component in (0,1)])
        m=mask.bit_count();expected=8-max(0,m-1);rank=matrix.rank()
        if rank!=expected:raise ValueError('cycle dual-rank class differs')
        rank_classes.append(dict(mask=mask,rank=rank,rank_one_pairs=m))
    return dict(schema='factor-source-cycle-strata-v1',source=source.digest,group_equalities_verified=True,groups=groups,
        zero_common_momentum_excluded_by_source_guard=zero_guard,guard_substitution_exactly_zero=True,
        mandatory_guards={str(k):guards[k] for k in required},rank_classes=rank_classes,
        generic_dimension=28,minimum_component_dimension=28,exceptional_stratum_dimension_bound=27,
        source_domain_irreducible=True,
        proof_kind='exact source checks plus explicit algebraic dimension argument',
        argument='P is nonzero on the source domain. Rank-one angle pairs have the common column line of P. With m>=2 such pairs the angle codimension is at least 2m-1, and the two dotted fibers gain 2(m-1) dimensions. Thus the low-rank locus has dimension <=27. Every component of 16 equations in 44 variables has dimension >=28. It cannot be a separate component; the full-rank kernel bundle has one irreducible closure.',
        rank_class_scope='Representatives preserve the complete dual annihilator constraints, not numerical kinematic sampling.',
        pointwise_endpoint_evaluation_on_all_source_points_proven=False)


def certify(source):
    return full_rank(source) or cycle_strata(source) or dict(schema='factor-source-domain-unresolved-v1',source=source.digest,
        source_domain_irreducible=False,pointwise_endpoint_evaluation_on_all_source_points_proven=False)
