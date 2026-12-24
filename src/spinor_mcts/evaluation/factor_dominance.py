"""Complete two-form cost exclusion for disjoint free-ring product blocks.

Cancellation stays a globally expanded reduced fraction. Factoring stays the
complete integer-polynomial factor form. A bound excludes a representation
only when its actual Native structural cost cannot beat the retained source.
Insufficient proof/time/capacity never becomes a completed negative result.
"""
from math import prod
import time
from ..dataio.cut_structure import normalize,fragment,Builder
from ..dataio.incremental_rational import compact_reduce,compact_verify,atom,reachable

SCHEMA='contextual-component-factor-menu-dominance-v3'


class NotApplicable(Exception):pass


def decomposition(source):
    prepared=normalize(source);root=prepared.nodes[prepared.root]
    if root['type']!='multiply':
        if not any(atom(prepared.nodes[i]) is not None for i in reachable(prepared)):
            raise NotApplicable('nonconstant complete component required')
        return prepared,[prepared]
    if len(root['children'])>128:raise NotApplicable('complete top-factor incidence capacity')
    # Connected components of the complete factor/atom incidence graph.
    # Inverses and numerators sharing an atom stay in the same block.
    factors=[];parent=list(range(len(root['children'])));seen={};constants=[]
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for index,child in enumerate(root['children']):
        local=fragment(prepared,child)
        atoms={atom(local.nodes[i]) for i in reachable(local) if atom(local.nodes[i]) is not None}
        factors.append((child,atoms))
        if not atoms:constants.append(child)
        for a in sorted(atoms):
            if a in seen:
                left,right=find(index),find(seen[a]);parent[max(left,right)]=min(left,right)
            else:seen[a]=index
    groups={}
    for index,(child,atoms) in enumerate(factors):
        if atoms:groups.setdefault(find(index),[]).append(child)
    if not groups or len(groups)>128:raise NotApplicable('complete component capacity')
    ordered=list(groups.values());ordered[0]=constants+ordered[0];blocks=[]
    builder=Builder();mapping=builder.import_dag(prepared)
    for children in ordered:
        if len(children)==1:local=fragment(prepared,children[0])
        else:local=builder.export(prepared,builder.mul(mapping[i] for i in children))
        blocks.append(local)
    return prepared,blocks


def encode_factor(polynomial,n,d):
    if polynomial==n:return dict(root='numerator')
    if polynomial==d:return dict(root='denominator')
    return dict(terms=[[[int(k) for k in m],str(int(q))] for m,q in sorted(polynomial.to_dict().items())])


def polynomial_cost_lower_bound(polynomial):
    """Expanded Native Add retains every monomial's distinct variable leaves.

    Numeric contents/signs can move outside the polynomial, so ignore them.
    The existing codec does not refactor an expanded polynomial Add. Positive
    powers retain their base leaf; DAG sharing does not reduce expanded C.
    """
    terms=polynomial.to_dict()
    return sum(max(1,sum(int(e)>0 for e in powers)) for powers in terms)+(len(terms)>1)


def variable_leaves(polynomial):
    return sum(sum(int(e)>0 for e in powers) for powers in polynomial.to_dict())


def metric_scope(source,context,check):
    """Bind a whole problem or the actual enclosing source and occurrence.

    Local C dominance alone cannot exclude a representation: merging can
    cancel an outside term. For a regional request require >2*S variable
    leaves, with S the entire old source's expanded Native C. Builder has no
    distributive expansion or symbolic power cancellation. Erasing candidate
    variable leaves at a context boundary requires matching old outside
    leaves; there are at most S of these. Thus at least K-S>S leaves survive.
    Numeric contents and Add nodes are excluded from this contextual bound.
    """
    check()
    if context is False:raise NotApplicable('regional request lacks an enclosing metric certificate')
    if context is None:return dict(kind='whole-source-native-C',required_bound=source.stats()['expanded_structure_nodes'])
    if type(context) is not dict or set(context)!={'source','region'}:raise ValueError('closed enclosing factor metric context')
    from ..dataio.cut_dag import CutDAG
    from ..dataio.bridge_regions import extract_region
    enclosing=CutDAG(context['source']);local=extract_region(enclosing,context['region'])
    if local.record!=source.record:raise ValueError('factor metric context does not extract the actual source')
    from ..dataio.structural_syntax import same_commutative_syntax
    if not same_commutative_syntax(normalize(enclosing),enclosing,check):
        raise NotApplicable('contextual variable-leaf proof requires the normalized actual enclosing source')
    whole=context['region'].get('kind')=='whole' and context['region']['occurrence']==[] and 'positions' not in context['region']
    S=enclosing.stats()['expanded_structure_nodes']
    return dict(kind='whole-source-native-C' if whole else 'enclosing-variable-leaf-budget-v1',
        enclosing_source=enclosing.digest,enclosing_C=S,required_bound=S if whole else 2*S+2)


def factorization(value,n,d,check):
    check();unit,factors=value.factor();rows=[];costs=[];leaves=[];rebuilt=value.context().constant(unit)
    for polynomial,exponent in factors:
        check();rebuilt*=polynomial**exponent
        rows.append(dict(polynomial=encode_factor(polynomial,n,d),exponent=int(exponent)))
        costs.append(polynomial_cost_lower_bound(polynomial))
        leaves.append(variable_leaves(polynomial))
    if rebuilt!=value:raise ValueError('exact factor multiplication residual')
    return dict(unit=str(int(unit)),factors=rows),[len(f) for f,e in factors],costs,leaves


def exclusion_bounds(rows,scope):
    # Pairwise disjoint variable sets and separately reduced nonzero blocks
    # rule out cross-block polynomial cancellation or monomial collisions.
    if scope['kind']=='enclosing-variable-leaf-budget-v1':
        def expanded_leaves(terms,leaves):
            return sum(r[leaves]*prod(s[terms] for j,s in enumerate(rows) if j!=i) for i,r in enumerate(rows))
        cancel=max(expanded_leaves('numerator_terms','numerator_variable_leaves'),expanded_leaves('denominator_terms','denominator_variable_leaves'))
        factor=max([0]+[cost for r in rows for key in ('numerator_factor_variable_leaves','denominator_factor_variable_leaves') for cost in r[key]])
        return cancel,factor
    cancel=max(prod(r['numerator_terms'] for r in rows),prod(r['denominator_terms'] for r in rows),
        max(r['cancel_polynomial_C_lower_bound'] for r in rows))
    # Native from_sympy/Builder does not refactor a polynomial Add. Distinct
    # monomials remain distinct summands. Power nodes retain the entire base.
    factor=max([1]+[cost for r in rows for key in ('numerator_factor_C_lower_bounds','denominator_factor_C_lower_bounds') for cost in r[key]])
    return cancel,factor


def produce(source,check=lambda:None,*,metric_context=None,material=None):
    started=time.monotonic();scope=metric_scope(source,metric_context,check);prepared,blocks=decomposition(source);rows=[]
    for local in blocks:
        cached=material.get(local) if material is not None else None
        if cached is not None:
            check();rows.append(cached);continue
        check();engine,(n,d),trace=compact_reduce(local,check)
        if not n:raise NotApplicable('nonzero blocks required for exclusion')
        gcd=n.gcd(d)
        if not gcd.is_constant():raise ValueError('reduced local fraction required')
        nf,nt,nc,nv=factorization(n,n,d,check);df,dt,dc,dv=factorization(d,n,d,check)
        rows.append(dict(source=local.digest,trace=trace,numerator=nf,denominator=df,
            numerator_terms=len(n),denominator_terms=len(d),numerator_factor_terms=nt,denominator_factor_terms=dt,
            numerator_factor_C_lower_bounds=nc,denominator_factor_C_lower_bounds=dc,
            numerator_variable_leaves=variable_leaves(n),denominator_variable_leaves=variable_leaves(d),
            numerator_factor_variable_leaves=nv,denominator_factor_variable_leaves=dv,
            cancel_polynomial_C_lower_bound=max(polynomial_cost_lower_bound(n),polynomial_cost_lower_bound(d))))
    cb,fb=exclusion_bounds(rows,scope);cost=source.stats()['expanded_structure_nodes']
    if min(cb,fb)<scope['required_bound']:raise NotApplicable('both complete forms not proved dominated in enclosing metric')
    return dict(kind='factor-dominance-noop-v1',source=source.digest,endpoint=source.digest,
        completion_status='completed',certificate=dict(schema=SCHEMA,prepared=prepared.digest,blocks=rows,metric_context=metric_context,metric_scope=scope,
            retained_source_C=cost,rows=[dict(representation='cancel',status='metric_dominated',native_C_lower_bound=cb),
                                       dict(representation='factor',status='metric_dominated',native_C_lower_bound=fb)],
            selection='retain-source;both-complete-forms-cannot-strictly-improve-native-C'),
        producer_seconds=time.monotonic()-started,certificate_proof_seconds=0.)


def verify(source,endpoint,proof,check=lambda:None,*,expected_metric_context=None,material=None):
    """Fresh quotient replay, reducedness, factorization and source coverage."""
    if (set(proof)!={'kind','source','endpoint','completion_status','certificate','producer_seconds','certificate_proof_seconds'}
            or proof['kind']!='factor-dominance-noop-v1' or proof['source']!=source.digest
            or proof['endpoint']!=source.digest or endpoint.record!=source.record or proof['completion_status']!='completed'):
        raise ValueError('cost-exclusion source/endpoint/status binding')
    cert=proof['certificate'];prepared,blocks=decomposition(source)
    if (set(cert)!={'schema','prepared','blocks','retained_source_C','rows','selection','metric_context','metric_scope'}
            or cert['schema']!=SCHEMA or cert['prepared']!=prepared.digest or len(cert['blocks'])!=len(blocks)
            or cert['selection']!='retain-source;both-complete-forms-cannot-strictly-improve-native-C'):
        raise ValueError('complete product-factor exclusion contract')
    if expected_metric_context is not None and cert['metric_context']!=expected_metric_context:
        raise ValueError('factor enclosing context differs from the actual Native request')
    scope=metric_scope(source,cert['metric_context'],check)
    if cert['metric_scope']!=scope:raise ValueError('factor enclosing metric budget differs')
    rows=[]
    for local,row in zip(blocks,cert['blocks']):
        check()
        if (set(row)!={'source','trace','numerator','denominator','numerator_terms','denominator_terms','numerator_factor_terms','denominator_factor_terms',
                'numerator_factor_C_lower_bounds','denominator_factor_C_lower_bounds','cancel_polynomial_C_lower_bound'}
                |{'numerator_variable_leaves','denominator_variable_leaves','numerator_factor_variable_leaves','denominator_factor_variable_leaves'}
                or row['source']!=local.digest):raise ValueError('complete original block coverage')
        cached=material.get(local,row) if material is not None else None
        if cached is not None:
            rows.append(cached);continue
        ctx,(n,d)=compact_verify(local,row['trace'],check)
        if not n or not n.gcd(d).is_constant():raise ValueError('nonzero reduced block not independently established')
        # Recompute the full factorization from independently reconstructed
        # polynomials, then check its exact multiplication and claimed counts.
        nf,nt,nc,nv=factorization(n,n,d,check);df,dt,dc,dv=factorization(d,n,d,check)
        actual=dict(source=local.digest,trace=row['trace'],numerator=nf,denominator=df,
            numerator_terms=len(n),denominator_terms=len(d),numerator_factor_terms=nt,denominator_factor_terms=dt,
            numerator_factor_C_lower_bounds=nc,denominator_factor_C_lower_bounds=dc,
            numerator_variable_leaves=variable_leaves(n),denominator_variable_leaves=variable_leaves(d),
            numerator_factor_variable_leaves=nv,denominator_factor_variable_leaves=dv,
            cancel_polynomial_C_lower_bound=max(polynomial_cost_lower_bound(n),polynomial_cost_lower_bound(d)))
        if row!=actual:raise ValueError('independent factor form or term count differs')
        if material is not None:material._admit_independently_replayed(local,actual)
        rows.append(actual)
    cb,fb=exclusion_bounds(rows,scope);cost=source.stats()['expanded_structure_nodes']
    expected=[dict(representation='cancel',status='metric_dominated',native_C_lower_bound=cb),
              dict(representation='factor',status='metric_dominated',native_C_lower_bound=fb)]
    if cert['rows']!=expected or type(cert['retained_source_C']) is not int or cert['retained_source_C']!=cost or min(cb,fb)<scope['required_bound']:
        raise ValueError('independent full-menu cost exclusion failed')
    check();return endpoint
