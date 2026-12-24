"""Explicit nonzero subdomains and division-bearing spinor actions.

New denominators are admitted only in separately bound problem forks. The
fork retains every original source, relation, pole and guard. It does not
assert equality on the excluded denominator-zero locus or cover that locus.
"""
from itertools import combinations
from .context import digest,Context
from .expressions import bracket,multiply,add,power,rational,encode_dag,decode_dag,occurrences,ZERO


def nonzero_body(expression):
    if expression[0]=='multiply':
        return multiply(*(f for f in expression[1:] if f[0]!='q'))
    return expression


def guard_name(expression):
    return 'conditional-nz:'+digest(nonzero_body(expression))


def restrict_problem(problem,denominators):
    """Return a new explicitly restricted problem, never mutate the parent."""
    from .problem import GuardedProblem
    record=problem.record();context=Context.from_record(record['context'])
    added={}
    for expression in denominators:
        body=nonzero_body(expression)
        if body==ZERO:raise ValueError('cannot restrict to a zero denominator')
        if body[0]=='q':continue
        from .contextual_codec import encode_bound_dag
        name=guard_name(body);dag=encode_bound_dag(body,context,problem.source)
        if name in record['guard_dags'] and record['guard_dags'][name]!=dag:
            raise ValueError('conditional guard identifier collision')
        record['guard_dags'][name]=dag;added[name]=dag
    record['context']['original_guards']=sorted(set(context.original_guards)|set(added))
    record['provenance']['record']=dict(operation='explicit-nonzero-subdomain-v1',
        parent_problem_sha256=problem.sha256,parent_record=problem.record()['provenance']['record'],
        additional_nonzero_guards=added,pointwise_extension=False)
    result=GuardedProblem(record)
    receipt=dict(schema='spinor-egraph-nonzero-subdomain-v1',parent_problem_sha256=problem.sha256,
        restricted_problem_sha256=result.sha256,additional_nonzero_guards=added,
        scope='intersection of original domain with explicit additional nonzero conditions',
        excluded_locus_covered=False,domain_nonempty=None,physical_certified=False)
    return result,receipt


def verify_restriction(parent,restricted,receipt):
    denominators=[decode_dag(dag)[0] for dag in receipt['additional_nonzero_guards'].values()]
    expected,binding=restrict_problem(parent,denominators)
    if expected.record()!=restricted.record() or binding!=receipt:
        raise ValueError('conditional subdomain transport differs')
    return True


def ratio_parts(local,context,action):
    """Search-side numerator and denominator with an explicit typed binding."""
    if local[0]!='bracket' or action.positions or action.factor_bindings is not None or action.contraction is not None:
        raise ValueError('ratio rule requires a single bound bracket')
    if action.factor_coefficient is not None:raise ValueError('ratio rule has unrelated factor content')
    kind,a,b=local[1:]
    if action.rule=='schouten-ratio-v1':
        if action.relation_id is not None or action.pivot is not None or action.direction!=0:
            raise ValueError('Schouten ratio unrelated binding')
        c,d=action.endpoints
        if len({a,b,c,d})!=4 or not {a,b,c,d}<=set(context.labels):raise ValueError('Schouten ratio labels')
        numerator=add(multiply(bracket(kind,a,c),bracket(kind,b,d)),
                      multiply(rational(-1),bracket(kind,a,d),bracket(kind,b,c)))
        denominator=bracket(kind,c,d)
    elif action.rule=='momentum-ratio-v1':
        rows=[row for row in context.relations if row.id==action.relation_id]
        if len(rows)!=1 or action.direction not in (0,1):raise ValueError('ratio complete generator binding')
        row=dict(rows[0].members);left,right=action.endpoints;k=action.pivot
        if k not in row or not {left,right,k}<=set(context.labels):raise ValueError('ratio momentum endpoints')
        ordered=(a,b) if action.direction==0 else (b,a)
        sign=1 if action.direction==0 else -1
        if kind=='a':
            if (left,k)!=ordered:raise ValueError('ratio angle pivot binding')
            denominator=bracket('s',k,right)
        else:
            if (k,right)!=ordered:raise ValueError('ratio square pivot binding')
            denominator=bracket('a',left,k)
        if denominator==ZERO:raise ValueError('zero momentum ratio denominator')
        numerator=add(*(multiply(rational(-sign*q/row[k]),bracket('a',left,p),bracket('s',p,right))
                        for p,q in rows[0].members if p!=k))
    else:raise ValueError('unregistered conditional rule')
    if guard_name(denominator) not in context.original_guards:
        raise ValueError('ratio denominator lacks an explicitly restricted nonzero context')
    return numerator,denominator


def ratio_replacement(local,context,action):
    numerator,denominator=ratio_parts(local,context,action)
    return multiply(numerator,power(denominator,-1))


def enumerate_ratios(expression,context,*,maximum_occurrences=100000,maximum_actions=65536):
    from .rules import Action
    result=[];sha=digest(expression)
    def emit(action):
        try:ratio_parts(local,context,action)
        except ValueError as error:
            if 'lacks an explicitly restricted' in str(error):return
            raise
        result.append(action)
        if len(result)>maximum_actions:raise OverflowError('complete conditional action domain exceeds capacity')
    for path,local in occurrences(expression,maximum_occurrences,unique=True):
        if local[0]!='bracket':continue
        kind,a,b=local[1:];other=[p for p in context.labels if p not in (a,b)]
        for c,d in combinations(other,2):
            emit(Action(context.sha256,sha,path,'schouten-ratio-v1',(),0,endpoints=(c,d)))
        for direction,(i,j) in enumerate(((a,b),(b,a))):
            pivot=j if kind=='a' else i
            for row in context.relations:
                if pivot not in dict(row.members):continue
                for helper in other:
                    endpoints=(i,helper) if kind=='a' else (helper,j)
                    emit(Action(context.sha256,sha,path,'momentum-ratio-v1',(),direction,
                                relation_id=row.id,endpoints=endpoints,pivot=pivot))
    return tuple(result)
