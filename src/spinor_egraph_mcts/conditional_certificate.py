"""Independent cross-multiplied certificates for new-denominator rules.

No search-side rule execution or ratio constructor is imported here.
"""
from .context import digest
from .expressions import bracket,multiply,add,power,rational,ZERO


def replacement(local,context,action):
    from .certificate import _schouten,_nonzero_body
    if (local[0]!='bracket' or action.positions or action.factor_bindings is not None
            or action.factor_coefficient is not None or action.contraction is not None
            or type(action.direction) is not int or not action.endpoints
            or len(action.endpoints)!=2 or not set(action.endpoints)<=set(context.labels)):
        raise ValueError('checker conditional bracket binding')
    kind,a,b=local[1:]
    if action.rule=='schouten-ratio-v1':
        c,d=action.endpoints
        if action.direction or action.relation_id is not None or action.pivot is not None or len({a,b,c,d})!=4:
            raise ValueError('checker conditional Schouten binding')
        _schouten(a,b,c,d)
        den=bracket(kind,c,d)
        numerator=add(multiply(bracket(kind,a,c),bracket(kind,b,d)),
                      multiply(rational(-1),bracket(kind,a,d),bracket(kind,b,c)))
    elif action.rule=='momentum-ratio-v1':
        rows=[r for r in context.relations if r.id==action.relation_id]
        left,right=action.endpoints;k=action.pivot
        if len(rows)!=1 or k not in dict(rows[0].members) or action.direction not in (0,1):
            raise ValueError('checker conditional full generator')
        coefficients=dict(rows[0].members)
        ordered=(a,b) if not action.direction else (b,a)
        if kind=='a':
            if ordered!=(left,k):raise ValueError('checker conditional angle orientation')
            den=bracket('s',k,right)
        else:
            if ordered!=(k,right):raise ValueError('checker conditional square orientation')
            den=bracket('a',left,k)
        if den==ZERO:raise ValueError('checker conditional zero denominator')
        orientation=-1 if action.direction else 1
        numerator=add(*(multiply(rational(-orientation*q/coefficients[k]),
                            bracket('a',left,p),bracket('s',p,right))
                        for p,q in rows[0].members if p!=k))
    else:raise ValueError('checker conditional rule not registered')
    name='conditional-nz:'+digest(_nonzero_body(den))
    if name not in context.original_guards:raise ValueError('checker conditional nonzero guard absent')
    # det(a,b)det(c,d)=... or the complete signed generator sandwich
    # supplies the cleared identity. Division is authorized only on this NZ.
    return multiply(numerator,power(den,-1))
