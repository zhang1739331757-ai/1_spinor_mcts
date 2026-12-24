"""Bounded-degree exact coordinate splitting; no evaluations or source parameter assignments."""
from fractions import Fraction
from ..core.tool_task_v2 import digest


def extra_keys(engine):
    progress=(getattr(engine,'sum_schedule',None) or {}).get('linear_split',{})
    from .coefficient_frontier import keys
    return keys(progress)


def reduce_coefficients(engine,values,persist,*,minimum_terms=20000,maximum_depth=None,maximum_degree=2):
    if maximum_depth is None:maximum_depth=getattr(engine,'linear_maximum_depth',2)
    if type(maximum_depth) is not int or not 1<=maximum_depth<=3 or maximum_depth>getattr(engine,'linear_maximum_depth',2):raise ValueError('coordinate depth limit')
    depth=getattr(engine,'linear_depth',0)
    if depth>=maximum_depth or len(values)<2:return None
    keys=set().union(*(v.powers for v in values))
    if not keys or max(len(engine.factors[k]) for k in keys)<minimum_terms:return None
    common={k:min(v.powers.get(k,0) for v in values) for k in keys}
    degrees={k:tuple(map(int,engine.factors[k].degrees())) for k in keys}
    n=len(next(iter(degrees.values())));choices=[]
    for j in range(n):
        bound=max(sum((v.powers.get(k,0)-common[k])*degrees[k][j] for k in keys) for v in values)
        dependent={k for k in keys if degrees[k][j] and any(v.powers.get(k,0)>common[k] for v in values)}
        if 1<=bound<=maximum_degree and dependent and max(len(engine.factors[k]) for k in dependent)>=minimum_terms:
            choices.append((bound,-sum(len(engine.factors[k]) for k in dependent),j))
    if not choices:return None
    degree,_,variable=min(choices)
    signature=digest([[str(v.scalar),sorted(v.powers.items())] for v in values])
    schedule=engine.sum_schedule
    progress=schedule.get('linear_split')
    if progress is None:
        progress=dict(schema='factored-coordinate-coefficients-v4',depth=depth,maximum_depth=maximum_depth,input=signature,variable=variable,degree=degree,coefficients={})
        schedule['linear_split']=progress
    elif progress.get('schema')!='factored-coordinate-coefficients-v4' or progress.get('depth')!=depth or progress.get('maximum_depth')!=maximum_depth or progress['input']!=signature or progress['variable']!=variable or progress.get('degree')!=degree or set(progress['coefficients'])-{str(j) for j in range(degree+1)}:
        raise ValueError('linear coefficient frontier binding')
    child=engine.fresh_context();child.context=engine.context;child.factors=dict(engine.factors)
    child.linear_depth=depth+1
    child.linear_maximum_depth=maximum_depth
    child.diagnostic=getattr(engine,'diagnostic',None)
    from .loop_minor_factored import arithmetic_phase
    components={j:[] for j in range(degree+1)};split={}
    # Exact coefficient convolution over the factored products. Degree bounds
    # limit this expansion in one coordinate; no full multivariate expansion.
    with arithmetic_phase(engine,'coordinate-components',variable=variable,degree=degree):
        for value in values:
            residual={k:value.powers.get(k,0)-common[k] for k in keys if value.powers.get(k,0)!=common[k]}
            dependent=[k for k in residual if degrees[k][variable]]
            other={k:e for k,e in residual.items() if k not in dependent}
            terms=[(0,child.build(value.scalar,other))]
            for key in sorted(dependent):
                if key not in split:
                    coefficients=[{} for _ in range(degrees[key][variable]+1)]
                    for powers,coefficient in engine.factors[key].to_dict().items():
                        exponent=powers[variable];powers=list(powers);powers[variable]=0
                        coefficients[exponent][tuple(powers)]=coefficient
                    split[key]=[(j,child(child.context.from_dict(c))) for j,c in enumerate(coefficients) if c]
                for _ in range(residual[key]):
                    terms=[(i+j,a*b) for i,a in terms for j,b in split[key]]
            for j,term in terms:
                if j>degree:raise ValueError('coordinate degree invariant')
                components[j].append(term)
    active=progress.get('child')
    if active is not None and (type(active.get('coefficient')) is not int or not 0<=active['coefficient']<=degree or str(active['coefficient']) in progress['coefficients']):
        raise ValueError('coordinate child coefficient binding')
    try:
        for j in range(degree+1):
            if str(j) not in progress['coefficients']:
                from .coefficient_frontier import attach
                attach(engine,child,progress,j,components[j],persist)
                with arithmetic_phase(child,'coefficient-sum',coefficient=j,terms=len(components[j])):
                    coefficient=child.sum_many(components[j])
                # These are exact polynomial coefficients, not substitutions
                # of source parameters or sampled zero observations.
                engine.factors.update(child.factors)
                progress['coefficients'][str(j)]=dict(scalar=str(coefficient.scalar),powers=sorted(coefficient.powers.items()))
                progress.pop('child',None)
                child.sum_checkpoint=None
                persist(True)
        coefficients=[engine.build(Fraction(progress['coefficients'][str(j)]['scalar']),
                                  dict(progress['coefficients'][str(j)]['powers'])) for j in range(degree+1)]
        nonzero=[c for c in coefficients if c.scalar];coordinate=engine(engine.context.gens()[variable])
        if not nonzero:reconstructed=engine(0)
        else:
            shared=nonzero[0]
            for c in nonzero[1:]:
                ratio=(shared*(c**-1)).cross_cancel()
                numerator=engine.build(ratio.scalar,{k:e for k,e in ratio.powers.items() if e>0})
                shared=(shared*(numerator**-1)).cross_cancel()
            if any(e<0 for e in shared.powers.values()):return None
            reduced=[(c*(shared**-1)).cross_cancel() if c.scalar else engine(0) for c in coefficients]
            if any(e<0 for c in reduced for e in c.powers.values()):return None
            reconstructed=reduced[-1]
            for c in reversed(reduced[:-1]):reconstructed=coordinate*reconstructed+c
            reconstructed=shared*reconstructed
        result=engine.build(1,common)*reconstructed
    except RuntimeError as error:
        if not str(error).startswith('factored polynomial capacity:'):raise
        return None
    engine.linear_records.append(dict(schema='exact-coordinate-factor-reconstruction-v2',node=getattr(engine,'current_node',None),
        input=signature,depth=depth,variable=variable,degree_bound=degree,coefficients=list(range(degree+1)),zero=not bool(result.scalar),
        proof='exact coefficient extraction and factored ring reconstruction; no point evaluations'))
    return result


def reduce_linear(engine,values,persist,*,minimum_terms=20000,maximum_depth=1):
    """Compatibility wrapper restricted to degree one."""
    return reduce_coefficients(engine,values,persist,minimum_terms=minimum_terms,maximum_depth=maximum_depth,maximum_degree=1)
