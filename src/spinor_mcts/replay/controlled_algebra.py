"""Source-only local equality and domain verification, no reference generators."""
def symbolic(dag):
    from spinor_mcts.dataio.cut_algebra import require_sympy
    s=require_sympy()
    symbols={x:s.symbols('L'+str(i)+'_0 L'+str(i)+'_1 R'+str(i)+'_0 R'+str(i)+'_1') for i,x in enumerate(dag.constraints.labels)}
    values=[]
    for n in dag.nodes:
        k=n['type']
        if k=='rational':v=s.Rational(n['numerator'],n['denominator'])
        elif k=='bracket':
            x,y=(symbols[j] for j in n['labels']);off=0 if n['kind']=='a' else 2;v=x[off]*y[off+1]-x[off+1]*y[off]
        elif k=='parameter':v=s.Symbol(n['name'])
        elif k=='add':v=s.Add(*(values[j] for j in n['children']))
        elif k=='multiply':v=s.Mul(*(values[j] for j in n['children']))
        else:v=values[n['base']]**n['exponent']
        values.append(v)
    return values[dag.root]


def denominator_guards(dag,components=True):
    """All original negative powers, represented as component polynomials."""
    from spinor_mcts.dataio.cut_structure import fragment
    from spinor_mcts.dataio.cut_algebra import require_sympy
    s=require_sympy()
    guards=[]
    # Retain the full label context so component variable names remain stable.
    reachable=set();todo=[dag.root]
    while todo:
        i=todo.pop()
        if i in reachable:continue
        reachable.add(i);n=dag.nodes[i]
        todo.extend(n.get('children',[n['base']] if n['type']=='power' else []))
    for i in sorted(reachable):
        n=dag.nodes[i]
        if n['type']=='power' and n['exponent']<0:
            small=fragment(dag,n['base'])
            if components:value=symbolic(small)
            else:
                from spinor_mcts.dataio.cut_algebra import sympy_expression
                value=sympy_expression(small)[0]
            num,den=s.fraction(s.cancel(value))
            if num==0:raise ValueError('identically zero denominator')
            guards.append(s.factor(num))
    return guards


def nonzero_domain_witness(dag):
    """Exact rational evaluation proves denominator polynomials are not zero.

    This is a nonzero witness only, never an equality test. Degenerate witness
    choices fall back to symbolic zero detection; no sampled equality is used.
    """
    from fractions import Fraction
    from random import Random
    from spinor_mcts.rewrite.cut_ring import RingLimit
    reachable=set();todo=[dag.root]
    while todo:
        i=todo.pop()
        if i in reachable:continue
        reachable.add(i);n=dag.nodes[i]
        todo.extend(n.get('children',[n['base']] if n['type']=='power' else []))
    for seed in range(5):
        rng=Random(20261022+seed)
        spinors={label:tuple(Fraction(rng.randint(-101,101)) for _ in range(4)) for label in dag.constraints.labels}
        values={}
        try:
            for i in sorted(reachable):
                n=dag.nodes[i];kind=n['type']
                if kind=='rational':v=Fraction(int(n['numerator']),int(n['denominator']))
                elif kind=='parameter':v=Fraction(int(n['name'][3:-1])+7+seed)
                elif kind=='bracket':
                    x,y=(spinors[z] for z in n['labels']);o=0 if n['kind']=='a' else 2
                    v=x[o]*y[o+1]-x[o+1]*y[o]
                elif kind=='add':v=sum((values[j] for j in n['children']),Fraction(0))
                elif kind=='multiply':
                    v=Fraction(1)
                    for j in n['children']:v*=values[j]
                else:v=values[n['base']]**n['exponent']
                if max(v.numerator.bit_length(),v.denominator.bit_length())>100000:raise RingLimit('domain witness bit capacity')
                values[i]=v
            return
        except ZeroDivisionError:continue
    # All exact witnesses degenerate: only symbolic proof may reject the input.
    denominator_guards(dag,True)


def verify_local(left,right):
    """Universal bracket identity plus no silently added denominator restriction."""
    from spinor_mcts.dataio.cut_algebra import require_sympy
    s=require_sympy()
    if left.constraints!=right.constraints:raise ValueError('constraint mismatch')
    from spinor_mcts.dataio.cut_algebra import sympy_expression
    # Reject empty domains before free-ring cancellation can erase a zero divisor.
    nonzero_domain_witness(left);nonzero_domain_witness(right)
    ring_equal=s.cancel(sympy_expression(left)[0]-sympy_expression(right)[0])==0
    if not ring_equal and s.cancel(symbolic(left)-symbolic(right))!=0:raise ValueError('nonzero component difference')
    def check(components):
        old=denominator_guards(left,components);new=denominator_guards(right,components)
        old_factors=set()
        for g in old:
            _,fs=s.factor_list(g)
            old_factors.update(s.Poly(f).monic().as_expr() for f,_ in fs)
        for g in new:
            _,fs=s.factor_list(g)
            for f,_ in fs:
                if s.Poly(f).monic().as_expr() not in old_factors:raise ValueError('new denominator domain restriction')
        return len(old),len(new)
    try:old,new=check(False)
    except ValueError:old,new=check(True)
    return dict(schema='component-local-proof-v1',source=left.digest,endpoint=right.digest,old_guards=old,new_guards=new,domain='original nonzero factors retained',momentum_chart=False)
