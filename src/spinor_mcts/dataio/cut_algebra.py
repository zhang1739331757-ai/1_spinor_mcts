"""Bounded source-driven local fraction reduction with replayable ideal quotients."""
from itertools import combinations
from fractions import Fraction
from .cut_structure import Builder
from .cut_incremental import polynomial_dag
from spinor_mcts.rewrite.cut_ring import Budget, RingLimit, rational, add, mul
from spinor_mcts.rewrite.cut_witness import generators


def require_sympy():
    try:
        import sympy
    except ImportError as exc:
        from spinor_mcts.interfaces.capabilities import MissingCapabilityError
        raise MissingCapabilityError("controlled_exact_algebra", "controlled cuts", detail="SymPy is required for this optional experiment") from exc
    return sympy


def sympy_expression(dag):
    s=require_sympy()
    atoms={};values=[]
    for n in dag.nodes:
        k=n['type']
        if k=='rational':v=s.Rational(n['numerator'],n['denominator'])
        elif k in ('bracket','parameter'):
            a=('parameter',n['name']) if k=='parameter' else (n['kind'],*n['labels'])
            if a not in atoms:
                symbol=s.Symbol('b_'+'_'.join(a))
                if symbol in atoms.values():raise ValueError('ambiguous free-ring atom encoding')
                atoms[a]=symbol
            v=atoms[a]
        elif k=='add':v=s.Add(*(values[j] for j in n['children']))
        elif k=='multiply':v=s.Mul(*(values[j] for j in n['children']))
        else:v=values[n['base']]**n['exponent']
        values.append(v)
    return values[dag.root],atoms


def from_sympy(template,expr,atoms,*,maximum_nodes=10000):
    s=require_sympy()
    b=Builder();rev={v:k for k,v in atoms.items()};memo={}
    def visit(e):
        if e in memo:return memo[e]
        if e.is_Rational:i=b.rat(Fraction(int(e.p),int(e.q)))
        elif e in rev:
            a=rev[e];i=b.intern(dict(type='parameter',name=a[1])) if a[0]=='parameter' else b.intern(dict(type='bracket',kind=a[0],labels=list(a[1:])))
        elif e.is_Add:i=b.add(visit(x) for x in e.args)
        elif e.is_Mul:i=b.mul(visit(x) for x in e.args)
        elif e.is_Pow and e.exp.is_Integer:i=b.power(visit(e.base),int(e.exp))
        else:raise ValueError('unsupported CAS term')
        if len(b.nodes)>maximum_nodes:raise RingLimit('CAS DAG capacity')
        memo[e]=i;return i
    return b.export(template,visit(expr))


def factor_ring(dag):
    s=require_sympy()
    expr,atoms=sympy_expression(dag)
    # Free-ring factorization only; no physical relation is silently assumed.
    return from_sympy(dag,s.factor(s.cancel(expr)),atoms)


def local_candidates(dag,budget=None):
    """One explicit polynomial pivot reduction per identity, all three pivots.

    This is bounded outer algebra, not a change to the GNN action domain.
    Candidate equality is checked independently before accepting a whole result.
    """
    b=budget or Budget(terms=20000,seconds=2)
    num,den,_=rational(dag,b);atoms={a for m in num for a in m};seen=set()
    for spec,g in generators(dag.constraints,atoms,b):
        if spec['kind']!='schouten':continue  # momentum construction is available separately
        for pivot,c in g.items():
            b.charge();remainder=dict(num);quotient={}
            for mon,q in list(num.items()):
                rest=list(mon)
                for a in pivot:
                    if a not in rest:break
                    rest.remove(a)
                else:
                    m=tuple(rest);quotient[m]=quotient.get(m,Fraction(0))+q/c
                    remainder=add(remainder,{x:-v*q/c for x,v in mul({m:Fraction(1)},g,b).items()},b)
            if not quotient:continue
            key=tuple(sorted(remainder.items()))
            if key in seen:continue
            seen.add(key)
            n=polynomial_dag(dag,remainder);d=polynomial_dag(dag,den);builder=Builder()
            ni=builder.import_dag(n)[n.root];di=builder.import_dag(d)[d.root]
            candidate=builder.export(dag,builder.mul([ni,builder.power(di,-1)]))
            candidate=factor_ring(candidate)
            yield candidate,spec,quotient
