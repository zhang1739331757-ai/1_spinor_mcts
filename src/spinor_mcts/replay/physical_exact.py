"""Exact polynomial rational replay through FLINT, with bounded support.

Uses the same gcd arithmetic pattern as evaluation.loop_minor_flint, placed
below the composition layer. Expressions are traversed, never string-evaluated.
"""
def exact_zero(expression,check=lambda:None):
    from ..core.physical_cut import PhysicsError
    try:import flint
    except ImportError as error:raise PhysicsError('missing_capability','exact_polynomial','offline python-flint is required') from error
    symbols=sorted(expression.free_symbols,key=str)
    if hasattr(flint.fmpz_mpoly,'gens'):
        generators=flint.fmpz_mpoly.gens(max(1,len(symbols)))
        constant=lambda n:generators[0]*0+n
    else:
        ctx=flint.fmpz_mpoly_ctx.get([str(x) for x in symbols] or ['constant'])
        generators=ctx.gens();constant=ctx.constant
    zero=constant(0);one=constant(1)
    class Rat:
        def __init__(self,n,d=one):
            check()
            if not d:raise ValueError('identically zero exact denominator')
            if not n:self.n,self.d=zero,one;return
            g=n.gcd(d);self.n,self.d=n//g,d//g
            if len(self.n)+len(self.d)>500000:raise PhysicsError('capacity','exact_polynomial','support exceeds 500000 terms')
        def add(self,v):
            g=self.d.gcd(v.d)
            return Rat(self.n*(v.d//g)+v.n*(self.d//g),(self.d//g)*v.d)
        def mul(self,v):
            g=self.n.gcd(v.d);h=v.n.gcd(self.d)
            return Rat((self.n//g)*(v.n//h),(self.d//h)*(v.d//g))
        def power(self,k):return Rat(self.n**k,self.d**k) if k>=0 else Rat(self.d**(-k),self.n**(-k))
    atoms=dict(zip(symbols,generators));memo={}
    def visit(e):
        check()
        if e in memo:return memo[e]
        if e.is_Rational:r=Rat(constant(int(e.p)),constant(int(e.q)))
        elif e in atoms:r=Rat(atoms[e])
        elif e.is_Add:
            r=Rat(zero)
            for a in e.args:r=r.add(visit(a))
        elif e.is_Mul:
            r=Rat(one)
            for a in e.args:r=r.mul(visit(a))
        elif e.is_Pow and e.exp.is_Integer and abs(int(e.exp))<=1024:r=visit(e.base).power(int(e.exp))
        else:raise ValueError('unsupported exact expression')
        memo[e]=r;return r
    r=visit(expression)
    return not r.n,dict(kernel='python-flint-fmpz_mpoly',version=flint.__version__,parameters=[str(x) for x in symbols],nodes=len(memo),numerator_terms=len(r.n),denominator_terms=len(r.d))


def exact_dags(chart, left, right, check=lambda:None, progress=lambda x:None):
    """Exact topological DAG replay. No sampled identities or persisted cache.

    A block binds every native node and its rational polynomial output. Replay
    reconstructs these outputs; hashes alone are never accepted as a proof.
    Equal homogeneous weights permit cancelling the common scale monomial on
    the already declared nonzero-scale chart, not setting coefficients to one.
    """
    import sympy as s
    try:import flint
    except ImportError as error:
        from ..core.physical_cut import PhysicsError
        raise PhysicsError('missing_capability','exact_polynomial','offline python-flint is required') from error
    from hashlib import sha256
    from ..core.physical_cut import digest, PhysicsError
    from .physical_domain import homogeneity
    weights=homogeneity(left),homogeneity(right)
    if weights[0]!=weights[1]:raise PhysicsError('proof_failed','covariance','different homogeneous sectors')
    # General cut charts do not have the single-row homogeneous coordinate API.
    if not hasattr(chart,'normal_lam'):
        return exact_zero(chart.expression(left)-chart.expression(right),check)
    symbols=set()
    brackets={}
    for dag in (left,right):
        if dag.record['labels']!=chart.labels or dag.record['relations']!=[chart.row]:raise ValueError('chart generators differ')
        for node in dag.nodes:
            if node['type']=='bracket':
                key=(node['kind'],*node['labels'])
                if key not in brackets:
                    i,j=[chart.labels.index(k) for k in node['labels']]
                    a,b=(chart.normal_lam[i],chart.normal_lam[j]) if key[0]=='a' else (chart.normal_tilde[i],chart.normal_tilde[j])
                    brackets[key]=s.cancel((-1 if key[0]=='a' else 1)*(a[0]*b[1]-a[1]*b[0]))
                symbols.update(brackets[key].free_symbols)
            elif node['type']=='parameter':symbols.add(s.Symbol('coefficient_'+node['name']))
    # Inhomogeneous internal additions need scale restoration even if root is homogeneous.
    symbols.update(chart.scales)
    symbols=sorted(symbols,key=str);ctx=flint.fmpz_mpoly_ctx.get([str(x) for x in symbols] or ['constant'])
    gens=dict(zip(symbols,ctx.gens()));one=ctx.constant(1);zero=ctx.constant(0)
    counters=dict(gcd_calls=0,nodes=0,max_support=0);memo={};leafmemo={}
    def gcd(a,b):
        check();counters['gcd_calls']+=1;return a.gcd(b)
    class Rat:
        def __init__(self,n,d=one,reduce=True):
            check()
            if not d:raise ValueError('zero denominator')
            if not n:n,d=zero,one
            elif reduce and d!=one:
                g=gcd(n,d);n,d=n//g,d//g
            if len(n)+len(d)>500000:raise PhysicsError('capacity','dag_exact','support exceeds 500000')
            self.n,self.d=n,d;counters['max_support']=max(counters['max_support'],len(n)+len(d))
        def add(self,b):
            if not self.n:return b
            if not b.n:return self
            if self.d==b.d:return Rat(self.n+b.n,self.d)
            g=gcd(self.d,b.d)
            return Rat(self.n*(b.d//g)+b.n*(self.d//g),(self.d//g)*b.d)
        def mul(self,b):
            if not self.n or not b.n:return Rat(zero)
            g=gcd(self.n,b.d) if b.d!=one else one
            h=gcd(b.n,self.d) if self.d!=one else one
            return Rat((self.n//g)*(b.n//h),(self.d//h)*(b.d//g),False)
        def power(self,k):
            if abs(k)>1024:raise ValueError('power bound')
            return Rat(self.n**k,self.d**k,False) if k>=0 else Rat(self.d**(-k),self.n**(-k),False)
    def leaf(e):
        check()
        if e in leafmemo:return leafmemo[e]
        if e.is_Rational:r=Rat(ctx.constant(int(e.p)),ctx.constant(int(e.q)))
        elif e in gens:r=Rat(gens[e])
        elif e.is_Add:r=combine([leaf(a) for a in e.args],'add')
        elif e.is_Mul:r=combine([leaf(a) for a in e.args],'mul')
        elif e.is_Pow and e.exp.is_Integer:r=leaf(e.base).power(int(e.exp))
        else:raise ValueError('unsupported exact leaf')
        leafmemo[e]=r;return r
    def combine(values,op):
        if not values:return Rat(zero if op=='add' else one)
        # Stable balanced tree prevents a left fold from repeatedly expanding
        # the complete denominator against every following term.
        while len(values)>1:
            values=[getattr(values[i],op)(values[i+1]) if i+1<len(values) else values[i] for i in range(0,len(values),2)]
        return values[0]
    blocks=[]
    def evaluate(dag):
        v=[];ws=[];zero_weight=(0,)*len(chart.labels);records=[]
        for index,node in enumerate(dag.nodes):
            check();kind=node['type'];weight=zero_weight
            if kind=='rational':value=Rat(ctx.constant(int(node['numerator'])),ctx.constant(int(node['denominator'])))
            elif kind=='parameter':value=leaf(s.Symbol('coefficient_'+node['name']))
            elif kind=='bracket':
                value=leaf(brackets[(node['kind'],*node['labels'])]);w=list(zero_weight)
                for label in node['labels']:w[chart.labels.index(label)]+=1 if node['kind']=='a' else -1
                weight=tuple(w)
            elif kind=='multiply':
                ix=node['children'];value=combine([v[j] for j in ix],'mul');weight=tuple(sum(ws[j][i] for j in ix) for i in range(len(ws[0])))
            elif kind=='add':
                ix=node['children'];nonzero=[j for j in ix if v[j].n]
                if nonzero and len({ws[j] for j in nonzero})==1:weight=ws[nonzero[0]];value=combine([v[j] for j in ix],'add')
                else:
                    terms=[]
                    for j in ix:
                        term=v[j]
                        for scale,w in zip(chart.scales,ws[j]):
                            if w:term=term.mul(leaf(scale).power(w))
                        terms.append(term)
                    value=combine(terms,'add')
            elif kind=='power':value=v[node['base']].power(node['exponent']);weight=tuple(node['exponent']*w for w in ws[node['base']])
            else:raise ValueError('unsupported DAG node')
            v.append(value);ws.append(weight);counters['nodes']+=1
            records.append(dict(index=index,node=node,weight=weight,n=sha256(str(value.n).encode()).hexdigest(),d=sha256(str(value.d).encode()).hexdigest()))
            if len(records)==32 or index==len(dag.nodes)-1:
                blocks.append(dict(dag=dag.digest,start=records[0]['index'],end=index,outputs=digest(records)))
                records=[];progress(dict(counters,blocks=len(blocks),dag=dag.digest,node=index))
        return v[dag.root],ws[dag.root]
    a,aw=evaluate(left);b,bw=evaluate(right)
    if aw!=bw:raise PhysicsError('proof_failed','covariance','root coordinate weights differ')
    difference=a.add(Rat(-b.n,b.d,False))
    return not difference.n,dict(kernel='python-flint-native-dag-v1',version=flint.__version__,parameters=[str(x) for x in symbols],
        inputs=[left.digest,right.digest],blocks=blocks,block_size=32,root_numerator_zero=not difference.n,
        numerator_terms=len(difference.n),denominator_terms=len(difference.d),**counters)
