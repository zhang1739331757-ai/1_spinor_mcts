"""Exact affine spinor charts, without numerical coverage assumptions.

For a single signed conservation equation choose two independent lambda
columns. All lambda entries and remaining tilde entries are free; the two
pivot tildes are the unique solution of the 2x2 linear system. This covers
precisely the open set det(lambda_p,lambda_q)!=0, not its boundary.
"""
from ..core.physical_cut import PhysicsError, digest

class SpinorChart:
    def __init__(self, labels, rows, *, branch='generic', gauge=True):
        import sympy as s
        self.s=s;self.labels=list(labels)
        if branch!='generic' or len(rows)!=1 or any(c not in (-1,1) for c in rows[0]):
            raise PhysicsError('unsupported_domain','chart','single-tree nondegenerate chart only')
        n=len(labels);self.row=list(rows[0]);self.parameters=[]
        self.z=list(s.symbols('z0:'+str(n)));self.scales=list(s.symbols('scale0:'+str(n)))
        self.gauged=gauge
        if gauge:self.z[:3]=[s.Integer(0),s.Integer(1),s.Integer(-1)]
        self.normal_lam=[(s.Integer(1),z) for z in self.z]
        self.normal_tilde=[]
        for i in range(n-2):self.normal_tilde.append(s.symbols(f't{i}_0 t{i}_1'))
        if gauge:self.normal_tilde[:2]=[(s.Integer(1),s.Integer(0)),(s.Integer(0),s.Integer(1))]
        self.parameters=[x for x in self.z+self.scales+[x for pair in self.normal_tilde for x in pair] if x.is_Symbol]
        p,q=n-2,n-1;det=self.z[q]-self.z[p];self.pivot=det
        rhs=[[-sum(self.row[i]*self.normal_lam[i][a]*self.normal_tilde[i][b] for i in range(n-2)) for b in range(2)] for a in range(2)]
        self.normal_tilde += [tuple((rhs[0][b]*self.z[q]-rhs[1][b])/(det*self.row[p]) for b in range(2)),
                              tuple((rhs[1][b]-self.z[p]*rhs[0][b])/(det*self.row[q]) for b in range(2))]
        self.lam=[(t,t*z) for t,z in zip(self.scales,self.z)]
        self.tilde=[tuple(x/t for x in pair) for pair,t in zip(self.normal_tilde,self.scales)]
        if any(s.cancel(sum(self.row[i]*self.lam[i][a]*self.tilde[i][b] for i in range(n)))!=0 for a in range(2) for b in range(2)):
            raise ValueError('chart conservation failure')
        self.record=dict(schema='physical-projective-spinor-chart-v2',labels=self.labels,relations=rows,pivots=[labels[p],labels[q]],
            formula='lambda_i=scale_i*(1,z_i); tilde_i=normalized_tilde_i/scale_i; solve last two normalized_tilde columns',
            inverse='scale_i=lambda_i[0]; z_i=lambda_i[1]/lambda_i[0]; normalized_tilde_i=scale_i*tilde_i',
            coverage='all complex massless spinors with every lambda first coordinate nonzero and z_q-z_p nonzero; intersect all guards',
            boundary='lambda first-coordinate zeros, pivot zero and source/candidate/generated poles excluded; no extension',parameters=[str(x) for x in self.parameters])
        if gauge:
            self.record.update(schema='physical-covariant-projective-chart-v3',gauge=dict(angle_anchors=labels[:3],square_basis=labels[:2]),
                coverage='invertible Lorentz and little-group orbit of the explicit chart image, restricted to anchor minors, finite transformed lambdas and recorded guards',
                covariance=verify_mobius_covariance())
    def bracket(self,kind,a,b):
        i,j=self.labels.index(a),self.labels.index(b)
        x,y=(self.lam[i],self.lam[j]) if kind=='a' else (self.tilde[i],self.tilde[j])
        return (-1 if kind=='a' else 1)*(x[0]*y[1]-x[1]*y[0])
    def expression(self,dag):
        s=self.s;v=[];weights=[];nlabels=len(self.labels);zero=(0,)*nlabels
        if dag.record['labels']!=self.labels or dag.record['relations']!=[self.row]:raise ValueError('chart generators/labels differ')
        def restore(value,weight):return value*s.prod(t**w for t,w in zip(self.scales,weight))
        for node in dag.nodes:
            kind=node['type'];w=zero
            if kind=='rational':x=s.Rational(node['numerator'],node['denominator'])
            elif kind=='parameter':x=s.Symbol('coefficient_'+node['name'])
            elif kind=='bracket':
                i,j=[self.labels.index(k) for k in node['labels']];sign=1 if node['kind']=='a' else -1
                a,b=(self.normal_lam[i],self.normal_lam[j]) if sign==1 else (self.normal_tilde[i],self.normal_tilde[j])
                x=-sign*(a[0]*b[1]-a[1]*b[0]);ws=[0]*nlabels;ws[i]+=sign;ws[j]+=sign;w=tuple(ws)
            elif kind=='multiply':
                ix=node['children'];x=s.Mul(*(v[j] for j in ix));w=tuple(sum(weights[j][i] for j in ix) for i in range(nlabels))
            elif kind=='add':
                ix=node['children'];nonzero=[j for j in ix if v[j]!=0]
                if nonzero and len({weights[j] for j in nonzero})==1:w=weights[nonzero[0]];x=s.Add(*(v[j] for j in ix))
                else:x=s.Add(*(restore(v[j],weights[j]) for j in ix))
            else:
                exponent=node['exponent'];x=v[node['base']]**exponent;w=tuple(exponent*k for k in weights[node['base']])
            v.append(x);weights.append(w)
        return restore(v[dag.root],weights[dag.root])
    def equal(self,left,right,check=lambda:None,*,backend="dag",progress=lambda x:None):
        if getattr(self,'gauged',False):
            a,b=homogeneity(left),homogeneity(right)
            if a!=b:raise PhysicsError('proof_failed','covariance','nonzero or mixed homogeneous sectors cannot be dropped')
        check()
        if backend=='dag':
            from .physical_exact import exact_dags
            reduced,kernel=exact_dags(self,left,right,check,progress)
            if not reduced:raise PhysicsError('proof_failed','exact_chart','nonzero rational difference')
            result=dict(kind='exact-rational-zero',chart=digest(self.record),all_parameter_coefficients=True,kernel=kernel)
        elif backend=='legacy':result=self.zero(self.expression(left)-self.expression(right),check)
        else:raise ValueError('unknown proof backend')
        if getattr(self,'gauged',False):result['covariance']=dict(weights=list(a),rule='same multidegree under both GL2 groups and independent little-group scales')
        return result
    def zero(self,expr,check=lambda:None):
        from .physical_exact import exact_zero
        reduced,kernel=exact_zero(expr,check)
        if not reduced:raise PhysicsError('proof_failed','exact_chart','nonzero rational difference')
        return dict(kind='exact-rational-zero',chart=digest(self.record),all_parameter_coefficients=True,kernel=kernel)
    def guards(self,dags,check=lambda:None):
        from ..dataio.cut_dag import CutDAG
        guards=[self.pivot]+getattr(self,'scales',[]);identities=[];seen=set();values={}
        for dag in dags:
            check()
            for i,node in enumerate(dag.nodes):
                if node['type']=='power' and node['exponent']<0:
                    sub=CutDAG(dict(dag.record,root=node['base']))
                    key=sub.digest
                    if key not in values:values[key]=self.expression(sub)
                    if key not in seen:guards.append(values[key]);seen.add(key)
                    identities.append(dict(dag=dag.digest,node=node['base']))
        # A single exact witness proves this finite intersection is nonempty.
        # Coverage comes from the invertible linear system above, not this point.
        import random
        for seed in range(128):
            check();rng=random.Random(81031+seed)
            point={x:self.s.Integer(rng.randrange(1,31)) for x in self.parameters}
            if all((lambda v: v.is_finite is True and v!=0)(g.subs(point)) for g in guards):
                return dict(kind='exact-nonempty-witness',point={str(k):str(v) for k,v in point.items()},guards=identities,
                            pivot_nonzero=True,coverage_evidence=self.record)
        raise PhysicsError('pending','domain','no finite guard witness found; not a proof of emptiness')


def three_point_chart(branch):
    """Exact component parameterizations, separate from nondegenerate charts."""
    import sympy as s
    a,b,u,v,c,d=s.symbols('a b u v c d')
    # p3 cancels p1+p2; a,b and the independent pair determine the open patch.
    independent=[(u,v),(c,d),(-a*u-b*c,-a*v-b*d)]
    proportional=[(a,0),(b,0),(1,0)]
    if branch=='mhv3':lam,tilde=independent,proportional
    elif branch=='anti_mhv3':lam,tilde=proportional,independent
    else:raise ValueError('three-point branch required')
    assert all(s.expand(sum(lam[i][x]*tilde[i][y] for i in range(3)))==0 for x in range(2) for y in range(2))
    return dict(lam=lam,tilde=tilde,scope='explicit parameterization image only; proportional spinor second component zero',branch=branch)

class SimpleCutChart(SpinorChart):
    """One shared on-shell leg: MHV3 x anti-MHV3, with no generic-chart shortcut."""
    def __init__(self,spec):
        import sympy as s
        from .physical_reference import cut_profile
        left,right,edge=cut_profile(spec);r=spec.record
        self.s=s;self.labels=r['relations']['labels'];self.rows=[x['coefficients'] for x in r['relations']['rows']]
        ext=lambda vertex:[e['id'] for e in r['external_legs'] if e['vertex']==vertex['id']]
        p1,p2=ext(left);p3,p4=ext(right);q=edge['id']
        a,b,c,d,u,v,w,x,r0,r1,t0,t1=s.symbols('a b c d u v w x r0 r1 t0 t1')
        self.parameters=[a,b,c,d,u,v,w,x,r0,r1,t0,t1];lq=(-a*u-b*w,-a*v-b*x);tq=(r0,r1)
        lam={p1:(u,v),p2:(w,x),q:lq,p3:tuple(c*z for z in lq),p4:tuple(d*z for z in lq)}
        tilde={p1:tuple(a*z for z in tq),p2:tuple(b*z for z in tq),q:tq,p3:(t0,t1),p4:((r0-c*t0)/d,(r1-c*t1)/d)}
        self.lam=[lam[k] for k in self.labels];self.tilde=[tilde[k] for k in self.labels];self.pivot=d
        if any(s.cancel(sum(row[i]*self.lam[i][j]*self.tilde[i][k] for i in range(len(self.labels))))!=0 for row in self.rows for j in range(2) for k in range(2)):
            raise ValueError('cut chart conservation')
        self.record=dict(schema='one-edge-three-point-cut-chart-v1',labels=self.labels,relations=self.rows,
            parameters=[str(x) for x in self.parameters],branches={left['id']:'mhv3',right['id']:'anti_mhv3'},
            formula='tilde1=a*tildeq; tilde2=b*tildeq; lambdaq=-a*lambda1-b*lambda2; lambda3=c*lambdaq; lambda4=d*lambdaq; tilde4=(tildeq-c*tilde3)/d',
            roles=[p1,p2,p3,p4,q],coverage='explicit rational parameterization image with d nonzero and every recorded denominator guard',
            boundary='other branch components and uncovered patches pending; no full-branch coverage assertion')
    def expression(self,dag):
        if dag.record['labels']!=self.labels or dag.record['relations']!=self.rows:raise ValueError('cut chart generators differ')
        # Evaluate the common DAG codec without asserting a single relation.
        return evaluate_dag(self,dag)


def evaluate_dag(chart,dag):
    s=chart.s;values=[]
    for n in dag.nodes:
        k=n['type']
        if k=='rational':x=s.Rational(n['numerator'],n['denominator'])
        elif k=='bracket':x=chart.bracket(n['kind'],*n['labels'])
        elif k=='parameter':x=s.Symbol('coefficient_'+n['name'])
        elif k=='add':x=s.Add(*(values[j] for j in n['children']))
        elif k=='multiply':x=s.Mul(*(values[j] for j in n['children']))
        else:x=values[n['base']]**n['exponent']
        values.append(x)
    return values[dag.root]


def chart_for(spec):
    r=spec.record
    return SimpleCutChart(spec) if r['cut_edges'] else SpinorChart(r['relations']['labels'],[x['coefficients'] for x in r['relations']['rows']])


def homogeneity(dag):
    """Exact syntactic multigrading, including independent coefficient symbols."""
    n=len(dag.record['labels']);weights=[];zero=(0,)*(n+2)
    for node in dag.nodes:
        kind=node['type'];w=zero
        if kind=='bracket':
            row=[0]*(n+2);sign=1 if node['kind']=='a' else -1
            for label in node['labels']:row[dag.record['labels'].index(label)]+=sign
            row[n+(node['kind']=='s')]=1;w=tuple(row)
        elif kind=='power':w=tuple(x*node['exponent'] for x in weights[node['base']])
        elif kind=='multiply':w=tuple(sum(weights[j][i] for j in node['children']) for i in range(n+2))
        elif kind=='add':
            ws={weights[j] for j in node['children'] if not (dag.nodes[j]['type']=='rational' and int(dag.nodes[j]['numerator'])==0)}
            if len(ws)>1:raise PhysicsError('proof_failed','covariance','nonzero or mixed homogeneous sectors require separate proof')
            w=next(iter(ws),zero)
        weights.append(w)
    return weights[dag.root]


def verify_mobius_covariance():
    import sympy as s
    x,y,z,t=s.symbols('x y z t');d=y+z-2*x;a=y-z;p=y*d-a*(y-x)
    matrix=s.Matrix([[-p,d],[-a*x,a]])
    for point,wanted in ((x,0),(y,1),(z,-1)):
        image=matrix*s.Matrix([1,point])
        if s.cancel(image[1]-wanted*image[0])!=0:raise ValueError('anchor transformation')
    determinant=s.factor(matrix.det())
    if determinant==0:raise ValueError('singular symbolic Mobius map')
    return dict(rule='invertible-two-by-two-bracket-determinant-covariance-v1',
        matrix=[['-p','d'],['-a*x','a']],definitions={'d':'y+z-2*x','a':'y-z','p':'y*d-a*(y-x)'},
        determinant=str(determinant),excluded=['determinant=0','d*z_i-p=0','square basis determinant=0'],
        square_normalization='inverse of the two independent dotted spinors; all square brackets receive the same determinant factor',
        required_check='identical per-leg weights and total angle/square degrees on both sides')
