"""Demand-driven exact views and shared, persistent ancestor replacement."""
from .cut_dag import CutDAG, ExpansionLimit
from .cut_structure import Builder, fragment

class IncrementalDAG:
    def __init__(self,source):
        self.source=source;self.b=Builder();self.ids=self.b.import_dag(source);self.root=self.ids[source.root]
        self.parents=[set() for _ in source.nodes];self.support=[];self.coefficients={};self.recomputed=0
        for i,n in enumerate(source.nodes):
            ch=n.get('children',[n['base']] if n['type']=='power' else [])
            s=set()
            for j in ch:self.parents[j].add(i);s.update(self.support[j])
            if n['type']=='parameter':s.add(int(n['name'][3:-1]))
            self.support.append(frozenset(s))
    def coefficient(self,node,k):
        """Coefficient in an affine subtree, without materializing sibling coefficients."""
        if not 0<=k<=5:raise ValueError('coefficient index')
        key=(node,k)
        if key in self.coefficients:return self.coefficients[key]
        n=self.source.nodes[node];kind=n['type'];b=self.b
        if k and k not in self.support[node]:v=b.zero
        elif not self.support[node]:v=self.ids[node] if k==0 else b.zero
        elif kind=='parameter':v=b.one if int(n['name'][3:-1])==k else b.zero
        elif kind=='add':v=b.add(self.coefficient(j,k) for j in n['children'])
        elif kind=='multiply':
            active=[j for j in n['children'] if self.support[j]]
            if len(active)>1:raise ExpansionLimit('nonlinear parameter product')
            v=b.mul(self.coefficient(j,k) if self.support[j] else self.ids[j] for j in n['children'])
        elif kind=='power':
            if n['exponent']==0:v=b.one if k==0 else b.zero
            elif n['exponent']==1:v=self.coefficient(n['base'],k)
            else:raise ExpansionLimit('parameter denominator or nonlinear power')
        else:raise ExpansionLimit('unsupported affine view')
        self.coefficients[key]=v;return v
    def coefficient_dag(self,node,k):return self.b.export(self.source,self.coefficient(node,k))
    def replace_all(self,node,replacement,source_digest):
        """Replace all occurrences of a shared node; no accidental single-use edits."""
        if source_digest!=self.source.digest:raise ValueError('stale view')
        if self.source.constraints!=replacement.constraints:raise ValueError('foreign constraints')
        ids=list(self.ids);ids[node]=self.b.import_dag(replacement)[replacement.root]
        affected=set();todo=list(self.parents[node])
        while todo:
            i=todo.pop()
            if i in affected:continue
            affected.add(i);todo.extend(self.parents[i])
        for i in sorted(affected):
            n=self.source.nodes[i];k=n['type'];self.recomputed+=1
            if k=='add':ids[i]=self.b.add(ids[j] for j in n['children'])
            elif k=='multiply':ids[i]=self.b.mul(ids[j] for j in n['children'])
            else:ids[i]=self.b.power(ids[n['base']],n['exponent'])
        return self.b.export(self.source,ids[self.source.root])


def polynomial_dag(template,polynomial):
    b=Builder();terms=[]
    for mon,q in polynomial.items():
        factors=[b.rat(q)]
        for a in mon:
            if a[0]=='parameter':i=b.intern(dict(type='parameter',name=a[1]))
            else:i=b.intern(dict(type='bracket',kind=a[0],labels=list(a[1:])))
            factors.append(i)
        terms.append(b.mul(factors))
    return b.export(template,b.add(terms))


def package_witness(template,result):
    if result['status']!='proved':raise ValueError('no constructed proof')
    return [dict(x['spec'],coefficient=polynomial_dag(template,x['polynomial'])) for x in result['witness']]


def coefficient_delta(source,node,k,replacement):
    """Reassemble one changed coefficient by a delta, retaining untouched terms."""
    if not 1<=k<=5:raise ValueError('nonconstant coefficient required')
    arena=IncrementalDAG(source);before=arena.coefficient_dag(node,k);b=Builder()
    old=b.import_dag(fragment(source,node));oldroot=old[-1]
    c=b.import_dag(before)[before.root];new=b.import_dag(replacement)[replacement.root]
    parameter=b.intern(dict(type='parameter',name=f'x1[{k}]'))
    delta=b.mul([parameter,b.add([new,b.mul([b.rat(-1),c])])])
    return b.export(source,b.add([oldroot,delta])),before
