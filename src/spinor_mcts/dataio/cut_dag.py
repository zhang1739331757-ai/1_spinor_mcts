"""Bounded factor-DAG codec for exact spinor cuts; never reads reference answers."""
from pathlib import Path
from fractions import Fraction
import hashlib,json,re
from spinor_mcts.core.momentum_constraints import MomentumConstraints
from spinor_mcts.core.ir import KinematicContext,LaurentMonomial,SparseExpression
from spinor_mcts.core.algebra import Bracket

SCHEMA='spinor-factor-dag-v1'
_PARAM_NAME_RE=re.compile(r'^[A-Za-z][A-Za-z0-9_]{0,63}(?:\[[0-9]{1,6}\])?$')

class ExpansionLimit(ValueError):pass

class CutDAG:
    def __init__(self,record):
        if record.get('schema')!=SCHEMA:raise ValueError('unknown cut DAG schema')
        self.record=record;self.nodes=record['nodes'];self.root=record['root']
        if len(self.nodes)>1000000 or type(self.root) is not int or not 0<=self.root<len(self.nodes):raise ValueError('DAG size/root invalid')
        # Preserve declared JSON rows and their order. Only the constraint
        # algebra receives parsed exact coefficients; never admit JSON floats.
        rows=[]
        for row in record['relations']:
            parsed=[]
            for x in row:
                if type(x) not in (int,str,Fraction):raise ValueError('exact rational relation coefficients required')
                if isinstance(x,str) and len(x)>10000:raise ValueError('relation coefficient bound')
                value=Fraction(x)
                if max(abs(value.numerator).bit_length(),value.denominator.bit_length())>32768:
                    raise ValueError('relation coefficient bound')
                parsed.append(value)
            rows.append(tuple(parsed))
        self.constraints=MomentumConstraints(tuple(record['labels']),tuple(rows),tuple(record.get('references',())))
        self.labels={s:i for i,s in enumerate(self.constraints.labels,1)}
        for i,node in enumerate(self.nodes):
            kind=node['type']
            if kind in ('add','multiply'):
                if not node['children']:raise ValueError('empty operation')
                refs=node['children']
            elif kind=='power':
                refs=[node['base']]
                if type(node['exponent']) is not int or abs(node['exponent'])>1024:raise ValueError('power bound')
            elif kind=='rational':
                if len(str(node['numerator']))>10000 or len(str(node['denominator']))>10000:raise ValueError('coefficient bound')
                Fraction(int(node['numerator']),int(node['denominator']));refs=[]
            elif kind=='bracket':
                if node['kind'] not in ('a','s') or len(node['labels'])!=2 or any(x not in self.labels for x in node['labels']):raise ValueError('invalid bracket')
                refs=[]
            elif kind=='parameter':
                name=node.get('name')
                if not isinstance(name,str) or not _PARAM_NAME_RE.match(name):raise ValueError('unsupported symbolic parameter')
                refs=[]
            else:raise ValueError('unknown DAG node')
            if any(type(j) is not int or not 0<=j<i for j in refs):raise ValueError('DAG is not topologically bound')
        self.context=KinematicContext(len(self.labels),total_momentum_zero=False)
        self._digest=None
        self._stats=None
        self._sparse_cache={}
        self._laurent_cache={}
    @classmethod
    def _from_trusted(cls,record,template):
        """Internal fast constructor for Builder.export when nodes are freshly built from a validated template."""
        obj=cls.__new__(cls)
        obj.record=record
        obj.nodes=record['nodes']
        obj.root=record['root']
        obj.constraints=template.constraints
        obj.labels=template.labels
        obj.context=template.context
        obj._digest=None
        obj._stats=None
        obj._sparse_cache={}
        obj._laurent_cache={}
        return obj
    @classmethod
    def load(cls,path):
        path=Path(path)
        if path.stat().st_size>128*1024*1024:raise ValueError('cut input allocation bound')
        return cls(json.loads(path.read_bytes()))
    @property
    def digest(self):
        d=self._digest
        if d is None:
            d=hashlib.sha256(json.dumps(self.record,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            self._digest=d
        return d
    def sparse(self,index,maximum_terms=25,maximum_products=4096):
        """Expand only a bounded parameter-free polynomial/Laurent fragment."""
        ckey=(index,maximum_terms,maximum_products)
        cached=self._sparse_cache.get(ckey)
        if cached is not None:return cached
        memo={};work=0;nodes=self.nodes;labels=self.labels
        def mul_maps(left,right):
            nonlocal work
            work+=len(left)*len(right)
            if work>maximum_products:raise ExpansionLimit('bounded local multiplication')
            out={}
            for ka,ca in left.items():
                if not ka:
                    for kb,cb in right.items():
                        v=out.get(kb)
                        nv=ca*cb if v is None else v+ca*cb
                        if nv:out[kb]=nv
                        elif v is not None:del out[kb]
                    continue
                for kb,cb in right.items():
                    if not kb:
                        km=ka
                    else:
                        # merge two sorted tuples of ((kind, i, j), power)
                        la,lb=len(ka),len(kb);ia=ib=0;merged=[]
                        while ia<la and ib<lb:
                            ak,ap=ka[ia];bk,bp=kb[ib]
                            if ak<bk:merged.append((ak,ap));ia+=1
                            elif bk<ak:merged.append((bk,bp));ib+=1
                            else:
                                sp=ap+bp
                                if sp:merged.append((ak,sp))
                                ia+=1;ib+=1
                        if ia<la:merged.extend(ka[ia:])
                        if ib<lb:merged.extend(kb[ib:])
                        km=tuple(merged)
                    v=out.get(km)
                    nv=ca*cb if v is None else v+ca*cb
                    if nv:out[km]=nv
                    elif v is not None:del out[km]
            if len(out)>maximum_terms:raise ExpansionLimit('local term limit')
            return out
        def build(i):
            if i in memo:return memo[i]
            node=nodes[i];kind=node['type']
            if kind=='parameter':raise ExpansionLimit('symbolic parameter stays in outer DAG')
            if kind=='rational':
                q=Fraction(int(node['numerator']),int(node['denominator']))
                res={():q} if q else {}
            elif kind=='bracket':
                a,b=labels[node['labels'][0]],labels[node['labels'][1]]
                if a==b:res={}
                elif a<b:res={(((node['kind'],a,b),1),):Fraction(1)}
                else:res={(((node['kind'],b,a),1),):Fraction(-1)}
            elif kind=='add':
                res={}
                for j in node['children']:
                    for km,c in build(j).items():
                        v=res.get(km)
                        nv=c if v is None else v+c
                        if nv:res[km]=nv
                        elif v is not None:del res[km]
                if len(res)>maximum_terms:raise ExpansionLimit('local term limit')
            elif kind=='multiply':
                res={():Fraction(1)}
                for j in node['children']:
                    res=mul_maps(res,build(j))
                    if not res:break
            elif kind=='power':
                base=build(node['base']);power=node['exponent']
                if not base:
                    if power<0:raise ValueError('zero denominator')
                    res={():Fraction(1)} if power==0 else {}
                elif len(base)!=1:
                    raise ExpansionLimit('factored sum power stays outer')
                else:
                    (km,c),=base.items()
                    if c==0 and power<0:raise ValueError('zero denominator')
                    if power==0:res={():Fraction(1)}
                    else:res={tuple((bk,p*power) for bk,p in km):c**power}
            else:
                raise ValueError('unknown DAG node')
            memo[i]=res;return res
        raw=build(index)
        bcache={}
        def get_bracket(bk):
            b=bcache.get(bk)
            if b is None:
                b=Bracket(bk[0],bk[1],bk[2]);bcache[bk]=b
            return b
        terms=tuple(
            LaurentMonomial.from_mapping(c,{get_bracket(bk):p for bk,p in km})
            for km,c in raw.items() if c
        )
        expr=SparseExpression(terms,context=self.context)
        self._sparse_cache[ckey]=expr
        return expr
    def local_groups(self,maximum_terms=25,maximum_products=4096):
        """All admissible add nodes; deterministic structure order, no target use."""
        result=[]
        for i,n in enumerate(self.nodes):
            if n['type']!='add':continue
            try:s=self.sparse(i,maximum_terms,maximum_products)
            except ExpansionLimit:continue
            if s.term_count>1:
                support={j for t in s.terms for a,_ in t.powers for j in (a.i,a.j)}
                overlap=max((len(support&{j for j,c in enumerate(row,1) if c}) for row in self.constraints.relations),default=0)
                denominator=tuple(sorted({str(a) for t in s.terms for a,p in t.powers if p<0}))
                result.append((i,s,overlap,denominator))
        return sorted(result,key=lambda x:(-x[2],x[3],x[1].term_count,x[0]))
    def stats(self):
        if self._stats is not None:return dict(self._stats)
        counts={};leaves=[]
        for n in self.nodes:
            k=n['type'];counts[k]=counts.get(k,0)+1
            if k in ('add','multiply'):leaves.append(sum(leaves[j] for j in n['children'])+1)
            elif k=='power':leaves.append(leaves[n['base']]+2)
            else:leaves.append(1)
        self._stats=dict(unique_nodes=len(self.nodes),node_types=counts,expanded_structure_nodes=leaves[self.root],constraints=len(self.constraints.relations))
        return dict(self._stats)

    def replace_sparse(self,index,expression):
        """Replace every identical shared subexpression, retaining outer factors."""
        if expression.context!=self.context:raise ValueError('replacement context differs')
        nodes=[];interned={}
        def intern(node):
            t=node['type']
            if t=='rational':key=('R',node['numerator'],node['denominator'])
            elif t=='bracket':key=('B',node['kind'],node['labels'][0],node['labels'][1])
            elif t=='power':key=('P',node['base'],node['exponent'])
            elif t=='multiply':key=('M',tuple(node['children']))
            elif t=='add':key=('A',tuple(node['children']))
            elif t=='parameter':key=('X',node['name'])
            else:key=json.dumps(node,sort_keys=True,separators=(',',':'))
            idx=interned.get(key)
            if idx is None:idx=len(nodes);interned[key]=idx;nodes.append(node)
            return idx
        def rational(q):return intern(dict(type='rational',numerator=str(q.numerator),denominator=str(q.denominator)))
        def product(children):
            q=Fraction(1);other=[]
            for j in children:
                n=nodes[j]
                if n['type']=='rational':q*=Fraction(int(n['numerator']),int(n['denominator']))
                else:other.append(j)
            if not q:return rational(Fraction(0))
            if q!=1 or not other:other.append(rational(q))
            return other[0] if len(other)==1 else intern(dict(type='multiply',children=sorted(other)))
        def addition(children):
            q=Fraction(0);other=[]
            for j in children:
                n=nodes[j]
                if n['type']=='rational':q+=Fraction(int(n['numerator']),int(n['denominator']))
                else:other.append(j)
            if q or not other:other.append(rational(q))
            return other[0] if len(other)==1 else intern(dict(type='add',children=sorted(other)))
        terms=[]
        for term in expression.terms:
            factors=[rational(term.coefficient)]
            for atom,power in term.powers:
                if not isinstance(atom,Bracket):raise ValueError('cut replacement must contain brackets only')
                j=intern(dict(type='bracket',kind=atom.kind,labels=[self.constraints.labels[atom.i-1],self.constraints.labels[atom.j-1]]))
                if power!=1:j=intern(dict(type='power',base=j,exponent=power))
                factors.append(j)
            terms.append(product(factors))
        replacement=addition(terms);mapped={index:replacement}
        def rebuild(i):
            if i in mapped:return mapped[i]
            n=dict(self.nodes[i]);kind=n['type']
            if kind in ('add','multiply'):
                children=[rebuild(j) for j in n['children']];out=addition(children) if kind=='add' else product(children)
            elif kind=='power':
                base=rebuild(n['base']);b=nodes[base]
                if b['type']=='rational':out=rational(Fraction(int(b['numerator']),int(b['denominator']))**n['exponent'])
                else:n['base']=base;out=intern(n)
            else:out=intern(n)
            mapped[i]=out;return out
        root=rebuild(self.root)
        r=dict(self.record,nodes=nodes,root=root)
        return CutDAG(r)

    def persistent(self, *, budget=None):
        from .cut_incremental_v1 import PersistentCut
        return PersistentCut(self, budget=budget)

    def affine_coefficients(self):
        """Exact coefficient-DAG separation; reject nonlinear/parameter denominators.

        No parameter is set to zero and discarded: all six coefficients survive.
        """
        nodes=[];interned={};polys=[]
        def intern(node):
            key=json.dumps(node,sort_keys=True,separators=(',',':'))
            if key not in interned:interned[key]=len(nodes);nodes.append(node)
            return interned[key]
        def rat(q):return intern(dict(type='rational',numerator=str(q.numerator),denominator=str(q.denominator)))
        zero=rat(Fraction(0));one=rat(Fraction(1))
        def mul(ids):
            ids=list(ids);q=Fraction(1);factors=[]
            while ids:
                j=ids.pop();n=nodes[j]
                if n['type']=='rational':q*=Fraction(int(n['numerator']),int(n['denominator']))
                elif n['type']=='multiply':ids.extend(n['children'])
                else:factors.append(j)
            if not q:return zero
            if q!=1 or not factors:factors.append(rat(q))
            return factors[0] if len(factors)==1 else intern(dict(type='multiply',children=sorted(factors)))
        def add(ids):
            counts={};constant=Fraction(0)
            for j in ids:
                n=nodes[j];q=Fraction(1);key=j
                if n['type']=='rational':constant+=Fraction(int(n['numerator']),int(n['denominator']));continue
                if n['type']=='multiply':
                    rest=[]
                    for k in n['children']:
                        z=nodes[k]
                        if z['type']=='rational':q*=Fraction(int(z['numerator']),int(z['denominator']))
                        else:rest.append(k)
                    key=mul(rest)
                counts[key]=counts.get(key,Fraction(0))+q
            terms=[mul([rat(q),j]) for j,q in counts.items() if q]
            if constant:terms.append(rat(constant))
            return zero if not terms else terms[0] if len(terms)==1 else intern(dict(type='add',children=sorted(terms)))
        for node in self.nodes:
            kind=node['type']
            if kind=='parameter':poly={int(node['name'][3:-1]):one}
            elif kind in ('rational','bracket'):poly={0:intern(node)}
            elif kind=='add':
                keys=set().union(*(polys[i].keys() for i in node['children']))
                poly={k:add(polys[i].get(k,zero) for i in node['children']) for k in keys}
            elif kind=='multiply':
                poly={0:one}
                for i in node['children']:
                    tmp={}
                    for k,v in poly.items():
                        for j,w in polys[i].items():
                            if k and j and v!=zero and w!=zero:raise ExpansionLimit('nonlinear parameter product')
                            key=k or j;tmp.setdefault(key,[]).append(mul([v,w]))
                    poly={k:add(v) for k,v in tmp.items()}
            elif kind=='power':
                base=polys[node['base']];power=node['exponent']
                if any(k and v!=zero for k,v in base.items()):
                    if power==1:poly=base
                    elif power==0:poly={0:one}
                    else:raise ExpansionLimit('non-affine parameter power')
                else:
                    j=base.get(0,zero);n=nodes[j]
                    poly={0:rat(Fraction(int(n['numerator']),int(n['denominator']))**power) if n['type']=='rational' else intern(dict(type='power',base=j,exponent=power))}
            polys.append({k:v for k,v in poly.items() if v!=zero})
        def compact(root):
            compact_nodes=[];mapping={}
            def visit(i):
                if i in mapping:return mapping[i]
                n=dict(nodes[i])
                if n['type'] in ('add','multiply'):n['children']=[visit(j) for j in n['children']]
                elif n['type']=='power':n['base']=visit(n['base'])
                mapping[i]=len(compact_nodes);compact_nodes.append(n);return mapping[i]
            root=visit(root)
            return CutDAG(dict(self.record,nodes=compact_nodes,root=root))
        return {k:compact(polys[self.root].get(k,zero)) for k in range(6)}

    def regroup_add(self, index, positions):
        """Exact associativity only: expose a subset of a large sum as a node."""
        parent=self.nodes[index]
        if parent['type']!='add':raise ValueError('group parent must be a sum')
        positions=tuple(positions)
        if len(set(positions))!=len(positions) or not 2<=len(positions)<len(parent['children']) or any(type(i) is not int or not 0<=i<len(parent['children']) for i in positions):raise ValueError('invalid group positions')
        nodes=[];mapping={};group_index=None
        selected=set(positions)
        for i,n in enumerate(self.nodes):
            n=dict(n)
            if n['type'] in ('add','multiply'):n['children']=[mapping[j] for j in n['children']]
            elif n['type']=='power':n['base']=mapping[n['base']]
            if i==index:
                group_index=len(nodes);nodes.append(dict(type='add',children=[j for k,j in enumerate(n['children']) if k in selected]))
                n['children']=[j for k,j in enumerate(n['children']) if k not in selected]+[group_index]
            mapping[i]=len(nodes);nodes.append(n)
        return CutDAG(dict(self.record,nodes=nodes,root=mapping[self.root])),group_index

    def boundary_groups(self, maximum_terms=25, maximum_groups=64, excluded_digests=()):
        """Budgeted overlapping windows of structurally related sum children.

        This limits region proposals, never the legal actions of an admitted region.
        Larger overlapping windows progressively include terms across boundaries.
        """
        proposals=[]
        for index,node in enumerate(self.nodes):
            if node['type']!='add' or len(node['children'])<3:continue
            try:self.sparse(index,maximum_terms);continue
            except ExpansionLimit:pass
            entries=[]
            for pos,child in enumerate(node['children']):
                try:state=self.sparse(child,maximum_terms)
                except ExpansionLimit:continue
                support={j for t in state.terms for a,_ in t.powers for j in (a.i,a.j)}
                relation=max(range(len(self.constraints.relations)),key=lambda k:len(support&{j for j,c in enumerate(self.constraints.relations[k],1) if c}),default=-1)
                denominator=tuple(sorted((a.kind,a.i,a.j,p) for t in state.terms for a,p in t.powers if p<0))
                entries.append((relation,denominator,pos))
            entries.sort();seen=set()
            for width in (4,8,16):
                for start in range(0,len(entries),max(1,width//2)):
                    positions=tuple(sorted(e[2] for e in entries[start:start+width]))
                    if positions in seen or not 2<=len(positions)<len(node['children']):continue
                    seen.add(positions);dag,group=self.regroup_add(index,positions)
                    try:state=dag.sparse(group,maximum_terms)
                    except ExpansionLimit:continue
                    if state.term_count>1 and state.digest not in excluded_digests:proposals.append((dag,group,state,index,positions))
                    if len(proposals)>=maximum_groups:return proposals
        return proposals
