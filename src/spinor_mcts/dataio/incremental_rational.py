"""Exact opaque-bracket rational evaluation with compact quotient witnesses."""
from fractions import Fraction
import flint


def atom(node):
    if node['type']=='bracket':return (node['kind'],*node['labels'])
    if node['type']=='parameter':return ('parameter',node['name'])
    return None


def reachable(dag):
    found=set();todo=[dag.root]
    while todo:
        i=todo.pop()
        if i in found:continue
        found.add(i);n=dag.nodes[i]
        todo.extend(n.get('children',[n['base']] if n['type']=='power' else []))
    return sorted(found)


class Evaluator:
    def __init__(self,atoms,check=lambda:None,maximum_terms=50000):
        self.atoms=atoms;self.check=check;self.maximum_terms=maximum_terms
        self.ctx=flint.fmpz_mpoly_ctx.get(['v'+str(i) for i in range(len(atoms))])
        self.one=self.ctx.constant(1);self.zero=self.ctx.constant(0)
        self.values=[];self.steps=[];self.guards=[];self.polynomials=[];self.ids={};self.work=0
        self.zero_id=self.constant(Fraction(0));self.one_id=self.constant(Fraction(1))

    def bound(self,p):
        self.check();self.work+=1
        if self.work>200000 or len(p)>self.maximum_terms or p.total_degree()>256:
            raise OverflowError(f'incremental rational complete polynomial/work capacity: terms={len(p)}, degree={p.total_degree()}, work={self.work}')
        if any(abs(int(q)).bit_length()>32768 for q in p.coeffs()):
            raise OverflowError('incremental rational complete coefficient capacity')
        return p

    def pid(self,p):
        self.bound(p);key=id(p)
        if key not in self.ids:self.ids[key]=len(self.polynomials);self.polynomials.append(p)
        return self.ids[key]

    def emit(self,op,n,d,**fields):
        if not d:raise ValueError('zero rational denominator')
        unit=1
        if int(d.to_dict()[max(d.to_dict())])<0:n,d=-n,-d;unit=-1
        entry=dict(op=op,n=self.pid(n),d=self.pid(d),unit=unit,**fields)
        self.steps.append(entry);self.values.append((n,d));return len(self.values)-1

    def constant(self,q):
        return self.emit('constant',self.ctx.constant(q.numerator),self.ctx.constant(q.denominator),q=str(q))

    def variable(self,index):return self.emit('atom',self.ctx.gen(index),self.one,atom=index)

    def add(self,left,right):
        a,b=self.values[left];c,d=self.values[right]
        g=self.bound(b.gcd(d));u=self.bound(b//g);v=self.bound(d//g)
        numerator=self.bound(a*v+c*u);h=self.bound(numerator.gcd(g))
        n=self.bound(numerator//h);den=self.bound(u*(d//h))
        return self.emit('add',n,den,left=left,right=right,g=self.pid(g),u=self.pid(u),v=self.pid(v),h=self.pid(h))

    def multiply(self,left,right):
        a,b=self.values[left];c,d=self.values[right]
        if not a or not c:return self.emit('zero-product',self.zero,self.one,left=left,right=right)
        g=self.bound(a.gcd(d));h=self.bound(c.gcd(b))
        an=self.bound(a//g);dd=self.bound(d//g);cn=self.bound(c//h);bb=self.bound(b//h)
        return self.emit('multiply',self.bound(an*cn),self.bound(bb*dd),left=left,right=right,
            g=self.pid(g),h=self.pid(h),an=self.pid(an),dd=self.pid(dd),cn=self.pid(cn),bb=self.pid(bb))

    def power(self,base,exponent):
        if type(exponent) is not int or abs(exponent)>64:raise OverflowError('complete rational power capacity')
        n,d=self.values[base]
        if exponent<0:
            if not n:raise ValueError('identically zero input inverse')
            self.guards.append(self.pid(n));n,d=d,n
        return self.emit('power',self.bound(n**abs(exponent)),self.bound(d**abs(exponent)),base=base,exponent=exponent)

    def evaluate(self,dag):
        positions={a:i for i,a in enumerate(self.atoms)};mapping={};bindings=[]
        for i in reachable(dag):
            self.check();node=dag.nodes[i];kind=node['type'];before=len(self.steps)
            if kind=='rational':value=self.constant(Fraction(int(node['numerator']),int(node['denominator'])))
            elif kind in ('bracket','parameter'):value=self.variable(positions[atom(node)])
            elif kind=='power':value=self.power(mapping[node['base']],node['exponent'])
            else:
                value=self.zero_id if kind=='add' else self.one_id
                for child in node['children']:
                    value=(self.add if kind=='add' else self.multiply)(value,mapping[child])
            mapping[i]=value;bindings.append(dict(node=i,output=value,steps=list(range(before,len(self.steps)))))
        return mapping[dag.root],bindings





def compact_reduce(source,check=lambda:None):
    atoms=sorted({atom(source.nodes[i]) for i in reachable(source) if atom(source.nodes[i]) is not None})
    if not atoms:raise ValueError('nonconstant free-ring source required')
    engine=Evaluator(atoms,check,500000);result,bindings=engine.evaluate(source)
    polys=[];ids={};steps=[]
    def witness(old):
        polynomial=engine.polynomials[old]
        body=tuple((tuple(int(k) for k in m),int(q)) for m,q in sorted(polynomial.to_dict().items()))
        if body not in ids:ids[body]=len(polys);polys.append([[list(m),str(q)] for m,q in body])
        return ids[body]
    for step in engine.steps:
        row={k:v for k,v in step.items() if k not in ('n','d','u','v','an','dd','cn','bb')}
        for key in ('g','h'):
            if key in row:row[key]=witness(row[key])
        steps.append(row)
    proof=dict(schema='incremental-free-ring-quotient-trace-v1',source=source.digest,
        atoms=[list(a) for a in atoms],polynomials=polys,steps=steps,bindings=bindings,result=result,
        original_inverse_steps=[i for i,s in enumerate(steps) if s['op']=='power' and s['exponent']<0])
    return engine,engine.values[result],proof


def compact_verify(source,record,check=lambda:None):
    """Reconstruct every rational operation with exact quotient residuals.

    No GCD result, rational output, source operand, or inverse precondition is
    trusted. Denominator nonvanishing follows inductively from the original
    inverse requirements and the verified product equations.
    """
    if (set(record)!={'schema','source','atoms','polynomials','steps','bindings','result','original_inverse_steps'}
            or record['schema']!='incremental-free-ring-quotient-trace-v1' or record['source']!=source.digest):
        raise ValueError('incremental complete source/schema binding')
    atoms=sorted({atom(source.nodes[i]) for i in reachable(source) if atom(source.nodes[i]) is not None})
    if not atoms or record['atoms']!=[list(a) for a in atoms]:raise ValueError('incremental full atom table')
    ctx=flint.fmpz_mpoly_ctx.get(['v'+str(i) for i in range(len(atoms))]);polys=[];work=0
    def bound(p):
        nonlocal work
        check();work+=1
        if work>200000 or len(p)>500000 or p.total_degree()>256 or any(abs(int(q)).bit_length()>32768 for q in p.coeffs()):
            raise OverflowError('complete quotient replay capacity')
        return p
    if len(record['polynomials'])>200000 or len(record['steps'])>200000:raise OverflowError('complete trace capacity')
    for body in record['polynomials']:
        check();data={};last=None
        if len(body)>500000:raise OverflowError('complete witness polynomial capacity')
        for powers,q in body:
            if (len(powers)!=len(atoms) or any(type(k) is not int or k<0 for k in powers)
                    or sum(powers)>256 or (last is not None and tuple(powers)<=last)
                    or type(q) is not str or len(q)>10000):raise ValueError('canonical quotient polynomial')
            value=int(q)
            if not value or str(value)!=q or abs(value).bit_length()>32768:raise ValueError('canonical exact coefficient')
            last=tuple(powers);data[last]=value
        polys.append(bound(ctx.from_dict(data)))
    def p(i):
        if type(i) is not int or not 0<=i<len(polys):raise ValueError('quotient polynomial index')
        value=polys[i]
        if not value:raise ValueError('zero quotient divisor')
        return value
    def divide(a,b):
        quotient=bound(a//b)
        if bound(quotient*b)!=a:raise ValueError('nonzero exact division residual')
        return quotient
    values=[]
    def previous(i):
        if type(i) is not int or not 0<=i<len(values):raise ValueError('quotient dependency order')
        return values[i]
    fields={'constant':{'q'},'atom':{'atom'},'add':{'left','right','g','h'},
        'multiply':{'left','right','g','h'},'zero-product':{'left','right'},'power':{'base','exponent'}}
    for step in record['steps']:
        check();op=step.get('op');unit=step.get('unit')
        if op not in fields or set(step)!=fields[op]|{'op','unit'} or type(unit) is not int or unit not in (-1,1):
            raise ValueError('complete quotient operation fields')
        if op=='constant':
            if type(step['q']) is not str or len(step['q'])>10000:raise ValueError('exact constant')
            q=Fraction(step['q']);n,d=ctx.constant(q.numerator),ctx.constant(q.denominator)
            if unit!=1:raise ValueError('constant denominator unit')
        elif op=='atom':
            if type(step['atom']) is not int or not 0<=step['atom']<len(atoms) or unit!=1:raise ValueError('opaque atom binding')
            n,d=ctx.gen(step['atom']),ctx.constant(1)
        elif op in ('add','multiply','zero-product'):
            a,b=previous(step['left']);c,e=previous(step['right'])
            if op=='add':
                g,h=p(step['g']),p(step['h']);u=divide(b,g);v=divide(e,g)
                n=divide(bound(a*v+c*u),h);d=bound(u*divide(e,h))
            elif op=='multiply':
                g,h=p(step['g']),p(step['h'])
                n=bound(divide(a,g)*divide(c,h));d=bound(divide(b,h)*divide(e,g))
            else:
                if a and c:raise ValueError('false zero-product')
                n,d=ctx.constant(0),ctx.constant(1)
        else:
            n,d=previous(step['base']);exponent=step['exponent']
            if type(exponent) is not int or abs(exponent)>64:raise ValueError('bounded complete power')
            if exponent<0:
                if not n:raise ValueError('zero original inverse base')
                n,d=d,n
            n,d=bound(n**abs(exponent)),bound(d**abs(exponent))
        n,d=bound(n*unit),bound(d*unit)
        if not d or int(d.to_dict()[max(d.to_dict())])<0:raise ValueError('canonical nonzero denominator')
        values.append((n,d))
    if record['original_inverse_steps']!=[i for i,s in enumerate(record['steps']) if s['op']=='power' and s['exponent']<0]:
        raise ValueError('original inverse domain omitted')
    if (len(values)<2 or record['steps'][:2]!=[dict(op='constant',q='0',unit=1),dict(op='constant',q='1',unit=1)]):
        raise ValueError('fixed quotient origins')
    mapping={};cursor=2;positions={a:i for i,a in enumerate(atoms)}
    if [b.get('node') for b in record['bindings']]!=reachable(source):raise ValueError('full source traversal')
    for binding in record['bindings']:
        check()
        if set(binding)!={'node','output','steps'}:raise ValueError('source binding fields')
        i=binding['node'];node=source.nodes[i];kind=node['type'];steps=binding['steps']
        if steps!=list(range(cursor,cursor+len(steps))):raise ValueError('source operation sequence')
        if kind in ('rational','bracket','parameter','power'):
            if len(steps)!=1:raise ValueError('source node operation missing')
            step=record['steps'][steps[0]]
            if kind=='rational':valid=step['op']=='constant' and Fraction(step['q'])==Fraction(int(node['numerator']),int(node['denominator']))
            elif kind in ('bracket','parameter'):valid=step['op']=='atom' and step['atom']==positions[atom(node)]
            else:valid=step['op']=='power' and step['base']==mapping[node['base']] and step['exponent']==node['exponent']
            output=steps[0]
        else:
            if len(steps)!=len(node['children']):raise ValueError('source nary operand missing')
            output=0 if kind=='add' else 1;valid=True
            for index,child in zip(steps,node['children']):
                step=record['steps'][index]
                valid=valid and step['op'] in (('add',) if kind=='add' else ('multiply','zero-product')) and step['left']==output and step['right']==mapping[child]
                output=index
        if not valid or type(binding['output']) is not int or binding['output']!=output:raise ValueError('actual source operation differs')
        mapping[i]=output;cursor+=len(steps)
    if cursor!=len(record['steps']) or type(record['result']) is not int or record['result']!=mapping[source.root]:raise ValueError('actual source root/coverage')
    return ctx,values[record['result']]


