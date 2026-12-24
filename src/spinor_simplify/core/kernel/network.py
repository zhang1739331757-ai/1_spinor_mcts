"""Experimental typed-DAG message-passing policy/success/cost network."""
from spinor_simplify.core.kernel import bootstrap
from spinor_simplify.core.kernel.core import *
import torch
from torch import nn
torch.set_num_threads(1)

KINDS=('rational','a','s','parameter','add','multiply','power')
_GRAPHS={};_FEATURES={}
GRAPH_CACHE_BYTES=64*1024**2
FEATURE_CACHE_BYTES=32*1024**2
def tensor_bytes(value):
    return sum(t.numel()*t.element_size() for t in value) if isinstance(value,tuple) else value.numel()*value.element_size()
def bounded_cache(cache,key,value,limit):
    size=tensor_bytes(value)
    if size>limit:return
    while cache and (len(cache)>=32 or sum(tensor_bytes(x) for x in cache.values())+size>limit):
        cache.pop(next(iter(cache)))
    cache[key]=value
def graph(d):
    key=d.digest
    if key in _GRAPHS:return _GRAPHS[key]
    xs=[];edges=[]
    label_idx=d.labels
    denom=max(1,len(label_idx)-1)
    for i,node in enumerate(d.nodes):
        ntype=node['type']
        k=node['kind'] if ntype=='bracket' else ntype
        f=[float(k==x) for x in KINDS]+[0.]*5
        if ntype=='bracket':
            lbls=node['labels'];f[7]=(label_idx[lbls[0]]-1)/denom;f[8]=(label_idx[lbls[1]]-1)/denom
        elif ntype=='power':f[9]=node['exponent']/8
        elif ntype=='rational':
            q=Fraction(int(node['numerator']),int(node['denominator']));f[10]=float(q>0)-float(q<0);f[11]=math.log1p(abs(float(q)))/8
        xs.append(f)
        refs=node['children'] if ntype in ('add','multiply') else (node['base'],) if ntype=='power' else ()
        if refs:edges.extend((j,i) for j in refs)
    result=torch.tensor(xs,dtype=torch.float32),torch.tensor(edges,dtype=torch.long).reshape(-1,2)
    bounded_cache(_GRAPHS,key,result,GRAPH_CACHE_BYTES);return result

def action_features(d,actions):
    # Fast cache key avoiding json.dumps over thousands of actions
    first_r=(actions[0]['node'],actions[0]['native'][0],actions[0]['native'][3]) if actions else ()
    last_r=(actions[-1]['node'],actions[-1]['native'][0],actions[-1]['native'][3]) if actions else ()
    key=(d.digest,len(actions),first_r,last_r)
    cached=_FEATURES.get(key)
    if cached is not None:return cached
    rows=[];inv_n=1.0/len(d.labels);node_term_feats={}
    for a in actions:
        r=a['native']
        node=a['node']
        tfeats=node_term_feats.get(node)
        if tfeats is None:
            s=d.sparse(node,maximum_terms=256,maximum_products=100000)
            tfeats={}
            for term in s.terms:
                hexid=term.term_id.hex()
                if hexid not in tfeats:
                    pos_sum=0;neg_sum=0
                    for _,p in term.powers:
                        if p>0:pos_sum+=p
                        elif p<0:neg_sum-=p
                    coeff=float(term.coefficient)
                    tfeats[hexid]=(len(term.powers)/20.0, pos_sum/20.0, neg_sum/20.0, float(term.coefficient>0), math.log1p(abs(coeff))/8.0)
            node_term_feats[node]=tfeats
        tid=r[3]
        tf=tfeats.get(tid)
        if tf is None:raise StopIteration from None
        if r[0]=='schouten.isolate':
            atom=r[1];ps=r[2]
            rows.append((1.0, float(atom[1]=='s'), atom[2]*inv_n, atom[3]*inv_n, ps[0]*inv_n, ps[1]*inv_n, 0.0, tf[0], tf[1], tf[2], tf[3], tf[4]))
        else:
            rows.append((0.0, 0.0, r[4]*inv_n, r[5]*inv_n, r[6]*inv_n, 0.0, 1.0, tf[0], tf[1], tf[2], tf[3], tf[4]))
    result=torch.tensor(rows,dtype=torch.float32).reshape(-1,12)
    bounded_cache(_FEATURES,key,result,FEATURE_CACHE_BYTES);return result

class PolicyValue(nn.Module):
    architecture='demo-typed-DAG-message-passing-policy-success-cost-v1'
    def __init__(self,width=48):
        super().__init__();self.width=width;self.input=nn.Linear(12,width)
        self.up=nn.ModuleList([nn.Linear(width,width) for _ in range(2)]);self.down=nn.ModuleList([nn.Linear(width,width) for _ in range(2)])
        self.norm=nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.context=nn.Sequential(nn.Linear(width+5,width),nn.ReLU())
        self.policy=nn.Sequential(nn.Linear(width+12,width),nn.ReLU(),nn.Linear(width,1))
        self.value=nn.Linear(width,1);self.distance=nn.Sequential(nn.Linear(width,1),nn.Softplus())
        self.forwards=0
    def forward(self,d,actions,goal,horizon):
        self.forwards+=1;x,edges=graph(d);h=torch.relu(self.input(x))
        for up,down,norm in zip(self.up,self.down,self.norm):
            incoming=torch.zeros_like(h);outgoing=torch.zeros_like(h)
            if len(edges):
                src,dst=edges[:,0],edges[:,1];incoming.index_add_(0,dst,up(h[src]));outgoing.index_add_(0,src,down(h[dst]))
            h=norm(torch.relu(h+incoming+outgoing))
        flags=h.new_tensor([len(d.labels)/6,horizon/8,math.log1p(cost(d))/8,math.log1p(goal)/8,(term_count(d) or 0)/32])
        pooled=h.mean(0)
        self.last_state_embedding=(d.digest,pooled.detach())
        g=self.context(torch.cat((pooled,flags)));af=action_features(d,actions)
        logits=self.policy(torch.cat((g.expand(len(actions),-1),af),dim=1)).squeeze(-1) if actions else h.new_empty(0)
        return logits,self.value(g).squeeze(),self.distance(g).squeeze()

