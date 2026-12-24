"""Persistent normalized nodes; source-index replacement, never expansion.

The pool is run-local. Views are immutable. Legacy serialization remains an O(U)
compatibility boundary; it is measured separately from ancestor normalization.
"""
from collections import Counter
from dataclasses import dataclass,field
from fractions import Fraction
from types import MappingProxyType
from ..core.atomic_context import digest
from .cut_structure import Builder
from .cut_dag import CutDAG

VERSION = 'persistent-cut-incremental-v1'

class NodePool(Builder):
    def __init__(self, budget=None):
        self.budget = budget
        self.content = []
        self.counts = []
        self.domains = []
        super().__init__()

    def intern(self, node):
        if self.budget: self.budget.check(1)
        index = super().intern(node)
        if index == len(self.content):
            refs = node.get('children', [node['base']] if node['type']=='power' else [])
            shape = dict(node)
            if 'children' in shape: shape['children'] = sorted(self.content[i] for i in refs)
            if 'base' in shape: shape['base'] = self.content[node['base']]
            self.content.append(digest(shape))
            self.counts.append(sum(self.counts[i] for i in refs)+(2 if node['type']=='power' else 1))
            guards = set().union(*(self.domains[i] for i in refs))
            if node['type']=='power' and node['exponent']<0:
                guards.add('persistent-denominator:'+self.content[node['base']])
            self.domains.append(frozenset(guards))
        return index

    def operation(self, node, mapped):
        kind = node['type']
        if kind=='add': return self.add(mapped[i] for i in node['children'])
        if kind=='multiply': return self.mul(mapped[i] for i in node['children'])
        if kind=='power': return self.power(mapped[node['base']], node['exponent'])
        if kind=='rational': return self.rat(Fraction(int(node['numerator']),int(node['denominator'])))
        if kind=='bracket':
            a,b=node['labels']
            if a==b: return self.zero
            result=self.intern(dict(node,labels=sorted((a,b))))
            return self.mul([self.rat(-1),result]) if a>b else result
        return self.intern(dict(node))

    def sparse(self, expression, labels):
        terms=[]
        for term in expression.terms:
            factors=[self.rat(term.coefficient)]
            for atom,power in term.powers:
                i=self.intern(dict(type='bracket',kind=atom.kind,labels=[labels[atom.i-1],labels[atom.j-1]]))
                factors.append(self.power(i,power))
            terms.append(self.mul(factors))
        return self.add(terms)

class PersistentCut:
    def __init__(self, source, *, budget=None):
        # Defensive copy: source provenance is not a mutable caller-owned dict.
        import json
        self.source=CutDAG(json.loads(json.dumps(source.record)))
        self.source_digest=self.source.digest
        self.pool=NodePool(budget)
        mapping=[]; parents=[set() for _ in self.source.nodes]
        for i,node in enumerate(self.source.nodes):
            for j in node.get('children',[node['base']] if node['type']=='power' else []): parents[j].add(i)
            mapping.append(self.pool.operation(node,mapping))
        self.mapping=tuple(mapping);self.parents=tuple(frozenset(x) for x in parents)
        self.source_domain=frozenset().union(*(self.pool.domains[i] for i in mapping))

    def replace_sparse(self, region, expression):
        if expression.context!=self.source.context: raise ValueError('replacement context differs')
        if type(region) is not int or not 0<=region<len(self.mapping): raise ValueError('source region')
        affected=set(); todo=list(self.parents[region])
        while todo:
            i=todo.pop()
            if i not in affected: affected.add(i);todo.extend(self.parents[i])
        changed={region:self.pool.sparse(expression,self.source.constraints.labels)}
        class Overlay:
            def __getitem__(_,i): return changed[i] if i in changed else self.mapping[i]
        mapped=Overlay()
        for i in sorted(affected): changed[i]=self.pool.operation(self.source.nodes[i],mapped)
        root=mapped[self.source.root]
        return IncrementalView(self,root,region,len(affected),self.source_domain|self.pool.domains[root])

    def replace_occurrence(self,path,replacement,*,expected_source,positions=None):
        """Replace one source occurrence; shared-node replacement stays separate.

        Path entries are child positions (power has child position zero).
        Add-child selections use P1's explicit positions contract.
        """
        if expected_source!=self.source_digest:raise ValueError('stale occurrence source')
        if replacement.constraints!=self.source.constraints:raise ValueError('foreign occurrence constraints')
        node=self.source.root;spine=[]
        for position in path:
            raw=self.source.nodes[node]
            refs=raw.get('children',[raw['base']] if raw['type']=='power' else [])
            if type(position) is not int or not 0<=position<len(refs):raise ValueError('invalid occurrence path')
            spine.append((node,position));node=refs[position]
        current=self.pool.import_dag(replacement)[replacement.root]
        if positions is not None:
            raw=self.source.nodes[node]
            if raw['type']!='add' or not positions or len(set(positions))!=len(positions) or any(type(k) is not int or not 0<=k<len(raw['children']) for k in positions):
                raise ValueError('invalid occurrence selection')
            chosen=set(positions)
            current=self.pool.add([current]+[self.mapping[j] for k,j in enumerate(raw['children']) if k not in chosen])
        for parent,position in reversed(spine):
            raw=self.source.nodes[parent]
            refs=raw.get('children',[raw['base']] if raw['type']=='power' else [])
            mapped=[self.mapping[j] for j in refs];mapped[position]=current
            if raw['type']=='add':current=self.pool.add(mapped)
            elif raw['type']=='multiply':current=self.pool.mul(mapped)
            else:current=self.pool.power(mapped[0],raw['exponent'])
        return IncrementalView(self,current,tuple(path),len(spine),self.source_domain|self.pool.domains[current],scope='occurrence-path-v1')


@dataclass(frozen=True)
class IncrementalView:
    owner: PersistentCut
    root: int
    region: object
    ancestors: int
    domain: frozenset
    scope: str='shared-node-v1'
    binding: object=field(init=False)
    def __post_init__(self):
        object.__setattr__(self,'domain',frozenset(self.domain))
        object.__setattr__(self,'binding',MappingProxyType(dict(schema=VERSION,scope=self.scope,source=self.owner.source_digest,region=self.region,content=self.owner.pool.content[self.root])))

    def export(self):
        return self.owner.pool.export(self.owner.source,self.root)

    def stats(self):
        pool=self.owner.pool;seen=set();todo=[self.root];kinds=Counter()
        while todo:
            i=todo.pop()
            if i in seen: continue
            seen.add(i);node=pool.nodes[i];kinds[node['type']]+=1
            todo.extend(node.get('children',[node['base']] if node['type']=='power' else []))
        return dict(unique_nodes=len(seen),node_types=dict(kinds),expanded_structure_nodes=pool.counts[self.root],constraints=len(self.owner.source.constraints.relations))


def merge_region_incremental(persistent,region,replacement,*,carrier=None):
    """P1 catalog adapter; validates its source, content, occurrence and context."""
    from .bridge_regions import extract_region
    from .factor_context import occurrence_context
    source=persistent.source
    extract_region(source,region)
    if occurrence_context(source,region['occurrence'],carrier)!=region['context']:raise ValueError('stale region context')
    return persistent.replace_occurrence(region['occurrence'],replacement,expected_source=region['anchor'],positions=region.get('positions'))
