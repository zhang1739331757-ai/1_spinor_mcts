"""Exact structural views; no model, target or implicit momentum assumptions."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from .cut_dag import CutDAG, ExpansionLimit

VERSION = "cut-structure-v1"
ACTIVE_BUDGET = None
from contextvars import ContextVar
from contextlib import contextmanager
_LOCAL_BUDGET=ContextVar('cut_structure_budget',default=None)

@contextmanager
def structural_budget(budget):
    token=_LOCAL_BUDGET.set(budget)
    try:yield
    finally:_LOCAL_BUDGET.reset(token)

def charge(n=1):
    budget=_LOCAL_BUDGET.get() or ACTIVE_BUDGET
    if budget is not None: budget.charge(n)

class Builder:
    """Hash-consed commutative ring operations, without distributive expansion."""
    def __init__(self):
        self.nodes = []
        self.scalars = []
        self.table = {}
        self.zero = self.rat(0)
        self.one = self.rat(1)
    def intern(self, node):
        t = node["type"]
        if t == "rational":
            key = ("R", node["numerator"], node["denominator"])
        elif t == "bracket":
            key = ("B", node["kind"], node["labels"][0], node["labels"][1])
        elif t == "power":
            key = ("P", node["base"], node["exponent"])
        elif t == "multiply":
            key = ("M", tuple(node["children"]))
        elif t == "add":
            key = ("A", tuple(node["children"]))
        elif t == "parameter":
            key = ("X", node["name"])
        else:
            key = json.dumps(node, sort_keys=True, separators=(",", ":"))
        idx = self.table.get(key)
        if idx is None:
            idx = len(self.nodes)
            self.table[key] = idx
            self.nodes.append(node)
            self.scalars.append(
                Fraction(int(node["numerator"]), int(node["denominator"]))
                if t == "rational" else None
            )
        return idx
    def rat(self, q):
        charge()
        if type(q) is not Fraction:
            q = Fraction(q)
        key = ("R", str(q.numerator), str(q.denominator))
        idx = self.table.get(key)
        if idx is None:
            idx = len(self.nodes)
            self.table[key] = idx
            self.nodes.append(dict(type="rational", numerator=key[1], denominator=key[2]))
            self.scalars.append(q)
        return idx
    def scalar(self, i):
        return self.scalars[i]
    def mul(self, ids):
        todo = list(ids); factors = []; q = Fraction(1); nodes = self.nodes; scalars = self.scalars
        while todo:
            i = todo.pop(); c = scalars[i]
            if c is not None: charge(); q *= c
            elif nodes[i]["type"] == "multiply": todo.extend(nodes[i]["children"])
            else: factors.append(i)
        if not q: return self.zero
        if q != 1 or not factors: factors.append(self.rat(q))
        if len(factors) == 1: return factors[0]
        factors.sort()
        return self.intern(dict(type="multiply", children=factors))
    def add(self, ids):
        todo = list(ids); terms = {}; constant = Fraction(0); nodes = self.nodes; scalars = self.scalars
        one_frac = Fraction(1)
        while todo:
            i = todo.pop(); c = scalars[i]
            if c is not None: charge(); constant += c; continue
            n = nodes[i]
            t = n["type"]
            if t == "add": todo.extend(n["children"]); continue
            if t == "multiply":
                q = one_frac; rest = []; had_scalar = False
                for j in n["children"]:
                    c = scalars[j]
                    if c is None: rest.append(j)
                    else: charge(); q = c if not had_scalar else q * c; had_scalar = True
                charge()
                if not had_scalar:
                    key_i = i
                elif not rest:
                    key_i = self.one
                elif len(rest) == 1:
                    key_i = rest[0]
                else:
                    # n["children"] was already flattened & sorted; stripping scalars preserves order
                    key_i = self.intern(dict(type="multiply", children=rest))
            else:
                q = one_frac; charge(); key_i = i
            prev = terms.get(key_i)
            terms[key_i] = q if prev is None else prev + q
        result = []
        for i, q in terms.items():
            if not q: continue
            if q == 1:
                result.append(i)
            elif i == self.one:
                result.append(self.rat(q))
            else:
                rq = self.rat(q)
                ni = nodes[i]
                if ni["type"] != "multiply":
                    result.append(self.intern(dict(type="multiply", children=[rq, i] if rq <= i else [i, rq])))
                else:
                    result.append(self.mul([rq, i]))
        if constant: result.append(self.rat(constant))
        if not result: return self.zero
        if len(result) == 1: return result[0]
        result.sort()
        return self.intern(dict(type="add", children=result))
    def power(self, base, exponent):
        q = self.scalar(base)
        if q is not None: charge(max(1,abs(exponent))); return self.rat(q ** exponent)
        if exponent == 0: return self.one
        if exponent == 1: return base
        return self.intern(dict(type="power", base=base, exponent=exponent))
    def import_dag(self, dag):
        mapping = []
        for n in dag.nodes:
            k = n["type"]
            if k == "rational": i = self.rat(Fraction(int(n["numerator"]), int(n["denominator"])))
            elif k == "add": i = self.add(mapping[j] for j in n["children"])
            elif k == "multiply": i = self.mul(mapping[j] for j in n["children"])
            elif k == "power": i = self.power(mapping[n["base"]], n["exponent"])
            elif k == "bracket":
                a, b = n["labels"]
                i = self.zero if a == b else self.intern(dict(n, labels=sorted([a,b])))
                if a > b: i = self.mul([self.rat(-1), i])
            else: i = self.intern(dict(n))
            mapping.append(i)
        return mapping
    def export(self, template, root):
        nodes = []; mapping = {}
        def visit(i):
            if i in mapping: return mapping[i]
            n = dict(self.nodes[i])
            if n["type"] in ("add", "multiply"): n["children"] = [visit(j) for j in n["children"]]
            elif n["type"] == "power": n["base"] = visit(n["base"])
            mapping[i] = len(nodes); nodes.append(n); return mapping[i]
        root = visit(root)
        return CutDAG._from_trusted(dict(template.record, nodes=nodes, root=root), template)

def normalize(dag):
    b = Builder(); m = b.import_dag(dag)
    return b.export(dag, m[dag.root])

def splice(dag, node, replacement):
    if dag.constraints != replacement.constraints: raise ValueError("foreign constraints")
    b = Builder(); r = b.import_dag(replacement)[replacement.root]; mapping = []
    for i, n in enumerate(dag.nodes):
        if i == node: v = r
        elif n["type"] == "add": v = b.add(mapping[j] for j in n["children"])
        elif n["type"] == "multiply": v = b.mul(mapping[j] for j in n["children"])
        elif n["type"] == "power": v = b.power(mapping[n["base"]], n["exponent"])
        else: v = b.import_dag(CutDAG(dict(dag.record, nodes=[n], root=0)))[0]
        mapping.append(v)
    return b.export(dag, mapping[dag.root])

def reassemble(template, parts):
    if set(parts) != set(range(6)): raise ValueError("all six coefficients required")
    b = Builder(); terms = []
    for k in range(6):
        if parts[k].constraints != template.constraints: raise ValueError("coefficient context")
        root = b.import_dag(parts[k])[parts[k].root]
        terms.append(root if k == 0 else b.mul([root, b.intern(dict(type="parameter", name=f"x1[{k}]"))]))
    return b.export(template, b.add(terms))

def factor_view(dag, node, mode="common_factor", prepared=None):
    """Exact local distributivity. Never cancels a denominator or adds a pole."""
    b, mapping = prepared if prepared is not None else (Builder(), None)
    if mapping is None: mapping=b.import_dag(dag)
    root = mapping[node]; n = b.nodes[root]
    if n["type"] != "add": raise ExpansionLimit("not a sum")
    terms = n["children"]
    factors = [Counter(b.nodes[i]["children"] if b.nodes[i]["type"] == "multiply" else [i]) for i in terms]
    common = factors[0].copy()
    for f in factors[1:]: common &= f
    if mode == "common_factor":
        # Numerical coefficients remain in the numerator.
        common = Counter({i:p for i,p in common.items() if b.scalar(i) is None})
        if not common: raise ExpansionLimit("no explicit common factor")
        numerator = b.add(b.mul(list((f-common).elements())) for f in factors)
        outer = list(common.elements())
    elif mode == "common_denominator":
        denoms = []
        for f in factors:
            d = Counter()
            for i,p in f.items():
                z=b.nodes[i]
                if z["type"] == "power" and z["exponent"] < 0: d[z["base"]] += -z["exponent"]*p
            denoms.append(d)
        denominator = Counter()
        for d in denoms: denominator |= d
        if not denominator: raise ExpansionLimit("no explicit denominator")
        residuals=[]
        for f,d in zip(factors,denoms):
            keep=[i for i in f.elements() if not (b.nodes[i]["type"]=="power" and b.nodes[i]["exponent"]<0)]
            keep += [b.power(i,p) for i,p in (denominator-d).items()]
            residuals.append(b.mul(keep))
        numerator=b.add(residuals);outer=[b.power(i,-p) for i,p in denominator.items()]
    else: raise ValueError("unknown factor view")
    numdag=b.export(dag,numerator)
    full=b.export(dag,b.mul([numerator]+outer))
    return full, numdag, b.export(dag,b.mul(outer))

def multiply(a,b):
    if a.constraints!=b.constraints:raise ValueError("context")
    builder=Builder(); x=builder.import_dag(a)[a.root]; y=builder.import_dag(b)[b.root]
    return builder.export(a,builder.mul([x,y]))

def audit(dag):
    occurrence=[0]*len(dag.nodes);occurrence[dag.root]=1
    for i in range(len(dag.nodes)-1,-1,-1):
        n=dag.nodes[i]
        for j in n.get("children",[n["base"]] if n["type"]=="power" else []):occurrence[j]+=occurrence[i]
    flags=[];support=[];cost=[];rows=[];first=Counter();labels=dag.labels
    prep=Builder(); prepared=(prep,prep.import_dag(dag))
    for i,n in enumerate(dag.nodes):
        children=n.get("children",[n["base"]] if n["type"]=="power" else [])
        f=set().union(*(flags[j] for j in children));s=set().union(*(support[j] for j in children))
        if n["type"]=="parameter":f.add("parameter_coefficient")
        if n["type"]=="bracket":s.update(labels[x] for x in n["labels"])
        if n["type"]=="power" and dag.nodes[n["base"]]["type"] in ("add","multiply"):f.add("nested_factor")
        if n["type"]=="power" and n["exponent"]<0:f.add("denominator")
        flags.append(f);support.append(s)
        c=1
        if n["type"]=="add":c=sum(cost[j] for j in children)
        elif n["type"]=="multiply":
            for j in children:c=min(100001,c*cost[j])
        elif n["type"]=="power":c=min(100001,cost[n["base"]]**min(abs(n["exponent"]),8))
        cost.append(min(100001,c))
        if n["type"]!="add" or not occurrence[i]:continue
        reason="admitted"
        try:state=dag.sparse(i);reason="admitted" if state.term_count>1 else "trivial"
        except ExpansionLimit as e:reason=str(e)
        first[reason]+=1
        coverage=[[j,k,[v.numerator,v.denominator]] for j,row in enumerate(dag.constraints.relations) for k,v in enumerate(row,1) if k in s and v]
        for mode in ("common_factor","common_denominator"):
            try:factor_view(dag,i,mode,prepared);f.add(mode)
            except ExpansionLimit:pass
        rows.append(dict(node=i,occurrences=occurrence[i],first_reason=reason,tags=sorted(f),estimated_expanded_terms=cost[i],relations=coverage,actual_candidate_cost=None))
    return dict(schema=VERSION,source=dag.digest,constraints=dag.constraints.digest,reachable_add_nodes=len(rows),first_failure=dict(first),rows=rows,scope="unique reachable add nodes; occurrences separate; estimates saturated at 100001")


def fragment(dag,root):
    """Copy only reachable structure, without normalization or expansion."""
    nodes=[];mapping={}
    def visit(i):
        if i in mapping:return mapping[i]
        n=dict(dag.nodes[i])
        if n["type"] in ("add","multiply"):n["children"]=[visit(j) for j in n["children"]]
        elif n["type"]=="power":n["base"]=visit(n["base"])
        mapping[i]=len(nodes);nodes.append(n);return mapping[i]
    root=visit(root)
    return CutDAG(dict(dag.record,nodes=nodes,root=root))
