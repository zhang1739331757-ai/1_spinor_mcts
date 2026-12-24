"""Source-only exact structural replay; no checkpoint or reference reads."""
from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, normalize, splice, factor_view, multiply, reassemble, fragment
from spinor_mcts.dataio.graph_records import action_from_record
from spinor_mcts.rewrite.constrained import RelationAction, apply
from spinor_mcts.rewrite.closure import reduce_until_plateau, replay_closure

def verify_affine(source,parts):
    """Independent coefficient recurrence checks all six proposed DAGs."""
    if set(parts)!=set(range(6)):raise ValueError("missing coefficient")
    b=Builder();polys=[]
    for n in source.nodes:
        k=n["type"]
        if k=="parameter": p={int(n["name"][3:-1]):b.one}
        elif k in ("rational","bracket"):
            p={0:b.import_dag(CutDAG(dict(source.record,nodes=[n],root=0)))[0]}
        elif k=="add":
            p={j:b.add(polys[i].get(j,b.zero) for i in n["children"]) for j in range(6)}
        elif k=="multiply":
            p={0:b.one}
            for i in n["children"]:
                accum={}
                for j,x in p.items():
                    for l,y in polys[i].items():
                        if x==b.zero or y==b.zero:continue
                        if j and l:raise ExpansionLimit("nonlinear coefficient")
                        accum.setdefault(j or l,[]).append(b.mul([x,y]))
                p={j:b.add(xs) for j,xs in accum.items()}
        elif k=="power":
            p=polys[n["base"]];e=n["exponent"]
            if e==0:p={0:b.one}
            elif e==1:p=dict(p)
            elif any(j and x!=b.zero for j,x in p.items()):raise ExpansionLimit("parameter denominator or power")
            else:p={0:b.power(p.get(0,b.zero),e)}
        polys.append(p)
    for j in range(6):
        if parts[j].constraints!=source.constraints:raise ValueError("coefficient context")
        actual=b.import_dag(parts[j])[parts[j].root]
        if actual!=polys[source.root].get(j,b.zero):raise ValueError("coefficient reconstruction mismatch")
    return True

def local_replay(state,proof,constraints):
    if proof["kind"]=="structural":return state
    if proof["kind"]=="closure":return replay_closure(state,reduce_until_plateau(state))
    if proof["kind"]!="gnn" or proof["constraints"]!=constraints.digest:raise ValueError("unknown or foreign proof")
    current=state
    for r in proof["actions"]:
        action=RelationAction(r[1],r[2],bytes.fromhex(r[3]),r[4],r[5],r[6]) if r[0]=="momentum.signed-pair-v1" else action_from_record(r)
        current=apply(current,action,constraints)
    if current.digest_hex!=proof["endpoint"]:raise ValueError("local endpoint mismatch")
    return current

def replay_event(source,event):
    if event["source"]!=source.digest:raise ValueError("stale structural event")
    if event["kind"]=="normalize":return normalize(source)
    if event["kind"]=="coefficients":
        parts=source.affine_coefficients();verify_affine(source,parts)
        if set(map(int,event["steps"]))!=set(range(6)):raise ValueError("coefficient proof coverage")
        for key,steps in event["steps"].items():
            for step in steps:parts[int(key)]=replay_event(parts[int(key)],step)
        return reassemble(source,parts)
    if event["kind"]!="region":raise ValueError("unknown structural event")
    view=event["view"]
    parts=None
    if view["coefficient"] is not None:
        parts=source.affine_coefficients();verify_affine(source,parts);working=parts[view["coefficient"]]
    else:working=source
    if view.get("positions") is not None:
        working,node=working.regroup_add(view["parent"],view["positions"])
    else:node=view["node"]
    if view["mode"]=="direct":localdag=working;localnode=node;outer=None
    else:
        if view.get("positions") is not None:
            small=fragment(working,node);_,localdag,outer=factor_view(small,small.root,view["mode"])
        else:_,localdag,outer=factor_view(working,node,view["mode"])
        localnode=localdag.root
    state=localdag.sparse(localnode)
    if state.digest_hex!=event["local_source"]:raise ValueError("local source binding")
    result=local_replay(state,event["proof"],source.constraints)
    if outer is None:replacement=working.replace_sparse(node,result)
    else:
        num=localdag.replace_sparse(localnode,result)
        replacement=splice(working,node,multiply(num,outer))
    if parts is not None:
        parts[view["coefficient"]]=replacement;replacement=reassemble(source,parts)
    return replacement

def verify_run(source,directory,head=None):
    import json
    from pathlib import Path
    directory=Path(directory);head=head if head is not None else json.loads((directory/"HEAD.json").read_text());chain=[];seen=set();index=head["transaction"]
    while index is not None:
        if index in seen:raise ValueError("transaction cycle")
        seen.add(index);path=directory/f"tx-{index:06d}.json"
        if path.stat().st_size>128*1024*1024:raise ValueError("transaction allocation bound")
        r=json.loads(path.read_text())
        if r.get("schema")!="structure-transaction-v1":raise ValueError("unknown transaction schema")
        chain.append(r);index=r["parent"]
    current=source
    for r in reversed(chain):
        new=replay_event(current,r["event"])
        if new.digest!=r["endpoint_digest"] or new.record!=r["endpoint"]:raise ValueError("structural endpoint mismatch")
        if new.stats()["expanded_structure_nodes"]>=current.stats()["expanded_structure_nodes"]:raise ValueError("whole expression did not improve")
        current=new
    if current.digest!=head["endpoint"]:raise ValueError("head mismatch")
    return dict(exact_source_endpoint_replay=True,endpoint=current.digest,transactions=len(chain),reference_equivalence=False),current


def verify_coefficient_bank(original,directory,bank):
    if bank.get("schema")!="coefficient-progress-v1":raise ValueError("coefficient bank schema")
    _,base=verify_run(original,directory,dict(transaction=bank["base_transaction"],endpoint=bank["source"]))
    parts=base.affine_coefficients();verify_affine(base,parts)
    if set(bank["steps"])!={str(k) for k in range(6)} or set(bank["endpoints"])!={str(k) for k in range(6)}:raise ValueError("missing bank coefficient")
    for key,steps in bank["steps"].items():
        k=int(key)
        for event in steps:parts[k]=replay_event(parts[k],event)
        if parts[k].record!=bank["endpoints"][key]:raise ValueError("coefficient bank endpoint mismatch")
    return dict(exact_coefficients_replayed=True,steps=sum(map(len,bank["steps"].values())),zero_coefficients=[k for k,d in parts.items() if normalize(d).nodes[normalize(d).root]==dict(type="rational",numerator="0",denominator="1")],whole_acceptance=False)


def verify_ideal_certificate(left,right,certificate,budget=None):
    from spinor_mcts.rewrite.cut_ring import verify_ideal
    if certificate.get("schema")!="cut-ideal-v1":raise ValueError("ideal schema")
    witness=[dict(entry,coefficient=CutDAG(entry["coefficient"])) for entry in certificate["witness"]]
    return verify_ideal(left,right,witness,budget)
