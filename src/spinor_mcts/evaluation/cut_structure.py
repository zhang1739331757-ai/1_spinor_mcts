"""Isolated source-only experiment. Does not change public CLI or MCTS."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import time
try:import resource
except ImportError:resource=None
from contextlib import contextmanager
import sys

def deny_reference_access(event,args):
    if event=="open" and isinstance(args[0],(str,bytes)):
        path=str(Path(os.fsdecode(args[0])).resolve())
        if path.endswith(".mx") or "/czm_reference/" in path or path.endswith("_reference.json"):
            raise PermissionError("solver reference access blocked")
from spinor_mcts.dataio.cut_dag import CutDAG, ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, factor_view, normalize, multiply, splice, reassemble, fragment
from spinor_mcts.replay.cut_structure import verify_affine, local_replay

WEIGHTS="3e9d870905b140757448cf76ce531dc5ed86760b6d3fc31fa7d5b7a0bc90a1cf"

def atomic(path,record):
    path=Path(path);tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(record,f,separators=(",",":"));f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

class LocalAlgebraTimeout(RuntimeError): pass

class WallBudgetExpired(BaseException):
    """Pass through broad Exception wrappers in unchanged production code."""
    pass

@contextmanager
def local_deadline(seconds=5):
    remaining,interval=signal.getitimer(signal.ITIMER_REAL)
    previous=signal.getsignal(signal.SIGALRM);start=time.monotonic()
    if 0<remaining<=seconds:
        yield
        return
    def timeout(*_):raise LocalAlgebraTimeout("local algebra 5 second budget")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        if remaining:signal.setitimer(signal.ITIMER_REAL,max(.000001,remaining-(time.monotonic()-start)),interval)

class Store:
    def __init__(self,path,source):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        self.current=source;self.head=None;self.serial=0
        atomic(self.path/"HEAD.json",dict(transaction=None,endpoint=source.digest))
    def accept(self,base,parent,event,candidate,ledger):
        if candidate.stats()["expanded_structure_nodes"]>=self.current.stats()["expanded_structure_nodes"]:return False
        if event["source"]!=base.digest:raise ValueError("stale event")
        block=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM,signal.SIGTERM})
        try:
            index=self.serial;self.serial+=1
            atomic(self.path/f"tx-{index:06d}.json",dict(schema="structure-transaction-v1",parent=parent,event=event,endpoint=candidate.record,endpoint_digest=candidate.digest,ledger=dict(ledger)))
            atomic(self.path/"HEAD.json",dict(transaction=index,endpoint=candidate.digest))
            self.current=candidate;self.head=index
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,block)
        return True

class Views:
    def __init__(self,source,new):
        self.source=source;self.parts=None;self.steps={k:[] for k in range(6)};self.queues={};self.prepared={};self.reasons=Counter()
        if new:
            try:self.parts=source.affine_coefficients();verify_affine(source,self.parts)
            except ExpansionLimit as e:self.reasons[str(e)]+=1
        self.domains={None:source}
        if self.parts is not None:self.domains.update(self.parts)
    def candidates(self,k,boundary,new):
        key=(k,boundary)
        if key in self.queues:return self.queues[key]
        d=self.domains[k];out=[]
        if boundary:
            # Build structural overlap before asking whether children are Laurent.
            groups=[]
            supports=[];denoms=[]
            for n in d.nodes:
                ch=n.get("children",[n["base"]] if n["type"]=="power" else [])
                support=set().union(*(supports[j] for j in ch));den=set().union(*(denoms[j] for j in ch))
                if n["type"]=="bracket":support.update(d.labels[x] for x in n["labels"])
                if n["type"]=="power" and n["exponent"]<0:den.add((n["base"],n["exponent"]))
                supports.append(support);denoms.append(den)
            for i,n in enumerate(d.nodes):
                if n["type"]!="add" or len(n["children"])<3:continue
                entries=[]
                for pos,j in enumerate(n["children"]):
                    cover=tuple(sum(bool(c) and t in supports[j] for t,c in enumerate(row,1)) for row in d.constraints.relations)
                    entries.append((tuple(sorted(denoms[j])),tuple(-x for x in cover),pos))
                entries.sort()
                for width in (4,8,16):
                    for start in range(0,len(entries),width//2):
                        positions=tuple(sorted(x[2] for x in entries[start:start+width]))
                        if 2<=len(positions)<len(entries):groups.append((i,positions))
            for i,positions in dict.fromkeys(groups):
                for mode in ("common_factor","common_denominator","direct"):
                    out.append(dict(coefficient=k,parent=i,positions=list(positions),mode=mode))
        else:
            for i,state,_,_ in d.local_groups():out.append(dict(coefficient=k,node=i,mode="direct"))
            if new:
                for i,n in enumerate(d.nodes):
                    if n["type"]=="add":
                        for mode in ("common_factor","common_denominator"):out.append(dict(coefficient=k,node=i,mode=mode))
        self.queues[key]=out
        return out
    def material(self,view):
        d=self.domains[view["coefficient"]]
        if "positions" in view:d,node=d.regroup_add(view["parent"],view["positions"])
        else:node=view["node"]
        if view["mode"]=="direct":local=d;lnode=node;outer=None
        else:
            if "positions" not in view:
                key=view["coefficient"]
                if key not in self.prepared:
                    b=Builder();self.prepared[key]=(b,b.import_dag(d))
                prepared=self.prepared[key]
            else:prepared=None
            if prepared is None:
                small=fragment(d,node);_,local,outer=factor_view(small,small.root,view["mode"])
            else:_,local,outer=factor_view(d,node,view["mode"],prepared)
            lnode=local.root
        state=local.sparse(lnode)
        if state.term_count<2 and view["mode"]=="direct":raise ExpansionLimit("trivial local numerator")
        def merge(result,coefficient_only=False):
            if outer is None:replacement=d.replace_sparse(node,result)
            else:replacement=splice(d,node,multiply(local.replace_sparse(lnode,result),outer))
            if view["coefficient"] is not None and not coefficient_only:
                parts=dict(self.parts);parts[view["coefficient"]]=replacement
                replacement=reassemble(self.source,parts)
            return replacement
        return state,merge,d

def incremental_search(root,provider,seed,on_verified,ledger):
    from spinor_mcts.search.constrained import ConstraintEnvironment
    from spinor_mcts.search.mcts import SparseMCTS,MCTSLimits
    from spinor_mcts.rewrite.rank import complexity_rank
    class Observed(ConstraintEnvironment):
        def __init__(self):
            super().__init__(root,provider.constraints,provider.task);self.paths={(root.digest,0):()};self.best=complexity_rank(root)
        def candidates(self,state):
            old=state.digest in self.domains;r=super().candidates(state)
            if not old:ledger["candidate_descriptors"]+=len(r.actions)
            return r
        def transition(self,state,action,*,step=0):
            result=super().transition(state,action,step=step);ledger["transitions"]+=1
            prefix=self.paths.get((state.digest,step))
            if prefix is not None:
                chain=prefix+(action,);self.paths.setdefault((result.state.digest,step+1),chain)
                rank=complexity_rank(result.state)
                if rank<self.best:
                    proof=dict(kind="gnn",constraints=provider.constraints.digest,actions=[a.record for a in chain],endpoint=result.state.digest_hex)
                    checked=local_replay(root,proof,provider.constraints)
                    on_verified(checked,proof);self.best=rank
            return result
    env=Observed()
    tree=SparseMCTS(env,provider,simulations=16,gamma=provider.task.gamma,avoid_path_cycles=False,seed=seed,limits=MCTSLimits(maximum_nodes=10000,maximum_candidate_descriptors=1000000,maximum_materialized_states=128))
    return tree.search(root,temperature=1.)

def solve(args):
    started=time.monotonic();cpu=time.process_time();deadline=started+args.seconds
    sys.addaudithook(deny_reference_access)
    source=CutDAG.load(args.source);source_file_hash=hashlib.sha256(args.source.read_bytes()).hexdigest();store=Store(args.output,source)
    ledger=Counter(candidate_descriptors=0,transitions=0,model_calls=0,regions=0,boundary_attempts=0,boundary_executed=0,coefficient_operations=0)
    status="running";attempted_states=set();attempted=set();diagnostics=Counter();trace=[];timings=Counter();view_cache=None;cursor=0;active_region=None
    def expired(*_):raise WallBudgetExpired("wall budget")
    old_alarm=signal.signal(signal.SIGALRM,expired);old_term=signal.signal(signal.SIGTERM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))
    try:
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=WEIGHTS:raise ValueError("fixed checkpoint hash mismatch")
        from spinor_mcts.models.graph.constrained_network import ConstrainedGraphNetwork,ConstrainedProvider
        from spinor_mcts.core.search_task import SearchTask
        from spinor_mcts.rewrite.rank import complexity_rank
        from spinor_mcts.rewrite.closure import reduce_until_plateau,replay_closure
        import torch
        from spinor_mcts.dataio import cut_structure as algebra
        from spinor_mcts.rewrite.cut_ring import Budget,RingLimit
        algebra.ACTIVE_BUDGET=Budget(limit=args.operations,seconds=max(.001,deadline-time.monotonic()))
        torch.set_num_threads(1);torch.manual_seed(args.seed);torch.use_deterministic_algorithms(True)
        t=time.monotonic();model=ConstrainedGraphNetwork.load(args.checkpoint);model.eval();timings["model_load"]=time.monotonic()-t
        while ledger["regions"]<args.groups:
            if resource is not None and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>8*1024*1024:raise MemoryError("8 GiB RSS ceiling")
            base=store.current;parent=store.head;t=time.monotonic()
            if view_cache is None or view_cache.source.digest!=base.digest:view_cache=Views(base,args.mode=="new")
            domains=([1,2,3,4,5,0,None] if view_cache.parts is not None else [None]);selected=None
            boundary=args.mode=="new" and cursor%4==3
            # Boundary queue gets its own slot; fallback is recorded explicitly.
            for boundary_pass in ([True,False] if boundary else [False]):
                for offset in range(len(domains)):
                    k=domains[(cursor+offset)%len(domains)]
                    choices=view_cache.candidates(k,boundary_pass,args.mode=="new")
                    preferred=("common_factor","common_denominator","direct")[cursor%3] if args.mode=="new" else "direct"
                    for view in sorted(choices,key=lambda v:v["mode"]!=preferred):
                        key=(base.digest,view_cache.domains[k].digest,json.dumps(view,sort_keys=True))
                        if key in attempted:continue
                        attempted.add(key)
                        if boundary_pass:ledger["boundary_attempts"]+=1
                        try:
                            with local_deadline():state,merge,localbase=view_cache.material(view)
                        except (ExpansionLimit,LocalAlgebraTimeout) as e:diagnostics[str(e)]+=1;continue
                        if args.mode=="old" and state.digest in attempted_states:continue
                        attempted_states.add(state.digest)
                        selected=(view,state,merge,localbase);break
                    if selected:break
                if selected:break
            cursor+=1;timings["grouping"]+=time.monotonic()-t
            if selected is None:status="local_groups_consumed";break
            view,state,merge,localbase=selected;ledger["regions"]+=1
            active_region=dict(view=view,status="running",mcts_censored_reason=None)
            region_start=dict(ledger)
            coefficient=view["coefficient"]
            prefix=list(view_cache.steps[coefficient]) if coefficient is not None else []
            if "positions" in view:ledger["boundary_executed"]+=1
            accepted=0
            def on_verified(local,proof):
                nonlocal accepted
                ledger["local_verified_improvements"]+=1
                t=time.monotonic()
                try:
                    with local_deadline():candidate=merge(local,coefficient_only=coefficient is not None)
                    if coefficient is not None:
                        if candidate.stats()["expanded_structure_nodes"]>=view_cache.parts[coefficient].stats()["expanded_structure_nodes"]:return
                        # The local base precedes regrouping; replay recreates that regrouping.
                        localview=dict(view,coefficient=None)
                        coefficient_source=view_cache.domains[coefficient]
                        # Multiple incumbents in one MCTS call replace, rather than append to, its prefix.
                        event=dict(kind="region",source=coefficient_start.digest,view=localview,local_source=state.digest_hex,proof=proof)
                        view_cache.parts[coefficient]=candidate;view_cache.domains[coefficient]=candidate
                        view_cache.steps[coefficient]=prefix+[event]
                        for key in ((coefficient,False),(coefficient,True)):view_cache.queues.pop(key,None)
                        view_cache.prepared.pop(coefficient,None)
                        ledger["coefficient_accepted"]+=1
                        bank=dict(schema="coefficient-progress-v1",source=base.digest,base_transaction=parent,steps=view_cache.steps,endpoints={str(k):v.record for k,v in view_cache.parts.items()},whole_accepted=False)
                        atomic(store.path/("coefficients-"+base.digest+".json"),bank)
                        # Recombine at most once per six coefficient improvements.
                        all_zero=all(view_cache.parts[k].nodes[view_cache.parts[k].root].get("type")=="rational" and int(view_cache.parts[k].nodes[view_cache.parts[k].root]["numerator"])==0 for k in range(1,6))
                        if ledger["coefficient_accepted"]%6 and not all_zero:return
                        with local_deadline():candidate=reassemble(base,view_cache.parts)
                        event=dict(kind="coefficients",source=base.digest,steps=view_cache.steps)
                    else:
                        event=dict(kind="region",source=base.digest,view=view,local_source=state.digest_hex,proof=proof)
                    if store.accept(base,parent,event,candidate,ledger):
                        accepted+=1;ledger["whole_accepted"]+=1;ledger["accepted_"+proof["kind"]]+=1
                    else:
                        ledger["whole_rejected"]+=1
                        atomic(store.path/"last_verified_local.json",dict(event=event,global_before=store.current.stats()["expanded_structure_nodes"],global_candidate=candidate.stats()["expanded_structure_nodes"],whole_accepted=False))
                except LocalAlgebraTimeout as e:diagnostics[str(e)]+=1
                finally:timings["proof_splice_save"]+=time.monotonic()-t
            coefficient_start=view_cache.domains.get(coefficient)
            if view["mode"]!="direct":on_verified(state,dict(kind="structural"))
            if state.term_count<2:
                active_region["status"]="completed"
                trace.append(dict(region=ledger["regions"],view=view,accepted=accepted,elapsed=time.monotonic()-started,structural_only=True))
                continue
            t=time.monotonic();closed=replay_closure(state,reduce_until_plateau(state));timings["closure"]+=time.monotonic()-t
            if complexity_rank(closed)<complexity_rank(state):on_verified(closed,dict(kind="closure"))
            else:
                provider=ConstrainedProvider(model,base.constraints,SearchTask(complexity_rank(state),getattr(args,'horizon',3),goal=getattr(args,'task_goal','rank_decrease')));t=time.monotonic()
                proof_before=timings["proof_splice_save"]
                try:
                    policy=incremental_search(state,provider,args.seed,on_verified,ledger)
                    active_region["mcts_censored_reason"]=policy.censored_reason
                    if policy.censored_reason:ledger["mcts_censored_regions"]+=1
                finally:
                    ledger["model_calls"]+=provider.calls;timings["network"]+=provider.neural_seconds;timings["graph_input"]+=provider.feature_seconds
                    timings["search_other"]+=max(0.,time.monotonic()-t-provider.neural_seconds-provider.feature_seconds-(timings["proof_splice_save"]-proof_before))
            active_region["status"]="completed" if not active_region["mcts_censored_reason"] else "mcts_censored"
            ledger["coefficient_operations"]=algebra.ACTIVE_BUDGET.operations
            trace.append(dict(region=ledger["regions"],view=view,accepted=accepted,elapsed=time.monotonic()-started,mcts_censored_reason=active_region["mcts_censored_reason"],work={k:ledger[k]-region_start.get(k,0) for k in ("candidate_descriptors","transitions","model_calls","coefficient_operations")}))
        else:status="group_budget"
    except (TimeoutError,WallBudgetExpired):status="resource_censored"
    except MemoryError:status="memory_censored"
    except Exception as exc:
        from spinor_mcts.rewrite.cut_ring import RingLimit
        from spinor_mcts.search.environments.sparse import SearchResourceExhausted
        if isinstance(exc,(RingLimit,SearchResourceExhausted)):status="work_censored";diagnostics[str(exc)]+=1
        else:status="invalid";raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_alarm);signal.signal(signal.SIGTERM,old_term)
        from spinor_mcts.dataio import cut_structure as algebra
        if algebra.ACTIVE_BUDGET is not None:ledger["coefficient_operations"]=algebra.ACTIVE_BUDGET.operations
        algebra.ACTIVE_BUDGET=None
        if hashlib.sha256(args.source.read_bytes()).hexdigest()!=source_file_hash or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=WEIGHTS:status="invalid_asset_changed"
        atomic(store.path/"endpoint.json",store.current.record)
        atomic(store.path/"receipt.json",dict(schema="structure-solve-v1",status=status,mode=args.mode,seed=args.seed,source=source.digest,endpoint=store.current.digest,source_stats=source.stats(),endpoint_stats=store.current.stats(),weights=WEIGHTS,seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,peak_rss_kib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else None),active_region=active_region,other_seconds=max(0.,time.monotonic()-started-sum(timings.values())),ledger=dict(ledger),timings=dict(timings),diagnostics=dict(diagnostics),chart_used=False,reference_access=False,full_reference_equivalence_proven=False,trace=trace,exact_algebra_work_note="coefficient_operations counts new structural Builder rational arithmetic, including replay construction; existing Laurent arithmetic is not included; descriptors and transitions reported separately"))
    return status

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("old","new"),required=True);p.add_argument("--seconds",type=float,default=60);p.add_argument("--groups",type=int,default=256);p.add_argument("--seed",type=int,default=20261021);p.add_argument("--operations",type=int,default=4000000)
    a=p.parse_args()
    if not 0<a.seconds<=240 or not 1<=a.groups<=256 or not 1<=a.operations<=4000000:raise ValueError("bounded experiment limits")
    print(solve(a))
if __name__=="__main__":main()
