"""Isolated structure experiments: source-only algebra, unchanged fixed GNN."""
import json,time,signal
from pathlib import Path
from collections import Counter
from spinor_mcts.dataio.cut_dag import CutDAG
from spinor_mcts.dataio.cut_structure import fragment, normalize, splice
from spinor_mcts.dataio.cut_incremental import IncrementalDAG, coefficient_delta
from spinor_mcts.dataio.cut_algebra import factor_ring, local_candidates
from spinor_mcts.rewrite.cut_ring import Budget,RingLimit
from spinor_mcts.evaluation.cut_structure import atomic, local_deadline, LocalAlgebraTimeout


def algebra(source,output,seconds=10,operations=1000000,features=None):
    # Source-only verifier has no reference generator or reference-file access.
    from spinor_mcts.replay.controlled_algebra import verify_local
    features=set(['lazy','sharing','incremental','schedule','overlap','witness'] if features is None else features)
    started=time.monotonic();current=source;events=[];ledger=Counter();cache={};status='completed'
    budget=Budget(limit=operations,seconds=seconds,terms=20000)
    while time.monotonic()-started<seconds:
        best=None;index=IncrementalDAG(current)
        nodes=[i for i,n in enumerate(current.nodes) if n['type']=='add']
        if 'schedule' in features:nodes.sort(key=lambda i:(len(current.nodes[i]['children']),i))
        # Full-root free-ring cancellation reuses factors across region boundaries.
        jobs=[None]+nodes
        for i in jobs:
            try:
                budget.charge();ledger['regions']+=1
                d=current if i is None else fragment(current,i)
                with local_deadline(min(2,max(.001,seconds-(time.monotonic()-started)))):
                    candidates=[factor_ring(d)]
                    if i is not None and 'lazy' in features and index.support[i]:
                        for k in sorted(index.support[i]):
                            coefficient=index.coefficient_dag(i,k);ledger['coefficients_materialized']+=1
                            reduced=factor_ring(coefficient)
                            verify_local(coefficient,reduced)
                            delta,_=coefficient_delta(current,i,k,reduced);candidates.append(factor_ring(delta))
                    if i is not None and 'witness' in features:candidates.extend(x[0] for x in local_candidates(d,budget))
                    for candidate in candidates:
                        if candidate.digest==d.digest:continue
                        key=(d.digest,candidate.digest)
                        # Exact replay and original domain are required before splice.
                        if key in cache and 'sharing' in features:proof=cache[key];ledger['proof_cache_hits']+=1
                        else:proof=verify_local(d,candidate);cache[key]=proof
                        whole=candidate if i is None else index.replace_all(i,candidate,current.digest) if 'incremental' in features else splice(current,i,candidate)
                        # Recombine without fully expanding; cancellation is also proved.
                        if 'overlap' in features:
                            combined=factor_ring(whole)
                            verify_local(whole,combined);whole=combined
                        size=whole.stats()['expanded_structure_nodes']
                        if size<current.stats()['expanded_structure_nodes'] and (best is None or size<best[0]):
                            event=dict(node=i,before=d.digest,after=candidate.record,proof=proof,recombine='overlap' in features)
                            if i is not None and 'incremental' in features and 'overlap' not in features:event['whole_after']=whole.record
                            best=(size,whole,event)
                        ledger['candidates']+=1
            except (LocalAlgebraTimeout,RingLimit) as e:
                ledger[type(e).__name__]+=1
                if isinstance(e,RingLimit):status='work_censored';break
            except ValueError:ledger['proof_or_domain_rejected']+=1
        if best is None:break
        _,endpoint,event=best
        events.append(dict(source=current.digest,endpoint=endpoint.digest,**event));current=endpoint;ledger['whole_accepted']+=1
        atomic(Path(output)/'algebra_checkpoint.json',dict(schema='controlled-algebra-v2',source=source.digest,endpoint=current.record,events=events))
        if status!='completed':break
    if time.monotonic()-started>=seconds:status='wall_censored'
    result=dict(schema='controlled-algebra-v2',source=source.digest,endpoint=current.record,events=events,status=status,seconds=time.monotonic()-started,operations=budget.operations,ledger=dict(ledger),features=sorted(features))
    atomic(Path(output)/'algebra.json',result);return current,result


def replay_algebra(source,record):
    from spinor_mcts.replay.controlled_algebra import verify_local
    if record.get('schema') not in ('controlled-algebra-v1','controlled-algebra-v2'):raise ValueError('unknown algebra certificate')
    if record['source']!=source.digest:raise ValueError('wrong algebra source')
    current=source
    for event in record['events']:
        if event['source']!=current.digest:raise ValueError('stale algebra source')
        i=event['node'];d=current if i is None else fragment(current,i);candidate=CutDAG(event['after'])
        proof=verify_local(d,candidate)
        if d.digest!=event['before'] or proof!=event['proof']:raise ValueError('local proof binding')
        whole=candidate if i is None else splice(current,i,candidate)
        if event['recombine']:
            combined=factor_ring(whole);verify_local(whole,combined);whole=combined
        if 'whole_after' in event:
            if record['schema']!='controlled-algebra-v2':raise ValueError('unversioned whole representation')
            claimed=CutDAG(event['whole_after']);verify_local(whole,claimed);whole=claimed
        if whole.digest!=event['endpoint'] or whole.stats()['expanded_structure_nodes']>=current.stats()['expanded_structure_nodes']:raise ValueError('whole acceptance mismatch')
        current=whole
    if current.digest!=CutDAG(record['endpoint']).digest:raise ValueError('algebra endpoint')
    return current


def main():
    import argparse,sys,resource
    from types import SimpleNamespace
    from spinor_mcts.evaluation import cut_structure as legacy
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--mode',choices=['baseline','new'],required=True);p.add_argument('--seconds',type=float,default=20);p.add_argument('--operations',type=int,default=1000000);p.add_argument('--groups',type=int,default=64);p.add_argument('--seed',type=int,default=2026102201);p.add_argument('--disable',default='');args=p.parse_args()
    started=time.monotonic();cpu=time.process_time();args.output.mkdir(parents=True,exist_ok=False)
    def guard(event,values):
        if event=='open' and isinstance(values[0],(str,bytes)):
            import os
            path=str(Path(os.fsdecode(values[0])).resolve())
            if '/references/' in path or path.endswith('_reference.json') or path.endswith('.mx'):raise PermissionError('controlled solver reference access blocked')
    sys.addaudithook(guard);source=CutDAG.load(args.source)
    all_features={'lazy','sharing','incremental','schedule','overlap','witness'};features=all_features-set(filter(None,args.disable.split(',')))
    if args.mode=='new':prepared,rec=algebra(source,args.output,seconds=min(10,args.seconds/3),operations=args.operations,features=features)
    else:
        prepared=source;rec=dict(schema='controlled-algebra-v1',source=source.digest,endpoint=source.record,events=[],seconds=0,operations=0,ledger={},status='disabled');atomic(args.output/'algebra.json',rec)
    path=args.output/'prepared.json';atomic(path,prepared.record)
    if args.mode=='new' and 'lazy' in features:
        original=legacy.Views
        class LazyViews(original):
            def __init__(self,source,new):super().__init__(source,False)
            def candidates(self,k,boundary,new):
                rows=super().candidates(k,boundary,new)
                if boundary:rows=[v for v in rows if len(v.get('positions',[]))<=8]
                if 'schedule' in features:rows=sorted(rows,key=lambda v:(len(v.get('positions',[])),v.get('node',v.get('parent',0))))
                return rows
        legacy.Views=LazyViews
    remaining=max(.001,args.seconds-(time.monotonic()-started))
    status=legacy.solve(SimpleNamespace(source=path,output=args.output/'gnn',checkpoint=args.checkpoint,mode='new',seconds=remaining,operations=max(1,args.operations-rec['operations']),groups=args.groups,seed=args.seed))
    native=json.loads((args.output/'gnn/receipt.json').read_text())
    atomic(args.output/'receipt.json',dict(schema='controlled-solve-v1',mode=args.mode,seed=args.seed,status=status,seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source=source.digest,algebra_seconds=rec['seconds'],algebra_ledger=rec['ledger'],native=native,features=sorted(features),resource_policy='user-overridden reservation; not an exclusive timing claim'))
    print(json.dumps(dict(status=status,mode=args.mode,seconds=time.monotonic()-started)))
if __name__=='__main__':main()
