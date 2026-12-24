"""Offline source-only direct simplification and GNN-MCTS tool bridging."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from ..runtime.blind_launch import formal


class _DeferredProvider:
    zero_value=True
    """Instantiate inference only when search actually requests a prediction."""
    def __init__(self,factory,*,environment_factory=None):self.factory=factory;self.delegate=None;self.environment_factory=environment_factory
    def bind_environment(self,state,environment):
        if self.environment_factory is None:return state
        from dataclasses import replace
        self.delegate=self.environment_factory(environment)
        return replace(state,behavior_version=self.delegate.behavior_digest)
    @property
    def calls(self):return self.delegate.calls if self.delegate is not None else 0
    @property
    def records(self):return self.delegate.records if self.delegate is not None else []
    def predict(self,state,domain):
        if self.delegate is None:self.delegate=self.factory()
        return self.delegate.predict(state,domain)


def direct_tiers(args):
    cheap=getattr(args,'direct_cheap_seconds',None)
    if cheap is None:return (('cheap',1.),('standard',args.tool_seconds))
    if isinstance(cheap,bool) or not math.isfinite(cheap) or not 0<cheap<=3600:
        raise ValueError('cheap direct tier must be positive and bounded')
    return (('cheap',min(cheap,args.tool_seconds)),('standard',args.tool_seconds))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--continuation',type=Path)
    p.add_argument('--direct-publish-resume',action='store_true')
    p.add_argument('--direct-service-regions',type=int,default=256)
    p.add_argument('--direct-post-whole-regions',type=int,default=None)
    p.add_argument('--direct-execution-policy',choices=['legacy-v30','measured-chunks-v1'],default='legacy-v30')
    p.add_argument('--direct-coordinate-depth',type=int,choices=[2,3],default=2)
    p.add_argument('--direct-chart-max-terms',type=int,choices=[2000000,8000000,16000000],default=2000000)
    p.add_argument('--direct-coefficient-order',choices=['source','structure-ascending'],default='source')
    p.add_argument('--direct-slice-seconds',type=float,default=None)
    p.add_argument('--direct-resume-attempts',type=int,choices=range(9),default=4,help='bounded same-request continuations within the original tool quota')
    p.add_argument('--direct-request',dest='input',type=Path,default=None,help='one source-bound exact catalog region invocation;never a complete scan')
    p.add_argument('--direct-service',action='store_true',help='P1 versioned direct scan; opt-in pending retention')
    p.add_argument('--carrier','--config',dest='config',type=Path,help='explicit source-bound carrier metadata')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--tool-seconds',type=float,default=10)
    p.add_argument('--direct-cheap-seconds',type=float,default=None,help='optional first direct-scan tier; legacy default is one second')
    p.add_argument('--bridge-tool-seconds',type=float,default=1)
    p.add_argument('--bridge-methods',default='closure',help='actual leaf continuation: closure,factor,chart')
    p.add_argument('--bridge-peak',type=int,default=3,choices=[3,6,12,24],help='explicit whole-DAG peak multiplier; never removes actions')
    p.add_argument('--chart-direction',choices=['auto','angle','square'],default='angle')
    p.add_argument('--methods',default='closure,factor,chart')
    p.add_argument('--simulations',type=int,default=32)
    p.add_argument('--horizon',type=int,default=2,choices=[2,4,8])
    p.add_argument('--regions',type=int,default=8)
    p.add_argument('--region-policy',choices=['legacy','natural-first'],default='legacy')
    p.add_argument('--direct-region-terms',type=int,default=64)
    p.add_argument('--bridge-region-terms',type=int,default=25)
    p.add_argument('--bridge-schedule',choices=['after-stall','each-round'],default='after-stall',
                   help='each-round checks regional tool baselines even after whole-expression progress')
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--frozen-full-successor-provider',action='store_true',help='explicit frozen complete-successor engineering provider; value off')
    p.add_argument('--uniform',action='store_true')
    p.add_argument('--direct-only',action='store_true')
    p.add_argument('--telemetry',action='store_true',help='append-only search observation; no change to action or model semantics')
    p.add_argument('--bridge-baselines-only',action='store_true',help='matched MCTS-off control: retain region/tool baselines, skip atomic search and model loading')
    return p


@formal
def run(a):
    from ..runtime.blind_contract import require
    from ..runtime.atomic_budget import AtomicBudget,AtomicCapacity,AtomicDeadline
    from ..dataio.factor_context import load_source
    from ..dataio.cut_dag import CutDAG,ExpansionLimit
    from ..dataio.cut_structure import normalize
    from ..dataio.atomic_records import atomic_json
    from ..core.atomic_context import digest
    from ..dataio.bridge_regions import proposals
    from ..evaluation.factor_worker import run as option,fixed_deadline,FixedOptionExpired
    from ..rewrite.context_closure import close,replay
    from ..search.atomic_context_env import initial_state
    c=require();started=time.monotonic()
    continuation_record=None
    if c.get('mode')=='continuation':
        continuation_record=json.loads((a.output/'bridge-continuation.json').read_text())
        checkpoint=continuation_record['budget']
        checkpoint['spent']=max(checkpoint['spent'],c['prior_consumed_seconds'])
        budget=AtomicBudget.from_checkpoint(checkpoint)
    else:budget=AtomicBudget(max(.001,c['deadline']-started-min(5.,a.seconds*.1)))
    tiers=direct_tiers(a)
    methods=a.methods.split(',')
    if not set(methods)<= {'closure','factor','chart'} or not methods:raise ValueError('unknown direct method')
    if not 1<=a.regions<=64 or not 1<=a.rounds<=64 or not 1<=a.simulations<=4096:raise ValueError('search bounds')
    if not 2<=a.direct_region_terms<=64 or not 2<=a.bridge_region_terms<=25:raise ValueError('region term bounds')
    search_enabled=not a.direct_only and not getattr(a,'bridge_baselines_only',False)
    if search_enabled:
        if a.checkpoint is None:raise ValueError('checkpoint required for search')

    model_hash=c['inputs'].get(str(a.checkpoint.resolve())) if search_enabled else 'model-free'
    if search_enabled and not model_hash:raise ValueError('checkpoint not bound by owner')
    carrier=None
    if getattr(a,'config',None):
        from ..dataio.physical_carrier import load
        carrier=load(a.config,hashlib.sha256(a.source.read_bytes()).hexdigest())
    selected_request=getattr(a,'input',None)
    if selected_request is not None and (not a.direct_only or not a.direct_service or len(methods)!=1 or a.rounds!=1 or continuation_record is not None):raise ValueError('selected direct invocation requires a cold one-method one-round deterministic service')
    source=load_source(a.source);current=source if selected_request is not None else normalize(source);initial=current.stats()
    journal=None
    if getattr(a,'telemetry',False):
        from ..runtime.search_journal import SearchJournal
        journal=SearchJournal(a.output/'telemetry')
        journal.emit('pipeline_started',dict(source=source.digest,source_record=source.record,direct_only=a.direct_only,model_sha256=model_hash if search_enabled else None))
    cumulative_domain=set();proof_chain=[];retained_domain_sources={source.digest:source}
    def retain_domain(dag):
        retained_domain_sources[dag.digest]=dag
        for node in dag.nodes:
            if node['type']=='power' and node['exponent']<0:
                cumulative_domain.add('dag:'+digest(dict(nodes=dag.nodes[:node['base']+1],root=node['base'])))
    retain_domain(source)
    events=[];total_calls=0;bridges=0;status='running';reason=None;model=None
    def inference_provider(observer,environment=None):
        nonlocal model
        budget.check()
        if environment is not None:
            if a.uniform:raise ValueError('frozen GNN provider cannot be relabeled uniform')
            from ..models.inference.frozen_context_v1 import FrozenFullSuccessorProvider,full_successor_behavior
            import torch
            torch.set_num_threads(1)
            behavior=full_successor_behavior(model_hash,environment,horizon=a.horizon,simulations=a.simulations,seconds=a.seconds)
            provider=FrozenFullSuccessorProvider(a.checkpoint,checkpoint_sha256=model_hash,behavior=behavior,environment=environment,observer=observer)
            model=provider.model
            return provider
        from ..models.inference.atomic_context_provider import AtomicContextProvider
        if model is None:
            from ..models.graph.context_atomic import AtomicContextGraphV2
            import torch
            torch.set_num_threads(1);torch.manual_seed(a.seed)
            if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=model_hash:raise ValueError('checkpoint changed after owner binding')
            model=AtomicContextGraphV2.load(a.checkpoint)
        budget.check()
        return AtomicContextProvider(model,model_hash=model_hash,zero_value=True,uniform=a.uniform,observer=observer)
    def metrics(dag):
        result=dag.stats()
        result['laurent_terms']=None
        if result['expanded_structure_nodes']<=50000:
            try:result['laurent_terms']=dag.sparse(dag.root,4096,1000000).term_count
            except ExpansionLimit:pass
        return result
    def save():
        atomic_json(a.output/'endpoint.json',current.record)
        atomic_json(a.output/'summary.json',dict(schema='source-only-tool-bridge-pipeline-v1',status=status,reason=reason,
            source_digest=source.digest,endpoint_digest=current.digest,source_structure=source.stats(),root=initial,endpoint=metrics(current),
            events=events,gnn_calls=total_calls,tool_bridges=bridges,model_sha256=model_hash,model_loaded=model is not None,
            model_architecture='atomic-context-quotient-gnn-v2',effective_value=0,
            carrier=carrier,direct_service=getattr(a,'direct_service',False),
            source_only=True,historical_endpoint_read=False,historical_tree_read=False,external_llm=False,
            mcts_enabled=not a.direct_only and not getattr(a,'bridge_baselines_only',False),
            exact_scope='rational identities on the common admissible domain; chart exceptions retained in proofs; global pointwise extension not certified',
            cumulative_domain=sorted(cumulative_domain),proof_chain=proof_chain,
            budget=budget.record(),owner_startup_seconds=started-(c['deadline']-c['total_seconds']),
            scheduling=dict(schema='source-region-tool-schedule-v2',region_policy=a.region_policy,
                direct_region_terms=a.direct_region_terms,bridge_region_terms=a.bridge_region_terms,
                bridge_schedule=a.bridge_schedule,methods=methods,bridge_methods=a.bridge_methods.split(',')),
            implementation=c['implementation'],import_root=str(Path(__file__).resolve().parents[1]),
            **(dict(preparation_profile='exact-parent-selected-region-v1',selected_region_request_sha256=c['inputs'][str(selected_request.resolve())]) if selected_request is not None else {})))
    if continuation_record is not None:
        current=CutDAG(continuation_record['current'])
        proof_chain=list(continuation_record['proof_chain'])
        cumulative_domain.update(continuation_record.get('cumulative_domain',[]))
        for record in continuation_record['domain_sources']:retain_domain(CutDAG(record))
    save()
    try:
        with budget.hard_deadline():
            for round_id in range(a.rounds):
                improved=False;incomplete=False
                if getattr(a,'direct_service',False):
                    from ..evaluation.direct_tools import DirectTools
                    service_name=f'service_{round_id}' if continuation_record is None else f'service_resume_{c["attempt_id"]}_{round_id}'
                    service=DirectTools(a.output/service_name,run_id=c['run_id'],carrier=carrier,domain_sources=tuple(retained_domain_sources.values()))
                    def commit_direct(endpoint,result):
                        nonlocal current
                        parent=current.digest;current=endpoint;retain_domain(current)
                        intermediate=result['proof'].get('intermediate_domain_source')
                        if intermediate is not None:retain_domain(CutDAG(intermediate))
                        cumulative_domain.add('proof-domain:'+digest(result['proof']))
                        proof_chain.append(dict(source=parent,endpoint=current.digest,
                            artifact=service_name+'/'+result['artifact'],proof_sha256=digest(result['proof'])))
                        save()
                    if continuation_record is not None:
                        from ..runtime.blind_restart import claim
                        handle=continuation_record['item']['handle']
                        if handle['sha256'] not in c.get('restart_handles',[]):raise ValueError('untrusted supervisor restart handle')
                        token=service.restore_resume(handle,budget,trusted_handle=handle['sha256'],checkpoint_root=a.output,
                            owner_binding=handle['owner_binding'],claim=claim)
                        resumed=service.resume(token,budget)
                        if resumed['accepted']:commit_direct(CutDAG(resumed['endpoint']),resumed)
                        events.append(dict(phase='owner-continuation',status=resumed['status'],artifact=resumed['artifact'],accepted=resumed['accepted']))
                        continuation_record=None
                        if not resumed['accepted']:
                            if a.direct_publish_resume and resumed.get('resumable'):
                                from ..runtime.blind_restart import owner_binding,publish
                                handle=service.export_resume(resumed['resume_token'],budget,owner_binding=owner_binding(),publish=publish)
                                atomic_json(a.output/'bridge-continuation.json',dict(schema='p1-formal-tool-continuation-v1',
                                    item=dict(handle=handle),budget=budget.checkpoint(),current=current.record,proof_chain=proof_chain,
                                    cumulative_domain=sorted(cumulative_domain),domain_sources=[d.record for d in retained_domain_sources.values()]))
                            status='resource_hard';save();break
                    def publish_continuation(item,checkpoint):
                        atomic_json(a.output/'bridge-continuation.json',dict(schema='p1-formal-tool-continuation-v1',
                            item=item,budget=checkpoint,current=current.record,proof_chain=proof_chain,cumulative_domain=sorted(cumulative_domain),
                            domain_sources=[d.record for d in retained_domain_sources.values()]))
                    if selected_request is not None:
                        from ..evaluation.direct_selected import execute_selected
                        report=execute_selected(service,current,carrier,selected_request,methods[0],a.tool_seconds,budget,parameters=dict(direction=a.chart_direction,execution_policy=a.direct_execution_policy,coefficient_order=a.direct_coefficient_order,coordinate_depth=a.direct_coordinate_depth,maximum_terms=a.direct_chart_max_terms) if methods[0]=='chart' else None)
                        for event in report['events']:
                            if event['accepted']:commit_direct(CutDAG(event['endpoint']),event)
                    else:
                        report=service.scan(current,carrier,dict(methods=methods,rounds=a.rounds,maximum_regions=a.direct_service_regions,
                            post_whole_regions=a.direct_post_whole_regions,
                            publish_resume=publish_continuation if a.direct_publish_resume else None,execution_parameters=dict(execution_policy=a.direct_execution_policy,coefficient_order=a.direct_coefficient_order,coordinate_depth=a.direct_coordinate_depth,maximum_terms=a.direct_chart_max_terms,**({'slice_seconds':a.direct_slice_seconds} if a.direct_slice_seconds is not None else {})),chart_direction=a.chart_direction,resume_attempts=getattr(a,'direct_resume_attempts',4),tiers=tiers,on_accept=commit_direct),budget)
                    events.append(dict(phase='direct-service',status=report['status'],roots=report['roots'],
                        calls=len(report['events']),artifact=f'service_{round_id}/selected-report.json' if selected_request is not None else f'service_{round_id}/scan.json'))
                    incomplete=report['status']!='finite_fixed_point'
                    save()
                    if not search_enabled:
                        status=report['status'];break
                    if incomplete:
                        # Resource-hard/unknown tasks are not strict bridge-training roots.
                        status=report['status'];break
                else:
                    for method in methods:
                        budget.check();before=current;before_C=before.stats()['expanded_structure_nodes']
                        folder=a.output/f'direct_{round_id}_{method}';folder.mkdir(exist_ok=False)
                        atomic_json(folder/'source.json',before.record)
                        seconds=min(a.tool_seconds,max(.001,budget.limit-budget.elapsed-.1))
                        if journal:journal.emit('direct_started',dict(round=round_id,method=method,source=before.digest,before_C=before_C,seconds=seconds,artifact=folder.name))
                        if method=='closure':
                            proof_events=[];complete=True;local_started=time.monotonic()
                            for anchor,node,context in proposals(current,maximum_terms=a.direct_region_terms,maximum_regions=a.regions,policy=a.region_policy):
                                budget.check();local=anchor.sparse(node,64,100000)
                                end,proof=close(local,anchor.constraints,seconds=max(.001,seconds-(time.monotonic()-local_started)),check=budget.check)
                                end=replay(local,anchor.constraints,proof)
                                candidate=normalize(anchor.replace_sparse(node,end))
                                complete &= proof['status']=='completed'
                                if candidate.stats()['expanded_structure_nodes']<current.stats()['expanded_structure_nodes']:
                                    current=candidate;proof_events.append(dict(anchor=anchor.record,region=node,proof=proof,endpoint=current.digest));break
                                if time.monotonic()-local_started>=seconds:complete=False;break
                            atomic_json(folder/'proof.json',dict(schema='context-closure-whole-v1',events=proof_events,complete=complete))
                            tool_status='completed' if complete else 'censored'
                        else:
                            try:
                                with fixed_deadline(seconds):option(before,method,folder,seconds,chart_direction=a.chart_direction)
                                result=json.loads((folder/'result.json').read_text());tool_status=result['status']
                                candidate=CutDAG.load(folder/'endpoint.json')
                                if candidate.stats()['expanded_structure_nodes']<before_C:current=candidate
                            except FixedOptionExpired:tool_status='censored'
                        after_C=current.stats()['expanded_structure_nodes'];improved |= after_C<before_C;incomplete |= tool_status=='censored'
                        if after_C<before_C:
                            retain_domain(current)
                            proof_chain.append(dict(source=before.digest,endpoint=current.digest,artifact=folder.name,
                                proof_sha256=hashlib.sha256((folder/'proof.json').read_bytes()).hexdigest()))
                            atomic_json(folder/'accepted_endpoint.json',current.record)
                        events.append(dict(phase='direct',method=method,status=tool_status,before_C=before_C,after_C=after_C,artifact=folder.name))
                        if journal:journal.emit('direct_completed',events[-1])
                        save()
                        if metrics(current)['laurent_terms'] in (0,1):status='task_solved';break
                if status=='task_solved':break
                if improved and (a.bridge_schedule=='after-stall' or a.direct_only):continue
                if a.direct_only:status='direct_censored' if incomplete else 'direct_stalled';break
                # No global plateau is claimed if a direct method was censored.
                # Region baselines are checked independently before local search.
                direct_progress=improved;improved=False
                pool=proposals(current,maximum_terms=a.bridge_region_terms,maximum_regions=a.regions,policy=a.region_policy)
                if not pool:
                    if direct_progress:continue
                    status='unsupported_region_capacity';break
                region_censored=False
                for region_id,(anchor,node,context) in enumerate(pool):
                    budget.check()
                    observer=journal.scoped(f'bridge_{round_id}_{region_id}') if journal else None
                    if observer:observer('region_started',dict(anchor=anchor.digest,node=node,context=context))
                    context=dict(context,carrier=carrier,original_source_digest=source.digest,cumulative_domain=sorted(cumulative_domain),proof_chain=proof_chain)
                    search_enabled=not getattr(a,'bridge_baselines_only',False)
                    behavior=digest(dict(task='deterministic-tool-unlock-v1',peak=a.bridge_peak,
                        methods=a.bridge_methods,tool_seconds=a.bridge_tool_seconds,simulations=a.simulations,
                        horizon=a.horizon,uniform=a.uniform,model=model_hash))
                    root=initial_state(anchor,node,horizon=a.horizon,model=model_hash,behavior=behavior,context=context)
                    provider=_DeferredProvider(lambda:inference_provider(observer),environment_factory=(lambda env:inference_provider(observer,env)) if a.frozen_full_successor_provider else None) if search_enabled else None
                    from ..evaluation.tool_bridge import search
                    result=search(root,provider,budget,simulations=a.simulations,seed=a.seed,
                                  tool_seconds=a.bridge_tool_seconds,tool_methods=tuple(a.bridge_methods.split(',')),
                                  output=a.output/f'bridge_tools_{round_id}_{region_id}',peak=a.bridge_peak,observer=observer,enabled=search_enabled,completion_mode='observed-terminal-v1' if a.frozen_full_successor_provider else 'legacy',direct_domain_sources=tuple(retained_domain_sources.values()),direct_carrier=carrier,
                                  direct_configuration=(dict(methods=methods,rounds=a.rounds,maximum_regions=a.direct_service_regions,
                                    chart_direction=a.chart_direction,resume_attempts=a.direct_resume_attempts,
                                    execution_parameters=dict(execution_policy=a.direct_execution_policy,coefficient_order=a.direct_coefficient_order,coordinate_depth=a.direct_coordinate_depth,maximum_terms=a.direct_chart_max_terms,**({'slice_seconds':a.direct_slice_seconds} if a.direct_slice_seconds is not None else {})),
                                    tiers=tiers) if a.direct_service else None))
                    calls=provider.calls if provider else 0
                    total_calls+=calls
                    name=f'bridge_{round_id}_{region_id}.json';atomic_json(a.output/name,result)
                    event=dict(phase='bridge',status=result['status'],artifact=name,gnn_calls=calls,
                               platform_scope='selected-region '+a.bridge_methods,whole_direct_incomplete=incomplete,
                               whole_direct_progress=direct_progress,schedule=a.bridge_schedule,region_policy=a.region_policy)
                    region_censored |= result['status'] in ('baseline_censored','censored')
                    if result['status']=='direct_baseline_improved':
                        current=CutDAG(result['baseline']['endpoint']);improved=True;event['attribution']='direct'
                    elif result['success']:
                        current=CutDAG(result['bridge']['evaluation']['endpoint']);improved=True;bridges+=1;event['attribution']='atomic-path-plus-direct-tool'
                        cumulative_domain.update(result['bridge']['evaluation']['domain'])
                    if improved:
                        retain_domain(current)
                        proof_chain.append(dict(source=anchor.digest,endpoint=current.digest,artifact=name,
                            proof_sha256=hashlib.sha256((a.output/name).read_bytes()).hexdigest()))
                    events.append(event);save()
                    if improved:break
                if not improved and direct_progress:continue
                if not improved:status='censored' if incomplete or region_censored else ('no_bridge_within_budget' if not getattr(a,'bridge_baselines_only',False) else 'direct_stalled');break
            else:status='round_capacity'
    except (AtomicDeadline,AtomicCapacity) as error:
        status='censored';reason=str(error)
    except Exception as error:
        status='error';reason=type(error).__name__+': '+str(error)
        raise
    finally:
        save()
        if journal:journal.emit('pipeline_finished',dict(status=status,reason=reason,gnn_calls=total_calls,tool_bridges=bridges,endpoint=current.digest,budget=budget.record()))
    print(json.dumps(dict(status=status,endpoint=metrics(current),gnn_calls=total_calls,tool_bridges=bridges)))
    return 0


def main(argv=None):return run(parser().parse_args(argv))
if __name__=='__main__':raise SystemExit(main())
