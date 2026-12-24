"""Model-free bounded direct service; caller owns time and resource budgets."""
import json
import subprocess
import time
from pathlib import Path
from ..core.tool_task_v2 import digest,RESOURCES,sealed
from ..dataio.cut_dag import CutDAG,ExpansionLimit
from ..dataio.cut_structure import normalize
from ..dataio.factor_trace import atomic_json
from ..dataio.bridge_regions import catalog,extract_region
from .factor_worker import run as worker,fixed_deadline,FixedOptionExpired

VERSION='direct-tools-api-v52-verified-free-ring-point-domain-v35'

def _compact_endpoint(current):
    # Compact syntax alone can hide monomial cancellations (e.g. inverse
    # products). Do not stop while exact sparse reassembly still lowers cost.
    # This is a stopping predicate only: the checked current endpoint and all
    # its original/intermediate guards remain the published result.
    try:
        local=current.sparse(current.root,maximum_terms=1,maximum_products=4096)
        if local.term_count>1:return False
        canonical=normalize(current.replace_sparse(current.root,local))
        return canonical.stats()['expanded_structure_nodes']>=current.stats()['expanded_structure_nodes']
    except ExpansionLimit:return False

def verifier_kernels():
    from .preloaded_chart import warm_imports as warm_chart
    warm_chart()
    from .inline_refinement import warm_imports as warm_refinement
    warm_refinement()
    from .inline_map import warm_imports
    warm_imports()
    # Composition is owned by evaluation; replay/dataio never import higher layers.
    from .loop_signed_closure import replay
    from .generic_chart import _execute_chart,_tree,_command
    from .loop_minor_square_lift import involution,restore
    from .loop_minor_certificate_audit import audit
    from .factor_verify import denominator_audit
    from .generic_closure import replay as generic_closure_replay,guard_dag
    def tree_replay(source,proof):
        from ..search.experimental.spinor_chart import verify_chart_certificate,ChartLimits
        verify_chart_certificate(proof['certificate'],limits=ChartLimits(max_wall_seconds=300,max_operations=80000000,max_pair_products=20000000))
        return _tree(source,tuple(proof.get('parameters',())))[0]
    return dict(closure_replay=replay,generic_closure_replay=generic_closure_replay,closure_guards=guard_dag,tree_replay=tree_replay,chart_replay=_execute_chart,
                duality=(involution,restore),chart_command=_command,map_audit=audit,
                denominator_audit=denominator_audit)

def initial_whole_factor_budget(remaining_seconds, nominal_seconds, methods):
    """Reserve aggregate parent time, never promise service or proof success.

    Only the eager whole-factor allocation changes. The declared windows are
    total request budgets: chart 8s (nominal legacy compute/proof 5.6/2.4),
    closure 2s (1.6/.4), plus 1s shared scheduling/publication allowance.
    Preparation, later method order and overruns can consume these windows;
    the observed parent balance is recorded separately after the factor call.
    """
    import math
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
           for x in (remaining_seconds, nominal_seconds)):
        raise ValueError('finite nonnegative initial factor budgets required')
    windows = {}
    if 'chart' in methods:
        windows['chart'] = dict(request_seconds=8., nominal_compute_seconds=5.6,
                                nominal_proof_publication_seconds=2.4)
    if 'closure' in methods:
        windows['closure'] = dict(request_seconds=2., nominal_compute_seconds=1.6,
                                  nominal_proof_publication_seconds=.4)
    shared = 1. if windows else 0.
    reserve = sum(x['request_seconds'] for x in windows.values()) + shared
    fraction = .25 if windows else 1.
    requested = min(nominal_seconds, remaining_seconds*fraction,
                    max(0., remaining_seconds-reserve))
    # Round down to the actual ToolSpec nanosecond allocation.
    requested_ns = int(requested*1e9)
    return dict(schema='initial-whole-factor-parent-share-v2',
                parent_remaining_at_plan_seconds=remaining_seconds,
                original_standard_tool_seconds=nominal_seconds,
                factor_fraction_ceiling=fraction, requested_factor_ns=requested_ns,
                requested_factor_seconds=requested_ns/1e9,
                enabled_followup_windows=windows,
                shared_scheduling_publication_reserve_seconds=shared,
                declared_aggregate_reserve_seconds=reserve,
                aggregate_reservation_fundable=remaining_seconds>=reserve,
                planned_parent_remaining_after_factor_seconds=remaining_seconds-requested_ns/1e9,
                deferred=requested_ns==0,
                scheduling_guarantee='only limits initial whole-factor requested allocation; no per-method service guarantee',
                mathematical_success_claim=False, parent_budget_refilled=False)


class DirectTools:
    def __init__(self,output,*,run_id,carrier=None,domain_sources=()):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        from .factor_material import VerifiedFactorMaterial
        self._factor_material=VerifiedFactorMaterial()
        self.run_id=run_id;self.sequence=0;self._tokens={};self._request_leases={};self.domain_sources=tuple(domain_sources)
        self._contexts={};self.carrier=json.loads(json.dumps(carrier,allow_nan=False)) if carrier is not None else None
        self._context(None)

    def _prepare_verifier(self):
        # Commit only a completed import set. Per-option timers may interrupt
        # SymPy initialization and leave cached submodules bound to a removed
        # root module. The caller's cumulative hard owner still applies here.
        prepared=getattr(self,'_verifier_preparation',None)
        if prepared is None:
            error=None;kernels=None
            try:
                from ..dataio.cut_algebra import require_sympy
                require_sympy();kernels=verifier_kernels()
            except ImportError as exc:error=str(exc)
            prepared=(error,kernels);self._verifier_preparation=prepared
        return prepared

    def _context(self,context):
        if isinstance(context,str):
            if context not in self._contexts:raise ValueError('unregistered context digest')
            return context,json.loads(self._contexts[context])
        value=self.carrier if context is None else context
        if value is not None and not isinstance(value,dict):raise ValueError('context must be carrier metadata or a registered digest')
        encoded=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
        maximum=64*1024*1024 if isinstance(value,dict) and value.get('schema')=='physical-carrier-context-v2' else 1024*1024
        if len(encoded.encode())>maximum:raise ValueError('context allocation bound')
        frozen=json.loads(encoded);identity=digest(frozen)
        self._contexts[identity]=encoded
        return identity,frozen

    def regions(self,source,context=None,coverage_spec=None):
        identity,carrier=self._context(context)
        result=catalog(source,carrier=carrier,**(coverage_spec or {}))
        result['context_binding']=identity
        return result

    def apply(self,request,budget_lease):
        """One public request interval, including preparation, replay and cleanup."""
        from .direct_process import command_lease
        from ..runtime.atomic_budget import AtomicDeadline,AtomicCapacity
        spec=request.get('tool_spec',{})
        if spec.get('version') is not None and spec['version']!=VERSION:raise ValueError('tool implementation version')
        if 'limits' not in spec:return self._apply(request,budget_lease)
        started=time.monotonic_ns();spent=request.get('_spent_wall_ns',0)
        if type(spent) is not int or spent<0:raise ValueError('resume cost')
        budget_lease.check()
        allocation=min(max(0.,(spec['limits']['wall_ns']-spent)/1e9),max(0.,budget_lease.limit-budget_lease.elapsed))
        if allocation<=0:
            budget_lease.check();raise ValueError('empty tool slice')
        lease=budget_lease.lease(allocation)
        request_lease=self._request_leases.get(request.get('_checkpoint'),lease)
        reserve=min(.1,allocation/10)
        before=self.sequence
        committed_domains=self.domain_sources
        try:
            self._prepare_verifier();budget_lease.check()
            remaining=allocation-(time.monotonic_ns()-started)/1e9
            if remaining<=reserve:raise FixedOptionExpired('cold preparation exhausted original tool interval')
            with command_lease(lease,parameters=spec.get("parameters",{})),fixed_deadline(remaining-reserve):
                result=self._apply(request,budget_lease)
        except (FixedOptionExpired,AtomicDeadline,AtomicCapacity) as error:
            # _apply may have updated its accepted-domain tuple just before
            # publication was interrupted. The caller receives a censored,
            # uncommitted attempt, so no later proof may inherit that state.
            # Call slots, leases and sealed resume material are not rewound.
            self.domain_sources=committed_domains
            # A partial copy or uncommitted proof cannot replace the old state.
            source=CutDAG(request['source']);checkpoint=request.get('_checkpoint')
            # Preparation can expire before _apply reserves its call slot.
            # Retain that censored diagnostic and advance past its occupied ID;
            # when _apply already reserved it, never charge a second slot.
            self.sequence=max(self.sequence,before+1)
            folder=self.output/f'call-{before:06d}';folder.mkdir(exist_ok=True)
            result=dict(schema='direct-tool-result-v1',run_id=self.run_id,input=source.digest,
                        tool=spec['sha256'],region=request['region'],endpoint=source.record,
                        candidate=source.digest,accepted=False,proof=None,status='censored',
                        reason='request_budget:'+type(error).__name__,worker_status=None,
                        context_binding=request.get('context'),cost={k:None for k in RESOURCES},
                        resource_admitted=False,completion_scope=spec['coverage'],source_domain_retained=True,
                        artifact=folder.name,resumable=False)
            if checkpoint in self._tokens:
                result.update(resumable=True,resume_token=dict(run_id=self.run_id,token=checkpoint,
                              spent_wall_ns=spent),minimum_resume_ns=self._tokens[checkpoint][1].get('_minimum_resume_ns',0))
        except BaseException:
            self.domain_sources=committed_domains
            raise
        elapsed=time.monotonic_ns()-started
        result['wall_ns']=elapsed;result['cost']['wall_ns']=elapsed
        result['within_tool_allocation']=elapsed<=int(allocation*1e9)
        result['request_budget']=dict(allocation_ns=int(allocation*1e9),elapsed_ns=elapsed,
                    all_phases_included=['copy','compile','compute','proof','publication','seal','reap'],
                    lease_checkpoint=lease.checkpoint(),unknown_resources=[k for k in RESOURCES if k!='wall_ns'])
        if result.get('resumable'):
            token=result['resume_token']['token']
            if token in self._tokens:
                self._tokens[token][1]['_spent_wall_ns']=max(spent+elapsed,int(request_lease.elapsed*1e9))
                result['resume_token']['spent_wall_ns']=self._tokens[token][1]['_spent_wall_ns']
                self._request_leases[token]=request_lease
        folder=self.output/result['artifact'];atomic_json(folder/'result.json',result)
        return result

    def _apply(self,request,budget_lease):
        """Returns diagnostic material; resource admission requires owner's measured event."""
        started=time.monotonic_ns()
        from ..replay.direct_tools import verify
        if request['run_id']!=self.run_id:raise ValueError('foreign run')
        source=CutDAG(request['source']);region=request['region'];spec=request['tool_spec']
        context_id,carrier=self._context(request.get('context'))
        request=dict(request,context=context_id)
        slice_seconds=spec.get('parameters',{}).get('slice_seconds')
        if slice_seconds is not None:
            import math
            if type(slice_seconds) not in (int,float) or not math.isfinite(slice_seconds) or slice_seconds<=0:raise ValueError('tool slice seconds')
        local=extract_region(source,region)
        from ..dataio.factor_context import occurrence_context
        if occurrence_context(source,region['occurrence'],carrier)!=region['context']:raise ValueError('stale request context')
        # A slice signal must never interrupt Python module initialization and poison subsequent calls.
        # Preparation is still charged to the caller's hard owner budget.
        preparation_error,kernels=self._prepare_verifier()
        if kernels is not None:kernels=dict(kernels,factor_material=self._factor_material)
        budget_lease.check()
        from ..core.tool_task_v2 import ToolSpec
        if ToolSpec(**{k:v for k,v in spec.items() if k not in ('schema','sha256')}).record()!=spec:raise ValueError('tool spec binding')
        if spec['coverage']!=[region['id']]:raise ValueError('tool coverage differs')
        budget_lease.check()
        spent=request.get('_spent_wall_ns',0)
        if type(spent) is not int or spent<0:raise ValueError('resume cost')
        seconds=min(max(0,spec['limits']['wall_ns']-spent)/1e9,max(0,budget_lease.limit-budget_lease.elapsed))
        if seconds<=0:budget_lease.check();raise ValueError('empty tool slice')
        folder=self.output/f'call-{self.sequence:06d}';self.sequence+=1
        folder.mkdir(exist_ok=False)
        checkpoint=request.get('_checkpoint')
        if checkpoint:
            import shutil,hashlib
            if checkpoint not in self._tokens:raise ValueError('unissued checkpoint')
            old,original,owner=self._tokens[checkpoint]
            if owner is not budget_lease or original['source']!=request['source'] or original['tool_spec']!=spec or original.get('context')!=context_id:raise ValueError('resume owner/config/context')
            from .direct_restart import checkpoint_files
            frozen=original.get('_sealed_checkpoint')
            if not frozen or checkpoint_files(old)!=frozen:raise ValueError('checkpoint seal changed since issuance')
            for name,h in frozen.items():
                target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(old/name,target)
                if hashlib.sha256(target.read_bytes()).hexdigest()!=h:raise ValueError('checkpoint changed during copy')
        budget_lease.check()
        seconds=min(seconds-(time.monotonic_ns()-started)/1e9,max(0,budget_lease.limit-budget_lease.elapsed))
        endpoint=source;acceptance=None;reason=None
        status='censored';worker_status=None
        try:
            if seconds<=0:raise FixedOptionExpired()
            if preparation_error is not None:raise ImportError(preparation_error)
            with fixed_deadline(seconds):
                worker_seconds=min(seconds,spec['parameters'].get('slice_seconds',seconds))
                worker(local,spec['method'],folder/'worker',worker_seconds,parameters=tuple(spec['parameters'].get('pivots',())),chart_direction=spec['parameters'].get('direction','auto'),execution_policy=spec['parameters'].get('execution_policy','legacy-v30'),timing_costs=request.get('_phase_costs'),coefficient_order=spec['parameters'].get('coefficient_order','source'),factor_metric_context=dict(source=source.record,region=region),factor_dominance_replay='service' if spec['method']=='factor' else 'worker',factor_material=self._factor_material)
                raw=json.loads((folder/'worker/result.json').read_text());worker_status=raw.get('completion_status',raw['status'])
                proof=json.loads((folder/'worker/proof.json').read_text())
                candidate=CutDAG.load(folder/'worker/endpoint.json')
                if worker_status=='unsupported':status='unsupported'
                elif worker_status=='censored' and candidate.digest==local.digest:
                    # No proposed transition: keep the original source and save
                    # the remaining slice for continuation, not a noop proof.
                    status='censored';reason=proof.get('reason',proof.get('stop_reason'))
                else:
                    endpoint,acceptance=verify(source,region,candidate,proof,folder/'verification',carrier=carrier,check=budget_lease.check,kernels=kernels,domain_sources=self.domain_sources,tool=spec['sha256'])
                    status=('completed_improvement' if endpoint.stats()['expanded_structure_nodes']<source.stats()['expanded_structure_nodes'] else 'completed_no_improvement') if worker_status=='completed' else 'censored'
        except subprocess.CalledProcessError as e:status='censored';reason='native_exit:'+str(e.returncode)+'; actual stdout/stderr retained in '+str(folder)
        except FixedOptionExpired:reason='tool_or_proof_deadline'
        except ExpansionLimit as e:status='censored';reason=str(e)
        except (ValueError,AssertionError) as e:status='proof_rejected';reason=type(e).__name__+': '+str(e)
        except (RuntimeError,ImportError) as e:
            status='unsupported' if isinstance(e,ImportError) else 'censored';reason=type(e).__name__+': '+str(e)
        if acceptance is not None:
            acceptance['execution']=dict(status=status,completion_scope=spec['coverage'],worker_status=worker_status)
        accepted=acceptance is not None and endpoint.stats()['expanded_structure_nodes']<source.stats()['expanded_structure_nodes']
        if accepted:
            self._factor_material.clear()
            extra=acceptance.get('intermediate_domain_source')
            domains=(*self.domain_sources,source,endpoint,*((CutDAG(extra),) if extra is not None else ()))
            self.domain_sources=tuple({d.digest:d for d in domains}.values())
        result=dict(schema='direct-tool-result-v1',run_id=self.run_id,input=source.digest,tool=spec['sha256'],region=region,
            status=status,reason=reason,worker_status=worker_status,context_binding=context_id,endpoint=endpoint.record if acceptance is not None else source.record,
            candidate=endpoint.digest,accepted=accepted,proof=acceptance,wall_ns=time.monotonic_ns()-started,
            cost={k:None for k in RESOURCES},resource_admitted=False,completion_scope=spec['coverage'],
            source_domain_retained=True,artifact=str(folder.relative_to(self.output)),resumable=False)
        # Pin the manifest itself as well as its files at issuance. Hashing and
        # checkpoint preparation are part of this call's measured wall charge.
        snapshot=None
        if status=='censored' and not accepted and spent+result['wall_ns']<spec['limits']['wall_ns']:
            from .direct_restart import checkpoint_files
            try:snapshot=checkpoint_files(folder)
            except ValueError as error:
                result.update(status='proof_rejected',reason=str(error))
        result['wall_ns']=time.monotonic_ns()-started
        result['cost']['wall_ns']=result['wall_ns']
        capacity_stop=bool(reason and ('exact chart polynomial capacity' in reason or reason.startswith('native_exit:')))
        if capacity_stop:result['continuation_stop']=('capacity_exhausted_under_frozen_configuration' if 'exact chart polynomial capacity' in reason else 'native_error_requires_owner_review')+'; checkpoint retained'
        if snapshot and not capacity_stop and spent+result['wall_ns']<spec['limits']['wall_ns']:
            token=digest(dict(run_id=self.run_id,request=request,sequence=self.sequence))
            stored=dict({k:v for k,v in request.items() if k!='_checkpoint'},
                        _spent_wall_ns=spent+result['wall_ns'],_sealed_checkpoint=snapshot)
            self._tokens[token]=(folder,stored,budget_lease)
            result.update(resumable=True,resume_token=dict(run_id=self.run_id,token=token,spent_wall_ns=spent+result['wall_ns']))
        from .direct_timing import measured_costs,continuation_window
        result['factor_material']=self._factor_material.observation()
        result['phase_costs']=dict(request.get('_phase_costs',{}))
        for phase,cost in measured_costs(folder).items():result['phase_costs'][phase]=max(cost,result['phase_costs'].get(phase,0.))
        result['continuation_window']=continuation_window(result['phase_costs'])
        if spec['parameters'].get('execution_policy')=='measured-chunks-v1':
            result['minimum_resume_ns']=int(result['continuation_window']['minimum_seconds']*1e9)
        result['wall_ns']=time.monotonic_ns()-started
        result['cost']['wall_ns']=result['wall_ns']
        if result.get('resumable'):
            key=result['resume_token']['token'];stored=self._tokens[key][1]
            stored['_spent_wall_ns']=spent+result['wall_ns']
            stored['_minimum_resume_ns']=result.get('minimum_resume_ns',0)
            stored['_phase_costs']=result['phase_costs']
            result['resume_token']['spent_wall_ns']=stored['_spent_wall_ns']
        result['within_tool_allocation']=spent+result['wall_ns']<=spec['limits']['wall_ns']
        atomic_json(folder/'result.json',result)
        if checkpoint:self._tokens.pop(checkpoint,None)
        return result

    def scan(self,source,context,schedule,budget_lease):
        from ..core.tool_task_v2 import ToolSpec
        self.domain_sources=tuple({d.digest:d for d in (*self.domain_sources,source)}.values())
        context,_=self._context(context)
        current=normalize(source);events=[];roots=[];status='round_capacity'
        methods=schedule.get('methods',('closure','factor','chart'));rounds=schedule.get('rounds',8)
        if not methods or not set(methods)<={'closure','factor','chart'} or not 1<=rounds<=64:raise ValueError('scan schedule')
        rescan_limit=schedule.get('post_whole_regions')
        if rescan_limit is not None and (type(rescan_limit) is not int or not 0<=rescan_limit<=4096):
            raise ValueError('post-whole region bound')
        available=max(0,budget_lease.limit-budget_lease.elapsed)
        regional_deadline=budget_lease.elapsed+available*.5
        reserve_triggered=False
        resume_attempts=schedule.get('resume_attempts',4)
        if type(resume_attempts) is not int or not 0<=resume_attempts<=8:raise ValueError('resume bound')
        minimum_resume_ns=schedule.get('minimum_resume_ns',50000000)
        if type(minimum_resume_ns) is not int or not 0<=minimum_resume_ns<=1000000000:raise ValueError('minimum resume slice')
        continuations=[];restart_handles=[]
        from .direct_coverage import CoverageJournal
        sequence=getattr(self,'_scan_sequence',0);self._scan_sequence=sequence+1
        journal=CoverageJournal(self.output,sequence,self.run_id,source.digest,current.digest,context,schedule)
        def invoke(request,phase):
            journal.starting(request,phase)
            result=self.apply(dict(request,context=context),budget_lease)
            journal.result(result)
            result['scheduling_phase']=phase;events.append(result)
            trace=dict(input=request['region']['anchor'],tool=request['tool_spec']['sha256'],
                       phase=phase,attempt_limit=resume_attempts,resumes=0,
                       tool_limit_ns=request['tool_spec']['limits']['wall_ns'],minimum_resume_ns=minimum_resume_ns,stop_reason=None)
            continuations.append(trace)
            previous_spent=-1
            charged=result.get('wall_ns')
            while True:
                token=result.get('resume_token') or {}
                spent=token.get('spent_wall_ns')
                if result['accepted']:reason='accepted_transition'
                elif charged is not None and charged>=trace['tool_limit_ns']:reason='tool_budget_exhausted'
                elif not result.get('resumable'):reason='no_resumable_checkpoint'
                elif type(spent) is not int or spent<=previous_spent:reason='no_cumulative_budget_progress'
                elif spent>=trace['tool_limit_ns']:reason='tool_budget_exhausted'
                elif min(trace['tool_limit_ns']-spent,int(max(0,budget_lease.limit-budget_lease.elapsed)*1e9))<max(minimum_resume_ns,result.get('minimum_resume_ns',0)):reason='resume_slice_too_small'
                elif trace['resumes']>=resume_attempts:reason='resume_attempt_limit'
                else:reason=None
                trace.update(stop_reason=reason,last_artifact=result.get('artifact'),
                             checkpoint_spent_wall_ns=spent,charged_wall_ns=charged,
                             overshoot_wall_ns=None if charged is None else max(0,charged-trace['tool_limit_ns']),
                             parent_remaining_seconds=max(0,budget_lease.limit-budget_lease.elapsed))
                atomic_json(self.output/'continuations.json',dict(schema='direct-continuation-schedule-v1',invocations=continuations))
                if reason:
                    if result.get('resumable') and schedule.get('publish_resume'):
                        from ..runtime.blind_restart import owner_binding,publish
                        publication_started=time.monotonic_ns()
                        handle=self.export_resume(result['resume_token'],budget_lease,owner_binding=owner_binding(),publish=publish)
                        publication_ns=time.monotonic_ns()-publication_started
                        item=dict(handle=handle,publication_wall_ns=publication_ns,
                                  charged_request_wall_ns=(charged or 0)+publication_ns,
                                  within_tool_allocation=(charged or 0)+publication_ns<=trace['tool_limit_ns'])
                        restart_handles.append(item)
                        schedule['publish_resume'](item,budget_lease.checkpoint())
                        result.update(resumable=False,owner_published_handle=handle['sha256'])
                    break
                budget_lease.check()
                previous_spent=spent
                journal.starting(request,phase+'-continuation',continuation=True)
                result=self.resume(token,budget_lease)
                journal.result(result)
                charged=charged+result['wall_ns'] if charged is not None and result.get('wall_ns') is not None else None
                trace['resumes']+=1
                result['scheduling_phase']=phase+'-continuation';events.append(result)
            return result
        # Explicit versioned scheduling: probe the existing whole-factor
        # option before local descent can undo a useful equivalent rewrite.
        # The complete natural catalog and every declared method still run
        # below. A positive prefix never certifies that scan as complete.
        if 'factor' in methods:
            budget_lease.check()
            journal.preparing()
            eager_catalog=self.regions(current,context,dict(page_size=schedule.get('maximum_regions',4096),maximum_occurrences=schedule.get('maximum_regions',4096),maximum_visits=schedule.get('maximum_visits',100000),check=budget_lease.check))
            journal.catalog(eager_catalog)
            whole=next(row for row in eager_catalog['rows'] if row['kind']=='whole' and row['occurrence']==[])
            tier,seconds=schedule.get('tiers',(('cheap',1.),('standard',10.)))[-1]
            factor_parent_elapsed_before=budget_lease.elapsed
            factor_budget=initial_whole_factor_budget(max(0.,budget_lease.limit-factor_parent_elapsed_before),seconds,methods)
            factor_budget['parent_elapsed_at_plan_seconds']=factor_parent_elapsed_before
            budget_file=self.output/f'initial-factor-budget-{sequence:06d}.json'
            roots.append(dict(root=current.digest,coverage=eager_catalog['coverage'],enumeration_complete=eager_catalog['enumeration_complete'],stop_reason=eager_catalog['stop_reason'],total_prepared=eager_catalog['total_prepared'],next_offset=eager_catalog['next_offset'],visited_occurrences=eager_catalog['visited_occurrences'],limits=eager_catalog['limits'],phase='initial-whole-factor',initial_factor_budget=factor_budget,budget_receipt=budget_file.name))
            atomic_json(budget_file,factor_budget)
            if not factor_budget['deferred']:
                limits={k:0 for k in RESOURCES};limits.update(wall_ns=factor_budget['requested_factor_ns'],exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=schedule.get('execution_parameters',{}).get('maximum_terms',2000000),candidates=4096)
                spec=ToolSpec('factor',VERSION,'native-factor-dag',{},[whole['id']],tier,limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
                factor_result=None
                try:
                    result=invoke(dict(run_id=self.run_id,source=current.record,region=whole,tool_spec=spec),'initial-whole-factor')
                    factor_result=result
                finally:
                    factor_parent_elapsed_after=budget_lease.elapsed
                    after=max(0.,budget_lease.limit-factor_parent_elapsed_after)
                    consumed=max(0.,factor_parent_elapsed_after-factor_parent_elapsed_before)
                    factor_budget.update(observed_parent_remaining_after_factor_seconds=after,
                        parent_elapsed_after_factor_seconds=factor_parent_elapsed_after,
                        observed_parent_deadline_overrun_seconds=max(0.,factor_parent_elapsed_after-budget_lease.limit),
                        observed_parent_consumed_seconds=consumed,
                        parent_consumption_beyond_requested_seconds=max(0.,consumed-factor_budget['requested_factor_seconds']),
                        last_factor_result_wall_seconds=None if factor_result is None or factor_result.get('wall_ns') is None else factor_result['wall_ns']/1e9,
                        last_factor_result_within_tool_allocation=None if factor_result is None else factor_result.get('within_tool_allocation'),
                        aggregate_reservation_held_at_measurement=after>=factor_budget['declared_aggregate_reserve_seconds'],
                        measurement_scope='parent clock through factor invoke return/unwind, includes pre-call receipt and charged cleanup; excludes this final budget receipt and all subsequent work',
                        later_methods_individually_reserved=False)
                    atomic_json(budget_file,factor_budget)
                if result['accepted']:
                    current=CutDAG(result['endpoint'])
                    if schedule.get('on_accept'):schedule['on_accept'](current,result)
                    if _compact_endpoint(current):status='compact_endpoint'
        for round_id in range(rounds):
            if status=='compact_endpoint':break
            budget_lease.check()
            journal.preparing()
            cat=self.regions(current,context,dict(page_size=schedule.get('maximum_regions',4096),maximum_occurrences=schedule.get('maximum_regions',4096),maximum_visits=schedule.get('maximum_visits',100000),check=budget_lease.check))
            journal.catalog(cat)
            rows=cat['rows'];changed=False;start=len(events)
            roots.append(dict(root=current.digest,coverage=cat['coverage'],enumeration_complete=cat['enumeration_complete'],stop_reason=cat['stop_reason'],total_prepared=cat['total_prepared'],next_offset=cat['next_offset'],visited_occurrences=cat['visited_occurrences'],limits=cat['limits']))
            for tier,seconds in schedule.get('tiers',(('cheap',1.),('standard',10.))):
                for region in rows:
                    for method in methods:
                        budget_lease.check()
                        if len(rows)>1 and budget_lease.elapsed>=regional_deadline:
                            reserve_triggered=True;break
                        limits={k:0 for k in RESOURCES};limits.update(wall_ns=int(seconds*1e9),exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=schedule.get('execution_parameters',{}).get('maximum_terms',2000000),candidates=4096)
                        spec=ToolSpec(method,VERSION,'native-factor-dag',dict(direction=schedule.get('chart_direction','auto'),**schedule.get('execution_parameters',{})) if method=='chart' else {},[region['id']],tier,limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
                        result=invoke(dict(run_id=self.run_id,source=current.record,region=region,tool_spec=spec),'regional-scan')
                        if result['accepted']:
                            current=CutDAG(result['endpoint']);changed=True
                            if schedule.get('on_accept'):schedule['on_accept'](current,result)
                            if _compact_endpoint(current):status='compact_endpoint'
                            break
                    if changed or reserve_triggered:break
                if changed or reserve_triggered:break
            if reserve_triggered:
                status='coverage_budget_reserved';break
            if changed:
                if status=='compact_endpoint':break
                continue
            statuses=[e['status'] for e in events[start:]]
            complete=cat['enumeration_complete'] and cat['next_offset'] is None
            status='finite_fixed_point' if complete and statuses and all(x in ('completed_no_improvement','structurally_inapplicable') for x in statuses) and 'completed_no_improvement' in statuses else 'resource_hard' if 'censored' in statuses else 'unknown'
            break
        if status in ('round_capacity','coverage_budget_reserved'):
            # A bounded regional pass must not starve the complete-expression baseline.
            # The unvisited regional coverage stays incomplete even when this sweep improves.
            tier,seconds=schedule.get('tiers',(('cheap',1.),('standard',10.)))[-1]
            whole_passes=schedule.get('whole_passes',rounds)
            if not 1<=whole_passes<=64:raise ValueError('whole pass bound')
            for whole_pass in range(whole_passes):
                accepted_whole=False
                if whole_pass:
                    # A whole-root acceptance invalidates natural-region coverage
                    # too. Revisit cheap opportunities before another whole tool.
                    journal.preparing()
                    cat=self.regions(current,context,dict(page_size=schedule.get('maximum_regions',4096),maximum_occurrences=schedule.get('maximum_regions',4096),maximum_visits=schedule.get('maximum_visits',100000),check=budget_lease.check))
                    journal.catalog(cat)
                    roots.append(dict(root=current.digest,coverage=cat['coverage'],enumeration_complete=cat['enumeration_complete'],stop_reason=cat['stop_reason'],total_prepared=cat['total_prepared'],next_offset=cat['next_offset'],visited_occurrences=cat['visited_occurrences'],limits=cat['limits'],phase='post-whole-rescan'))
                    cheap_tier,cheap_seconds=schedule.get('tiers',(('cheap',1.),('standard',10.)))[0]
                    rescan_limit=schedule.get('post_whole_regions')
                    if rescan_limit is not None and (type(rescan_limit) is not int or not 0<=rescan_limit<=4096):
                        raise ValueError('post-whole region bound')
                    rescan_rows=cat['rows'] if rescan_limit is None else cat['rows'][:rescan_limit]
                    roots[-1].update(rescan_policy='bounded-post-whole-v1' if rescan_limit is not None else 'legacy',
                        selected_regions=len(rescan_rows),deferred_regions=len(cat['rows'])-len(rescan_rows))
                    # Deferred rows are not no-gain evidence. This reserve phase
                    # never certifies a fixed point, even when whole tools stall.
                    for region in rescan_rows:
                        for method in methods:
                            budget_lease.check()
                            limits={k:0 for k in RESOURCES};limits.update(wall_ns=int(cheap_seconds*1e9),exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=schedule.get('execution_parameters',{}).get('maximum_terms',2000000),candidates=4096)
                            spec=ToolSpec(method,VERSION,'native-factor-dag',dict(direction=schedule.get('chart_direction','auto'),**schedule.get('execution_parameters',{})) if method=='chart' else {},[region['id']],cheap_tier,limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
                            result=invoke(dict(run_id=self.run_id,source=current.record,region=region,tool_spec=spec),'post-whole-natural-rescan')
                            if result['accepted']:
                                current=CutDAG(result['endpoint']);accepted_whole=True
                                if schedule.get('on_accept'):schedule['on_accept'](current,result)
                                if _compact_endpoint(current):status='compact_endpoint'
                                break
                        if accepted_whole:break
                    if accepted_whole:
                        if status=='compact_endpoint':break
                        continue
                for method in sorted(methods,key=lambda m:('chart','factor','closure').index(m)):
                    budget_lease.check()
                    region=self.regions(current,context,dict(page_size=1,maximum_occurrences=1))['rows'][0]
                    limits={k:0 for k in RESOURCES};limits.update(wall_ns=int(seconds*1e9),exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=schedule.get('execution_parameters',{}).get('maximum_terms',2000000),candidates=4096)
                    spec=ToolSpec(method,VERSION,'native-factor-dag',dict(direction=schedule.get('chart_direction','angle'),**schedule.get('execution_parameters',{})) if method=='chart' else {},[region['id']],tier,limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
                    result=invoke(dict(run_id=self.run_id,source=current.record,region=region,tool_spec=spec),'reserved-whole-baseline')
                    if result['accepted']:
                        accepted_whole=True
                        current=CutDAG(result['endpoint'])
                        if schedule.get('on_accept'):schedule['on_accept'](current,result)
                        if _compact_endpoint(current):
                            status='compact_endpoint';break
                    if accepted_whole:break
                if status=='compact_endpoint' or not accepted_whole:break
        report=dict(schema='direct-scan-v1',source=source.digest,endpoint=current.record,status=status,roots=roots,events=events,continuations=continuations,
            # A mathematical scan report is not a fully metered P0 platform certificate.
            plateau_admitted=False,reason='P0 admission requires measured owner cost events')
        journal.finish(status)
        report['coverage_checkpoint']=str((journal.directory/'progress.json').relative_to(self.output))
        report['restart_handles']=restart_handles
        atomic_json(self.output/'scan.json',report)
        return report

    def export_resume(self,token,budget_lease,*,owner_binding,publish):
        from .direct_restart import export_resume
        return export_resume(self,token,budget_lease,owner_binding=owner_binding,publish=publish)

    def restore_resume(self,record,budget_lease,*,trusted_handle,checkpoint_root,owner_binding,claim):
        from .direct_restart import restore_resume
        return restore_resume(self,record,budget_lease,trusted_handle=trusted_handle,
                              checkpoint_root=checkpoint_root,owner_binding=owner_binding,claim=claim)

    def resume(self,token,budget_lease):
        """Only owner-issued same-run requests; never reset parent budget."""
        if token['run_id']!=self.run_id or token['token'] not in self._tokens:raise ValueError('foreign/unissued resume')
        _,request,owner=self._tokens[token['token']]
        if owner is not budget_lease:raise ValueError('resume resets parent budget')
        budget_lease.check()
        lifetime=self._request_leases.get(token['token'])
        if lifetime is not None:request['_spent_wall_ns']=max(request['_spent_wall_ns'],int(lifetime.elapsed*1e9))
        minimum=request.get('_minimum_resume_ns',0)
        if minimum:
            spec=request['tool_spec'];spent=request['_spent_wall_ns']
            available=min(spec['limits']['wall_ns']-spent,int(max(0,budget_lease.limit-budget_lease.elapsed)*1e9))
            if available<minimum:
                started=time.monotonic_ns();source=CutDAG(request['source'])
                folder=self.output/f'call-{self.sequence:06d}';self.sequence+=1;folder.mkdir(exist_ok=False)
                result=dict(schema='direct-tool-result-v1',run_id=self.run_id,input=source.digest,tool=spec['sha256'],region=request['region'],
                    status='censored',reason='insufficient_effective_resume_window',worker_status=None,context_binding=request.get('context'),
                    endpoint=source.record,candidate=source.digest,accepted=False,proof=None,cost={k:None for k in RESOURCES},
                    resource_admitted=False,completion_scope=spec['coverage'],source_domain_retained=True,artifact=folder.name,
                    resumable=True,minimum_resume_ns=minimum,checkpoint_preserved=True,arithmetic_started=False)
                elapsed=time.monotonic_ns()-started;request['_spent_wall_ns']=spent+elapsed
                result.update(wall_ns=elapsed,resume_token=dict(run_id=self.run_id,token=token['token'],spent_wall_ns=spent+elapsed))
                result['cost']['wall_ns']=elapsed
                atomic_json(folder/'result.json',result)
                return result
        return self.apply(dict(request,_checkpoint=token['token']),budget_lease)



def admit_receipt(result,task,state,tool,*,cost_event,cost_owner,cost,trusted_cost_events,source,trusted_acceptances):
    """P0 receipt adapter after independent replay AND measured owner accounting."""
    from collections.abc import Mapping
    if not isinstance(trusted_cost_events,Mapping) or cost_event not in trusted_cost_events:raise ValueError('trusted cost payload required')
    if set(cost)!=set(RESOURCES) or any(type(v) is not int or v<0 for v in cost.values()):raise ValueError('unknown resource cost')
    from ..core.tool_task_v2 import validate_state,validate_receipt
    validate_state(state,task,trusted_task=task['sha256'])
    if result['tool']!=tool or tool!=state['tool'] or result['input']!=state['raw']:raise ValueError('receipt state/tool')
    if source.digest!=result['input']:raise ValueError('receipt source')
    if state['domain']!=task['domain']:raise ValueError('receipt domain')
    if task['metric']!='native-C':raise ValueError('receipt adapter only supports native-C')
    if state['context']!=result['region']['context']:raise ValueError('receipt context binding')
    endpoint=CutDAG(result['endpoint'])
    proof=result['proof']
    if proof is not None and digest(proof) not in trusted_acceptances:raise ValueError('untrusted mathematical acceptance')
    if proof is not None:
        if proof.get('schema')!='direct-acceptance-v2' or proof.get('tool')!=tool or proof.get('source')!=source.digest or proof.get('endpoint')!=endpoint.digest or proof.get('region')!=result['region']['id']:raise ValueError('mathematical acceptance binding')
        execution=proof.get('execution',{})
        if execution.get('status')!=result['status'] or execution.get('completion_scope')!=[result['region']['id']]:raise ValueError('completion attestation binding')
    elif endpoint.digest!=source.digest:raise ValueError('unproved endpoint change')
    if result['status'].startswith('completed_') and proof is None:raise ValueError('unverified proof')
    if result['status']=='structurally_inapplicable':raise ValueError('structural proof admission requires a dedicated verifier')
    event=trusted_cost_events[cost_event]
    if any(event.get(k)!=v for k,v in dict(id=cost_event,owner=cost_owner,usage=cost,state=state['sha256'],tool=tool,input=source.digest).items()):raise ValueError('cost attribution binding')
    r=dict(schema='tool-receipt-v2',task=task['sha256'],state=state['sha256'],input=result['input'],tool=tool,
        domain=task['domain'],status=result['status'],before=source.stats()['expanded_structure_nodes'],
        after=endpoint.stats()['expanded_structure_nodes'],endpoint=endpoint.digest,
        proof=digest(proof) if proof else None,common_domain_nonempty=proof is not None,path_verified=proof is not None,
        merge_verified=proof is not None,new_poles_declared=proof is not None,cost_event=cost_event,cost_owner=cost_owner,cost=cost)
    r=sealed(r)
    validate_receipt(r,task,input_digest=source.digest,tool_digest=tool,trusted_receipts={r['sha256']},state_digest=state['sha256'])
    return r
