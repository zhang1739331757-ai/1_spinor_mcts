"""Experimental single-player neural PUCT / cost-guided best-first demos."""
from spinor_simplify.core.kernel import bootstrap
from spinor_simplify.core.kernel.core import *
from spinor_simplify.core.kernel.network import PolicyValue,torch
from spinor_simplify.core.kernel.oracle import PublicOracle
from spinor_simplify.core.kernel.frontier import LEGACY,OBJECTIVE,PRESENTATION,candidate_rank,fraction_summand_bound
from spinor_simplify.core.kernel.presentation_metric import PresentationMetrics,settings_record
import heapq,random,math,time
from spinor_simplify.core.kernel import bridge_reward as bridge_returns
from spinor_simplify.core.kernel import visit_control as visit_rules
from spinor_simplify.core.kernel import probe_schedule as probe_rules

class SearchBudgetExhausted(RuntimeError):
    """An owned search budget ended; completed evidence may still be published.

    Mathematical, source-binding and ordinary tool errors are deliberately not
    subclasses of this exception and must not be converted to budget stops.
    """


def load_model(path):
    payload=torch.load(path,map_location='cpu',weights_only=True);model=PolicyValue(payload['width'])
    assert payload['architecture']==model.architecture;model.load_state_dict(payload['state_dict']);model.eval();return model

def candidate_window(actions,priors,*,limit,rng,uniform=False,fixed_seed=None,state=None):
    """Explicit finite expansion window after scoring the full native domain.

    The remaining legal actions are unsearched, not disproved. Family mass is
    preserved after conditioning on the retained candidates; ties are seeded.
    """
    if type(limit) is not int or limit<0:raise ValueError('nonnegative candidate limit required')
    if len(actions)!=len(priors):raise ValueError('prior/domain length differs')
    if not all(math.isfinite(p) and p>=0 for p in priors):raise ValueError('invalid policy prior')
    if not limit or len(actions)<=limit:return actions,priors
    native=[i for i,a in enumerate(actions) if a.get('kind')!='structural']
    structural=[i for i,a in enumerate(actions) if a.get('kind')=='structural']
    if native and structural and limit<2:raise ValueError('mixed families need at least two candidates')
    sk=min(len(structural),max(1,limit//2)) if native and structural else min(len(structural),limit)
    nk=min(len(native),limit-sk)
    sk=min(len(structural),limit-nk)
    if fixed_seed is not None:
        keep=visit_rules.select_indices(actions,native,structural,nk,sk,fixed_seed,state)
        selected_native=[i for i in keep if actions[i].get('kind')!='structural']
        selected_structural=[i for i in keep if actions[i].get('kind')=='structural']
    else:
        if uniform:
            selected_native=rng.sample(native,nk)
        else:
            selected_native=sorted(native,key=lambda i:(-priors[i],rng.random()))[:nk]
        selected_structural=rng.sample(structural,sk)
        keep=sorted(selected_native+selected_structural)
    masses={False:sum(priors[i] for i in native),True:sum(priors[i] for i in structural)}
    sums={False:sum(priors[i] for i in selected_native),True:sum(priors[i] for i in selected_structural)}
    counts={False:nk,True:sk}
    weights=[]
    for i in keep:
        structural_kind=actions[i].get('kind')=='structural'
        weights.append(masses[structural_kind]*(priors[i]/sums[structural_kind]
            if sums[structural_kind] else 1/counts[structural_kind]))
    return [actions[i] for i in keep],weights

def solve(source,goal,oracle,model,*,arm='joint',seed=71,simulations=12,horizon=3,tool_calls=6,force_search=False,charged_seconds=120,budget_check=None,
          continue_after_tool_budget=False,structural_prior_mass=.25,candidate_limit=0,
          selection_objective=LEGACY,selection_source=None,term_bound_cap=1000000,
          metric_settings=None,presentation_metrics=None,first_play_value='zero',
          bridge_reward=None,bridge_forbidden_digests=(),visit_control=None,
          root_visit_limit=None,candidate_seed=None,probe_schedule=None,probe_call_offset=0,action_domain=domain):
    if probe_schedule is not None:
        probe_rules.validate(probe_schedule)
        if visit_control is None or type(probe_call_offset) is not int or probe_call_offset < 0:
            raise ValueError('probe scheduling needs visit control and a nonnegative search invocation offset')
    if arm not in ('joint','uniform','constant','policy','cost_best_first'):
        raise ValueError('unregistered search arm')
    if not 0 <= structural_prior_mass <= 1:
        raise ValueError('structural prior mass must be between zero and one')
    if first_play_value not in ('zero','parent'):
        raise ValueError('first_play_value must be zero or parent')
    if selection_objective not in (LEGACY,OBJECTIVE,PRESENTATION):
        raise ValueError('unregistered selection objective')
    balanced=selection_objective!=LEGACY
    if balanced and selection_source is None:
        raise ValueError('balanced selection requires the original input')
    reference=source if selection_source is None else selection_source
    if reference.constraints!=source.constraints:
        raise ValueError('selection source constraints differ from search root')
    bridge=bridge_returns.settings(bridge_reward) if bridge_reward is not None else None
    if visit_control is not None:
        visit_control=visit_rules.settings(visit_control)
        if (not bridge or not force_search or type(candidate_seed) is not int
                or type(candidate_limit) is not int or candidate_limit < 1
                or type(root_visit_limit) is not int or not 1 <= root_visit_limit <= visit_control['round_root_visits']
                or simulations < root_visit_limit + 1 or horizon < 1):
            raise ValueError('visit control needs a fixed candidate pool, bridge search and enough simulations for root visits')
    elif root_visit_limit is not None or candidate_seed is not None:
        raise ValueError('root visit limit and fixed seed require visit control')
    if bridge and (selection_objective!=PRESENTATION or arm not in ('joint','uniform')):
        raise ValueError('bridge objective requires exact presentation metrics and a joint or uniform arm')
    if not bridge and bridge_forbidden_digests:
        raise ValueError('forbidden bridge prefix supplied without an active bridge objective')
    forbidden=set(bridge_forbidden_digests)
    if any(type(key) is not str or len(key)!=64 or any(c not in '0123456789abcdef' for c in key) for key in forbidden):
        raise ValueError('invalid bridge prefix digest')
    bridge_ids={}
    def state_ids(d):
        key=d.digest
        if key not in bridge_ids:
            bridge_ids[key]=normalize(d).digest
        return {key,bridge_ids[key]}
    handoff=None
    root_visits_completed=0
    ranked_unlocks=[]
    rng=random.Random(seed);nodes={};events=[];winner=None;best=source;best_path=[];selected_count=0
    best_rank=None;root_rank=None;source_terms=None;value_goal_observations=0
    selected_tool_event=None;retained_event=None;best_metric=None;root_metric=None;reference_metric=None
    metric_service=presentation_metrics;metric_window=None
    counters={'observed_backups':0,'predicted_backups':0,'unknown_simulations':0,'selected_edges':0,
              'simulations_started':0,'simulations_completed':0,'budget_interrupted_edges':0,
              'tool_budget_skips':0,'structural_actions_applied':0,'coverage_interrupted_edges':0}
    started=time.monotonic();budget_stop=None;coverage_stop=None
    def check_owner_budget():
        if budget_check is not None:budget_check()
    def tool_limit_reason():
        if oracle.calls>=tool_calls:return 'maximum tool calls reached'
        if oracle.charged_seconds>=charged_seconds:return 'charged tool budget exhausted'
        return None
    def check_budget():
        check_owner_budget()
        reason=tool_limit_reason()
        if reason and not continue_after_tool_budget:raise SearchBudgetExhausted(reason)
    def metric(d,eligible_tool_event=None):
        if selection_objective==PRESENTATION:
            check_owner_budget()
            if eligible_tool_event is not None and getattr(metric_service,'count_contract',False):
                measured=metric_service.measure(d,eligible_tool_event=eligible_tool_event)
            else:
                measured=metric_service.measure(d)
            check_owner_budget()
            return measured.get('exact_terms'),measured
        if selection_objective==OBJECTIVE:
            measured=fraction_summand_bound(d,term_bound_cap)
            return measured['upper_bound'],measured
        return None,None
    def prepare_selection():
        nonlocal metric_service,metric_window,source_terms,best_rank,root_rank,best_metric,root_metric,reference_metric
        if selection_objective==PRESENTATION:
            check_owner_budget()
            if metric_service is None:metric_service=PresentationMetrics(reference,metric_settings)
            elif metric_service.source_digest!=reference.digest:
                raise ValueError('presentation metric source binding')
            elif metric_settings is not None and metric_service.settings!=settings_record(metric_settings):
                raise ValueError('presentation metric settings binding')
            metric_window=metric_service.begin_window('forward_round')
            reference_metric=dict(metric_service.source_metric)
            source_terms=reference_metric['exact_terms']
            check_owner_budget()
        elif selection_objective==OBJECTIVE:
            source_terms,reference_metric=metric(reference)
        if bridge:forbidden.update(state_ids(source)|state_ids(reference))
        terms,root_metric=metric(source)
        best_metric=root_metric
        root_rank=best_rank=candidate_rank(cost(source),terms,source_C=cost(reference),
            source_terms=source_terms,objective=selection_objective)
    def retain_candidate(child,path,tool_event=None,eligible_tool_event=None):
        nonlocal best,best_path,best_rank,best_metric,selected_tool_event,retained_event
        if not balanced:
            improves=cost(child)<cost(best);measured=None;rank=(cost(child),)
        else:
            terms,measured=metric(child,eligible_tool_event)
            rank=candidate_rank(cost(child),terms,source_C=cost(reference),
                source_terms=source_terms,objective=selection_objective)
            improves=rank is not None and (best_rank is None or rank<best_rank)
        if improves:
            best=child;best_path=list(path);best_rank=rank;best_metric=measured
            selected_tool_event=tool_event
            if hasattr(model,'options'):
                retained_event=tool_event if tool_event is not None else len(events)-1
        return measured
    def retain_action(d,action,child,path):
        # A completed algebraic action remains a candidate even if the next
        # recursive expansion or tool invocation cannot be admitted.
        events.append({'kind':'action_applied','source':d.digest,'child':child.digest,
                       'action':action,'path':list(path)})
        if action.get('kind')=='structural':counters['structural_actions_applied']+=1
        return retain_candidate(child,path)
    def invoke_tool(d,path):
        check_budget()
        reason=tool_limit_reason()
        if reason:
            # Exhausted direct-tool allowance is coverage-unknown. It does not
            # replenish that allowance or consume an observed zero reward.
            counters['tool_budget_skips']+=1
            events.append(dict(kind='tool_skipped',state=d.digest,path=list(path),
                               reason=reason,observation='unknown',new_call=False))
            return None
        # An owned source-algebra service needs the actual ordered action path
        # to retain poles that intermediate actions may later cancel.
        o=oracle.at_path(d,list(path)) if hasattr(oracle,'at_path') else oracle(d)
        index=len(events)
        events.append({'kind':'tool','state':d.digest,'path':path,'observation':o})
        return index,o
    def tool(d,path):
        nonlocal winner,value_goal_observations
        invocation=invoke_tool(d,path)
        if invocation is None:return None
        index,o=invocation
        endpoint=CutDAG(o['endpoint'])
        retain_candidate(endpoint,path,index)
        if o['endpoint_C']<=goal and (o['verified_gain'] or cost(d)<=goal):
            value_goal_observations+=1
            # The unchanged value head still predicts the C goal. Its observed
            # reward does not terminate the separately declared balanced search.
            if not balanced:winner=(d,path,o)
            return 1.
        if o['finite_scan_complete']:return 0.
        return None
    def predict(d,remaining):
        check_budget()
        actions=action_domain(d)
        check_budget()
        native=[a for a in actions if a.get('kind')!='structural']
        structural=[a for a in actions if a.get('kind')=='structural']
        mass=structural_prior_mass if native and structural else 1. if structural else 0.
        if hasattr(model,'options'):
            options=model.options
            candidates,priors,value,distance=model.predict(d,actions,mass,goal,remaining,candidate_limit,candidate_seed)
            members=[a.get('kind')=='structural' for a in candidates]
            events.append(dict(kind='policy_domain',state=d.digest,remaining=remaining,goal=goal,
                factorized_learning=options,actions_sha256=digest(actions),native_actions_sha256=digest(native),
                candidate_actions_sha256=digest(candidates),candidate_action_digests=[digest(a) for a in candidates],
                candidate_priors=priors,candidate_value=value,forward_index=model.forwards,
                action_count=len(actions),native_action_count=len(native),structural_action_count=len(structural),
                candidate_count=len(candidates),candidate_limit=candidate_limit,candidate_seed=candidate_seed,
                candidate_native_action_count=len(members)-sum(members),candidate_structural_action_count=sum(members),
                candidate_native_prior_mass=sum(p for p,flag in zip(priors,members) if not flag),
                candidate_structural_prior_mass=sum(p for p,flag in zip(priors,members) if flag),
                candidate_prior_sum=sum(priors),candidate_selection_scope=options['window'],
                structural_prior_mass=mass,macro_prior_trained=options['policy']=='position',policy_source=options['policy']))
            check_owner_budget()
            return candidates,priors,value,distance
        if arm=='uniform':
            # Match family exploration mass to the joint arm. No neural forward
            # or neural value is fabricated for this control.
            native_probs=[1/len(native)]*len(native) if native else []
            value,distance=0.,0.
        else:
            # Frozen policy features describe native actions only. New macros
            # are never passed through the momentum feature fallback.
            with torch.no_grad():logits,v,dist=model(d,native,goal,remaining)
            native_probs=torch.softmax(logits,0).tolist() if native else []
            value=float(torch.sigmoid(v)) if arm=='joint' else .5 if arm=='constant' else 0.
            if bridge:
                if getattr(model,'last_direct_tool_context',None)!=(model.forwards,d.digest,remaining):
                    raise ValueError('direct-tool probability is missing or bound to another leaf')
                value=float(model.last_direct_tool_probability)
                if not math.isfinite(value) or not 0<=value<=1:
                    raise ValueError('direct-tool head returned an invalid probability')
            distance=float(dist)
        # Completed inference observations are already recorded by the owner.
        # Do not back this value up if the owner's admission window has ended.
        # This check deliberately does not reapply the tool-call quota.
        check_owner_budget()
        iterator=iter(native_probs)
        probs=[mass/len(structural) if a.get('kind')=='structural'
               else (1-mass)*next(iterator) for a in actions]
        candidates,candidate_priors=candidate_window(actions,probs,limit=candidate_limit,rng=rng,uniform=arm=='uniform',
            fixed_seed=candidate_seed,state=d.digest)
        events.append(dict(kind='policy_domain',state=d.digest,remaining=remaining,goal=goal,
            actions_sha256=digest(actions),native_actions_sha256=digest(native),
            action_count=len(actions),native_action_count=len(native),structural_action_count=len(structural),
            candidate_actions_sha256=digest(candidates),candidate_count=len(candidates),candidate_limit=candidate_limit,
            candidate_native_action_count=sum(a.get('kind')!='structural' for a in candidates),
            candidate_structural_action_count=sum(a.get('kind')=='structural' for a in candidates),
            candidate_native_prior_mass=sum(p for a,p in zip(candidates,candidate_priors) if a.get('kind')!='structural'),
            candidate_structural_prior_mass=sum(p for a,p in zip(candidates,candidate_priors) if a.get('kind')=='structural'),
            candidate_prior_sum=sum(candidate_priors),
            candidate_selection_scope=(visit_rules.POOL_SCHEMA if visit_control else 'bounded seeded prior window; omitted actions remain unsearched'),
            **({'candidate_seed':candidate_seed} if visit_control else {}),
            structural_prior_mass=mass,macro_prior_trained=False,
            policy_source='uniform_family_control' if arm=='uniform' else 'native_neural_plus_uniform_structural'))
        # Full-domain hashing and seeded candidate selection consume owner time
        # too; an expiry there must not produce a value backup.
        check_owner_budget()
        return candidates,candidate_priors,value,distance
    def result():
        selected=winner[0] if winner else source;path=winner[1] if winner else best_path
        current=source;proof=[]
        for a in path:
            child=apply(current,a);proof.append(independent_step(current,a,child));current=child
        if winner:best_endpoint=winner[2]['endpoint']
        else:best_endpoint=best.record
        final_C=cost(CutDAG(best_endpoint))
        improved=bool(best_rank is not None and root_rank is not None and best_rank<root_rank) if balanced else final_C<cost(source)
        edge_statistics=[dict(state=state[0],remaining=state[1],goal=state[2],path_sha256=state[3],visits=node['visits'],action_count=len(node['actions']),
                              edges=[dict(edge=i,selected=s,N=node['N'][i],W=node['W'][i])
                                     for i,s in enumerate(node['selected']) if s])
                         for state,node in nodes.items()]
        return {'arm':arm,'success':winner is not None,'goal_C':goal,'source_C':cost(source),'endpoint_C':final_C,
                'endpoint':best_endpoint,'actions':path,'independent_step_proofs':proof,'actual_gnn_forwards':model.forwards,
                'tool_calls':oracle.calls,'fresh_tool_calls':oracle.fresh_calls,'tool_cache_hits':oracle.hits,'charged_tool_seconds':oracle.charged_seconds,
                'events':events,'counters':counters,'edge_statistics':edge_statistics,'forced_search_diagnostic':force_search,
                **(dict(probe_schedule=probe_schedule,probe_call_offset=probe_call_offset)
                   if probe_schedule is not None else {}),
                **(dict(visit_control=visit_control,root_visit_limit=root_visit_limit,
                        root_visits_completed=root_visits_completed) if visit_control else {}),
                'budget_exhausted':budget_stop is not None,'budget_stop_reason':budget_stop,
                'coverage_exhausted':coverage_stop is not None,'coverage_stop_reason':coverage_stop,
                'partial_simulation':counters['simulations_started']>counters['simulations_completed'],
                'elapsed_seconds':time.monotonic()-started,
                'budget':{'simulations':simulations,'horizon':horizon,'maximum_tool_calls':tool_calls,
                          'charged_seconds_stop':charged_seconds,'stop_semantics':'owner check at simulation, expansion and tool boundaries; dedicated budget stops retain completed evidence without backing up interrupted edges'},
                'continue_after_tool_budget':continue_after_tool_budget,
                'selection_objective':selection_objective,'selection_source_digest':reference.digest,
                'selection_improved':improved,'selection_improvement_scope':'relative to this round root under the original-input normalizer',
                'selection_score':[str(x) for x in best_rank] if best_rank is not None else None,
                'selection_root_score':[str(x) for x in root_rank] if root_rank is not None else None,
                'selection_metric':best_metric,'selection_root_metric':root_metric,'selection_source_metric':reference_metric,
                'selected_tool_event_index':selected_tool_event if not winner else None,
                'presentation_measurements':metric_service.snapshot() if selection_objective==PRESENTATION and metric_service is not None else None,
                'presentation_metric_window':metric_window,
                'value_goal_observed':bool(value_goal_observations),'value_goal_observation_count':value_goal_observations,
                'selected_endpoint_satisfies_C_goal':final_C<=goal,
                'C_goal_stops_round':not balanced,'success_semantics':'legacy C-goal stopping winner; balanced selection reported separately',
                'compact_success_claimed':False,
                'candidate_limit':candidate_limit,
                'structural_prior_mass':structural_prior_mass,'macro_prior_trained':False,
                'prediction_source':{'joint':'unchanged_neural_value_head','uniform':'uniform_zero_baseline',
                    'constant':'constant_half_baseline','policy':'zero_value_policy_control',
                    'cost_best_first':'neural_distance_head'}[arm],
                **({'bridge_reward':bridge,'bridge_forbidden_digests':sorted(forbidden),
                    'bridge_handoff_tool_event_index':handoff,
                    'bridge_growth_unknown_policy':'omit unmeasured increments and retain explicit unknown receipts',
                    'bridge_forbidden_identity':'actual or normalized DAG serialization on the real input path',
                    'prediction_source':'uniform_zero_baseline' if arm=='uniform' else 'frozen_encoder_direct_tool_head'}
                   if bridge else {}),
                **(dict(factorized_learning=model.options,factorized_retained_event=retained_event,prediction_source=model.options['value'],
                        macro_prior_trained=model.options['policy']=='position') if hasattr(model,'options') else {}),
                'first_play_value':first_play_value,'prediction_binding':'leaf_forward_v1',
                'state_key_contract':'expression_digest_remaining_horizon_goal_and_ordered_path_v1',
                'status':'verified_target_reached' if winner else 'bridge_handoff_observed' if handoff is not None
                    else 'action_domain_capacity_unknown' if coverage_stop else 'budget_or_coverage_censored',
                'value_admitted':False,'physical_generalization_certified':False}
    def bridge_probe(d,path,history,measured):
        """Return raw evidence. A veto or an incomplete scan has no observed scalar."""
        invocation=invoke_tool(d,path)
        if invocation is None:return None,'unknown',None,None,[],False
        index,o=invocation
        event=events[index]
        endpoint=CutDAG(o['endpoint'])
        if (o.get('source')!=d.digest or o.get('source_C')!=cost(d)
                or o.get('endpoint_C')!=cost(endpoint) or d.constraints!=endpoint.constraints):
            raise ValueError('bridge probe source, cost, or constraints do not match')
        same=endpoint.digest==d.digest
        forbidden_return=not same and bool(state_ids(endpoint)&history)
        bound=o.get('bound_for_search') is True and o.get('unknown') is not True
        gain=bound and o.get('verified_gain') is True and cost(endpoint)<cost(d) and not same
        admissible=bound and not forbidden_return
        unlock=admissible and gain and bool(path)
        event.update(bridge_admissible=admissible,bridge_unlock=unlock,
                     bridge_reward_scope='bound strict local C gain from the actually invoked configured tool',
                     bridge_value_target_scope='synthetic bounded whole-expression bracket contractions, closure or factor')
        if forbidden_return:
            events.append(dict(kind='bridge_veto',transition='tool',state=d.digest,child=endpoint.digest,
                path_sha256=digest(path),tool_event_index=index,reason='return_to_forbidden_state',
                forbidden_matches=sorted(state_ids(endpoint)&history),backup_applied=False))
            return None,'unknown',None,index,[],False
        if admissible and gain:
            after=retain_candidate(endpoint,path,index,eligible_tool_event=index)
            if unlock:
                if visit_control:
                    event['handoff_endpoint_metric']=after
                step=bridge_returns.measured_edge(d.digest,endpoint.digest,measured,after,digest(path),'tool')
                return bridge['unlock_reward'],'observed',None,index,[step],False
        if admissible and o.get('finite_scan_complete') is True:
            return 0.,'observed',None,index,[],False
        return None,'unknown',None,index,[],o.get('no_further_probe') is True and horizon==1

    def bridge_simulate(d,path,depth,history,measured):
        """A raw leaf score is shaped separately for each traversed edge's suffix."""
        nonlocal root_visits_completed
        check_budget()
        remaining=horizon-depth
        if not remaining:return bridge_probe(d,path,history,measured)
        key=(d.digest,remaining,goal,digest(path))
        if key not in nodes:
            # The first visit ranks the actual leaf. PUCT can compare its probability
            # with those of siblings before spending an expensive tool call here.
            actions,priors,value,_=predict(d,remaining)
            nodes[key]=dict(actions=actions,p=priors,selected=[0]*len(priors),N=[0]*len(priors),
                W=[0.]*len(priors),visits=0,first_Q=value if first_play_value=='parent' else 0.,
                blocked=set(),probe_pending=bool(depth))
            if hasattr(model,'options'):
                nodes[key]['policy_forward_index']=model.last_receipt['policy_forward_index']
            if probe_schedule is not None:
                nodes[key]['visited_children']={}
                events.append(dict(kind='probe_window',state=d.digest,path_sha256=key[3],remaining=remaining,
                    actions_sha256=digest(actions),families=[probe_rules.family(a) for a in actions],
                    action_digests=[digest(a) for a in actions],priors=list(priors),
                    first_play=nodes[key]['first_Q']))
            prediction=(model.forwards,d.digest,remaining) if arm=='joint' else None
            if hasattr(model,'options'):
                index=model.last_receipt['value_forward_index']
                prediction=(index,d.digest,remaining) if index is not None else None
            return value,'predicted',prediction,None,[],False
        node=nodes[key]
        if node['probe_pending'] and not tool_limit_reason():
            node['probe_pending']=False
            return bridge_probe(d,path,history,measured)
        if not node['actions']:
            return None,'unknown',None,None,[],True
        offered=[i for i in range(len(node['actions'])) if i not in node['blocked']]
        if not offered:return None,'unknown',None,None,[],True
        scores=probe_rules.scores(node,offered)
        i=probe_rules.choose(offered,scores,rng)
        natural=i
        if not depth and probe_schedule is not None and not tool_limit_reason():
            original=i
            preview_state=list(rng.getstate()[1])
            call_index=probe_call_offset+oracle.calls
            i,decision=probe_rules.allocate(node,offered,scores,original,remaining,nodes,rng,
                probe_schedule,probe_rules.wanted_family(candidate_seed,call_index))
            events.append(dict(kind='probe_schedule_decision',root_visit=root_visits_completed+1,
                search_call_index=call_index,preview_rng=preview_state,**decision))
        if hasattr(model,'options'):
            events.append(dict(kind='factorized_choice',state=d.digest,remaining=remaining,path_sha256=key[3],
                action=digest(node['actions'][i]),chosen=i,natural=natural,offered=offered,
                forward_index=node['policy_forward_index']))
        node['selected'][i]+=1;node['visits']+=1;counters['selected_edges']+=1
        action=node['actions'][i];next_path=path+[action];child=apply(d,action)
        evidence=dict(state=d.digest,child=child.digest,remaining=remaining,depth=depth,path_sha256=key[3],
                      child_path_sha256=digest(next_path),edge=i,raw_prior=node['p'][i])
        try:
            ids=state_ids(child)
            blocked=ids&history
            if blocked:
                events.append(dict(kind='bridge_veto',transition='action',reason='return_to_forbidden_state',
                    forbidden_matches=sorted(blocked),backup_applied=False,**evidence))
                raw,kind,prediction,observed,suffix,exhausted=None,'unknown',None,None,[],True
            else:
                after=retain_action(d,action,child,next_path)
                if probe_schedule is not None:
                    node['visited_children'][i]=(child.digest,remaining-1,goal,digest(next_path))
                raw,kind,prediction,observed,suffix,exhausted=bridge_simulate(
                    child,next_path,depth+1,history|ids,after)
                if raw is not None:
                    step=bridge_returns.measured_edge(d.digest,child.digest,measured,after,
                        evidence['child_path_sha256'],'action')
                    suffix=[step]+suffix
        except (SearchBudgetExhausted,ActionDomainCapacity) as error:
            stop_kind='coverage' if isinstance(error,ActionDomainCapacity) else 'budget'
            counters[stop_kind+'_interrupted_edges']+=1
            events.append(dict(kind='selection_interrupted',N=node['N'][i],W=node['W'][i],
                reason=str(error),stop_kind=stop_kind,backup_applied=False,**evidence))
            raise
        if exhausted:node['blocked'].add(i)
        penalty=None if raw is None else bridge_returns.growth_penalty(suffix,bridge)
        backed=None if raw is None else raw-penalty
        if backed is None:counters['unknown_simulations']+=1
        else:
            node['N'][i]+=1;node['W'][i]+=backed;counters[kind+'_backups']+=1
        events.append(dict(kind='selection',backed_value=backed,backed_kind=kind,raw_leaf_value=raw,
            bridge_growth_penalty=penalty,bridge_path_growth=suffix,bridge_tool_event_index=observed,
            prediction_forward_index=prediction[0] if prediction else None,
            prediction_state=prediction[1] if prediction else None,
            prediction_remaining=prediction[2] if prediction else None,
            bridge_edge_blocked=exhausted,N=node['N'][i],W=node['W'][i],**evidence))
        if visit_control and depth == 0:
            root_visits_completed += 1
        return raw,kind,prediction,observed,suffix,len(node['blocked'])==len(node['actions'])

    def best_first():
        queue=[];serial=0;heapq.heappush(queue,(0.,serial,source,[],0))
        seen={(source.digest,horizon,goal,digest([]))}
        for iteration in range(simulations):
            if not queue or winner:break
            check_budget()
            _,_,d,path,depth=heapq.heappop(queue)
            if depth:
                tool(d,path)
                if winner:break
            if depth>=horizon:continue
            actions,priors,_,_=predict(d,horizon-depth)
            # Declared active candidate window, following full native scoring.
            for i,a in enumerate(actions):
                check_owner_budget()
                child=apply(d,a)
                retain_action(d,a,child,path+[a])
                key=(child.digest,horizon-depth-1,goal,digest(path+[a]))
                if key in seen:continue
                seen.add(key)
                with torch.no_grad():_,_,distance=model(child,[],goal,horizon-depth-1)
                check_owner_budget()
                serial+=1;heapq.heappush(queue,(depth+1+float(distance)-.05*priors[i],serial,child,path+[a],depth+1))
            if oracle.calls>=tool_calls or oracle.charged_seconds>=charged_seconds:check_budget()
    def simulate(d,path,depth,seen):
        nonlocal winner,selected_count
        if winner:return 1.,'observed',None
        check_budget()
        if d.digest in seen:return None,'unknown',None
        if depth>=horizon:
            v=tool(d,path);return v,'observed' if v is not None else 'unknown',None
        # Do not merge equal expressions reached through different pole histories.
        # Within one source-bound round, the ordered path determines that history.
        key=(d.digest,horizon-depth,goal,digest(path))
        if key not in nodes:
            observed=None
            if depth>=2:
                observed=tool(d,path)
                if observed==1 and (not balanced or (tool_limit_reason() and not continue_after_tool_budget)):
                    return 1.,'observed',None
            actions,p,value,_=predict(d,horizon-depth)
            nodes[key]={'actions':actions,'p':p,'selected':[0]*len(p),'N':[0]*len(p),
                        'W':[0.]*len(p),'visits':0,'first_Q':value if first_play_value=='parent' else 0.}
            if observed==1:return 1.,'observed',None
            prediction=(model.forwards,d.digest,horizon-depth) if arm=='joint' else None
            return value,'predicted',prediction
        node=nodes[key]
        if not node['actions']:
            v=tool(d,path);return v,'observed' if v is not None else 'unknown',None
        # A first-play estimate affects selection only. Only completed backups
        # update N and W, including when a previously selected edge is unknown.
        scores=[(w/n if n else node['first_Q'])+1.5*p*math.sqrt(node['visits']+1)/(1+s) for p,n,w,s in zip(node['p'],node['N'],node['W'],node['selected'])]
        high=max(scores);i=rng.choice([i for i,x in enumerate(scores) if abs(x-high)<1e-12]);node['selected'][i]+=1;node['visits']+=1;counters['selected_edges']+=1
        a=node['actions'][i];child=apply(d,a)
        retain_action(d,a,child,path+[a])
        try:
            value,kind,prediction=simulate(child,path+[a],depth+1,seen|{d.digest})
        except (SearchBudgetExhausted,ActionDomainCapacity) as error:
            stop_kind='coverage' if isinstance(error,ActionDomainCapacity) else 'budget'
            counters[stop_kind+'_interrupted_edges']+=1
            events.append({'kind':'selection_interrupted','state':d.digest,'edge':i,
                           'raw_prior':node['p'][i],'N':node['N'][i],'W':node['W'][i],
                           'depth':depth,'reason':str(error),'stop_kind':stop_kind,'backup_applied':False})
            raise
        if value is not None:
            node['N'][i]+=1;node['W'][i]+=value;counters[kind+'_backups']+=1
        else:counters['unknown_simulations']+=1
        events.append({'kind':'selection','state':d.digest,'edge':i,'raw_prior':node['p'][i],'backed_value':value,'backed_kind':kind,
                       'prediction_forward_index':prediction[0] if prediction else None,
                       'prediction_state':prediction[1] if prediction else None,
                       'prediction_remaining':prediction[2] if prediction else None,
                       'N':node['N'][i],'W':node['W'][i],'depth':depth})
        return value,kind,prediction
    try:
        prepare_selection()
        if not force_search:
            if bridge:bridge_probe(source,[],forbidden,root_metric)
            else:tool(source,[])
        if not winner and arm=='cost_best_first':best_first()
        elif not winner:
            for simulation in range(simulations):
                if winner or handoff is not None:break
                check_budget()
                counters['simulations_started']+=1
                if bridge:
                    raw,kind,_,observed,_,exhausted=bridge_simulate(source,[],0,forbidden,root_metric)
                    if kind=='observed' and raw==bridge['unlock_reward']:
                        if not visit_control or visit_control['handoff']=='first_local':
                            handoff=observed
                        else:
                            event=events[observed]
                            endpoint_rank=candidate_rank(event['observation']['endpoint_C'],
                                event['handoff_endpoint_metric']['exact_terms'],source_C=cost(reference),
                                source_terms=source_terms,objective=selection_objective)
                            if root_rank is not None and endpoint_rank is not None and endpoint_rank<root_rank:
                                ranked_unlocks.append((endpoint_rank,observed))
                else:simulate(source,[],0,set())
                counters['simulations_completed']+=1
                if visit_control and root_visits_completed==root_visit_limit:
                    if visit_control['handoff']=='best_net' and ranked_unlocks:
                        handoff=min(ranked_unlocks)[1]
                    break
                if bridge and exhausted:break
    except SearchBudgetExhausted as error:
        budget_stop=str(error)
        events.append({'kind':'budget_stop','reason':budget_stop,
                       'completed_tool_calls':sum(e.get('kind')=='tool' for e in events),
                       'completed_simulations':counters['simulations_completed']})
    except ActionDomainCapacity as error:
        coverage_stop=str(error)
        events.append({'kind':'coverage_stop','reason':coverage_stop,'observation':'unknown',
                       'completed_tool_calls':sum(e.get('kind')=='tool' for e in events),
                       'completed_simulations':counters['simulations_completed']})
    return result()
