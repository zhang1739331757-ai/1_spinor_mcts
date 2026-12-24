"""Consume only a direct invocation owned and executed by this process.

The installed public simplify supervisor already independently replays its
worker results and checks their joint domain before accepting transitions.
This adapter binds those same-run results; it does NOT repeat the native math
replay or accept caller-supplied endpoints/acceptance booleans as evidence.
"""
import json
from pathlib import Path
from .context import digest


def checked_normalization_link(source,expected):
    from spinor_mcts.dataio.cut_structure import normalize
    from .expressions import decode_dag
    prepared=normalize(source)
    # The installed normalizer can require a second pass to stabilize DAG
    # ordering. Permit only this explicitly reconstructed pure-ring link,
    # independently checked in our codec; do not accept a foreign source.
    if prepared.digest!=expected or decode_dag(source.record)!=decode_dag(prepared.record):
        raise ValueError('unproved direct normalization source link')
    return prepared,dict(source=source.digest,endpoint=prepared.digest,
        verification='independent canonical free-ring codec equality; original domain retained')


def _bind_summary(dag,summary,endpoint_record,root):
    """Internal same-invocation chain audit, not portable proof admission."""
    from spinor_mcts.dataio.cut_dag import CutDAG
    from spinor_mcts.dataio.cut_structure import normalize
    root=Path(root).resolve();source=CutDAG(dag);endpoint=CutDAG(endpoint_record)
    if (not isinstance(summary,dict)
            or summary['source_digest']!=source.digest or summary['endpoint_digest']!=endpoint.digest
            or endpoint.constraints!=source.constraints
            or not summary['source_only'] or summary['gnn_calls'] or summary['model_loaded']
            or summary['mcts_enabled'] or summary['historical_endpoint_read'] or summary['historical_tree_read']):
        raise ValueError('owned direct invocation source/endpoint/runtime binding')
    selected_binding=None
    if summary.get('preparation_profile')=='exact-parent-selected-region-v1':
        from .selected_native_contract import exact_parent_binding
        selected_binding=exact_parent_binding(root,source,summary)
    current_dag=source if selected_binding is not None else normalize(source);current=current_dag.digest;domains=[dag];bindings=[];normalizations=[]
    chain=summary['proof_chain']
    for edge in chain:
        folder=(root/'solve'/edge['artifact']).resolve()
        if not folder.is_relative_to(root/'solve'):raise ValueError('direct proof path escapes invocation')
        call=json.loads((folder/'result.json').read_text());proof=call.get('proof')
        call_source=current
        call_source_dag=current_dag
        if call.get('input')!=current:
            prepared,link=checked_normalization_link(current_dag,call.get('input'))
            call_source=prepared.digest;normalizations.append(link)
            call_source_dag=prepared
        if (edge['source']!=current or not call['accepted'] or not call['source_domain_retained']
                or call['input']!=call_source or call['candidate']!=edge['endpoint']
                or CutDAG(call['endpoint']).digest!=edge['endpoint'] or not isinstance(proof,dict)
                or proof.get('schema')!='direct-acceptance-v2' or digest(proof)!=edge['proof_sha256']
                or proof['source']!=call_source or proof['endpoint']!=edge['endpoint']
                or proof.get('replay',{}).get('schema')!='direct-independent-replay-v1'
                or not isinstance(proof.get('domain'),dict) or proof.get('pointwise_extension') is not False):
            raise ValueError('owned direct acceptance chain binding')
        grading=None
        from .native_grading import uses_gauge_restoration,check_restoration
        if not isinstance(proof.get('tool_proof'),dict):raise ValueError('owned Native proof must identify the actual tool proof before gauge admission')
        if uses_gauge_restoration(proof['tool_proof']):
            from .tool_domain_codec import replayed_region_source
            local=replayed_region_source(call_source_dag,call['region'])
            native_endpoint=CutDAG.load(folder/'worker/endpoint.json')
            if native_endpoint.digest!=proof['replay']['endpoint']:raise ValueError('Native grading endpoint differs from actual independent replay')
            grading=check_restoration(local.record,native_endpoint.record)
        current=edge['endpoint'];current_dag=CutDAG(call['endpoint']);domains.append(call['endpoint'])
        if proof.get('intermediate_domain_source') is not None:domains.append(proof['intermediate_domain_source'])
        bindings.append(dict(artifact=str(folder.relative_to(root)),proof_sha256=edge['proof_sha256'],
            source=edge['source'],endpoint=edge['endpoint'],domain=proof['domain']))
        if grading is not None:bindings[-1]['native_grading']=grading
    if current!=endpoint.digest:
        raise ValueError('owned direct final endpoint differs from chain')
    result=dict(schema='spinor-egraph-owned-direct-binding-v1',accepted=True,
        source=source.digest,endpoint=endpoint.digest,chain=bindings,normalization_links=normalizations,
        native_math_replay_repeated=False,api_fresh_difference_verification_accepted=None,
        trust_boundary='same-process public simplify invocation; installed supervisor math replay and joint-domain checking',
        direct_exact_scope=summary['exact_scope'],direct_cumulative_domain=summary['cumulative_domain'],
        domain_sources=domains,physical_certified=False,pointwise_extension=False)
    if selected_binding is not None:result['selected_region_binding']=selected_binding
    return result


def bind_owned_result(dag,observation,root):
    """Internal binding audit after run_owned_direct, not an external verifier."""
    from spinor_mcts.dataio.cut_dag import CutDAG
    root=Path(root);raw=json.loads((root/'result.json').read_text())
    if (raw.get('returncode')!=0 or CutDAG(raw['endpoint']).digest!=CutDAG(observation['endpoint']).digest
            or len(raw.get('summary',{}).get('proof_chain',[]))!=observation['accepted_transition_count']):
        raise ValueError('owned direct invocation result/observation binding')
    result=_bind_summary(dag,raw.get('summary'),observation['endpoint'],root)
    (root/'owned_acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def bind_owned_prefix(dag,summary,root,configuration):
    """Only for the observer of this process's newly started public API call.

    The native supervisor saves summary after its on_accept reconciliation.
    endpoint.json is intentionally ignored: it can already belong to a later
    commit. Every endpoint is reconstructed from the exact committed call.
    """
    import hashlib,re
    from .direct import normalized_configuration
    from spinor_mcts.dataio.cut_dag import CutDAG
    root=Path(root).resolve()
    if (summary.get('schema')!='source-only-tool-bridge-pipeline-v1'
            or summary.get('direct_service') is not True or summary.get('external_llm') is not False
            or summary.get('effective_value')!=0 or summary.get('model_sha256')!='model-free'):
        raise ValueError('owned progress requires a direct-only supervisor commit')
    request=json.loads((root/'request.json').read_text())
    if (Path(request['source']).resolve()!=root/'input.json' or Path(request['output']).resolve()!=root/'solve'
            or json.loads((root/'input.json').read_text())!=dag
            or normalized_configuration(request['configuration'])!=normalized_configuration(configuration)):
        raise ValueError('owned progress invocation source/configuration binding')
    chain=summary['proof_chain']
    if not chain:return None
    if len(chain)>4096:raise ValueError('owned progress prefix capacity')
    calls=[];files=[];run_id=None
    for edge in chain:
        if not re.fullmatch(r'service_[0-9]+/call-[0-9]{6}',edge['artifact']):raise ValueError('owned progress artifact boundary')
        path=root/'solve'/edge['artifact']/'result.json';raw=path.read_bytes();call=json.loads(raw)
        if (call.get('schema')!='direct-tool-result-v1' or call.get('within_tool_allocation') is not True
                or call.get('accepted') is not True or not call.get('run_id')
                or run_id is not None and call['run_id']!=run_id):
            raise ValueError('owned progress accepted call/owner/allocation binding')
        run_id=call['run_id'];calls.append(call);files.append(dict(path=str(path.relative_to(root)),sha256=hashlib.sha256(raw).hexdigest()))
    endpoint=calls[-1]['endpoint'];binding=_bind_summary(dag,summary,endpoint,root)
    binding.update(schema='spinor-egraph-owned-accepted-prefix-binding-v1',
        supervisor_commit_sha256=digest(summary),supervisor_snapshot=summary,
        committed_result_files=files,run_id=run_id,scan_completion_claimed=False,
        portable_external_verification=False,whole_joint_domain_nonempty=None,
        scope='same-run supervisor on_accept commit with independently replayed native proofs; later scan completion unknown')
    observation=dict(schema='spinor-egraph-native-accepted-prefix-observation-v1',
        status='accepted_prefix_scan_pending',classification='resource_or_coverage_unknown',
        original_dag_sha256=digest(dag),endpoint=endpoint,source_C=CutDAG(dag).stats()['expanded_structure_nodes'],
        endpoint_C=CutDAG(endpoint).stats()['expanded_structure_nodes'],configuration=normalized_configuration(configuration),
        accepted_transition_count=len(chain),direct_chain_endpoint_bound=True,
        direct_cumulative_domain=summary['cumulative_domain'],direct_exact_scope=summary['exact_scope'],
        native_math_replay_repeated=False,native_progress_only=True,scan_completion_claimed=False,
        gnn_calls=0,new_native_invocations=0,platform_certified=False,training_eligible=False,
        bridge_success=False,physical_certified=False,pointwise_extension=False)
    return observation,binding


def run_owned_direct(dag,root,configuration,*,on_progress=None):
    from .direct import evaluate
    root=Path(root)
    if root.exists():raise ValueError('owned direct output must be new; historical results forbidden')
    if on_progress is None:observation=evaluate(dag,root,**configuration)
    else:
        from concurrent.futures import ThreadPoolExecutor
        from .owned_progress import observe_owned_call
        with ThreadPoolExecutor(max_workers=1) as executor:
            future=executor.submit(evaluate,dag,root,**configuration)
            observe_owned_call(dag,root,configuration,future,on_progress)
            observation=future.result()
    return observation,bind_owned_result(dag,observation,root)
