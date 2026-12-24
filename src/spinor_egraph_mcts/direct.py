"""Installed direct-service boundary. Never imports another source checkout."""
from fractions import Fraction
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys
import time


DEFAULT_CONFIGURATION=dict(seconds=30,tool_seconds=10,methods=['closure','chart'],
    chart_direction='auto',rounds=8,maximum_regions=256,post_whole_regions=None,
    chart_coordinate_depth=2,chart_maximum_terms=2000000,cheap_tool_seconds=None)


def normalized_configuration(configuration):
    """Full effective public config, also usable in the non-native parent."""
    if set(configuration)-set(DEFAULT_CONFIGURATION):raise ValueError('unknown direct configuration fields')
    result=dict(DEFAULT_CONFIGURATION,**configuration)
    methods=result['methods']
    if (type(methods) not in (tuple,list) or not methods or len(set(methods))!=len(methods)
            or not set(methods)<=set(('closure','factor','chart'))):
        raise ValueError('explicit ordered direct method portfolio required')
    result['methods']=list(methods)
    result['tool_seconds']=min(result['tool_seconds'],result['seconds'])
    return result


def amplitude(dag):
    from spinor_api.contracts.input import AmplitudeInput, RuleSet, MomentumRelation
    rows=[]
    for i, row in enumerate(dag['relations']):
        rows.append(MomentumRelation(f'declared-{i}',tuple((p,str(Fraction(q)))
                    for p,q in zip(dag['labels'],row) if Fraction(q)), 'original input generator'))
    result=AmplitudeInput(dag, RuleSet(tuple(dag['labels']),tuple(rows)))
    result.validate()
    return result


def evaluate(dag, output, *, seconds=30, tool_seconds=10, cheap_tool_seconds=None,
             rounds=8, maximum_regions=256,post_whole_regions=None,methods=('closure','chart'),
             chart_direction='auto',chart_coordinate_depth=2,chart_maximum_terms=2000000,
             declared_input=None,original_nonzero_guards=(),problem_binding=None,selected_region=None):
    from spinor_api.simplification.direct import DirectConfig, simplify
    from spinor_mcts.dataio.cut_dag import CutDAG
    import spinor_api.simplification.direct as implementation
    started=time.monotonic()
    config=DirectConfig(seconds=seconds,tool_seconds=min(tool_seconds,seconds),
        cheap_tool_seconds=cheap_tool_seconds,rounds=rounds,maximum_regions=maximum_regions,
        post_whole_regions=post_whole_regions,methods=tuple(methods),chart_direction=chart_direction,
        chart_coordinate_depth=chart_coordinate_depth,chart_maximum_terms=chart_maximum_terms)
    original=CutDAG(dag)
    declared=amplitude(dag) if declared_input is None else declared_input
    declared.validate()
    if declared.expression!=dag:raise ValueError('declared input expression differs from native source')
    if selected_region is not None:
        if type(selected_region) is dict and set(selected_region)=={'batch'}:
            from spinor_api.simplification.direct import simplify_regions
            result=simplify_regions(declared,selected_region['batch'],Path(output),config,original_nonzero_guards=original_nonzero_guards,problem_binding=problem_binding)
        else:
            from spinor_api.simplification.direct import simplify_region
            result=simplify_region(declared,selected_region,Path(output),config,original_nonzero_guards=original_nonzero_guards,problem_binding=problem_binding)
    elif original_nonzero_guards or problem_binding is not None:
        result=simplify(declared,Path(output),config,original_nonzero_guards=original_nonzero_guards,problem_binding=problem_binding)
    else:result=simplify(declared,Path(output),config)
    endpoint=CutDAG(result['endpoint'])
    if endpoint.record['labels']!=dag['labels'] or endpoint.record['relations']!=dag['relations']:
        raise ValueError('direct service changed original generators or labels')
    compact=False
    try:
        compact=endpoint.sparse(endpoint.root,maximum_terms=1).term_count<=1
    except ValueError:
        pass
    coverage=result['coverage']
    if compact:
        classification='direct_solved_retention'
    elif coverage['finite_scan_reported']:
        classification='finite_configuration_plateau_candidate'
    else:
        classification='resource_or_coverage_unknown'
    from dataclasses import asdict
    summary=result.get('summary',{});chain=summary.get('proof_chain',[])
    chain_bound=bool(chain) and chain[-1]['endpoint']==summary.get('endpoint_digest')
    chain_bound=chain_bound and all(a['endpoint']==b['source'] for a,b in zip(chain,chain[1:]))
    return dict(schema='spinor-egraph-direct-observation-v1',status=result['status'],configuration=asdict(config),
        classification=classification,endpoint=result['endpoint'],
        source_C=original.stats()['expanded_structure_nodes'],endpoint_C=endpoint.stats()['expanded_structure_nodes'],
        elapsed_seconds=time.monotonic()-started,coverage=coverage,
        original_dag_sha256=hashlib.sha256(json.dumps(dag,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        module=implementation.__file__,module_sha256=hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest(),
        installed={p:importlib.metadata.version(p) for p in
            ('spinor-api','spinor-api-simplification','spinor-symbolic-kernel')},
        torch_imported='torch' in sys.modules,gnn_calls=result['gnn_calls'],
        direct_proof_chain=chain,accepted_transition_count=len(chain),direct_chain_endpoint_bound=chain_bound,
        direct_cumulative_domain=summary.get('cumulative_domain'),direct_exact_scope=summary.get('exact_scope'),
        platform_certified=False,bridge_success=False,training_eligible=False)
