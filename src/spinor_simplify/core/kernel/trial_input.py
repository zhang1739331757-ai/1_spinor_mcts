"""Closed inputs for the controlled source-only comparison."""
from collections.abc import Mapping


def fields(value, allowed, location):
    if not isinstance(value, Mapping):
        raise ValueError(f'{location} must be an object')
    extra = set(value) - set(allowed.split())
    if extra:
        raise ValueError(f'unregistered {location} fields: {sorted(extra)}')


def validate_trial_request(packet, config):
    fields(packet, 'schema process source_dag source_nonzero_guards', 'input')
    if packet['schema'] != 'paper-forward-input-v1':
        raise ValueError('unsupported source packet')
    process = packet['process']
    fields(process, 'n_particles helicities loop_order kinematics vertices topology original_poles color_order reference_spinors n_external component', 'process')
    fields(process.get('kinematics', {}), 'dimension mass_shell', 'kinematics')
    fields(process.get('topology', {}), 'internal_edges external_legs vertices', 'topology')
    for vertex in process.get('vertices', []):
        fields(vertex, 'id relation_id ordering half_edges', 'vertex')
        for edge in vertex['half_edges']:
            fields(edge, 'momentum_id outgoing_sign helicity state', 'half edge')
    if 'component' in process and process['component'] != 'fixed_helicity_cut':
        raise ValueError('unregistered physical component')
    n = process.get('n_particles', process.get('n_external'))
    if type(n) is not int or n < 1:
        raise ValueError('external multiplicity required')
    for key in ('color_order', 'reference_spinors'):
        if key in process:
            values = process[key]
            if not isinstance(values, list) or len(values) != n or any(type(i) is not int or not 1 <= i <= n for i in values):
                raise ValueError('invalid declared external labels')
    # CutDAG validates references, types and topology separately. Also reject extra
    # metadata here, including on original guards which are themselves DAGs.
    node_fields = {
        'rational': 'numerator denominator', 'bracket': 'kind labels',
        'multiply': 'children', 'add': 'children', 'power': 'base exponent',
        'parameter': 'name',
    }
    for dag in [packet['source_dag'], *packet['source_nonzero_guards']]:
        fields(dag, 'schema labels nodes references relations root', 'DAG')
        for node in dag['nodes']:
            fields(node, 'type ' + node_fields[node['type']], 'node')

    fields(config, 'direct preprocess search publication_reserve_seconds minimum_tool_seconds seed seconds '
           'initial_direct_seconds search_direct_seconds initial_direct_methods search_direct_method_cycle '
           'initial_source_algebra_method source_algebra_search_cycle search_source_algebra_seconds', 'config')
    fields(config['direct'], 'seconds tool_seconds cheap_tool_seconds rounds maximum_regions post_whole_regions '
           'methods chart_direction chart_coordinate_depth chart_maximum_terms', 'direct')
    fields(config['preprocess'], 'use_topology_partition group maximum_block_terms minimum_sum_terms', 'preprocess')
    search = config['search']
    fields(search, 'arm goal_mode maximum_actions rounds simulations horizon tool_calls stop_after_no_gain '
           'root_pool_limit selection_objective term_bound_cap structural_limit continue_after_tool_budget '
           'structural_prior_mass candidate_limit retain_tool_continuation presentation_metric_settings '
           'root_direct_probe first_play_value prefer_improved_initial_direct bridge_reward visit_control '
           'probe_schedule total_search_tool_calls factorized_learning', 'search')
    if 'probe_schedule' in search:
        from spinor_simplify.core.kernel.probe_schedule import validate
        validate(search['probe_schedule'])
    fields(search['presentation_metric_settings'], 'source_seconds candidate_seconds window_seconds maximum_candidates '
           'term_cap work_cap cache_entries source_cost_multiplier candidate_max_seconds maximum_unknown_retries tool_endpoint_reserve total_search_candidates total_search_seconds',
           'presentation metric')
    fields(search['visit_control'], 'handoff total_root_visits round_root_visits', 'visits')
    fields(search['bridge_reward'], 'growth_cap growth_scale unlock_reward', 'reward')
    if 'factorized_learning' in search:
        spec = search['factorized_learning']
        fields(spec, 'policy value window', 'factorized learning')
        if (set(spec) != {'policy', 'value', 'window'}
                or spec['policy'] not in ('position', 'old', 'uniform', 'heuristic')
                or spec['value'] not in ('whole_gain', 'constant')
                or spec['window'] not in ('hash', 'topk', 'mixed')):
            raise ValueError('unknown learning factor')
    if (config['initial_source_algebra_method'] != 'bracket_contractions'
            or config['source_algebra_search_cycle'] != ['bracket_contractions', 'native']
            or config['initial_direct_methods'] != ['factor', 'closure']
            or config['search_direct_method_cycle'] != [['closure', 'factor']]
            or search['goal_mode'] != 'current_C_minus_one'
            or search['selection_objective'] != 'input_relative_C_presentation_v2'):
        raise ValueError('controlled study requires its source-only tool cycle and input-relative objective')
