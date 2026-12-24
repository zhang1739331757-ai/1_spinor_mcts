"""Visit-matched ablation settings and state-derived action windows."""
from spinor_simplify.core.kernel.core import digest


POOL_SCHEMA = 'fixed-state-pool-v1'


def settings(value):
    if not isinstance(value, dict) or set(value) != {'handoff', 'round_root_visits', 'total_root_visits'}:
        raise ValueError('visit control requires a handoff mode, round quota and total quota')
    if value['handoff'] not in ('first_local', 'best_net'):
        raise ValueError('unknown handoff mode')
    per_round, total = value['round_root_visits'], value['total_root_visits']
    if type(total) is not int or type(per_round) is not int or not 1 <= per_round <= total:
        raise ValueError('invalid root visit quotas')
    return dict(value)


def select_indices(actions, native, structural, native_quota, structural_quota, seed, state):
    """Select each family independently of policy, history and traversal RNG."""
    if type(seed) is not int:
        raise ValueError('fixed candidate seed must be an integer')

    def sample(indices, quota):
        if len(indices) <= quota:
            return indices
        def priority(index):
            return digest([POOL_SCHEMA, seed, state, digest(actions[index])])
        return sorted(indices, key=priority)[:quota]

    return sorted(sample(native, native_quota) + sample(structural, structural_quota))
