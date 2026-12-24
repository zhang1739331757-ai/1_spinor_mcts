"""Root-family allocation at the existing PUCT tool opportunities."""
import math
import random


MODES = ('current', 'alternate_root_family')


def validate(mode):
    if mode not in MODES:
        raise ValueError('unregistered tool probe schedule')
    return mode


def family(action):
    return 'structural' if action.get('kind') == 'structural' else 'native'


def wanted_family(seed, invocation):
    return ('native', 'structural')[(seed + invocation) % 2]


def scores(node, indices):
    return [((node['W'][i] / node['N'][i]) if node['N'][i] else node['first_Q'])
            + 1.5 * node['p'][i] * math.sqrt(node['visits'] + 1) / (1 + node['selected'][i])
            for i in indices]


def choose(indices, priorities, rng):
    best = max(priorities)
    return rng.choice([i for i, score in zip(indices, priorities) if abs(score - best) < 1e-12])


def next_leaf(node, edge, remaining, nodes, rng_state):
    """Read existing traversal state using a private RNG. No expansion, action or inference."""
    preview = random.Random(0)
    preview.setstate(rng_state)
    while remaining > 1:
        child = nodes.get(node['visited_children'].get(edge))
        if child is None:
            return 'new'
        if child['probe_pending']:
            return 'pending'
        available = [i for i in range(len(child['actions'])) if i not in child['blocked']]
        if not available:
            return 'exhausted'
        edge = choose(available, scores(child, available), preview)
        node = child
        remaining -= 1
    return 'horizon'


def allocate(node, offered, priorities, original, remaining, nodes, rng, mode, wanted):
    """Choose a real root edge. Only redirect a normal pending or horizon call."""
    state = rng.getstate()
    leaves = [next_leaf(node, i, remaining, nodes, state) for i in offered]
    original_slot = leaves[offered.index(original)] in ('pending', 'horizon')
    viable = [i for i, leaf in zip(offered, leaves) if leaf != 'exhausted']
    target = [i for i in viable if family(node['actions'][i]) == wanted]
    selected = original
    if mode == 'alternate_root_family' and original_slot and target and original not in target:
        # draw only for a real reassignment; the preview itself never advances the production RNG
        ranks = dict(zip(offered, priorities))
        selected = choose(target, [ranks[i] for i in target], rng)
    return selected, dict(offered=list(offered), puct=list(priorities), leaf_kind=leaves,
                          original_edge=original, selected_edge=selected,
                          natural_probe_slot=original_slot, wanted_family=wanted)
