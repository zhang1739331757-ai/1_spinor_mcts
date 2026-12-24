"""Finite bridge returns for a source-bound direct-tool search."""
import math


def settings(config):
    keys = {'growth_scale', 'growth_cap', 'unlock_reward'}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError('bridge reward requires growth_scale, growth_cap, and unlock_reward')
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in config.values()):
        raise ValueError('bridge scales must be finite numbers')
    if not (0 < config['growth_cap'] < 1 and config['growth_scale'] > 0
            and config['unlock_reward'] > 1 + config['growth_cap']):
        raise ValueError('require small bounded growth cost and a distinct finite unlock reward')
    return dict(config)


def measured_edge(source, child, before, after, path_hash, kind):
    def evidence(receipt, state):
        if receipt.get('source_digest') != state:
            raise ValueError('bridge term count belongs to a different expression')
        count = receipt.get('exact_terms')
        if count is not None and (type(count) is not int or count < 0
                                  or receipt.get('status') != 'exact_presentation_count'):
            raise ValueError('invalid exact bridge term count')
        return {k: receipt[k] for k in ('source_digest', 'metric', 'status', 'exact_terms', 'reason')
                if k in receipt}

    left, right = evidence(before, source), evidence(after, child)
    old, new = left['exact_terms'], right['exact_terms']
    growth = None if old is None or new is None else max(0., (new - old) / max(1, old))
    return dict(kind=kind, source=source, child=child, path_sha256=path_hash,
                source_terms=old, child_terms=new, source_metric=left, child_metric=right, growth=growth)


def growth_penalty(path, config):
    # Positive increments accumulate. Later contractions never refund a search cost.
    total = sum(edge['growth'] for edge in path if edge['growth'] is not None)
    return -config['growth_cap'] * math.expm1(-config['growth_scale'] * total)
