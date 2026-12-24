"""DAG adapter for the existing Schouten/signed-momentum closure kernel."""
from time import monotonic
from ..rewrite.context_closure import close, replay as replay_local
from ..dataio.cut_structure import Builder

SCHEMA = 'context-closure-dag-v2'


def execute(source, *, seconds, maximum_steps=128, maximum_candidates=65536):
    started = monotonic()
    current = source
    events = []
    status = 'censored'
    reason = 'time_slice'
    while monotonic() - started < seconds:
        groups = current.local_groups(maximum_terms=64)
        covered = {row[0] for row in groups}
        unvisited = [i for i, node in enumerate(current.nodes)
                     if node['type'] == 'add' and i not in covered]
        changed = False
        complete = not unvisited
        for node, local, _, _ in groups:
            remaining = seconds - (monotonic() - started)
            if remaining <= 0:
                complete = False
                break
            end, proof = close(local, current.constraints, seconds=remaining,
                               maximum_steps=maximum_steps, maximum_candidates=maximum_candidates)
            replay_local(local, current.constraints, proof)
            complete &= proof['status'] == 'completed'
            candidate = current.replace_sparse(node, end)
            if candidate.stats()['expanded_structure_nodes'] < current.stats()['expanded_structure_nodes']:
                events.append(dict(source=current.digest, endpoint=candidate.digest,
                                   node=node, proof=proof))
                current = candidate
                changed = True
                break
        if not changed:
            status = 'completed' if complete else 'censored'
            reason = 'finite_admissible_add_scan' if complete else 'incomplete_local_scan'
            break
    certificate = dict(schema=SCHEMA, source=source.digest, endpoint=current.digest,
                       events=events, status=status, reason=reason,
                       coverage_incomplete=status != 'completed',
                       intermediate_guards=sorted({g for e in events for g in e['proof']['domain']}))
    replay(source, certificate)
    return current, certificate


def replay(source, certificate):
    if certificate['schema'] != SCHEMA or certificate['source'] != source.digest:
        raise ValueError('generic closure source binding')
    current = source
    guards = set()
    for event in certificate['events']:
        if event['source'] != current.digest:
            raise ValueError('generic closure chain source')
        local = current.sparse(event['node'], maximum_terms=64, maximum_products=1000000)
        endpoint = replay_local(local, current.constraints, event['proof'])
        guards.update(event['proof']['domain'])
        current = current.replace_sparse(event['node'], endpoint)
        if current.digest != event['endpoint']:
            raise ValueError('generic closure chain endpoint')
    if current.digest != certificate['endpoint'] or sorted(guards) != certificate['intermediate_guards']:
        raise ValueError('generic closure endpoint/domain binding')
    return current


def guard_dag(source, certificate):
    """Represent every retained intermediate nonzero guard without simplifying it away.

    Caller verifies the certificate before accepting this domain carrier.
    """
    if certificate.get('schema') != SCHEMA:
        return None
    b = Builder()
    guards = []
    for guard in certificate['intermediate_guards']:
        kind, left, right = guard.split(':')
        i, j = int(left), int(right)
        if kind not in ('a', 's') or not 1 <= i < j <= len(source.constraints.labels):
            raise ValueError('closure guard encoding')
        node = b.intern(dict(type='bracket', kind=kind,
                            labels=[source.constraints.labels[i-1], source.constraints.labels[j-1]]))
        guards.append(b.power(node, -1))
    return b.export(source, b.intern(dict(type='add', children=guards)) if guards else b.zero)
