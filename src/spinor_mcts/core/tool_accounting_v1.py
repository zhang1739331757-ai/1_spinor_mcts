"""Pure receipt reducers for P2 consumption; no timers, processes or search loop."""
from .tool_task_v2 import BUDGET, RESOURCES, require, uint, sealed, verify, sha

ADDITIVE = ('wall_ns', 'exact_work', 'candidates')


def new_ledger(run_id, owner, binding, limits):
    require(run_id and owner and sha(binding), 'ledger identity')
    require(set(limits) == set(RESOURCES) and all(uint(v) for v in limits.values()), 'ledger limits')
    return sealed(dict(schema=BUDGET, run_id=run_id, owner=owner, binding=binding,
                       limits=dict(limits), used={k: 0 for k in RESOURCES}, events=[],
                       exhausted=False, sequence=0))


def charge(ledger, event, *, owner):
    """wall_ns is the parent's nonoverlapping active interval, never child time."""
    verify(ledger, BUDGET)
    require(owner == ledger['owner'] and event['owner'] == owner, 'unique parent owner')
    require(event['run_id'] == ledger['run_id'] and event['binding'] == ledger['binding'], 'charge binding')
    require(sha(event['id']) and set(event['usage']) == set(RESOURCES), 'charge fields')
    require(all(uint(v) for v in event['usage'].values()), 'negative/unknown charge')
    previous = next((e for e in ledger['events'] if e['id'] == event['id']), None)
    if previous is not None:
        require(previous == event, 'conflicting duplicate charge')
        return ledger
    require(event['sequence'] == ledger['sequence']+1, 'charge sequence')
    body = {k: v for k, v in ledger.items() if k != 'sha256'}
    body['used'] = {k: ledger['used'][k]+event['usage'][k] if k in ADDITIVE
                    else max(ledger['used'][k], event['usage'][k]) for k in RESOURCES}
    body['events'] = ledger['events']+[event]
    body['sequence'] = event['sequence']
    body['exhausted'] = any(body['used'][k] >= ledger['limits'][k] if k in ADDITIVE
                            else body['used'][k] > ledger['limits'][k] for k in RESOURCES)
    return sealed(body)


def resume_checkpoint(ledger, rng_state, pending, model, source):
    verify(ledger, BUDGET)
    require(sha(model) and sha(source), 'resume model/source')
    return sealed(dict(schema='tool-resume-contract-v1', ledger=ledger, rng=rng_state,
                       pending=pending, model=model, source=source))


def restore(checkpoint, *, trusted_checkpoint, run_id, binding, model, source):
    verify(checkpoint, 'tool-resume-contract-v1', trusted_checkpoint)
    verify(checkpoint['ledger'], BUDGET)
    require((checkpoint['ledger']['run_id'], checkpoint['ledger']['binding'], checkpoint['model'], checkpoint['source'])
            == (run_id, binding, model, source), 'resume identity/version')
    def tuples(item):
        return tuple(tuples(v) for v in item) if isinstance(item, (list, tuple)) else item
    import random
    rng = tuples(checkpoint['rng'])
    try:
        random.Random().setstate(rng)
    except (TypeError, ValueError) as error:
        raise ValueError('invalid RNG state') from error
    return dict(checkpoint, rng=rng)


def statistics(events):
    """One selection event may move pending->bootstrap->observed, never sum both."""
    counts = dict(N_selected=len(events), N_backed=0, N_observed=0, N_bootstrap=0,
                  N_unknown=0, N_pending=0, W=0.)
    require(len({e['id'] for e in events}) == len(events), 'duplicate selection')
    for event in events:
        kind = event['kind']
        require(kind in ('observed', 'bootstrap', 'unknown', 'pending'), 'return source')
        counts['N_'+kind] += 1
        if kind in ('observed', 'bootstrap'):
            from math import isfinite
            g = event['value']
            require(isinstance(g, (float, int)) and isfinite(g) and 0 <= g <= 1, 'backed value')
            if kind == 'bootstrap':
                require(sha(event.get('admission')), 'new value admission')
            counts['N_backed'] += 1
            counts['W'] += g
        else:
            require(event['value'] is None, 'unknown is not zero')
    return counts


def settle(events, event):
    require(event['kind'] != 'pending', 'settlement')
    existing = next((e for e in events if e['id'] == event['id']), None)
    require(existing is not None, 'unselected event')
    if existing == event:
        return events
    require(existing['kind'] in ('pending', 'bootstrap') and
            (existing['kind'] != 'bootstrap' or event['kind'] == 'observed'), 'already finalized')
    result = [event if e['id'] == event['id'] else e for e in events]
    statistics(result)
    return result
