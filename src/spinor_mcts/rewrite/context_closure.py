"""Bounded deterministic forward Schouten/signed-momentum descent.

No target, inverse witness, model, filesystem or historical result is read.
Completion means a full last scan found no strictly better canonical rank.
"""
from time import monotonic
from .constrained import actions, apply, RelationAction
from .rank import complexity_rank
from .atomic_signed import decode_native, guards
from .closure_delta import DeltaRank

VERSION = 'signed-schouten-closure-v1'


def close(source, constraints, *, seconds=1., maximum_steps=128,
          maximum_candidates=65536, check=lambda:None):
    if seconds<=0 or maximum_steps<1 or maximum_candidates<1:
        raise ValueError('positive closure limits required')
    started=monotonic();current=source;path=[];domain=set(guards(source));tested=0
    status='censored';reason='step_capacity'
    for _ in range(maximum_steps):
        check();best=None;rank=complexity_rank(current);complete=True
        scorer=DeltaRank(current,constraints)
        for action in actions(current,constraints):
            check()
            if monotonic()-started>=seconds or tested>=maximum_candidates:
                complete=False;reason='time_slice' if monotonic()-started>=seconds else 'candidate_capacity';break
            tested+=1;child_rank=scorer.rank(action)
            if child_rank<rank:
                best=action;rank=child_rank
        if best is not None:
            action=best;current=apply(current,action,constraints)
            # The accepted full expression must match the delta score exactly.
            if complexity_rank(current)!=rank:raise ValueError('exact closure rank delta drift')
            path.append(action.record);domain.update(guards(current))
            if not isinstance(action,RelationAction):
                domain.add(f'{action.anchor.kind}:{min(action.params)}:{max(action.params)}')
        if not complete:break
        if best is None:
            status='completed';reason='fixed_point';break
    proof=dict(schema=VERSION,source=source.digest_hex,endpoint=current.digest_hex,
               constraints=constraints.digest,actions=path,domain=sorted(domain),status=status,reason=reason,
               tested_actions=tested,elapsed_seconds=monotonic()-started)
    return current,proof


def replay(source,constraints,proof):
    if (proof['schema'],proof['source'],proof['constraints'])!=(VERSION,source.digest_hex,constraints.digest):
        raise ValueError('closure proof binding')
    current=source;domain=set(guards(source))
    for record in proof['actions']:
        action=decode_native(record);current=apply(current,action,constraints);domain.update(guards(current))
        if not isinstance(action,RelationAction):domain.add(f'{action.anchor.kind}:{min(action.params)}:{max(action.params)}')
    if current.digest_hex!=proof['endpoint'] or sorted(domain)!=proof['domain']:
        raise ValueError('closure endpoint/domain mismatch')
    return current
