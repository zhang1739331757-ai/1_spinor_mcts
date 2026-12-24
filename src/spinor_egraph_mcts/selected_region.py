"""Untrusted regional proposal derived only from the last selected rule.

The native worker independently replays the complete trace and binds this
parent/path/local triple to its own before_final and candidate states.
"""
from dataclasses import replace as change
from .context import digest
from .expressions import decode_dag,at,replace
from .contextual_codec import encode_bound_dag
from .moves import EclassMove
from .rules import apply


def selected_rule_region(branch,chosen,template,*,selection='selected-rule-v1'):
    if selection not in ('selected-rule-v1','nearest-additive-ancestor-v1'):
        raise ValueError('unknown explicit regional context selection')
    if not branch.actions or chosen!=branch.current:
        raise ValueError('contextual regional tools require the selected current endpoint')
    last=branch.actions[-1]
    if isinstance(last,EclassMove):before,_=decode_dag(last.basis_dag);primitive=last.primitive
    else:before=branch.representations[-2];primitive=last
    local=at(before,primitive.path)
    action=change(primitive,path=(),source_sha256=digest(local))
    endpoint=apply(local,branch.context,action)
    if replace(before,primitive.path,endpoint)!=chosen:
        raise ValueError('selected contextual region does not reassemble')
    path=primitive.path
    if selection=='nearest-additive-ancestor-v1':
        for depth in reversed(range(len(primitive.path))):
            if at(before,primitive.path[:depth])[0]=='add':
                path=primitive.path[:depth];break
        endpoint=at(chosen,path)
    descriptor=dict(parent=encode_bound_dag(before,branch.context,template),path=path,
                    candidate=encode_bound_dag(endpoint,branch.context,template))
    if selection!='selected-rule-v1':
        descriptor.update(schema='spinor-egraph-bound-region-v2',selection=selection,
                          selected_action_path=primitive.path)
    return descriptor
