"""Fresh source-bound replay of the delivered whole-expression parent chain."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import uuid
from ..dataio.cut_dag import CutDAG
from ..dataio.cut_structure import normalize
from ..dataio.factor_trace import TraceStore,atomic_json


def denominator_audit(source,endpoint):
    """Conservative syntactic guard comparison, not a nonvanishing proof.

    Even if endpoint guards are a subset, a proof may have divided by another
    bracket on an intermediate step. Pointwise extension needs its own proof.
    """
    def guards(dag):
        active=set();stack=[dag.root]
        while stack:
            index=stack.pop()
            if index in active:continue
            active.add(index);node=dag.nodes[index]
            stack.extend(node.get('children',[]))
            if node['type']=='power':stack.append(node['base'])
        hashes={};result={}
        for index,node in enumerate(dag.nodes):
            if index not in active:continue
            record=dict(node)
            if 'children' in record:record['children']=[hashes[c] for c in record['children']]
            if 'base' in record:record['base']=hashes[record['base']]
            hashes[index]=sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if node['type']=='power' and node['exponent']<0:
                result.setdefault(hashes[node['base']],[]).append(node['base'])
        return result
    left,right=guards(source),guards(endpoint)
    return dict(schema='factor-endpoint-denominator-audit-v1',source=source.digest,endpoint=endpoint.digest,
        source_bases=left,endpoint_bases=right,new_syntactic_bases=sorted(set(right)-set(left)),
        comparison='Exact subtree fingerprints; algebraically equivalent guards may be listed separately.',
        intermediate_guards_discharged=False,pointwise_extension_certified=False)


def replay_region(current,proof):
    from ..dataio.cut_structure import fragment,splice
    local=fragment(current,proof['node']);inner=proof['inner']
    if inner.get('schema') in ('controlled-algebra-v1','controlled-algebra-v2'):
        from .controlled_structure import replay_algebra
        endpoint=replay_algebra(local,inner)
    elif inner.get('schema')=='signed-closure-dag-v1':
        from .loop_signed_closure import replay
        endpoint=replay(local,inner)
    elif inner.get('kind')=='factor-dominance-noop-v1':
        from .factor_dominance import verify as verify_exclusion
        endpoint=verify_exclusion(local,local,inner)
    elif inner.get('kind')=='factor-ring':
        from ..replay.controlled_algebra import verify_local
        endpoint=CutDAG(inner['endpoint'])
        if verify_local(local,endpoint)!=inner['certificate']:raise ValueError('regional factor proof')
    elif inner.get('kind')=='factor-budget-noop-v1':
        if inner['source']!=local.digest or inner['endpoint']!=local.digest:raise ValueError('regional bounded no-op binding')
        endpoint=local
    else:raise ValueError('unsupported regional proof')
    result=normalize(splice(current,proof['node'],endpoint))
    if result.digest!=proof['endpoint']:raise ValueError('regional splice binding')
    return result


def verify(directory):
    directory=Path(directory);start=time.monotonic();store=TraceStore(directory/'trace')
    summary=json.loads((directory/'summary.json').read_text());source=CutDAG.load(directory/'source.json')
    if source.digest!=summary['source']:raise ValueError('solver source binding')
    current=normalize(source)
    if current.digest!=summary['prepared']:raise ValueError('preprocessing replay mismatch')
    scope='source domain';proofs=[];generic_chart_domain_restricted=False
    for index,key in enumerate(summary['parent_chain']):
        event=store.get(key);r=event['receipt'];endpoint=CutDAG(store.get(r['endpoint']))
        if r['source']!=current.digest or event['source']['dag']!=store.put(current.record):raise ValueError('stale parent chain')
        if not event['admissible']:raise ValueError('rejected transition on parent chain')
        proof=store.get(r['proof']) if r['proof'] else None
        if proof is None:
            checked=current
        elif proof.get('schema') in ('controlled-algebra-v1','controlled-algebra-v2'):
            from .controlled_structure import replay_algebra
            checked=replay_algebra(current,proof)
        elif proof.get('schema')=='signed-closure-dag-v1':
            from .loop_signed_closure import replay
            checked=replay(current,proof)
        elif proof.get('kind')=='factor-dominance-noop-v1':
            from .factor_dominance import verify as verify_exclusion
            checked=verify_exclusion(current,current,proof)
        elif proof.get('kind')=='factor-ring':
            from ..replay.controlled_algebra import verify_local
            checked=CutDAG(proof['endpoint'])
            if verify_local(current,checked)!=proof['certificate']:raise ValueError('ring proof differs')
        elif proof.get('kind')=='factor-budget-noop-v1':
            if proof['source']!=current.digest or proof['endpoint']!=current.digest:raise ValueError('bounded no-op binding')
            checked=current
        elif proof.get('kind')=='atomic-factor-v1':
            from ..rewrite.constrained import apply
            from ..dataio.constrained_records import decode_action
            local=current.sparse(proof['node'],maximum_terms=32)
            for action in proof['actions']:local=apply(local,decode_action(action),current.constraints)
            checked=normalize(current.replace_sparse(proof['node'],local))
            if proof.get('recombine') is not None:
                from ..dataio.cut_algebra import factor_ring
                from ..replay.controlled_algebra import verify_local
                combined=normalize(factor_ring(checked))
                if verify_local(checked,combined)!=proof['recombine']:raise ValueError('atomic outer cancellation proof')
                checked=combined
        elif proof.get('kind')=='regroup-factor-v1':
            checked,_=current.regroup_add(proof['parent'],proof['positions'])
        elif proof.get('kind')=='region-option-v1':checked=replay_region(current,proof)
        elif proof.get('kind') in ('minor-chart-affine-v1','tree-chart-v1','generic-chart-v1','generic-affine-zero-v1'):
            if proof.get('kind') in ('generic-chart-v1','generic-affine-zero-v1'):
                generic_chart_domain_restricted=True
            if proof.get('generic_only') or proof.get('kind') in ('generic-chart-v1','generic-affine-zero-v1'):
                from .generic_chart import execute_chart
            else:
                from .factor_chart import execute_chart
            parameters=() if proof.get('kind') in ('generic-chart-v1','generic-affine-zero-v1') else tuple(proof.get('parameters',()))
            checked,recomputed=execute_chart(current,directory/'fresh_replay'/uuid.uuid4().hex/str(index),parameters=parameters)
            scope='rational identity on the common source/endpoint domain; new endpoint poles remain guarded'
            if proof['kind']=='minor-chart-affine-v1':
                from .factor_domain import certify
                domain=certify(source)
                atomic_json(directory/'source_domain_certificate.json',domain)
                scope='rational identity on the common source/endpoint domain; new endpoint poles remain guarded' if domain['source_domain_irreducible'] else 'certified nonempty chart; global extension unresolved'
        elif proof.get('kind')=='tree-chart-noop':checked=current
        else:raise ValueError('unsupported exact proof type')
        if checked.digest!=endpoint.digest or endpoint.digest!=CutDAG(store.get(event['child']['dag'])).digest:raise ValueError('proof endpoint differs')
        current=endpoint;proofs.append(dict(receipt=key,endpoint=current.digest,method=r['method']))
    if store.put(current.record)!=summary['endpoint']:raise ValueError('final endpoint binding')
    from ..dataio.factor_provenance import implementation_pin
    domain_audit=denominator_audit(source,current)
    if (proofs or domain_audit['new_syntactic_bases']) and scope=='source domain':
        scope='rational identity under the recorded relations and denominator guards; pointwise extension is not certified'
    if generic_chart_domain_restricted:
        # A later rewrite cannot remove a domain restriction introduced by an
        # earlier generic chart. No global rank-stratum extension was proved.
        scope='rational identity on the certified chart intersected with the common source/endpoint denominator domain; global extension is not certified'
    result=dict(schema='factor-fresh-replay-v3',exact_replay=True,source=source.digest,endpoint=current.digest,
        implementation=implementation_pin(),
        stats=current.stats(),proofs=proofs,scope=scope,denominator_audit=domain_audit,seconds=time.monotonic()-start,
        generic_chart_domain_restricted=generic_chart_domain_restricted,
        chart_domain_extension_certified=False if generic_chart_domain_restricted else None,
        pointwise_endpoint_evaluation_on_all_source_points_proven=not proofs and not domain_audit['new_syntactic_bases'])
    atomic_json(directory/'replay.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.run)))
if __name__=='__main__':main()
