"""Teacher-free, exact H2 physical context extension. No executable configuration."""
import json
from .cut_dag import CutDAG
from .cut_structure import fragment
from .factor_context import region_environment
from ..core.atomic_context import digest
SCHEMA = 'physical-atomic-h2-v1'

def extension(bundle):
    source=CutDAG(bundle['source_dag']);whole=CutDAG(bundle['whole_dag'])
    guards=bundle['physical_spec']['domain']['additional_guards']
    dags={source.digest:source.record,whole.digest:whole.record}
    for guard in guards:
        if guard.get('schema')!='native-nonzero-guard-v1':raise ValueError('unsupported original guard')
        dag=CutDAG(guard['dag']);dags[dag.digest]=dag.record
        from .cut_structure import Builder
        builder=Builder();node=builder.import_dag(dag)[dag.root]
        inverse=builder.export(dag,builder.power(node,-1));dags[inverse.digest]=inverse.record
    # Numeric nonempty witnesses and generation proofs stay on the verifier side.
    endpoint=bundle['domain']['endpoint_guards']
    refs=endpoint['guards']
    for ref in refs:
        if ref['dag'] not in dags or not 0<=ref['node']<len(dags[ref['dag']]['nodes']):
            raise ValueError('unresolved physical guard')
    body=dict(schema=SCHEMA,horizon=2,source_sha256=source.digest,source_dag=source.record,
        whole_sha256=whole.digest,region=bundle['region'],relations=bundle['relations'],
        boundary=bundle['boundary'],parent_context=bundle['parent_context'],
        external_denominators=bundle['external_denominators'],original_guards=guards,
        guard_dags=dags,guard_references=refs,certified_scope=bundle['domain']['certified_scope'],
        state_domain=bundle['domain']['state_domain'],plateau_verified=False,training_eligible=False)
    body['sha256']=digest(body)
    validate(body,whole)
    return body

def validate(ext,whole):
    body={k:v for k,v in ext.items() if k!='sha256'}
    if ext.get('schema')!=SCHEMA or ext.get('horizon')!=2 or ext.get('sha256')!=digest(body):
        raise ValueError('physical H2 extension binding')
    source=CutDAG(ext['source_dag'])
    if source.digest!=ext['source_sha256'] or whole.digest!=ext['whole_sha256']:
        raise ValueError('physical source/whole binding')
    if source.record['relations']!=ext['relations'] or whole.record['relations']!=ext['relations'] or source.record['labels']!=whole.record['labels']:
        raise ValueError('physical relation generators/order')
    if fragment(whole,ext['region']['node']).digest!=ext['region']['content_sha256']:
        raise ValueError('physical region binding')
    context=region_environment(whole,ext['region']['node'])
    if context!=ext['parent_context'] or context['external_denominators']!=ext['external_denominators']:
        raise ValueError('physical parent/denominator binding')
    for key,record in ext['guard_dags'].items():
        dag=CutDAG(record)
        if dag.digest!=key or dag.record['relations']!=ext['relations'] or dag.record['labels']!=whole.record['labels']:raise ValueError('physical guard DAG')
    for ref in ext['guard_references']:
        if ref['dag'] not in ext['guard_dags'] or not 0<=ref['node']<len(ext['guard_dags'][ref['dag']]['nodes']):raise ValueError('physical guard reference')
    for guard in ext['original_guards']:
        if guard['schema']!='native-nonzero-guard-v1' or CutDAG(guard['dag']).digest not in ext['guard_dags']:raise ValueError('original guard missing')
    return True

def validate_state(state):
    context=json.loads(state.context);ext=context.get('physical_atomic')
    if ext is None:return
    validate(ext,CutDAG(json.loads(state.anchor)))
    if state.task.horizon!=2 or state.region!=ext['region']['node']:raise ValueError('H2 state task/region')
    if context['boundary']!=ext['boundary'] or context['external_denominators']!=ext['external_denominators'] or context['parent_context']!=ext['parent_context']:raise ValueError('physical state context')
    from ..core.momentum_constraints import MomentumConstraints
    if json.loads(state.constraints)!=MomentumConstraints.from_record(CutDAG(json.loads(state.anchor)).constraints.record()).record():raise ValueError('physical state constraints')
    from .cut_structure import normalize
    if state.task.root_C!=normalize(CutDAG(json.loads(state.anchor))).stats()['expanded_structure_nodes']:raise ValueError('physical root complexity')
    marker='physical:'+ext['sha256']
    if marker not in state.domain:raise ValueError('physical domain missing')
