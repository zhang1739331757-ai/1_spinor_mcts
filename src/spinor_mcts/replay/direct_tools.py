"""Independent acceptance of source-bound direct-tool candidates."""
from pathlib import Path
from ..dataio.cut_dag import CutDAG
from ..dataio.cut_structure import normalize
from ..core.tool_task_v2 import digest


def verify_local_result(source,endpoint,proof,output,check=lambda:None,kernels=None,metric_context=None):
    check();kind=proof.get('kind');schema=proof.get('schema')
    if proof.get('source') not in (None,source.digest):raise ValueError('proof source')
    if kind=='factor-dominance-noop-v1':
        from ..evaluation.factor_dominance import verify as verify_exclusion
        checked=verify_exclusion(source,endpoint,proof,check,expected_metric_context=metric_context,material=kernels.get('factor_material') if kernels else None)
    elif kind=='factor-ring':
        from .controlled_algebra import verify_local
        checked=CutDAG(proof['endpoint'])
        if 'menu' in proof:
            from .factor_menu import verify as verify_menu
            checked=verify_menu(source,endpoint,proof,check)
        elif verify_local(source,checked)!=proof['certificate']:raise ValueError('factor proof differs')
    elif schema=='signed-closure-dag-v1':
        checked=kernels['closure_replay'](source,proof)
    elif schema=='context-closure-dag-v2':
        checked=kernels['generic_closure_replay'](source,proof)
    elif kind=='tree-chart-v1':
        checked=kernels['tree_replay'](source,proof)
    elif kind=='dual-chart-v1':
        involution,restore=kernels['duality']
        mapped,exchange=involution(source)
        if exchange!=proof['exchange']:raise ValueError('duality proof differs')
        verify_local_result(mapped,restore(endpoint),proof['inner'],Path(output)/'dual',check,kernels)
        checked=endpoint
    elif kind in ('generic-chart-v1','generic-affine-zero-v1','generic-affine-partial-v1'):
        # Fresh coordinate computation; no worker boolean is trusted.
        execute_chart=kernels['chart_replay']
        if kind=='generic-affine-partial-v1':
            from ..dataio.tool_partition import coefficients,reassemble
            parts,_=coefficients(source)
            for name in proof['coefficients']:
                k=int(name)
                if k not in range(1,6):raise ValueError('invalid coefficient removal')
                candidate,p=execute_chart(parts[k],Path(output)/('coefficient-'+name))
                n=normalize(candidate)
                if n.nodes[n.root]!=dict(type='rational',numerator='0',denominator='1'):raise ValueError('coefficient not zero')
                parts[k]=candidate
            if proof.get('representation')=='source-affine-projection-v1':
                from ..dataio.tool_partition import zero_coefficient_projection
                from ..replay.cut_structure import verify_affine
                checked=zero_coefficient_projection(source,map(int,proof['coefficients']))
                verify_affine(checked,parts)
            else:checked=reassemble(source,parts)
        else:checked,_=execute_chart(source,Path(output)/'fresh')
    elif kind in ('factor-budget-noop-v1','tree-chart-noop'):
        checked=source
    else:raise ValueError('unsupported direct proof')
    if checked.record!=endpoint.record and normalize(checked).digest!=normalize(endpoint).digest:raise ValueError('independent endpoint mismatch')
    check()
    return dict(schema='direct-independent-replay-v1',source=source.digest,endpoint=endpoint.digest,proof=digest(proof))


def common_domain(source,endpoint,output,check=lambda:None,kernels=None,extra_sources=(),exact_identity_point=False):
    """One exact witness for the joint guards, never a sampled equality test."""
    from ..dataio.cut_structure import Builder,fragment
    # Extract guards BEFORE any normalization. A zero numerator must not erase
    # a denominator exclusion, including guards from previously accepted roots.
    b=Builder();guards=[];seen=set()
    for dag in (source,endpoint,*extra_sources):
        if dag.constraints!=source.constraints:raise ValueError('domain constraints differ')
        reachable=set();todo=[dag.root]
        while todo:
            check();i=todo.pop()
            if i in reachable:continue
            reachable.add(i);node=dag.nodes[i]
            todo.extend(node.get('children',[node['base']] if node['type']=='power' else []))
            if node['type']=='power' and node['exponent']<0:
                base=fragment(dag,node['base'])
                if base.digest in seen:continue
                seen.add(base.digest)
                value=b.import_dag(base)[base.root]
                guards.append(b.power(value,-1))
    joint=b.export(source,b.intern(dict(type='add',children=guards)) if guards else b.zero)
    # Keep the exact pre-normalization body referenced by chart guard nodes.
    # This is a nonzero-domain carrier, not a requirement that its sum be NZ.
    import hashlib
    from ..dataio.factor_trace import atomic_json
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    path=output/'joint-guards-original.json';atomic_json(path,joint.record)
    publication=dict(schema='direct-joint-guard-source-v1',file=path.name,
        file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),dag_sha256=joint.digest,
        ordered_input_digests=[d.digest for d in (source,endpoint,*extra_sources)],
        extraction='all reachable inverse bases before normalization; separate inverses; exact fragment deduplication')
    if exact_identity_point:
        # The local identity has already been independently replayed. For a
        # free-ring factor proof this also checked that new denominator factors
        # are included in the original domain. Check the complete raw joint
        # guards and ALL rows; the point proves nonemptiness, never equality.
        from .momentum_point import find
        witness=find(joint,check)
        if witness is not None:
            return dict(kind='joint-exact-rational-momentum-point-domain',guard_source=publication,
                witness=witness,pointwise_extension=False,identity_test=False)
    rows=source.record['relations']
    if not rows:
        from .controlled_algebra import nonzero_domain_witness
        nonzero_domain_witness(joint)
        return dict(kind='free-spinor-open-domain',scope='rational identity on source and endpoint nonzero guards',guard_source=publication)
    if len(rows)==1 and all(x in (-1,1) for x in rows[0]):
        from .physical_domain import SpinorChart
        chart=SpinorChart(source.record['labels'],rows,gauge=False)
        result=chart.guards([joint],check)
        return dict(kind='joint-exact-chart-domain',chart=chart.record,guards=result,pointwise_extension=False,guard_source=publication)
    command=kernels['chart_command'];audit=kernels['map_audit']
    from ..dataio.factor_trace import atomic_json
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    # Parameter-dependent denominators are not supported by this map audit.
    # Affine source coefficients have parameter-free denominators.
    if any(n['type']=='parameter' for n in joint.nodes):
        from ..dataio.tool_partition import coefficients
        parts,_=coefficients(joint)
        b=Builder();ids=[b.import_dag(d)[d.root] for d in parts.values()]
        joint=b.export(joint,b.intern(dict(type='add',children=ids)))
    path=output/'domain-source.json';mapping=output/'map.json';atomic_json(path,joint.record)
    command('spinor_mcts.evaluation.loop_minor_map',['--source',path,'--output',mapping],output/'map.log')
    result=audit(path,mapping)
    if not result['nonempty_domain_witness_verified']:raise ValueError('empty or unproved domain')
    return dict(kind='joint-minor-domain',audit=result,pointwise_extension=False,guard_source=publication)


def verify(source,region,local_endpoint,proof,output,*,carrier=None,check=lambda:None,kernels=None,domain_sources=(),tool=None):
    from ..dataio.bridge_regions import extract_region,merge_region
    denominator_audit=kernels['denominator_audit']
    local=extract_region(source,region)
    replay=verify_local_result(local,local_endpoint,proof,Path(output)/'replay',check,kernels,metric_context=dict(source=source.record,region=region))
    # Independently replayed factor/closure identities with literal unchanged
    # output leave the complete parent bytes unchanged. Keep every intermediate
    # guard below; an exact point proves only that their joint domain is nonempty.
    # Neither the worker's completion flag nor point sampling proves equality.
    noop_profile=(proof.get('kind')=='factor-dominance-noop-v1' or
        proof.get('schema') in ('signed-closure-dag-v1','context-closure-dag-v2'))
    exact_local_noop=noop_profile and local_endpoint.record==local.record
    if exact_local_noop:
        from ..dataio.factor_context import occurrence_context
        if occurrence_context(source,region['occurrence'],carrier)!=region['context']:
            raise ValueError('stale no-op enclosing context')
    endpoint=source if exact_local_noop else normalize(merge_region(source,region,local_endpoint,carrier=carrier))
    from ..dataio.physical_carrier import domain_guards
    carrier_guards,carrier_domain=domain_guards(source,carrier)
    closure_guards=kernels['closure_guards'](source,proof)
    all_domains=(*domain_sources,*((carrier_guards,) if carrier_guards is not None else ()),
                 *((closure_guards,) if closure_guards is not None else ()))
    from ..dataio.structural_syntax import same_commutative_syntax
    exact_identity_point=(proof.get('kind')=='factor-ring' or exact_local_noop or proof.get('kind')=='factor-dominance-noop-v1' and
        same_commutative_syntax(normalize(source),normalize(endpoint),check))
    domain=common_domain(source,endpoint,Path(output)/'domain',check,kernels,all_domains,exact_identity_point=exact_identity_point)
    return endpoint,dict(schema='direct-acceptance-v2',source=source.digest,endpoint=endpoint.digest,tool=tool,
        region=region['id'],replay=replay,domain=domain,carrier_domain=carrier_domain,tool_proof=proof,
        intermediate_domain_source=closure_guards.record if closure_guards is not None else None,
        retained_domain_sources=[d.digest for d in (source,*domain_sources)],
        tool_domain='intersection with all chart pivots and gauges in tool_proof; no boundary extension',denominators=denominator_audit(source,endpoint),
        merge='checked occurrence and current root; exact congruence',pointwise_extension=False)
