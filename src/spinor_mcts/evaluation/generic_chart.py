"""Bounded, source-only chart/candidate construction; no named-cut dispatch.

All files reused here must have been produced inside the current fresh run.
Nonzero parameter coefficients are restored and retained, never discarded.
"""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from ..dataio.cut_dag import CutDAG
from ..dataio.cut_structure import normalize, Builder
from ..dataio.factor_trace import atomic_json


VERSION = 'source-derived-chart-v35-preloaded-isolated-chart-v14'


class GenericCapacity(RuntimeError):
    pass


def _command(module, args, output, env=None):
    with Path(output).open('ab') as stream, Path(str(output)+'.stderr').open('ab') as errors:
        argv=[sys.executable, '-m', module, *map(str, args)]
        from .direct_process import current_lease
        lease=current_lease()
        if module=='spinor_mcts.evaluation.loop_minor_map' and lease is not None:
            from .inline_map import compile_owned_map
            compile_owned_map(args,lease,stream)
            return
        if module=='spinor_mcts.evaluation.loop_factor_refine' and lease is not None:
            from .inline_refinement import compile_owned_refinement
            compile_owned_refinement(args,lease,stream)
            return
        if lease is None:
            result=subprocess.run(argv,stdout=stream,stderr=errors,env=env)
            returncode=result.returncode
        else:
            policy='exec-v1'
            if module=='spinor_mcts.evaluation.loop_minor_factored':
                from .preloaded_chart import available,POLICY
                if available():policy=POLICY
            event=lease.run_child(argv,seconds=max(.001,lease.remaining-.05),launch_policy=policy,
                                  stdout=stream,stderr=errors,env=env,
                                  binding=dict(kind='direct-native-command-v1',module=module))
            returncode=event['returncode']
    if returncode:
        tail = Path(output).read_text()[-6000:]+Path(str(output)+'.stderr').read_text()[-6000:]
        if any(q in tail for q in ('factored polynomial capacity:', "RuntimeError: polynomial capacity")):
            raise GenericCapacity('exact chart polynomial capacity; see ' + str(output))
        raise subprocess.CalledProcessError(returncode, argv)


def chart_environment():
    from .direct_process import current_parameters
    parameters=current_parameters()
    depth=parameters.get("coordinate_depth",2)
    if type(depth) is not int or depth not in (2,3):raise ValueError("coordinate depth")
    storage=("chunks-v1" if parameters.get("execution_policy")=="measured-chunks-v1" else os.environ.get("SPINOR_GENERIC_FRONTIER_STORAGE","legacy"))
    env = os.environ.copy()
    maximum=int(parameters.get('maximum_terms',env.get('SPINOR_GENERIC_CHART_MAX_TERMS','2000000')))
    if maximum not in (2000000,8000000,16000000):
        raise ValueError('unsupported generic chart capacity')
    # Remove historical capture/selection switches; all decisions are local.
    for key in list(env):
        if key.startswith('SPINOR_CHART_'):
            del env[key]
    env.update(SPINOR_CHART_COORDINATE_DEPTH=str(depth), SPINOR_CHART_FRONTIER_STORAGE=storage, SPINOR_CHART_MAX_TERMS=str(maximum), SPINOR_CHART_SUM_ORDER='overlap',
               SPINOR_CHART_FACTOR_THRESHOLD='20000', SPINOR_CHART_EAGER_CANCEL='1')
    return env


def _tree(source, parameters):
    from ..core.ir import KinematicContext, SparseExpression
    from ..search.experimental.spinor_chart import normalize_spinor_chart, verify_chart_certificate, ChartLimits, ChartSpec
    row = source.constraints.relations[0]
    local = source.sparse(source.root, maximum_terms=4096, maximum_products=2000000)
    tree = SparseExpression(local.terms, context=KinematicContext(len(row), total_momentum_zero=True))
    limits = ChartLimits(max_wall_seconds=300, max_operations=80000000, max_pair_products=20000000)
    chart = ChartSpec(tuple(parameters[:2]), tuple(parameters[2:])) if parameters else None
    result = normalize_spinor_chart(tree, limits=limits, chart=chart)
    if not result.verified:
        return source, dict(kind='tree-chart-noop', status=result.status, reason=result.reason)
    checked = verify_chart_certificate(result.certificate, limits=limits)
    endpoint = normalize(source.replace_sparse(source.root, SparseExpression(result.candidate.terms, context=source.context)))
    return endpoint, dict(kind='tree-chart-v1', source=source.digest, endpoint=endpoint.digest,
                          certificate=result.certificate, checked=checked, parameters=list(parameters), generic_only=True)


def _native(path, result_path, mapping, directory, env, map_source):
    result = json.loads(result_path.read_text())
    source = CutDAG.load(path)
    if result['source_sha256'] != sha256(path.read_bytes()).hexdigest() or result['certificate_sha256'] != sha256(mapping.read_bytes()).hexdigest():
        raise ValueError('chart result binding')
    if result['exact_coordinate_zero']:
        b = Builder()
        return b.export(source, b.rat(0)), dict(kind='exact-coordinate-zero', result_sha256=sha256(result_path.read_bytes()).hexdigest())
    # Deferred coordinate factorization must finish BEFORE native restoration.
    # Otherwise a large reducible numerator is mistaken for one inverse factor.
    from .factor_chart_common import refine_bound_result
    source_refined=directory/'source.refined.json'
    refine_bound_result(result_path,source_refined)
    result=json.loads(source_refined.read_text())
    native = directory / 'native'
    if not native.exists():
        # Fast algebraic bracket factor recognition, applicable to any angle-only
        # factorization. Failure falls back to a full homogeneous inverse map.
        try:
            if 'rational_polynomial' not in result:
                raise ValueError('expanded angle polynomial unavailable')
            from .loop_minor_angle_lift import lift
            lift(path, source_refined, native)
        except (ValueError, AssertionError, KeyError) as error:
            import traceback
            frames=traceback.extract_tb(error.__traceback__)
            atomic_json(directory/'angle-lift-fallback.json',dict(error=type(error).__name__,reason=str(error),frames=[dict(file=Path(f.filename).name,line=f.lineno,code=f.line) for f in frames]))
            if native.exists():
                raise ValueError('incomplete native candidate directory')
            from .generic_native import restore
            restore(path, source_refined, mapping, native)
    candidate = CutDAG.load(native / 'endpoint.json')
    check = native / 'forward.json'
    if not check.exists():
        args = ['--source', native / 'endpoint.json', '--certificate', mapping, '--map-source', map_source,
                '--output', check, '--angle-gauge', '--square-gauge', '--angle-gauge-indices',
                *[q['index'] for q in result['gauge']]]
        _command('spinor_mcts.evaluation.loop_minor_factored', args, native / 'forward.log', env)
    refine_bound_result(check, native / 'forward.refined.json')
    from .loop_chart_compare import compare
    comparison = compare([directory / 'source.refined.json', native / 'forward.refined.json'])
    if not comparison['equal_canonical_factored_rational_functions']:
        raise ValueError('automatic candidate failed exact forward equality')
    from .loop_minor_certificate_audit import audit
    atomic_json(native/'forward.map_audit.json',audit(native/'endpoint.json',mapping,check))
    return candidate, dict(kind='source-derived-native', candidate=candidate.digest, comparison=comparison,
                           source_result_sha256=sha256(result_path.read_bytes()).hexdigest(),
                           candidate_result_sha256=sha256(check.read_bytes()).hexdigest())


def coefficient_schedule(parts,order):
    if order not in ('source','structure-ascending'):raise ValueError('coefficient order')
    indices=[k for k in parts if k]
    return indices if order=='source' else sorted(indices,key=lambda k:(parts[k].stats()['expanded_structure_nodes'],k))


def _execute_chart(source, output, parameters=(),coefficient_order='source'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if coefficient_order not in ('source','structure-ascending'):raise ValueError('coefficient order')
    parameter_names = sorted({q['name'] for q in source.nodes if q['type'] == 'parameter'})
    rows = source.constraints.relations
    if not parameter_names and len(rows) == 1 and len(set(rows[0])) == 1 and rows[0][0] and len(rows[0]) == 5:
        from ..dataio.cut_dag import ExpansionLimit
        try:return _tree(source, parameters)
        except ExpansionLimit:
            # A factored sum denominator belongs to the general DAG chart.
            # The sparse specialization cannot declare the whole method done.
            pass
    if parameters:
        raise ValueError('multi-relation generic chart does not accept five-point pivots')
    if not rows:
        return source, dict(kind='tree-chart-noop', status='unsupported', reason='no declared momentum constraints')
    if not parameter_names:
        from ..replay.physical_domain import homogeneity
        from ..core.physical_cut import PhysicsError
        try:homogeneity(source)
        except PhysicsError:
            return source,dict(kind='tree-chart-noop',status='unsupported',generic_only=True,
                reason='mixed homogeneous sectors require separate grouping or an ungauged proof')
    from ..runtime.blind_contract import require
    from ..core.tool_task_v2 import digest
    binding=dict(schema='chart-run-binding-v1',run_id=require()['run_id'],source=source.digest,
                 version=VERSION,parameters=list(parameters),configuration=chart_environment()['SPINOR_CHART_MAX_TERMS'],frontier_storage=chart_environment()['SPINOR_CHART_FRONTIER_STORAGE'],coefficient_order=coefficient_order,coordinate_depth=chart_environment()['SPINOR_CHART_COORDINATE_DEPTH'])
    binding_path=output/'binding.json'
    verified_continuation=binding_path.exists()
    if binding_path.exists():
        if json.loads(binding_path.read_text())!=binding:raise ValueError('foreign chart continuation')
        manifest=output/'committed-files.json'
        if manifest.exists():
            entries=json.loads(manifest.read_text())
            actual={str(p.relative_to(output)) for p in output.rglob('*') if p.is_file() and p.name not in ('committed-files.json','progress.json')}
            if actual!=set(entries):raise ValueError('unsealed extra chart files')
            for name,h in entries.items():
                q=output/name
                if q.is_symlink() or sha256(q.read_bytes()).hexdigest()!=h:raise ValueError('chart checkpoint changed')
        else:raise ValueError('unsealed chart continuation')
    else:
        if any(output.iterdir()):raise ValueError('unbound chart artifacts')
        atomic_json(binding_path,binding)
    if parameter_names:
        from ..replay.cut_structure import verify_affine
        # Only a sealed same-run affine decomposition can avoid repeating its
        # preparation. Independent endpoint replay still starts from the source.
        indices = [int(name[3:-1]) for name in parameter_names]
        if verified_continuation:
            b=Builder();zero=b.export(source,b.zero)
            all_parts={k:CutDAG.load(output/f'coefficient-{k}.source.json') if k in (0,*indices) else zero for k in range(6)}
        else:
            all_parts = source.affine_coefficients()
            verify_affine(source, all_parts)
        parts = {k: all_parts[k] for k in [0, *indices]}
    else:
        parts = {0: source}
    # The gauged multi-relation backend requires every additive sector to
    # have a consistent multigrading. Arbitrary grouped algebra need not.
    # Reject applicability before launching the worker, never erase sectors
    # or let an assertion turn an ordinary tool query into a pipeline error.
    from ..replay.physical_domain import homogeneity
    from ..core.physical_cut import PhysicsError
    for part in parts.values():
        try:homogeneity(part)
        except PhysicsError:
            return source,dict(kind='tree-chart-noop',status='unsupported',generic_only=True,
                reason='mixed homogeneous sectors require separate grouping or an ungauged proof')
    from ..dataio.tool_partition import blocks,coupled_blocks
    if not verified_continuation:atomic_json(output/'partitions.json',{str(k):blocks(part) for k,part in parts.items()})
    for k, part in parts.items():
        path = output / f'coefficient-{k}.source.json'
        if path.exists() and CutDAG.load(path).digest != part.digest:
            raise ValueError('stale fresh-run coefficient')
        if not path.exists():atomic_json(path, part.record)
    mapping = output / 'map.json'
    c0 = output / 'coefficient-0.source.json'
    if not mapping.exists():
        _command('spinor_mcts.evaluation.loop_minor_map', ['--source', c0, '--output', mapping], output / 'map.log')
    cert = json.loads(mapping.read_text())
    if len(cert['free_columns']) < 2:
        return source, dict(kind='tree-chart-noop', status='unsupported', reason='fewer than two independent square spinors')
    physical = [i for i in range(1, len(source.record['labels']) + 1) if i not in source.record['references']]
    if len(physical) < 3:
        return source, dict(kind='tree-chart-noop', status='unsupported', reason='fewer than three angle anchors')
    anchors = physical[-3:]
    env = chart_environment()
    workers=int(os.environ.get('SPINOR_GENERIC_CHART_WORKERS','1'))
    if workers not in (1,2,3):raise ValueError('unsupported generic chart worker count')
    candidates, receipts = {}, {}
    def compute(k):
        directory = output / f'coefficient-{k}'
        directory.mkdir(exist_ok=True)
        path = directory / 'execution.source.json'
        partition_path=directory/'execution.partition.json'
        if not path.exists():
            grouped,partition=coupled_blocks(parts[k])
            atomic_json(path,grouped.record)
            atomic_json(partition_path,partition)
        elif not partition_path.exists() or json.loads(partition_path.read_text())['endpoint']!=CutDAG.load(path).digest:
            raise ValueError('execution partition binding')
        # Compilation is a complete source-derived transaction even before
        # the first arithmetic frontier. A timeout must not discard it.
        manifest=output/'committed-files.json'
        files=json.loads(manifest.read_text()) if manifest.exists() else {}
        names=['binding.json','partitions.json','map.json',*[f'coefficient-{j}.source.json' for j in parts],
               str(path.relative_to(output)),str(partition_path.relative_to(output))]
        files.update({name:sha256((output/name).read_bytes()).hexdigest() for name in names})
        atomic_json(manifest,files)
        result_path = directory / 'chart.json'
        if not result_path.exists():
            checkpoint=directory/'frontier.json'
            try:
                _command('spinor_mcts.evaluation.loop_minor_factored',
                         ['--source', path, '--certificate', mapping, '--map-source', c0, '--output', result_path,
                          '--angle-gauge', '--square-gauge', '--angle-gauge-indices', *anchors,
                          '--checkpoint',checkpoint,'--checkpoint-binding',digest(binding)], directory / 'chart.log', env)
            finally:
                # subprocess.run has joined its child before this executes. Only
                # atomic frontier and previously sealed files are resumable;
                # a half-written chart/native output is never admitted.
                if checkpoint.exists():
                    # The child atomically publishes this file. Seal its bytes
                    # here; the arithmetic loader checks the internal digest,
                    # source/config binding and structure before using values.
                    # Re-decoding a large frontier during timeout cleanup would
                    # spend uninterruptible Python work after the slice expired.
                    manifest=output/'committed-files.json'
                    files=json.loads(manifest.read_text()) if manifest.exists() else {}
                    for name,h in files.items():
                        if not name.endswith('/frontier.json') and (output/name).exists() and sha256((output/name).read_bytes()).hexdigest()!=h:
                            raise ValueError('committed coefficient modified')
                    names=['binding.json','partitions.json','map.json',*[f'coefficient-{j}.source.json' for j in parts],str(path.relative_to(output)),str(partition_path.relative_to(output)),str(checkpoint.relative_to(output))]
                    names.extend(str(p.relative_to(output)) for p in directory.glob('factor-objects/*.json'))
                    files.update({name:sha256((output/name).read_bytes()).hexdigest() for name in names})
                    atomic_json(manifest,files)
        from .loop_minor_certificate_audit import audit
        atomic_json(directory / 'map_audit.json', audit(path, mapping, result_path))
        candidate,receipt = _native(path, result_path, mapping, directory, env, c0)
        return k,candidate,receipt
    def accept(result):
        k,candidate,receipt=result
        candidates[k],receipts[str(k)]=candidate,receipt
        if k and receipt['kind']=='exact-coordinate-zero':
            from ..dataio.tool_partition import zero_coefficient_projection
            removed=[j for j in candidates if j and receipts[str(j)]['kind']=='exact-coordinate-zero']
            committed=zero_coefficient_projection(source,removed)
            partial_proof=dict(kind='generic-affine-partial-v1',source=source.digest,endpoint=committed.digest,
                coefficients={str(j):receipts[str(j)] for j in candidates if j and receipts[str(j)]['kind']=='exact-coordinate-zero'},
                version=VERSION,mapping=cert,anchors=anchors,source_only=True,
                representation='source-affine-projection-v1',parameter_values_assigned=False,
                scope='exact coefficient elimination on certified common chart domain; unproved coefficients retained')
            atomic_json(output/'committed_endpoint.json',committed.record)
            atomic_json(output/'committed_proof.json',partial_proof)
        files={str(p.relative_to(output)):sha256(p.read_bytes()).hexdigest() for p in output.rglob('*')
               if p.is_file() and p.name not in ('committed-files.json','progress.json')}
        atomic_json(output/'committed-files.json',files)
        atomic_json(output / 'progress.json', dict(version=VERSION, coefficients_completed=list(receipts),
                    coefficients_total=len(parts), source_only=True, templates=False, anchors=anchors,
                    arithmetic_capacity=int(env['SPINOR_CHART_MAX_TERMS']),workers=workers))
    # Single worker: all children belong to the same parent slice and checkpoint transaction.
    if workers!=1:raise ValueError('resumable coefficient protocol requires one worker')
    for k in coefficient_schedule(parts,coefficient_order):
        if k:
            accept(compute(k))
            if receipts[str(k)]['kind']=='exact-coordinate-zero':
                # Return this source-bound exact transition immediately. Keeping
                # work on later coefficients here can consume the caller's
                # independent-proof reserve and discard otherwise valid progress.
                proof=json.loads((output/'committed_proof.json').read_text())
                proof.update(completion_status='censored',stop_reason='coefficient_committed_remaining_stages_pending')
                return CutDAG.load(output/'committed_endpoint.json'),proof
    if parameter_names and all(receipts[str(k)]['kind']=='exact-coordinate-zero' for k in parts if k):
        # Commit the already proved whole-expression improvement first. Native
        # restoration is a later generic chart option on this constant DAG;
        # its capacity/time failure must not discard parameter elimination.
        endpoint=normalize(parts[0])
        return endpoint,dict(kind='generic-affine-zero-v1',source=source.digest,endpoint=endpoint.digest,
            version=VERSION,source_only=True,templates=False,parameters=parameter_names,
            coefficients=receipts,mapping=cert,anchors=anchors,
            arithmetic_capacity=int(env['SPINOR_CHART_MAX_TERMS']),workers=workers,
            scope='affine reconstruction plus exact zero coefficients on the certified common chart domain')
    accept(compute(0))
    b = Builder()
    terms = []
    for k in sorted(candidates):
        candidate=candidates[k]
        value = b.import_dag(candidate)[candidate.root]
        if k:
            param = b.intern(dict(type='parameter', name=f'x1[{k}]'))
            value = b.mul([param, value])
        terms.append(value)
    endpoint = normalize(b.export(source, b.add(terms)))
    proof = dict(kind='generic-chart-v1', source=source.digest, endpoint=endpoint.digest,
                 version=VERSION, source_only=True, templates=False, parameters=parameter_names,
                 arithmetic_capacity=int(env['SPINOR_CHART_MAX_TERMS']),
                 workers=workers,
                 coefficients=receipts, mapping=cert, anchors=anchors,
                 scope='exact identity on the certified chart and common denominator domain; global extension not certified')
    return endpoint, proof


def execute_chart(source, output, parameters=(), *, direction="angle",coefficient_order="source"):
    from ..runtime.blind_contract import require,owned
    require();owned(output)
    from ..dataio.cut_dag import ExpansionLimit
    from ..rewrite.cut_ring import RingLimit
    from .generic_native import NativeCapacity
    try:
        if direction not in ('auto','angle','square'):raise ValueError('chart direction')
        from .loop_minor_square_lift import involution,restore
        if direction=='square':
            mapped,exchange=involution(source)
            candidate,proof=_execute_chart(mapped,Path(output)/'dual',parameters,coefficient_order=coefficient_order)
            endpoint=restore(candidate)
            return endpoint,dict(kind='dual-chart-v1',source=source.digest,endpoint=endpoint.digest,
                                 exchange=exchange,inner=proof)
        candidate,proof=_execute_chart(source,Path(output)/'angle',parameters,coefficient_order=coefficient_order)
        if direction=='auto' and candidate.stats()['expanded_structure_nodes']>=source.stats()['expanded_structure_nodes']:
            mapped,exchange=involution(source)
            other,inner=_execute_chart(mapped,Path(output)/'dual',parameters,coefficient_order=coefficient_order)
            other=restore(other)
            if other.stats()['expanded_structure_nodes']<candidate.stats()['expanded_structure_nodes']:
                return other,dict(kind='dual-chart-v1',source=source.digest,endpoint=other.digest,exchange=exchange,inner=inner)
        return candidate,proof
    except (GenericCapacity, ExpansionLimit, RingLimit, NativeCapacity) as error:
        partial=Path(output)/'angle'/'committed_endpoint.json'
        if partial.exists():
            proof=json.loads((partial.parent/'committed_proof.json').read_text())
            proof.update(completion_status='censored',stop_reason=str(error))
            return CutDAG.load(partial),proof
        return source, dict(kind='tree-chart-noop', status='censored', reason=str(error), generic_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-terms',type=int,choices=(2000000,8000000,16000000),default=2000000)
    p.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('candidate construction requires a new output directory')
    from ..dataio.factor_context import load_source
    os.environ['SPINOR_GENERIC_CHART_MAX_TERMS']=str(args.max_terms)
    os.environ['SPINOR_GENERIC_CHART_WORKERS']=str(args.workers)
    endpoint, proof = execute_chart(normalize(load_source(args.source)), args.output)
    atomic_json(args.output / 'endpoint.json', endpoint.record)
    atomic_json(args.output / 'proof.json', proof)
    print(json.dumps(dict(stats=endpoint.stats(), proof=proof['kind'])))


if __name__ == '__main__':
    main()
