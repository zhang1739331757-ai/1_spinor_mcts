"""Isolated deterministic option worker; all accepted outputs have replay data."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time
from ..dataio.cut_dag import CutDAG
from ..dataio.cut_structure import normalize, fragment, splice, factor_view
from ..dataio.factor_trace import atomic_json


class FixedOptionExpired(BaseException):
    """A method slice ended before its endpoint and proof were both ready."""


@contextmanager
def fixed_deadline(seconds):
    def expired(*_):raise FixedOptionExpired()
    previous=signal.signal(signal.SIGALRM,expired)
    timer=signal.setitimer(signal.ITIMER_REAL,max(.001,seconds))
    started=time.monotonic()
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        if timer[0]:signal.setitimer(signal.ITIMER_REAL,max(.001,timer[0]-(time.monotonic()-started)),timer[1])


def option_status(proof):
    """An unfinished bounded chart is not a completed no-op or a value label."""
    if proof.get('completion_status')=='censored' or proof.get('coverage_incomplete'):return 'censored'
    if proof.get('kind')=='dual-chart-v1':return option_status(proof['inner'])
    if proof.get('kind')=='factor-budget-noop-v1':return 'censored'
    if proof.get('schema') in ('signed-closure-dag-v1','context-closure-dag-v2') and proof.get('status')=='censored':return 'censored'
    if proof.get('schema') in ('controlled-algebra-v1','controlled-algebra-v2'):
        if proof.get('status') in ('work_censored','wall_censored'):return 'censored'
    if proof.get('kind')=='tree-chart-noop':
        return 'censored' if proof['status']=='censored' else 'not_applicable'
    if proof.get('kind')=='region-option-v1':return option_status(proof['inner'])
    return 'completed'


def completion_status(proof):
    """New completion semantics; old worker status remains wire-compatible."""
    if proof.get('kind')=='dual-chart-v1':return completion_status(proof['inner'])
    if proof.get('kind')=='region-option-v1':return completion_status(proof['inner'])
    status=option_status(proof)
    return 'unsupported' if status=='not_applicable' else status


def run(source, method, output, seconds, region=-1,parameters=(),chart_direction="angle",execution_policy="legacy-v30",timing_costs=None,coefficient_order="source",factor_metric_context=False,factor_dominance_replay='worker',factor_material=None):
    if factor_dominance_replay not in ('worker','service') or (factor_dominance_replay=='service' and (method!='factor' or region>=0)):
        raise ValueError('closed factor replay owner and local service request required')
    from ..runtime.blind_contract import require,owned
    require();owned(output)
    started = time.monotonic(); output = Path(output); output.mkdir(parents=True,exist_ok=True)
    proof_started = None
    if region>=0:
        local=fragment(source,region);run(local,method,output/'local',seconds,parameters=parameters,chart_direction=chart_direction)
        endpoint=normalize(splice(source,region,CutDAG.load(output/'local'/'endpoint.json')))
        proof_started=time.monotonic();checked=endpoint
        proof=dict(kind='region-option-v1',source=source.digest,node=region,
                   inner=json.loads((output/'local'/'proof.json').read_text()),endpoint=endpoint.digest)
    elif method == 'algebra':
        from .controlled_structure import algebra, replay_algebra
        endpoint, proof = algebra(source, output, seconds=max(.01,seconds*.8))
        proof_started = time.monotonic()
        checked = replay_algebra(source,proof)
    elif method == 'factor':
        from .factor_menu import execute
        endpoint,proof=execute(source,seconds,metric_context=factor_metric_context,dominance_replay=factor_dominance_replay,material=factor_material)
        proof_started=time.monotonic()-proof.get('certificate_proof_seconds',0.);checked=endpoint
    elif method == 'closure':
        from .generic_closure import execute,replay
        endpoint,proof=execute(source,seconds=seconds*.8)
        proof_started=time.monotonic();checked=replay(source,proof)
    elif method == 'chart':
        from .generic_chart import execute_chart
        import os
        if execution_policy not in ('legacy-v30','measured-chunks-v1'):raise ValueError('execution policy')
        old_storage=os.environ.get('SPINOR_GENERIC_FRONTIER_STORAGE')
        from .direct_timing import measured_costs,chart_slice
        allowance=seconds*.7 if execution_policy=='legacy-v30' else chart_slice(seconds,timing_costs or measured_costs(output))
        try:
            os.environ['SPINOR_GENERIC_FRONTIER_STORAGE']='legacy' if execution_policy=='legacy-v30' else 'chunks-v1'
            with fixed_deadline(max(.001,allowance)):
                endpoint,proof = execute_chart(source,output,parameters=parameters,direction=chart_direction,coefficient_order=coefficient_order)
        except FixedOptionExpired:
            committed=output/'angle'/'committed_endpoint.json'
            if committed.exists():
                endpoint=CutDAG.load(committed);proof=json.loads((committed.parent/'committed_proof.json').read_text())
                proof.update(completion_status='censored',stop_reason='chart_slice')
            else:endpoint=source;proof=dict(kind='tree-chart-noop',status='censored',reason='chart_slice')
        finally:
            if old_storage is None:os.environ.pop('SPINOR_GENERIC_FRONTIER_STORAGE',None)
            else:os.environ['SPINOR_GENERIC_FRONTIER_STORAGE']=old_storage
        proof_started=time.monotonic();checked=endpoint
    else:
        raise ValueError('unknown deterministic option')
    if checked.digest != endpoint.digest:raise ValueError('worker replay differs')
    atomic_json(output/'endpoint.json',endpoint.record)
    atomic_json(output/'proof.json',proof)
    atomic_json(output/'result.json',dict(schema='factor-option-worker-v1',status=option_status(proof),
        completion_status=completion_status(proof),
        resumable=(output/'angle'/'committed-files.json').exists(),
        source=source.digest,endpoint=endpoint.digest,method=method,exact_replay=factor_dominance_replay!='service',
        factor_dominance_replay_owner=factor_dominance_replay,
        seconds=time.monotonic()-started,proof_seconds=time.monotonic()-proof_started,gnn_calls=0))


def main():
    from ..runtime.blind_launch import startup
    from ..runtime.blind_contract import require
    startup();require()
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--region',type=int,default=-1)
    p.add_argument('--parameters',default='[]');p.add_argument('--implementation');a=p.parse_args()
    if a.implementation:
        from ..dataio.factor_provenance import implementation_pin
        if a.implementation!=implementation_pin()['sha256']:raise ValueError('worker implementation changed during search')
    run(CutDAG.load(a.source),a.method,a.output,a.seconds,a.region,tuple(json.loads(a.parameters)))

if __name__=='__main__':main()
