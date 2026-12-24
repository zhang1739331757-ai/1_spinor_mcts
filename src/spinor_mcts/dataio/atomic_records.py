"""Bounded canonical records and explicit teacher-free projection."""
import json
import os
from pathlib import Path
from ..core.atomic_context import canonical, digest, AtomicContextStateV1, AtomicContextTaskV1, TASK

MAX_BYTES=128*1024*1024

def read_json(path):
    p=Path(path)
    if p.stat().st_size>MAX_BYTES: raise ValueError('record allocation bound')
    return json.loads(p.read_bytes())

def atomic_json(path, record):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    raw=canonical(record)
    if len(raw)>MAX_BYTES:raise ValueError('record allocation bound')
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def state_from_record(r):
    if r['schema']!='atomic-context-state-v1' or r['task']['id']!=TASK:raise ValueError('state/task contract')
    t=r['task'];task=AtomicContextTaskV1(t['root_C'],t['horizon'],t['gamma'])
    s=AtomicContextStateV1(*(canonical(r[k]) for k in ('local','whole','anchor')),r['region'],
        canonical(r['constraints']),tuple(r['domain']),task,canonical(r['best_whole']),r['best_C'],
        r['remaining_H'],r['remaining_work'],canonical(r['context']),r['bridge_steps'],tuple(r['history']),
        r['model_version'],r['behavior_version'])
    from .physical_atomic_contract import validate_state
    validate_state(s)
    if s.record()!=r:raise ValueError('noncanonical or unknown state fields')
    return s

SOLVER_FIELDS={'schema','state','source','budget'}
FORBIDDEN={'teacher','teacher_only','inverse_trace','endpoint','target','positive_actions','witness','reachable_C_threshold'}
def solver_projection(record):
    result={k:record[k] for k in SOLVER_FIELDS if k in record}
    def check(x):
        if isinstance(x,dict):
            if FORBIDDEN.intersection(x):raise ValueError('teacher field in solver input')
            for v in x.values():check(v)
        elif isinstance(x,list):
            for v in x:check(v)
    check(result)
    if result.get('schema')!='atomic-solver-input-v1':raise ValueError('solver schema')
    state_from_record(result['state'])
    return result


class AttemptHeartbeat:
    """Crash receipts charge active time, never the offline gap before resume."""
    def __init__(self,path,interval=.25):
        import threading,time
        self.path=Path(path);self.interval=interval;self.started=time.monotonic()
        self.stop_event=threading.Event();self.error=None
        def beat():
            while not self.stop_event.is_set():
                try:self.flush()
                except Exception as error:self.error=error;return
                self.stop_event.wait(self.interval)
        self.flush();self.thread=threading.Thread(target=beat,daemon=True);self.thread.start()
    def flush(self):
        import time
        atomic_json(self.path,dict(schema='atomic-attempt-heartbeat-v2',elapsed_seconds=time.monotonic()-self.started,
            unresolved_tail_bound=self.interval))
    def close(self):
        self.stop_event.set();self.thread.join();self.flush()
        if self.error:raise self.error


def recover_stage(state):
    """Return committed next state or charge a bounded interrupted attempt once."""
    inflight=state.get('inflight')
    if not inflight:return state
    receipt=Path(inflight['receipt'])
    if receipt.exists():
        saved=read_json(receipt)
        if saved['source_pin']!=state['source_pin']:raise ValueError('stage source changed')
        return saved['state']
    heartbeat=Path(inflight['heartbeat'])
    record=read_json(heartbeat) if heartbeat.exists() else dict(elapsed_seconds=0.,unresolved_tail_bound=.25)
    charge=record['elapsed_seconds']+record['unresolved_tail_bound']
    state['spent_seconds']+=charge
    state['interrupted_attempts'].append(dict(**inflight,charged_seconds=charge,charge_kind='active-time-upper-bound'))
    state['inflight']=None
    return state


def bind_cycle_assets(state):
    import hashlib
    paths=[]
    if state.get('config',{}).get('checkpoint'):paths.append(Path(state['config']['checkpoint']))
    for key in ('champion','frozen_champion','candidate'):
        if state.get(key):
            path=Path(state[key]);paths.append(path)
            if path.exists():paths.append(path.parent/read_json(path)['checkpoint'])
    for key in ('corpus','next_corpus','dev_corpus'):
        if state.get(key):
            directory=Path(state[key]);manifest=directory/'manifest.json'
            if manifest.exists():
                paths.append(manifest)
                for entry in read_json(manifest)['entries']:
                    if entry['split']=='sealed':continue
                    paths.extend(directory/entry[k] for k in ('solver','teacher'))
    if state.get('training_rows'):paths.append(Path(state['training_rows']))
    return {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths)) if p.exists()}


def verify_cycle_assets(state):
    import hashlib
    for path,expected in state.get('asset_bindings',{}).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('resume artifact changed: '+path)


def validate_observed_value(row):
    import math
    if not row.get('value_mask'):return False
    state=state_from_record(row['state']);v=row.get('value')
    if (row.get('target_source')!='observed-mcts-execution' or row.get('completed') is not True or
        row.get('trajectory_status') not in ('horizon','empty_domain','work_budget') or
        not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1-state.q+1e-12):
        raise ValueError('invalid observed value label')
    if row.get('behavior_version')!=state.behavior_version:raise ValueError('label behavior mismatch')
    if not row.get('family_id') or not row.get('trajectory_id'):raise ValueError('label provenance missing')
    return True
