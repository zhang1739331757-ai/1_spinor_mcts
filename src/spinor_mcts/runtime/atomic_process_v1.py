"""Identity-bound process recovery for an owner-approved same-run checkpoint.

This is a local supervisor primitive. P6 still owns durable latest-commit
selection and single-writer authorization across service replicas.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import time


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _identity(pid):
    try:
        raw=Path(f'/proc/{pid}/stat').read_text()
        fields=raw[raw.rfind(')')+2:].split()
        return dict(pid=pid,start_ticks=int(fields[19]),group=int(fields[2]),session=int(fields[3]),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except FileNotFoundError:
        return None


def publish_process(path,owner,process,*,started,allocated_seconds,binding):
    identity=_identity(process.pid)
    # A process that already exited may still have a zombie identity until wait.
    if identity is None:raise RuntimeError('process identity unavailable')
    record=dict(schema='atomic-supervised-process-v1',budget_id=owner.budget_id,
                identity=identity,started_monotonic=started,published_monotonic=time.monotonic(),
                allocated_seconds=allocated_seconds,owner_checkpoint=owner.checkpoint(),binding=binding)
    record['sha256']=_digest(record)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation prevents replacing a previous process handle.
    with path.open('x') as stream:
        json.dump(record,stream,sort_keys=True,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    return record['sha256']


def recover_process(owner,record,*,trusted_handle,binding):
    """Stop the identified old writer before charging its unreconciled interval.

    The caller must supply a trusted latest parent checkpoint and handle.
    Wall time overlaps the parent interval and is reconciled by maximum,
    rather than added. Native work in the lost tail remains unknown.
    """
    if not isinstance(record,dict) or len(json.dumps(record))>2**20:raise ValueError('process recovery capacity')
    body={k:v for k,v in record.items() if k!='sha256'}
    if record.get('schema')!='atomic-supervised-process-v1' or record.get('sha256')!=trusted_handle or _digest(body)!=trusted_handle:
        raise ValueError('process recovery binding')
    if record['budget_id']!=owner.budget_id or record['binding']!=binding:raise ValueError('process owner binding')
    for event in owner.child_events:
        if event.get('process_handle')==trusted_handle:return dict(event)
    if trusted_handle in owner.recovered_processes:raise ValueError('process already recovered')
    prior=record['owner_checkpoint']
    if prior.get('budget_id')!=owner.budget_id or owner.limit>prior['seconds'] or owner.work<prior['spent_work'] or owner.maximum_work>prior['maximum_work']:
        raise ValueError('process recovery resets parent budget')
    identity=record['identity'];now_identity=_identity(identity['pid'])
    current_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if current_boot!=identity['boot_id']:raise ValueError('process recovery boot changed; owner reconciliation required')
    if now_identity is not None and now_identity!=identity:raise ValueError('process PID identity changed')
    if identity['group']!=identity['pid'] or identity['session']!=identity['pid']:
        raise ValueError('process is not owned session leader')
    started=time.monotonic()
    if now_identity is not None:
        # Recovery does not wait for cooperative termination of a stale writer.
        try:os.killpg(identity['pid'],signal.SIGKILL)
        except ProcessLookupError:pass
        try:os.waitpid(identity['pid'],0)
        except ChildProcessError:pass
        # A non-child zombie is stopped and cannot continue writing.
        while True:
            active=_identity(identity['pid'])
            if active is None:break
            stat=Path(f"/proc/{identity['pid']}/stat").read_text()
            if stat[stat.rfind(')')+2:].split()[0]=='Z':break
            if time.monotonic()-started>1:raise RuntimeError('stale writer did not stop')
            time.sleep(.005)
    now=time.monotonic()
    recovered_elapsed=prior['spent']+max(0.,now-record['published_monotonic'])
    owner.previous+=max(0.,recovered_elapsed-owner.elapsed)
    owner.recovered_processes.append(trusted_handle)
    owner.unknown_costs_runtime.append(dict(process_handle=trusted_handle,exact_work=None,
                                           reason='uncommitted-process-tail',wall_accounting='reconciled-owner-interval'))
    event=dict(status='censored',reason='supervisor_restart_uncommitted_tail',returncode=None,
               seconds=now-record['started_monotonic'],allocated_seconds=record['allocated_seconds'],
               process_handle=trusted_handle,binding=binding,exact_work=None,memory_bytes=None,
               owner_end_seconds=owner.elapsed,wall_accounting='included-in-owner-interval; do-not-add',
               old_writer_stopped=True,timing_policy='supervisor-recovery-v1')
    event['within_allocation']=event['seconds']<=event['allocated_seconds']
    owner.child_events.append(event)
    return dict(event)
