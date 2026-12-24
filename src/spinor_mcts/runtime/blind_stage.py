"""Persistent stage budget owned by the formal supervisor, across run IDs."""
try:import fcntl
except ImportError:fcntl=None
import json
import os
import time
from pathlib import Path


def atomic_write(path, value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
    temporary.replace(path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


class StageBudget:
    def __init__(self,root,requested):
        self.root=Path(root);self.requested=float(requested);self.lock=None
    def __enter__(self):
        if fcntl is None:raise RuntimeError('POSIX fcntl file locking is required for StageBudget')
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'stage.lock').open('a')
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.path=self.root/'STAGE_BUDGET.json'
            self.record=json.loads(self.path.read_text()) if self.path.exists() else dict(schema='blind-stage-budget-v1',limit_seconds=3600,single_seconds=300,used_seconds=0.,attempts=[])
            if self.record.get('pending'):raise RuntimeError('unreconciled stage attempt: unknown tail cannot reset budget')
            if not 0<self.requested<=self.record['single_seconds']:raise ValueError('single controlled run exceeds stage limit')
            if self.record['used_seconds']+self.requested>self.record['limit_seconds']:raise TimeoutError('stage budget exhausted')
            self.started=time.monotonic();self.queue_seconds=0.
            self.record['pending']=dict(pid=os.getpid(),started_monotonic=self.started,requested_seconds=self.requested)
            atomic_write(self.path,self.record)
            return self
        except BaseException:
            self.lock.close();raise
    def record_queue(self,seconds):
        import math
        if not math.isfinite(seconds) or seconds<0:raise ValueError('invalid queue interval')
        self.queue_seconds+=seconds
        self.record['pending']['queue_seconds']=self.queue_seconds
        atomic_write(self.path,self.record)
    def __exit__(self,kind,value,tb):
        elapsed=time.monotonic()-self.started
        self.record['attempts'].append(dict(self.record.pop('pending'),elapsed_seconds=elapsed,charged_seconds=max(0.,elapsed-self.queue_seconds),queue_seconds=self.queue_seconds,status='error' if kind else 'returned',reason=None if kind is None else str(value),within_single_limit=elapsed<=self.record['single_seconds']))
        self.record['used_seconds']+=max(0.,elapsed-self.queue_seconds)
        self.record['queue_seconds_separate']=self.record.get('queue_seconds_separate',0.)+self.queue_seconds
        self.record['accounting']='known successful lease wait separate; prior legacy charges preserved; failures/retries and all work remain charged'
        try:atomic_write(self.path,self.record)
        finally:self.lock.close()
