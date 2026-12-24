"""Public parent-mediated P1 restart publication and one-use claim protocol.

The solver mailbox is untrusted. The private registry is outside its read
allowlist. Only the supervisor records writer termination and authorizes claims.
"""
import json
import time
from pathlib import Path
from .blind_contract import digest,require
from .blind_stage import atomic_write


def owner_binding():
    c=require()
    return dict(owner=c['binding'],parent_commit=c['attempt_id'],writer_id=Path(c['cgroup']).name)


def _call(operation,payload):
    c=require();mail=Path(c['output'])/'.s0/restart'
    if not c.get('restart_authority'):raise PermissionError('restart supervisor unavailable')
    request=dict(schema='blind-restart-request-v1',run_id=c['run_id'],attempt_id=c['attempt_id'],operation=operation,payload=payload)
    name=digest(request);path=mail/(name+'.request.json')
    if path.exists():raise ValueError('restart request already submitted')
    atomic_write(path,request);reply=Path(c['restart_response_root'])/(name+'.response.json')
    while time.monotonic()<c['deadline']:
        if reply.exists():
            r=json.loads(reply.read_text())
            if r['request_sha256']!=name:raise ValueError('restart acknowledgement identity')
            if r['status']!='accepted':raise PermissionError(r['reason'])
            return r['handle']
        time.sleep(.01)
    raise TimeoutError('restart publication/claim charged to owner deadline')


def publish(record):return _call('publish',dict(record=record))
def claim(record,actual_parent_budget):return _call('claim',dict(record=record,parent_budget=actual_parent_budget))


class RestartAuthority:
    def __init__(self,contract,registry):
        self.contract=contract;self.root=Path(registry)/'restart';self.root.mkdir(parents=True,exist_ok=True)
        self.mail=Path(contract['output'])/'.s0/restart';self.mail.mkdir(parents=True)
        self.responses=self.root/'responses'/contract['attempt_id']
        self.responses.mkdir(parents=True,exist_ok=False)
        self.contract['restart_response_root']=str(self.responses)
        self.seen=set();self.receipts=[]
        (self.root/'latest').mkdir(exist_ok=True)
    def _path(self,handle):
        if not isinstance(handle,str) or len(handle)!=64 or any(x not in '0123456789abcdef' for x in handle):raise ValueError('restart handle')
        return self.root/(handle+'.json')
    def publish(self,record):
        from ..core.tool_task_v2 import verify
        verify(record,'direct-tool-restart-v2',record['sha256'])
        c=self.contract;binding=dict(owner=c['binding'],parent_commit=c['attempt_id'],writer_id=Path(c['cgroup']).name)
        if record['run_id']!=c['run_id'] or record['implementation']!=c['implementation'] or record['owner_binding']!=binding:raise ValueError('restart source/run/writer binding')
        # Exact committed file set only; no path chosen by a worker may escape.
        base=Path(c['output']);files=record['files']
        if not files or len(files)>20000:raise ValueError('restart file capacity')
        from .blind_contract import file_hash
        for name,h in files.items():
            p=base/name
            if p.is_symlink() or not p.resolve().is_relative_to(base.resolve()) or file_hash(p)!=h:raise ValueError('restart checkpoint boundary/hash')
        handle=record['sha256'];path=self._path(handle)
        if path.exists():raise ValueError('restart commit already published')
        row=dict(schema='blind-restart-publication-v1',handle=handle,record=record,checkpoint_root=str(base),attempt_id=c['attempt_id'],run_id=c['run_id'],implementation=c['implementation'],writer_stopped=False,owner_consumed_seconds=None,claimed_by=None)
        row['request_key']=digest(dict(run_id=c['run_id'],implementation=c['implementation'],request={k:record['request'][k] for k in ('source','region','tool_spec','context')}))
        atomic_write(path,row)
        atomic_write(self.root/'latest'/row['request_key'],dict(handle=handle))
        return handle
    def claim(self,record,parent_budget):
        c=self.contract;handle=record['sha256'];path=self._path(handle);row=json.loads(path.read_text())
        if c['mode']!='continuation' or row['run_id']!=c['run_id'] or row['implementation']!=c['implementation']:raise ValueError('restart cold/foreign run')
        if handle not in c.get('restart_handles',[]) or row['record']!=record:raise ValueError('restart handle not trusted by parent')
        if row['claimed_by'] is not None:raise ValueError('restart already claimed')
        if json.loads((self.root/'latest'/row['request_key']).read_text())['handle']!=handle:raise ValueError('restart superseded commit')
        if not row['writer_stopped'] or row['owner_consumed_seconds'] is None:raise ValueError('old writer stop/cost not reconciled')
        if c['prior_consumed_seconds']<row['owner_consumed_seconds']:raise ValueError('restart cumulative owner cost reset')
        old=[record['parent_budget'],*record['parent_budget']['owner_chain']];new=[parent_budget,*parent_budget['owner_chain']]
        import math
        if len(new)>16 or any(type(row[k]) not in (int,float) or not math.isfinite(row[k]) or row[k]<0 for row in new for k in ('elapsed_seconds','limit_seconds')):raise ValueError('restart malformed budget')
        if len(old)!=len(new):raise ValueError('restart budget chain reset')
        for prior,actual in zip(old,new):
            if actual['elapsed_seconds']<prior['elapsed_seconds'] or actual['limit_seconds']>prior['limit_seconds']:raise ValueError('restart budget reset')
            for key in ('exact_work','maximum_work'):
                if prior[key] is not None and (actual[key] is None or (actual[key]<prior[key] if key=='exact_work' else actual[key]>prior[key])):raise ValueError('restart work reset')
        row['claimed_by']=c['attempt_id'];atomic_write(path,row)
        return handle
    def poll(self):
        for p in sorted(self.mail.glob('*.request.json')):
            if p.name in self.seen:continue
            self.seen.add(p.name);request=None;answer=dict(status='rejected',handle=None,reason=None,request_sha256=None)
            try:
                if p.is_symlink() or p.stat().st_size>16*1024*1024:raise ValueError('restart mailbox boundary/capacity')
                request=json.loads(p.read_text());answer['request_sha256']=digest(request)
                if p.name!=answer['request_sha256']+'.request.json' or request['run_id']!=self.contract['run_id'] or request['attempt_id']!=self.contract['attempt_id']:raise ValueError('restart request identity')
                payload=request['payload']
                if request['operation']=='publish':handle=self.publish(payload['record'])
                elif request['operation']=='claim':handle=self.claim(payload['record'],payload['parent_budget'])
                else:raise ValueError('restart operation')
                answer.update(status='accepted',handle=handle)
            except Exception as e:answer['reason']=type(e).__name__+': '+str(e)
            self.receipts.append(answer);atomic_write(self.responses/p.name.replace('.request.','.response.'),answer)
    def stopped(self,consumed_seconds,*,verified):
        # Called only after the parent has stopped the entire systemd scope.
        handles=[]
        for p in sorted(self.root.glob('*.json')):
            row=json.loads(p.read_text())
            if row['attempt_id']!=self.contract['attempt_id']:continue
            row.update(writer_stopped=bool(verified),owner_consumed_seconds=consumed_seconds if verified else None)
            atomic_write(p,row);handles.append(row['handle'])
        return handles
