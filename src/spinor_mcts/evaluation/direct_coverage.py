"""Atomic diagnostic checkpoints for interrupted direct scans, never proof admission."""
from pathlib import Path
from ..core.tool_task_v2 import sealed,digest
from ..dataio.cut_dag import CutDAG
from ..dataio.factor_trace import atomic_json


class CoverageJournal:
    def __init__(self,output,sequence,run_id,source,current,context,schedule):
        self.output=Path(output);self.directory=self.output/'coverage'/f'scan-{sequence:06d}'
        self.directory.mkdir(parents=True,exist_ok=False)
        self.state=dict(schema='direct-scan-coverage-v1',run_id=run_id,source=source,
            scan=sequence,context=context,active_root=current,active_catalog=None,
            schedule={k:v for k,v in schedule.items() if k not in ('on_accept','publish_resume')},
            phase='preparing_catalog',status='in_progress',pending=None,catalogs=[],calls=[],accepted_chain=[],
            plateau_admitted=False,resumable=False,
            scope='diagnostic progress; Owner reconciliation and independent proofs required')
        self.save()

    def save(self):
        record=sealed(self.state)
        atomic_json(self.directory/'progress.json',record)
        # A pointer may lag its checkpoint after interruption. Consumers inspect
        # the named progress file; neither file authorizes continuation.
        atomic_json(self.output/'coverage.json',dict(schema='direct-scan-coverage-pointer-v1',
            run_id=self.state['run_id'],scan=self.state['scan'],
            artifact=str((self.directory/'progress.json').relative_to(self.output)),sha256=record['sha256']))

    def preparing(self):
        self.state['phase']='preparing_catalog';self.save()

    def catalog(self,catalog):
        if catalog['root']!=self.state['active_root']:raise ValueError('coverage catalog root')
        name=f"catalog-{len(self.state['catalogs']):06d}.json"
        record=sealed(dict(schema='direct-scan-catalog-checkpoint-v1',run_id=self.state['run_id'],context=self.state['context'],catalog=catalog))
        atomic_json(self.directory/name,record)
        entry=dict(root=catalog['root'],artifact=str((self.directory/name).relative_to(self.output)),
            sha256=record['sha256'],coverage=catalog['coverage'],enumeration_complete=catalog['enumeration_complete'],
            stop_reason=catalog['stop_reason'],next_offset=catalog['next_offset'])
        self.state['catalogs'].append(entry);self.state['active_catalog']=entry
        self.state['phase']='catalog_ready';self.save()

    def starting(self,request,phase,*,continuation=False):
        if request['region']['anchor']!=self.state['active_root']:raise ValueError('coverage request root')
        self.state.update(phase=phase,pending=dict(input=request['region']['anchor'],region=request['region'],
            tool_spec=request['tool_spec'],continuation=continuation,attempt=len(self.state['calls'])))
        self.save()

    def result(self,result):
        pending=self.state['pending']
        if pending is None:raise ValueError('coverage result without attempt')
        row=dict(input=pending['input'],region=pending['region']['id'],tool=pending['tool_spec']['sha256'],
            tool_spec=pending['tool_spec'],
            continuation=pending['continuation'],status=result['status'],accepted=result['accepted'],
            artifact=result.get('artifact'),wall_ns=result.get('wall_ns'))
        self.state['calls'].append(row)
        if result['accepted']:
            endpoint=CutDAG(result['endpoint']).digest
            self.state['accepted_chain'].append(dict(input=pending['input'],endpoint=endpoint,
                artifact=result.get('artifact'),proof=digest(result['proof']) if result.get('proof') else None))
            self.state.update(active_root=endpoint,active_catalog=None,phase='accepted_requires_rescan')
        else:self.state['phase']='tool_returned'
        self.state['pending']=None;self.save()

    def finish(self,status):
        self.state.update(status=status,phase='terminal');self.save()
