"""Owner-mediated same-run tool transfer; never a cold-run proof cache."""
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
from ..core.tool_task_v2 import digest,sealed,RESOURCES,verify as verify_seal
from ..dataio.cut_dag import CutDAG
from ..dataio.factor_context import occurrence_context
from ..runtime.blind_contract import require


def _file(root,name):
    part=PurePosixPath(name)
    if not name or part.is_absolute() or '..' in part.parts or str(part)!=name:raise ValueError('restart path')
    path=root/name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():raise ValueError('restart file boundary')
    return path


def checkpoint_files(folder):
    """Hash exactly the committed set; unsealed logs/output are never inputs."""
    files={}
    for direction in ('angle','dual'):
        base=folder/'worker'/direction;manifest=base/'committed-files.json'
        if not manifest.exists():continue
        raw=_file(base,'committed-files.json').read_bytes();entries=json.loads(raw)
        if not isinstance(entries,dict) or len(entries)>10000:raise ValueError('restart file capacity')
        for name,h in entries.items():
            if hashlib.sha256(_file(base,name).read_bytes()).hexdigest()!=h:raise ValueError('checkpoint file changed')
            files[str((base/name).relative_to(folder))]=h
        files[str(manifest.relative_to(folder))]=hashlib.sha256(raw).hexdigest()
    return files


def _budget(budget):
    # P2 leases expose their owner but intentionally do not copy its work
    # counters. Preserve every level so a lease cannot hide a parent reset.
    chain=[];seen=set();current=budget
    while current is not None:
        if id(current) in seen or len(chain)>=16:raise ValueError('restart budget owner chain')
        seen.add(id(current));chain.append(current);current=getattr(current,'owner',None)
    rows=[]
    for current in chain:
        current.check()
        row=dict(limit_seconds=current.limit,elapsed_seconds=current.elapsed,
                 exact_work=getattr(current,'work',None),maximum_work=getattr(current,'maximum_work',None))
        if any(type(row[k]) not in (int,float) or not math.isfinite(row[k]) or row[k]<0 for k in ('limit_seconds','elapsed_seconds')):raise ValueError('restart budget')
        if any(row[k] is not None and (type(row[k]) is not int or row[k]<0) for k in ('exact_work','maximum_work')):raise ValueError('restart work budget')
        rows.append(row)
    return dict(rows[0],owner_chain=rows[1:])


def _check_budget(prior,actual):
    old=[prior,*prior['owner_chain']];new=[actual,*actual['owner_chain']]
    if len(old)!=len(new):raise ValueError('restart budget owner chain differs')
    for before,after in zip(old,new):
        if after['limit_seconds']>before['limit_seconds'] or after['elapsed_seconds']<before['elapsed_seconds']:raise ValueError('restart resets parent budget')
        for key,compare in [('exact_work',lambda a,b:a<b),('maximum_work',lambda a,b:a>b)]:
            if before[key] is not None and (after[key] is None or compare(after[key],before[key])):raise ValueError('restart resets work budget')


def export_resume(service,token,budget,*,owner_binding,publish):
    """Publish a complete handle; revoke the local token only after Owner ack.

    publish must durably register the latest commit and return its digest.
    An acknowledgement failure leaves the old token available; restoration
    still requires the Owner to prove that the old writer has stopped.
    """
    contract=require()
    if contract['run_id']!=service.run_id or token.get('run_id')!=service.run_id:raise ValueError('restart run')
    if token.get('token') not in service._tokens:raise ValueError('unissued restart token')
    folder,request,parent=service._tokens[token['token']]
    if parent is not budget:raise ValueError('restart parent identity')
    if not isinstance(owner_binding,dict) or set(owner_binding)!={'owner','parent_commit','writer_id'} or not all(isinstance(v,str) and v for v in owner_binding.values()):raise ValueError('restart owner binding')
    snapshot=checkpoint_files(folder)
    if snapshot!=request.get('_sealed_checkpoint'):raise ValueError('checkpoint seal changed since issuance')
    checkpoint_root=Path(contract['output']) if contract.get('restart_authority') else service.output
    files={str((folder/name).relative_to(checkpoint_root)):h for name,h in snapshot.items()}
    if not files:raise ValueError('no sealed restart checkpoint')
    spent=request.get('_spent_wall_ns')
    if type(spent) is not int or spent<0 or token.get('spent_wall_ns')!=spent:raise ValueError('restart child cost')
    lifetime=service._request_leases.get(token['token'])
    if lifetime is not None:
        lifetime.check()
        spent=max(spent,int(lifetime.elapsed*1e9))
        if spent>=request['tool_spec']['limits']['wall_ns']:raise ValueError('restart tool budget exhausted')
        request=dict(request,_spent_wall_ns=spent)
    context=json.loads(service._contexts[request['context']])
    record=sealed(dict(schema='direct-tool-restart-v2',run_id=service.run_id,implementation=contract['implementation'],
        owner_binding=owner_binding,checkpoint_artifact=str(folder.relative_to(checkpoint_root)),files=files,
        request=request,context=context,domain_sources=[d.record for d in service.domain_sources],
        request_lease=lifetime.checkpoint() if lifetime is not None else None,parent_budget=_budget(budget),cost={k:spent if k=='wall_ns' else None for k in RESOURCES},resource_admitted=False))
    record=json.loads(json.dumps(record,allow_nan=False))
    if lifetime is not None:
        from .factor_worker import fixed_deadline
        with fixed_deadline(max(.001,lifetime.remaining-.01)):
            acknowledgement=publish(json.loads(json.dumps(record)))
        lifetime.check()
    else:acknowledgement=publish(json.loads(json.dumps(record)))
    if acknowledgement!=record['sha256']:raise ValueError('restart publication not acknowledged')
    service._tokens.pop(token['token'])
    service._request_leases.pop(token['token'],None)
    return record


def restore_resume(service,record,budget,*,trusted_handle,checkpoint_root,owner_binding,claim):
    """Restore only after an independent Owner claim of a stopped writer.

    claim(record, actual_parent_budget) must atomically consume the latest
    one-use commit, verify writer termination and reconcile any unknown tail.
    It returns the trusted handle digest on success. It is not a payload flag.
    The P6 supervisor must authorize reads of checkpoint_root for this run.
    """
    record=json.loads(json.dumps(record,allow_nan=False))
    contract=require()
    if contract.get('mode')!='continuation':raise ValueError('restart requires owner continuation mode')
    verify_seal(record,'direct-tool-restart-v2',trusted_handle)
    if record['run_id']!=service.run_id or contract['run_id']!=service.run_id:raise ValueError('restart run')
    if record['implementation']!=contract['implementation'] or record['owner_binding']!=owner_binding:raise ValueError('restart implementation/owner')
    request=record['request'];source=CutDAG(request['source'])
    if request['run_id']!=service.run_id or request['context']!=digest(record['context']):raise ValueError('restart request/context')
    if occurrence_context(source,request['region']['occurrence'],record['context'])!=request['region']['context']:raise ValueError('restart region context')
    from ..dataio.bridge_regions import extract_region
    extract_region(source,request['region'])
    from ..core.tool_task_v2 import ToolSpec
    spec=request['tool_spec']
    if ToolSpec(**{k:v for k,v in spec.items() if k not in ('schema','sha256')}).record()!=spec:raise ValueError('restart tool binding')
    from .direct_tools import VERSION
    if spec['version']!=VERSION:raise ValueError('restart tool implementation version')
    spent=request['_spent_wall_ns']
    if type(spent) is not int or not 0<=spent<spec['limits']['wall_ns'] or record['cost']['wall_ns']!=spent:raise ValueError('restart child budget')
    domains=tuple(CutDAG(d) for d in record['domain_sources'])
    if any(d.constraints!=source.constraints for d in domains):raise ValueError('restart domain context')
    root=Path(checkpoint_root);artifact=record['checkpoint_artifact']
    # Validate the complete sealed file set before handing it to normal resume.
    if not record['files'] or len(record['files'])>20000:raise ValueError('restart files')
    for name,h in record['files'].items():
        if not name.startswith(artifact+'/worker/'):raise ValueError('restart artifact membership')
        if hashlib.sha256(_file(root,name).read_bytes()).hexdigest()!=h:raise ValueError('restart file hash')
    snapshot=checkpoint_files(root/artifact)
    if snapshot!=request.get('_sealed_checkpoint') or {str(PurePosixPath(artifact)/k):v for k,v in snapshot.items()}!=record['files']:
        raise ValueError('restart complete file set differs')
    prior=record['parent_budget'];actual=_budget(budget)
    _check_budget(prior,actual)
    used=getattr(service,'_restored_handles',set())
    if trusted_handle in used:raise ValueError('restart handle already claimed')
    if claim(json.loads(json.dumps(record)),dict(actual))!=trusted_handle:raise ValueError('restart owner claim rejected')
    used.add(trusted_handle);service._restored_handles=used
    service._context(record['context']);service.domain_sources=tuple({d.digest:d for d in (*service.domain_sources,*domains)}.values())
    token=digest(dict(restart=trusted_handle,output=str(service.output)))
    if record.get('request_lease') is not None:
        from ..runtime.atomic_budget import AtomicBudgetLease
        lifetime=AtomicBudgetLease.from_checkpoint(record['request_lease'],owner=budget)
        lifetime.check()
        spent=max(spent,int(lifetime.elapsed*1e9))
        if spent>=spec['limits']['wall_ns']:raise ValueError('restart tool budget exhausted by owner tail')
        request=dict(request,_spent_wall_ns=spent)
        service._request_leases[token]=lifetime
    service._tokens[token]=(root/artifact,request,budget)
    return dict(run_id=service.run_id,token=token,spent_wall_ns=spent)
