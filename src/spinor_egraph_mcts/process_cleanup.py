"""Bounded cleanup of one spawned child and its source-bound native scopes."""
import hashlib,json,os,re,signal,subprocess,time
from pathlib import Path


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=int(pid),state=fields[0],ppid=int(fields[1]),group=int(fields[2]),start_ticks=int(fields[19]))
    except (OSError,ValueError,IndexError):return None


def owned_processes(pid):
    """Linux records children under the thread that actually spawned them."""
    pending=[pid];seen={}
    while pending:
        child=pending.pop()
        if child in seen:continue
        record=identity(child)
        if record is None:continue
        seen[child]=record
        try:threads=list(Path(f'/proc/{child}/task').iterdir())
        except OSError:continue
        for thread in threads:
            try:pending.extend(map(int,(thread/'children').read_text().split()))
            except (OSError,ValueError):continue
    return seen


def owned_groups(pid):
    return {r['group'] for r in owned_processes(pid).values() if r['group']!=os.getpgrp()}


def cgroup_members(path):
    try:return set(map(int,(Path(path)/'cgroup.procs').read_text().split()))
    except FileNotFoundError:return set()


def native_scopes(root,processes):
    """Only fresh portable public-API contracts rooted in the owned output.

    A unit name alone never authorizes a stop: source bytes, API paths and all
    currently observed cgroup members must bind to this spawned process tree.
    """
    if root is None:return []
    root=Path(root).resolve();rows=[];count=0
    for file in root.rglob('contract.json'):
        if file.parent.name!='.s0':continue
        count+=1
        if count>256:raise ValueError('owned native scope contract capacity')
        if file.is_symlink() or file.stat().st_size>4*1024*1024:raise ValueError('owned native scope contract boundary')
        contract=json.loads(file.read_text());solve=file.parent.parent.resolve();api=solve.parent
        if not solve.is_relative_to(root):raise ValueError('native cleanup output escapes owned job')
        request_path=api/'request.json';input_path=api/'input.json'
        if not request_path.exists() or not input_path.exists():continue
        request=json.loads(request_path.read_text());scope=Path(contract['cgroup'])
        if (contract.get('entry')!=['spinor_mcts.cli.solve_bridge','run']
                or Path(contract['output']).resolve()!=solve or solve.name!='solve'
                or Path(request['output']).resolve()!=solve or Path(request['source']).resolve()!=input_path
                or Path(request['runtime_root']).resolve()!=Path(contract['portable_runtime_root']).resolve()
                or not Path(contract['portable_runtime_root']).resolve().is_relative_to(api)
                or contract.get('inputs',{}).get(str(input_path))!=hashlib.sha256(input_path.read_bytes()).hexdigest()
                or not scope.is_relative_to('/sys/fs/cgroup')
                or not re.fullmatch(r'spinor-s0-[0-9a-f]{32}\.scope',scope.name)):
            raise ValueError('native cleanup source/API/scope binding')
        members=cgroup_members(scope)
        if members and not members<=set(processes):raise ValueError('native cleanup cgroup has unowned processes')
        rows.append(dict(unit=scope.name,cgroup=str(scope),contract=str(file),
            run_id=contract['run_id'],attempt_id=contract['attempt_id'],members=sorted(members)))
    return rows


def terminate_owned(child,*,output=None):
    """Stop only the recorded tree; retain failure evidence instead of guessing."""
    started=time.monotonic();processes=owned_processes(child.pid)
    groups={r['group'] for r in processes.values() if r['group']!=os.getpgrp()}
    leaders={g:identity(g) for g in groups};errors=[]
    try:scopes=native_scopes(output,processes)
    except (OSError,ValueError,KeyError,TypeError) as error:
        scopes=[];errors.append(dict(stage='native_scope_binding',reason=str(error)))
    def send(group,sig):
        before=leaders[group];now=identity(group)
        if now is not None and (before is None or now['start_ticks']!=before['start_ticks']):
            errors.append(dict(stage='process_group_identity',group=group,reason='leader identity changed'));return
        try:os.killpg(group,sig)
        except ProcessLookupError:pass
    for group in groups:send(group,signal.SIGTERM)
    for row in scopes:
        try:
            if cgroup_members(row['cgroup']):
                stop=subprocess.run(['systemctl','--user','stop',row['unit']],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
                row['stop_returncode']=stop.returncode
            else:row['stop_returncode']=None
        except (OSError,subprocess.TimeoutExpired) as error:
            row['stop_error']=str(error);errors.append(dict(stage='native_scope_stop',unit=row['unit'],reason=str(error)))
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
    for group in groups:send(group,signal.SIGKILL)
    child.wait()
    # Observe only recorded identities, never scan other users/jobs by name.
    settle_until=time.monotonic()+1
    while True:
        remaining=[];zombies=[]
        for pid,before in processes.items():
            now=identity(pid)
            if now is not None and now['start_ticks']==before['start_ticks']:
                (zombies if now['state'] in ('Z','X') else remaining).append(pid)
        if not remaining or time.monotonic()>=settle_until:break
        time.sleep(.02)
    for row in scopes:
        try:row['members_after']=sorted(cgroup_members(row['cgroup']))
        except OSError as error:row['members_after']=None;errors.append(dict(stage='native_scope_liveness',reason=str(error)))
    return dict(schema='spinor-egraph-owned-process-cleanup-v1',direct_child_pid=child.pid,
        direct_child_reaped=child.returncode is not None,owned_processes=list(processes.values()),
        owned_groups=sorted(groups),native_scopes=scopes,remaining_running_pids=remaining,
        terminated_zombies_not_running=zombies,errors=errors,
        verified=not remaining and not errors and all(r['members_after']==[] for r in scopes),
        elapsed_seconds=time.monotonic()-started,
        scope='only the spawned child, all-thread descendants and exact source-bound native cgroups; no unrelated job lookup or termination')
