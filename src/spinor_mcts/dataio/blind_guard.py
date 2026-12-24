"""Python event audit complements mandatory kernel file/network isolation."""
import importlib.abc,json,os,sys
from pathlib import Path
from ..runtime import blind_contract as bc
_AUDITORS=[]
FORBIDDEN=bc.FORBIDDEN
WORKERS={'spinor_mcts.evaluation.'+name for name in ('factor_worker','factor_verify','loop_minor_map','loop_minor_factored','loop_factor_refine','physical_task_worker','physics_execute_worker','physics_source_worker')}
class DenyHistorical(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.startswith('spinor_mcts.') and fullname.rsplit('.',1)[-1] in FORBIDDEN:raise ImportError('historical module forbidden: '+fullname)

def install_contract(contract,read_paths):
    root=Path(contract['output']).resolve();audit=root/'.s0'/'io';audit.mkdir(exist_ok=True)
    fd=os.open(audit/(str(os.getpid())+'.jsonl'),os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
    paths=[Path(p).resolve() for p in read_paths];seen=set()
    def beneath(p,q):return p==q or (q.is_dir() and q in p.parents)
    def emit(kind,p,allowed):
        key=(kind,str(p),allowed)
        if key not in seen:
            seen.add(key);os.write(fd,(json.dumps({'event':kind,'path':str(p),'allowed':allowed,'pid':os.getpid()})+'\n').encode())
    def hook(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
            write=(isinstance(mode,str) and any(q in mode for q in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            allowed=(beneath(p,root) or str(p)=='/dev/null') if write else any(beneath(p,q) for q in paths)
            emit('write' if write else 'read',p,allowed)
            if not allowed:raise PermissionError('undeclared file: '+str(p))
        elif event=='import' and args[0].startswith('spinor_mcts.') and args[0].rsplit('.',1)[-1] in FORBIDDEN:
            emit('import',args[0],False);raise ImportError('historical module forbidden')
        elif event=='subprocess.Popen':
            command=args[1];env=args[3] or os.environ
            allowed=(Path(args[0]).resolve()==Path(sys.executable).resolve() and isinstance(command,(list,tuple)) and len(command)>2 and command[1]=='-m' and command[2] in WORKERS and env.get('SPINOR_RUN_REQUEST')==os.environ.get('SPINOR_RUN_REQUEST') and env.get('SPINOR_GENERIC_ONLY')=='1')
            emit('subprocess',command,allowed)
            if not allowed:raise PermissionError('unaudited child command/environment')
        elif event=='spinor_mcts.preloaded_chart':
            command,env=args
            allowed=(isinstance(command,(list,tuple)) and len(command)>2 and Path(command[0]).resolve()==Path(sys.executable).resolve() and command[1:3]==['-m','spinor_mcts.evaluation.loop_minor_factored'] and env.get('SPINOR_RUN_REQUEST')==os.environ.get('SPINOR_RUN_REQUEST') and env.get('SPINOR_GENERIC_ONLY')=='1')
            emit('preloaded-chart-child',command,allowed)
            if not allowed:raise PermissionError('unaudited preloaded chart command/environment')
        elif event in ('os.system','os.exec','socket.connect','socket.bind'):
            emit(event,str(args),False);raise PermissionError('unaudited execution/communication')
    _AUDITORS.append(dict(fd=fd,root=root,seen=seen,emit=emit))
    sys.meta_path.insert(0,DenyHistorical());sys.addaudithook(hook);emit('guard-installed',contract['run_id'],True)

def install(policy_path):
    # Old worker policies may narrow their view, never authorize a fresh run.
    bc.require()
    return {'schema':bc.SCHEMA,'parent_contract':bc.current()['run_id']}

def startup():
    from ..runtime.blind_launch import startup as start
    start()
    if not bc.current():
        os.write(2,b'blind worker has no supervisor contract\n');os._exit(79)


def inherited_audit_fds():
    return tuple(item['fd'] for item in _AUDITORS)


def rebind_inherited_audits(parent_pid,launch_policy):
    """Retain identical hooks and kernel restrictions, with a child-owned log."""
    import hashlib
    for item in _AUDITORS:
        target=item['root']/'.s0'/'io'/(str(os.getpid())+'.jsonl')
        newfd=os.open(target,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
        try:os.dup2(newfd,item['fd'])
        finally:
            if newfd!=item['fd']:os.close(newfd)
        item['seen'].clear();item['emit']('guard-inherited',str(parent_pid),True)
    contract=bc.current()
    if contract is None:
        if _AUDITORS:raise PermissionError('fork audit has no activated supervisor contract')
        return
    group=Path(contract['cgroup'])
    if str(os.getpid()) not in (group/'cgroup.procs').read_text().split() or (group/'memory.max').read_text().strip()!='8589934592':raise PermissionError('fork child lacks inherited kernel owner identity')
    parent=Path(contract['output'])/'.s0'/('isolation-'+str(parent_pid)+'.json');raw=parent.read_bytes();record=json.loads(raw)
    if record['source']!=contract['implementation'] or record['inputs']!=contract['inputs']:raise PermissionError('fork isolation source/input binding')
    record['inheritance']=dict(schema='blind-fork-inherited-isolation-v1',parent_pid=parent_pid,child_pid=os.getpid(),parent_receipt_sha256=hashlib.sha256(raw).hexdigest(),launch_policy=launch_policy,group=str(group),kernel_cgroup_membership_verified=True,read_write_network_restrictions='inherited by Linux fork; no authority added')
    (Path(contract['output'])/'.s0'/('isolation-'+str(os.getpid())+'.json')).write_text(json.dumps(record))
