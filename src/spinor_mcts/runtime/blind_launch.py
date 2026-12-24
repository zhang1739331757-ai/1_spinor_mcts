"""Isolated formal entrypoint supervisor. No historical fallback."""
import argparse,functools,importlib,json,os,signal,subprocess,sys,time,uuid,shutil
try:import fcntl
except ImportError:fcntl=None
from pathlib import Path
from . import blind_contract as bc
PACKAGE=Path(__file__).resolve().parents[1]
def _default_runtime_root():
    env_root=os.environ.get('SPINOR_SIMPLIFY_RUNTIME_DIR')
    if env_root:
        return Path(env_root).expanduser().resolve()
    try:
        from platformdirs import user_state_dir
        return Path(user_state_dir('spinor-simplify'))
    except Exception:
        return Path.home()/'.local'/'state'/'spinor-simplify'
_PORTABLE_RUNTIME=_default_runtime_root()
CHECKOUT=_PORTABLE_RUNTIME
S0=CHECKOUT.parent
REGISTRY=CHECKOUT/'registry'
RESOURCE_LOCK=CHECKOUT/'resource.lock'

def configure_portable_runtime(root):
    """Select caller-owned storage, retaining the actual kernel isolation contract.

    Called by the API supervisor before launch, never by an untrusted amplitude.
    It changes storage locations only; it does not activate a solver contract.
    """
    global CHECKOUT,S0,REGISTRY,RESOURCE_LOCK,_PORTABLE_RUNTIME
    if bc.current():raise RuntimeError('cannot reconfigure an active owner')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    CHECKOUT=root;S0=root.parent;REGISTRY=root/'registry';REGISTRY.mkdir(exist_ok=True)
    RESOURCE_LOCK=root/'resource.lock';RESOURCE_LOCK.touch(exist_ok=True)
    _PORTABLE_RUNTIME=root
PATH_FIELDS={'source','input','checkpoint','config','spec','champion','solver','atomic_expert','macro_model','macro_checkpoint'}

def encode(x):
    if isinstance(x,Path):return {'__s0_path__':str(x.resolve())}
    if isinstance(x,argparse.Namespace):return {'__s0_namespace__':{k:encode(v) for k,v in vars(x).items()}}
    if isinstance(x,dict):return {k:encode(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [encode(v) for v in x]
    return x

def decode(x):
    if isinstance(x,dict):
        if set(x)=={'__s0_path__'}:return Path(x['__s0_path__'])
        if set(x)=={'__s0_namespace__'}:return argparse.Namespace(**decode(x['__s0_namespace__']))
        return {k:decode(v) for k,v in x.items()}
    if isinstance(x,list):return [decode(v) for v in x]
    return x

def source_pin():
    files={str(p.relative_to(PACKAGE)):bc.file_hash(p) for p in sorted(PACKAGE.rglob('*.py'))}
    return bc.digest(files)

def input_files(args):
    paths=[]
    for name in PATH_FIELDS:
        p=getattr(args,name,None)
        if p:
            p=Path(p).resolve()
            if p.is_dir():paths.extend([p/'manifest.json',p/'weights.pt'])
            else:paths.append(p)
    for item in getattr(args,'expert',[]):paths.append(Path(item.split('=',1)[1]).resolve())
    champion=getattr(args,'champion',None)
    if champion:
        p=Path(champion).resolve();r=json.loads(p.read_bytes());paths.append((p.parent/r['checkpoint']).resolve())
    run=getattr(args,'run',None)
    if run:
        if getattr(args,'stage',None)!='export':raise ValueError('run directory is verifier-only')
        paths.extend(p for p in Path(run).resolve().rglob('*') if p.is_file())
    for p in paths:
        if not p.is_file():raise ValueError('missing explicit input: '+str(p))
    return {str(p):bc.file_hash(p) for p in paths}

def payload_manifest(output):
    return {str(p.relative_to(output)):({'symlink':os.readlink(p)} if p.is_symlink() else bc.file_hash(p)) for p in sorted(output.rglob('*')) if (p.is_file() or p.is_symlink()) and '.s0' not in p.relative_to(output).parts}

def supervise(module,function,args):
    stage=CHECKOUT/'runs/coordination_20261031/P6_STAGE_ENABLED.json'
    if stage.exists():
        from .blind_stage import StageBudget
        with StageBudget(stage.parent,float(getattr(args,'seconds',getattr(args,'timeout',30)))) as stage_budget:
            return _supervise(module,function,args,stage_budget=stage_budget)
    return _supervise(module,function,args)

def _supervise(module,function,args,*,stage_budget=None):
    allowed={('spinor_mcts.evaluation.tool_joint_v1','verify_run'),('spinor_mcts.cli.solve_bridge','run'),('spinor_mcts.evaluation.physical_atomic_worker','verify_result'),('spinor_mcts.evaluation.physical_receive','run'),('spinor_mcts.cli.physical_supply','worker'),('spinor_mcts.cli.factor','solve'),('spinor_mcts.cli.gnn','run_gnn'),('spinor_mcts.cli.gnn','run_cut'),('spinor_mcts.evaluation.cut_solve','run'),('spinor_mcts.cli.solve_physical','_physical'),('spinor_mcts.cli.solve_physical','_generation'),('spinor_mcts.cli.atomic','worker'),('spinor_mcts.evaluation.plateau_receiver','verify'),('spinor_mcts.evaluation.blind_probe','run'),('spinor_mcts.evaluation.prejoint_probe','run')}
    if (module,function) not in allowed:raise PermissionError('unregistered formal entrypoint')
    started=time.monotonic()
    from .blind_registry import installed
    registration=installed(CHECKOUT) if _PORTABLE_RUNTIME is None else None
    if getattr(args,'resume',None) and not getattr(args,'continuation',None):raise ValueError('legacy resume forbidden; use --continuation with a sealed S0 attempt')
    if getattr(args,'chart_stage_cache',None):raise ValueError('historical proof cache forbidden')
    if getattr(args,'device','cpu')!='cpu':raise ValueError('S0 validated envelope is CPU only')
    output=Path(args.output).resolve()
    if output.exists():raise ValueError('cold/continuation attempt requires a new output directory')
    seconds=float(getattr(args,'seconds',getattr(args,'timeout',30)))
    if not 0<seconds<=3600:raise ValueError('owner budget')
    continuation_preflight=getattr(args,'continuation',None)
    if continuation_preflight:
        parent_path=Path(continuation_preflight).resolve()
        identity=json.loads((parent_path/'.s0/contract.json').read_text())
        attempt=identity.get('attempt_id','')
        if len(attempt)!=32 or any(x not in '0123456789abcdef' for x in attempt):raise ValueError('continuation attempt identity')
        trusted=json.loads((REGISTRY/(attempt+'.json')).read_text())
        if trusted['output']!=str(parent_path):raise ValueError('continuation owner output mismatch')
        if trusted.get('child'):raise ValueError('continuation already consumed by one child')
    inputs=input_files(args);implementation=source_pin()
    behavior=encode({k:v for k,v in vars(args).items() if k not in ('output','resume','continuation','fault_stage','interrupt_after_options')})
    if registration:behavior['registry_sha256']=registration[1]
    binding=bc.digest({'inputs':inputs,'implementation':implementation,'behavior':behavior,'entry':[module,function]})
    REGISTRY.mkdir(parents=True,exist_ok=True)
    p0_resource=CHECKOUT/'resource-registry.json'
    registered_lock=None;registered_wait_seconds=0.
    if p0_resource.exists():
        if fcntl is None:raise RuntimeError('POSIX fcntl file locking is required for supervised blind_launch')
        resource=json.loads(p0_resource.read_text())
        registered_lock=open(resource['locks']['cpu-heavy'],'a')
        waiting=time.monotonic()
        wait_limit=max(0,295-seconds)
        if signal.getitimer(signal.ITIMER_REAL)[0]:raise RuntimeError('nested supervisor queue timer')
        old_handler=signal.getsignal(signal.SIGALRM)
        def queue_expired(*_):raise BlockingIOError('P0 cpu-heavy resource busy; bounded queue exhausted')
        signal.signal(signal.SIGALRM,queue_expired)
        try:
            if wait_limit:
                signal.setitimer(signal.ITIMER_REAL,wait_limit)
                fcntl.flock(registered_lock,fcntl.LOCK_EX)
            else:fcntl.flock(registered_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            registered_lock.close();raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)
        registered_wait_seconds=time.monotonic()-waiting
        started+=registered_wait_seconds
    if fcntl is None:raise RuntimeError('POSIX fcntl file locking is required for supervised blind_launch')
    lock=open(RESOURCE_LOCK,'r');lock_started=time.monotonic()
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if time.monotonic()-lock_started>=max(0,min(60,295-seconds)):
                lock.close()
                if registered_lock:registered_lock.close()
                raise BlockingIOError('shared_resource_busy: no task started')
            time.sleep(.1)
    lock_wait_seconds=time.monotonic()-lock_started
    started+=lock_wait_seconds  # Queue time is reported separately, never a speed claim.
    if stage_budget:stage_budget.record_queue(registered_wait_seconds+lock_wait_seconds)
    run_id=uuid.uuid4().hex;consumed=0.;mode='cold';parent=None
    continuation=getattr(args,'continuation',None)
    if continuation:
        parent=Path(continuation).resolve();identity=json.loads((parent/'.s0/contract.json').read_text());record_path=REGISTRY/(identity['attempt_id']+'.json')
        record=json.loads(record_path.read_text())
        if len(identity['attempt_id'])!=32 or any(x not in '0123456789abcdef' for x in identity['attempt_id']):raise ValueError('continuation attempt identity')
        if record['output']!=str(parent) or record['binding']!=binding or record.get('child'):raise ValueError('continuation identity/binding/already consumed')
        if payload_manifest(parent)!=record['payload']:raise ValueError('continuation payload changed')
        if any(p.is_symlink() for p in parent.rglob('*')):raise ValueError('continuation contains symlink')
        consumed=record['consumed_seconds'];run_id=record['run_id'];mode='continuation'
        if consumed>=seconds:raise TimeoutError('continuation budget exhausted')
        if module not in ('spinor_mcts.cli.factor','spinor_mcts.cli.solve_physical','spinor_mcts.cli.solve_bridge'):raise ValueError('continuation adapter not validated for this entry')
        if module=='spinor_mcts.cli.solve_bridge' and (not record.get('old_writer_stopped') or not record.get('restart_handles')):raise ValueError('bridge continuation requires trusted stopped writer and published handles')
    # Resource capability is mandatory for formal execution. No RLIMIT_RSS fiction.
    cgroup=create_cgroup()
    output.mkdir(parents=True,exist_ok=False)
    attempt_id=uuid.uuid4().hex
    if parent:
        for p in parent.iterdir():
            if p.name=='.s0':continue
            if p.is_symlink():raise ValueError('continuation symlink')
            if p.is_dir():shutil.copytree(p,output/p.name)
            else:shutil.copy2(p,output/p.name)
        record['child']=attempt_id;record_path.write_text(json.dumps(record))
        if module!='spinor_mcts.cli.solve_bridge':args.resume=(output/'search.json') if module=='spinor_mcts.cli.solve_physical' else True
    private=output/'.s0';private.mkdir()
    tmp=private/'tmp';tmp.mkdir();bootstrap=private/'bootstrap';bootstrap.mkdir()
    (bootstrap/'sitecustomize.py').write_text('from spinor_mcts.runtime.blind_launch import startup\nstartup()\n')
    contract={'schema':bc.SCHEMA,'run_id':run_id,'attempt_id':attempt_id,'mode':mode,'output':str(output),'inputs':inputs,'implementation':implementation,'binding':binding,'generic_only':True,'total_seconds':seconds,'prior_consumed_seconds':consumed,'deadline':started+seconds-consumed,'entry':[module,function],'cgroup':str(cgroup),'ancestors':([str(parent)]+record.get('ancestors',[]) if parent else [])}
    if _PORTABLE_RUNTIME is not None:contract['portable_runtime_root']=str(_PORTABLE_RUNTIME)
    from .blind_restart import RestartAuthority
    contract['restart_authority']=True
    if parent:contract['restart_handles']=list(record.get('restart_handles',[]))
    authority=RestartAuthority(contract,REGISTRY)
    broker=None
    if registration:
        from .blind_process import ParentBroker
        contract.update(schema='blind-run-contract-v2',registry_sha256=registration[1],broker_enabled=True)
        broker=ParentBroker(contract,registration[0],registration[1],REGISTRY/('delegates-'+attempt_id))
    (private/'contract.json').write_text(json.dumps(contract,indent=2))
    request={'contract':contract,'args':encode(args)};request_path=private/'request.json';request_path.write_text(json.dumps(request))
    env={k:v for k,v in os.environ.items() if k in ('PATH','LANG','LC_ALL','SYSTEMROOT','XDG_RUNTIME_DIR','DBUS_SESSION_BUS_ADDRESS')}
    paths=[str(bootstrap),str(PACKAGE.parent)]
    deps=CHECKOUT/'.deps/flint_factor'
    if deps.exists():paths.insert(1,str(deps))
    env.update(PYTHONPATH=os.pathsep.join(paths),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SPINOR_GENERIC_ONLY='1',SPINOR_RUN_REQUEST=str(request_path),TMPDIR=str(tmp),XDG_CACHE_HOME=str(tmp/'cache'))
    env.update(SPINOR_GENERIC_CHART_MAX_TERMS=str(getattr(args,'chart_max_terms',2000000)),SPINOR_GENERIC_CHART_WORKERS=str(getattr(args,'chart_workers',1)))
    code='import sys;sys.path[:0]='+repr(paths)+';from spinor_mcts.runtime.blind_launch import child;child()'
    proc=None;status='error'
    try:
        # Join delegated cgroup before executing Python; descendants inherit the hard limit.
        def join(): (cgroup/'cgroup.procs').write_text(str(os.getpid()))
        with (private/'worker.log').open('w') as log:
            command=['systemd-run','--user','--scope','--quiet','--unit='+cgroup.name,'-p','MemoryMax=8589934592','-p','MemorySwapMax=0','-p','TasksMax=64','-p','Delegate=yes',sys.executable,'-B','-I','-c',code]
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,close_fds=True,start_new_session=True)
            try:
                while proc.poll() is None:
                    if time.monotonic()>=contract['deadline']:raise subprocess.TimeoutExpired(command,seconds)
                    if broker:broker.poll()
                    authority.poll()
                    time.sleep(.02)
                result=proc.returncode;status='completed' if result==0 else 'error'
            except subprocess.TimeoutExpired:
                status='censored';result=124
            finally:
                # Also terminate orphaned grandchildren or stopped option workers.
                stopped=subprocess.run(['systemctl','--user','stop',cgroup.name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
                if proc.poll() is None:proc.wait(timeout=5)
        return result
    finally:
        elapsed=time.monotonic()-started
        if module=='spinor_mcts.cli.solve_bridge':
            # Seal the owner's terminal status before hashing the payload. A
            # forcibly terminated worker can only have saved a running snapshot.
            summary_path=output/'summary.json'
            if summary_path.exists():
                summary=json.loads(summary_path.read_text())
                if summary.get('status')=='running':
                    summary.update(status='censored' if status=='censored' else 'error',
                                   reason='owner_'+status,owner_seconds=elapsed,
                                   endpoint_status='last_committed_verified_snapshot')
                    from ..dataio.atomic_records import atomic_json
                    atomic_json(summary_path,summary)
        stopped_verified=(proc is not None and proc.poll() is not None and (not cgroup.exists() or not (cgroup/'cgroup.procs').read_text().strip()))
        restart_handles=authority.stopped(consumed+elapsed,verified=stopped_verified)
        elapsed=time.monotonic()-started
        record={'schema':'blind-attempt-receipt-v2','attempt_id':attempt_id,'run_id':run_id,'mode':mode,'binding':binding,'output':str(output),'status':status,'ancestors':contract['ancestors'],'owner_seconds':elapsed,'lock_wait_seconds':lock_wait_seconds+registered_wait_seconds,'consumed_seconds':consumed+elapsed,'payload':payload_manifest(output),'implementation':implementation,'inputs':inputs,'cgroup_memory_events':(cgroup/'memory.events').read_text() if (cgroup/'memory.events').exists() else 'scope collected by systemd','old_writer_stopped':stopped_verified,'restart_handles':restart_handles,'restart_events':authority.receipts,'restart_adapter':'public-P1-export-restore-v1; actual consumer receipt required'}
        if broker:record.update(registry_sha256=registration[1],child_receipts=broker.receipts,child_seconds_included_in_owner=True)
        (REGISTRY/(attempt_id+'.json')).write_text(json.dumps(record,indent=2));(private/'receipt.json').write_text(json.dumps(record,indent=2))
        lock.close()
        if registered_lock:registered_lock.close()

def create_cgroup():
    probe=subprocess.run(['systemctl','--user','show','--property=ControlGroup','--value'],capture_output=True,text=True,timeout=5)
    if probe.returncode or not probe.stdout.strip():raise RuntimeError('missing_capability: user systemd cgroup supervisor')
    root=Path('/sys/fs/cgroup')/probe.stdout.strip().lstrip('/')/'app.slice'
    return root/('spinor-s0-'+uuid.uuid4().hex+'.scope')


def startup():
    if bc.current():return
    path=os.environ.get('SPINOR_RUN_REQUEST')
    if not path:return
    try:install(Path(path))
    except BaseException as e:
        import traceback
        traceback.print_exc();os._exit(79)

def install(path):
    request=json.loads(path.read_bytes());c=request['contract']
    if str(os.getpid()) not in (Path(c['cgroup'])/'cgroup.procs').read_text().split():raise PermissionError('worker not in supervised cgroup')
    if (Path(c['cgroup'])/'memory.max').read_text().strip()!='8589934592':raise PermissionError('aggregate memory limit missing')
    if c['implementation']!=source_pin():raise ValueError('source pin drift')
    if any(name.rsplit('.',1)[-1] in bc.FORBIDDEN for name in sys.modules if name.startswith('spinor_mcts.')):raise PermissionError('preloaded historical module')
    bc.activate(c)
    from .atomic_isolation import restrict_reads
    from .physical_offline import install as offline
    offline()
    # The package contains source, never dataset/runs. Legacy imports are additionally denied.
    paths=[Path(c['cgroup'])/'cgroup.procs',Path(c['cgroup'])/'memory.max',PACKAGE.parent,sys.prefix,sys.base_prefix,'/usr','/lib','/lib64','/etc/ld.so.cache','/dev/null','/dev/urandom','/proc/meminfo','/proc/cpuinfo',c['output']]+list(c['inputs'])+c.get('ancestors',[])+[c['restart_response_root']]
    deps=CHECKOUT/'.deps/flint_factor'
    if deps.exists():paths.append(deps)
    paths=[Path(p).resolve() for p in paths if Path(p).exists()]
    isolation=restrict_reads(paths)
    from .blind_isolation import restrict_writes
    writes=restrict_writes([c['output'],'/dev/null'])
    from ..dataio.blind_guard import install_contract
    install_contract(c,paths)
    (Path(c['output'])/'.s0'/('isolation-'+str(os.getpid())+'.json')).write_text(json.dumps({'kernel':isolation,'writes':writes,'network':'seccomp','source':c['implementation'],'import_root':str(PACKAGE),'inputs':c['inputs']}))
    return request

def child():
    request=install(Path(os.environ['SPINOR_RUN_REQUEST']))
    args=decode(request['args']);module,function=request['contract']['entry']
    result=getattr(importlib.import_module(module),function)(args)
    if module=='spinor_mcts.cli.factor' and not result:
        result=subprocess.run([sys.executable,'-m','spinor_mcts.evaluation.factor_verify','--run',str(args.output)],env=child_environment()).returncode
    raise SystemExit(result if isinstance(result,int) else 0)

def formal(fn):
    @functools.wraps(fn)
    def wrapped(args):
        if bc.current():bc.require();return fn(args)
        spec=fn.__globals__.get('__spec__')
        module=spec.name if fn.__module__=='__main__' and spec else fn.__module__
        return supervise(module,fn.__name__,args)
    return wrapped


def child_environment(env=None):
    """Preserve the immutable parent bootstrap through legacy worker launchers."""
    c=bc.require();result=dict(env or os.environ)
    bootstrap=Path(c['output'])/'.s0/bootstrap'
    paths=[str(bootstrap),str(PACKAGE.parent)]
    deps=CHECKOUT/'.deps/flint_factor'
    if deps.exists():paths.insert(1,str(deps))
    result.update(PYTHONPATH=os.pathsep.join(paths),SPINOR_RUN_REQUEST=os.environ['SPINOR_RUN_REQUEST'],SPINOR_GENERIC_ONLY='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    return result
