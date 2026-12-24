"""A fresh exact factored chart in an owner-supervised preloaded child.

No arithmetic result is cached. The parent retains its state and environment;
all driver mutations happen in the child, which is reaped by AtomicBudget.
"""
import argparse,hashlib,os,signal,subprocess,sys,threading,time
from pathlib import Path
POLICY='preloaded-exact-chart-fork-v1'
_KERNELS=None
_CLOSE_RANGE=None


def warm_imports():
    global _KERNELS,_CLOSE_RANGE
    if _KERNELS is None:
        from . import loop_minor_flint as driver
        from .loop_minor_factored import Factored,FactorSumCapacity
        from . import chart_frontier,factored_linear,coefficient_frontier
        from ..dataio import blind_guard
        import ctypes
        try:
            close_range=ctypes.CDLL(None,use_errno=True).close_range
            close_range.argtypes=[ctypes.c_uint,ctypes.c_uint,ctypes.c_uint];close_range.restype=ctypes.c_int;_CLOSE_RANGE=close_range
        except AttributeError:_CLOSE_RANGE=None
        _KERNELS=(driver,Factored,FactorSumCapacity)


def available():
    if not sys.platform.startswith('linux') or not hasattr(os,'fork'):return False
    if threading.current_thread() is not threading.main_thread() or threading.active_count()!=1:return False
    import flint
    return flint.ctx.threads==1


def arguments(argv):
    if list(map(str,argv[:3]))!=[sys.executable,'-m','spinor_mcts.evaluation.loop_minor_factored']:raise ValueError('preloaded chart module not allowed')
    p=argparse.ArgumentParser(add_help=False)
    for name in ['source','certificate','output']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['map-source','checkpoint']:p.add_argument('--'+name,type=Path)
    for name in ['angle-gauge','square-gauge','reference-infinity']:p.add_argument('--'+name,action='store_true')
    p.add_argument('--angle-gauge-indices',type=int,nargs='+');p.add_argument('--checkpoint-binding')
    try:return p.parse_args(list(map(str,argv[3:])))
    except SystemExit as error:raise ValueError('unsupported preloaded chart arguments') from error


def authorize(a,cwd,stdout,stderr):
    from ..runtime.blind_contract import require,owned
    contract=require();inputs=[]
    for path in [a.source,a.certificate,*([a.map_source] if a.map_source else [])]:
        path=path.resolve();declared=None
        try:owned(path)
        except PermissionError:
            declared=contract.get('inputs',{}).get(str(path))
            if declared is None:raise PermissionError('chart input neither current-owned nor declared')
        if declared is not None and hashlib.sha256(path.read_bytes()).hexdigest()!=declared:raise ValueError('declared chart input changed')
        inputs.append(path)
    target=owned(a.output)
    if target in inputs:raise ValueError('chart output cannot overwrite input')
    if a.checkpoint:
        checkpoint=owned(a.checkpoint)
        if checkpoint in inputs or checkpoint==target:raise ValueError('chart checkpoint/input/output overlap')
    if cwd is not None:owned(cwd)
    for stream in [stdout,stderr]:
        if stream is None or not hasattr(stream,'fileno') or not isinstance(stream.name,(str,os.PathLike)):raise ValueError('preloaded chart requires current-owned log files')
        owned(stream.name);stream.flush()
    return contract


class ForkedChart:
    def __init__(self,pid,args):self.pid=pid;self.args=args;self.returncode=None
    def poll(self):
        if self.returncode is None:
            pid,status=os.waitpid(self.pid,os.WNOHANG)
            if pid:self.returncode=os.waitstatus_to_exitcode(status)
        return self.returncode
    def wait(self,timeout=None):
        if self.returncode is not None:return self.returncode
        if timeout is None:
            _,status=os.waitpid(self.pid,0);self.returncode=os.waitstatus_to_exitcode(status);return self.returncode
        start=time.monotonic()
        while self.poll() is None:
            if time.monotonic()-start>=timeout:raise subprocess.TimeoutExpired(self.args,timeout)
            time.sleep(min(.005,max(0,timeout-(time.monotonic()-start))))
        return self.returncode


def _stop_unreturned_child(process):
    previous=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
    try:
        for target in ['group','pid']:
            try:
                if target=='group':os.killpg(process.pid,signal.SIGKILL)
                else:os.kill(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        process.wait()
    finally:signal.pthread_sigmask(signal.SIG_SETMASK,previous)


def close_interval(first,last):
    # Keep the exact old half-open descriptor range contract. Some CPython
    # builds implement closerange with one close syscall per possible fd.
    if last<=first:return
    if _CLOSE_RANGE is not None and 0<=first<last<=2**32:
        if _CLOSE_RANGE(first,last-1,0)==0:return
        import ctypes,errno
        error=ctypes.get_errno()
        if error not in (errno.ENOSYS,errno.EPERM):raise OSError(error,'close_range')
    os.closerange(first,last)


def _child(a,cwd,env,stdout_fd,stderr_fd,ready,previous_mask,parent_pid):
    try:
        os.setsid();os.dup2(stdout_fd,1);os.dup2(stderr_fd,2)
        # Close inherited native API sockets and parent file handles. No /proc
        # observation or extra authority is needed to close our own descriptors.
        import resource
        soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE);high=max(x for x in [soft,hard,os.sysconf('SC_OPEN_MAX')] if x>0)
        from ..dataio.blind_guard import inherited_audit_fds,rebind_inherited_audits
        low=3
        for keep in sorted({ready,*inherited_audit_fds()}):
            if keep>=low:close_interval(low,keep);low=keep+1
        close_interval(low,high)
        rebind_inherited_audits(parent_pid,POLICY)
        sys.stdout=os.fdopen(1,'w',buffering=1,closefd=False);sys.stderr=os.fdopen(2,'w',buffering=1,closefd=False)
        if cwd is not None:os.chdir(cwd)
        if env is not None:os.environ.clear();os.environ.update(env)
        driver,Factored,FactorSumCapacity=_KERNELS
        engine=Factored.fresh_context();engine.maximum_terms=int(os.environ.get('SPINOR_CHART_MAX_TERMS','500000'));driver.Rational=engine
        signal.pthread_sigmask(signal.SIG_SETMASK,previous_mask)
        os.write(ready,b'1');os.close(ready)
        try:driver.solve(a.source,a.certificate,a.output,a.map_source,a.angle_gauge,a.square_gauge,a.angle_gauge_indices,a.reference_infinity,a.checkpoint,a.checkpoint_binding)
        except FactorSumCapacity as error:
            a.output.with_suffix('.pending.json').write_text(__import__('json').dumps(error.pending));raise
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    except BaseException:
        import traceback
        traceback.print_exc(file=sys.stderr)
        try:sys.stderr.flush()
        finally:os._exit(1)


def launch(argv,*,cwd=None,env=None,stdout=None,stderr=None):
    if not available():raise RuntimeError('preloaded chart fork unavailable; use original exec backend')
    a=arguments(argv);authorize(a,cwd,stdout,stderr);warm_imports();sys.audit('spinor_mcts.preloaded_chart',list(map(str,argv)),env or os.environ);sys.stdout.flush();sys.stderr.flush();parent_pid=os.getpid()
    read_fd,write_fd=os.pipe();process=None;pid=None
    try:
        previous=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
        try:
            pid=os.fork()
            if pid==0:
                os.close(read_fd);_child(a,cwd,env,stdout.fileno(),stderr.fileno(),write_fd,previous,parent_pid);os._exit(1)
            process=ForkedChart(pid,list(map(str,argv)))
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,previous)
        os.close(write_fd);write_fd=None
        if os.read(read_fd,1)!=b'1':raise RuntimeError('preloaded chart child startup failed')
        return process
    except BaseException:
        if process is not None:_stop_unreturned_child(process)
        elif pid is not None and pid>0:_stop_unreturned_child(ForkedChart(pid,list(map(str,argv))))
        raise
    finally:
        os.close(read_fd)
        if write_fd is not None:os.close(write_fd)
