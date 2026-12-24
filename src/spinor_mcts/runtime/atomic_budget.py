"""Owner wall/work ledger; POSIX hard deadline wraps expensive native calls."""
from contextlib import contextmanager
import signal
import time

class AtomicCapacity(RuntimeError): pass
class AtomicDeadline(RuntimeError): pass

class AtomicBudget:
    def __init__(self, seconds, *, spent=0., maximum_work=1000000, spent_work=0):
        import math
        if not math.isfinite(seconds) or not math.isfinite(spent) or seconds <= 0 or spent < 0 or type(spent_work) is not int or spent_work<0 or type(maximum_work) is not int or maximum_work<0: raise ValueError('budget')
        self.started=time.monotonic();self.limit=float(seconds);self.previous=spent
        self.work=spent_work;self.maximum_work=maximum_work;self.timings={};self.child_events=[]
        from uuid import uuid4
        self.budget_id=uuid4().hex;self.recovered_processes=[];self.unknown_costs_runtime=[]
    @property
    def elapsed(self): return self.previous+time.monotonic()-self.started
    def check(self, work=0):
        if type(work) is not int or work<0:raise ValueError('nonnegative exact work required')
        self.work+=work
        if self.work>self.maximum_work: raise AtomicCapacity('exact_work_capacity')
        if self.elapsed>=self.limit: raise AtomicDeadline('owner_deadline')
    @contextmanager
    def phase(self,name):
        start=time.monotonic()
        try:
            self.check();yield;self.check()
        finally:self.timings[name]=self.timings.get(name,0.)+time.monotonic()-start
    @contextmanager
    def hard_deadline(self):
        self.check()
        if signal.getitimer(signal.ITIMER_REAL)[0]: raise RuntimeError('nested deadline owner refused')
        old=signal.getsignal(signal.SIGALRM)
        def expired(*_): raise AtomicDeadline('owner_hard_deadline')
        signal.signal(signal.SIGALRM,expired)
        signal.setitimer(signal.ITIMER_REAL,max(.001,self.limit-self.elapsed))
        try:yield self
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
    def record(self):
        return dict(elapsed_seconds=self.elapsed,limit_seconds=self.limit,exact_work=self.work,
                    phases=self.timings,deadline='posix-owner-alarm',child_events=[dict(e) for e in self.child_events])


    def lease(self, seconds):
        return AtomicBudgetLease(self,seconds)

    def charge(self, work=1):
        self.check(work)

    def checkpoint(self):
        return dict(schema='atomic-budget-runtime-v2',spent=self.elapsed,spent_work=self.work,
                    seconds=self.limit,maximum_work=self.maximum_work,timings=dict(self.timings),child_events=[dict(e) for e in self.child_events],
                    budget_id=self.budget_id,recovered_processes=list(self.recovered_processes),unknown_costs_runtime=list(self.unknown_costs_runtime))

    @classmethod
    def from_checkpoint(cls, record):
        if record['schema']!='atomic-budget-runtime-v2':raise ValueError('budget version')
        if 'parent_ledger' in record:
            from ..core.tool_task_v2 import verify,BUDGET
            verify(record['parent_ledger'],BUDGET)
            b=ParentAtomicBudget.__new__(ParentAtomicBudget)
            AtomicBudget.__init__(b,record['seconds'],spent=record['spent'],maximum_work=record['maximum_work'],spent_work=record['spent_work'])
            b.ledger=record['parent_ledger'];b.unknown_costs=record['unknown_costs'];b.last_wall_ns=record['last_wall_ns'];b.last_work=record['last_work']
        else:b=cls(record['seconds'],spent=record['spent'],maximum_work=record['maximum_work'],spent_work=record['spent_work'])
        b.timings=dict(record['timings']);b.child_events=list(record.get('child_events',[]))
        b.budget_id=record.get('budget_id',b.budget_id)
        b.recovered_processes=list(record.get('recovered_processes',[]));b.unknown_costs_runtime=list(record.get('unknown_costs_runtime',[]))
        return b

    def run_child(self, argv, *, seconds, cwd=None, env=None, memory_bytes=None,
                  stdout=None, stderr=None, supervisor_path=None, binding=None, launch_policy='exec-v1'):
        """Own a process group; bound wall time, sample RSS, reap on all exits.

        Outputs are returned to the caller; native work not reported by the
        child remains unknown, never fabricated as zero exact operations.
        """
        import os, subprocess
        self.check()
        if launch_policy not in ('exec-v1','preloaded-exact-chart-fork-v1'):raise ValueError('child launch policy')
        if stdout==subprocess.PIPE or stderr==subprocess.PIPE:
            raise ValueError('use files for supervised stdout/stderr')
        if seconds<=0:raise ValueError('child quota')
        import math
        if not math.isfinite(seconds):raise ValueError('child quota')
        started=time.monotonic();owner_start=self.elapsed
        limit=min(seconds,self.limit-owner_start)
        # Termination and reaping consume the same allocation. Stop useful
        # execution early instead of starting cleanup at the hard boundary.
        # The final measured check remains authoritative (scheduler stalls or
        # uninterruptible native work can still exceed this reserve).
        cleanup_reserve=min(.25,limit/4)
        execution_limit=limit-cleanup_reserve
        process=None;peak=0;samples=0;reason=None;status='error';psutil=None;handle=None;memory_error=None
        try:
            if launch_policy=='exec-v1':process=subprocess.Popen(argv,cwd=cwd,env=env,start_new_session=True,stdout=stdout,stderr=stderr)
            else:
                from ..evaluation.preloaded_chart import launch
                process=launch(argv,cwd=cwd,env=env,stdout=stdout,stderr=stderr)
            if supervisor_path is not None:
                from .atomic_process_v1 import publish_process
                handle=publish_process(supervisor_path,self,process,started=started,
                                       allocated_seconds=limit,binding=binding)
            try:import psutil
            except (ImportError,OSError) as error:
                psutil=None;memory_error=type(error).__name__+': '+str(error)
            if memory_bytes is not None and psutil is None:
                raise AtomicCapacity('missing_process_memory_capability')
            while process.poll() is None:
                self.check()
                elapsed=time.monotonic()-started
                if elapsed>=execution_limit:raise AtomicDeadline('child_execution_deadline')
                if psutil:
                    try:
                        parent=psutil.Process(process.pid)
                        peak=max(peak,sum(p.memory_info().rss for p in [parent]+parent.children(recursive=True) if p.is_running()))
                        samples+=1
                    except (psutil.Error,OSError) as error:
                        # Restricted /proc can raise builtin PermissionError,
                        # not psutil.AccessDenied. Optional observation stays
                        # unknown; a requested measurement boundary fails closed.
                        memory_error=type(error).__name__+': '+str(error)
                        psutil=None
                        if memory_bytes is not None and process.poll() is None:
                            raise AtomicCapacity('missing_process_memory_capability') from error
                    if memory_bytes is not None and peak>memory_bytes:
                        raise AtomicCapacity('child_memory')
                time.sleep(min(.02,max(.001,execution_limit-elapsed)))
            self.check()
            if time.monotonic()-started>=limit:raise AtomicDeadline('child_deadline')
            status='completed' if process.returncode==0 else 'error'
        except BaseException as exc:
            reason=type(exc).__name__+': '+str(exc)
            status='censored' if isinstance(exc,(AtomicDeadline,AtomicCapacity)) else 'error'
            raise
        finally:
            # An owner alarm may arrive while graceful wait or waitpid runs.
            # Deliver it only after SIGKILL, reap and the measured event. The
            # actual overdue interval remains charged and marked censored.
            previous_mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
            try:
                if process is not None:
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    # Cooperative grace must leave part of the reserve for SIGKILL
                    # and waitpid. Spending the entire remainder here caused real
                    # final-slice overruns for SIGTERM-resistant workers.
                    try:process.wait(timeout=min(.1,cleanup_reserve/2,max(0.,limit-(time.monotonic()-started)-cleanup_reserve/2)))
                    except subprocess.TimeoutExpired:pass
                    # Include reaping and surviving descendants in the same owner interval.
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait()
                event=dict(returncode=None if process is None else process.returncode,
                           seconds=time.monotonic()-started,allocated_seconds=limit,
                           timing_policy='child-wall-including-reap-v2',
                           cleanup_alarm_policy='defer-owner-alarm-through-reap-v1',
                           execution_limit_seconds=execution_limit,cleanup_reserve_seconds=cleanup_reserve,
                           owner_start_seconds=owner_start,owner_end_seconds=self.elapsed,
                           memory_bytes=peak if samples and memory_error is None else None,memory_samples=samples,
                           sampled_rss_lower_bound_bytes=peak if samples else None,memory_unavailable_reason=memory_error,
                           memory_scope='sampled-child-process-group; not certified peak',
                           exact_work=None,status=status,reason=reason,
                           process_handle=handle,wall_accounting='included-in-owner-interval; do-not-add',binding=binding)
                if launch_policy!='exec-v1':event['launch_policy']=launch_policy
                event['within_allocation']=event['seconds']<=limit
                if not event['within_allocation'] and event['status']=='completed':
                    event.update(status='censored',reason='child_cleanup_deadline')
                self.child_events.append(event)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK,previous_mask)
        if not event['within_allocation']:raise AtomicDeadline('child_cleanup_deadline')
        return dict(event)

    def recover_child(self, record, *, trusted_handle, binding):
        from .atomic_process_v1 import recover_process
        return recover_process(self,record,trusted_handle=trusted_handle,binding=binding)



class ParentAtomicBudget(AtomicBudget):
    """P0 receipt ledger adapter. Unknown fields remain outside confirmed ledger."""
    def __init__(self, seconds, *, run_id, binding, limits, owner='P2', **kwargs):
        from ..core.tool_accounting_v1 import new_ledger
        super().__init__(seconds,**kwargs)
        self.ledger=new_ledger(run_id,owner,binding,limits)
        self.unknown_costs=[];self.last_wall_ns=0;self.last_work=0

    def settle_usage(self, *, candidates, peaks):
        from ..core.tool_task_v2 import RESOURCES,digest
        from ..core.tool_accounting_v1 import charge
        wall=int(self.elapsed*1e9)
        usage=dict(wall_ns=wall-self.last_wall_ns,exact_work=self.work-self.last_work,candidates=candidates,**peaks)
        if set(usage)!=set(RESOURCES):raise ValueError('resource fields')
        if any(v is None for v in usage.values()):
            self.unknown_costs.append(dict(wall_ns=wall,usage=usage))
            self.last_wall_ns=wall;self.last_work=self.work
            return None
        event=dict(run_id=self.ledger['run_id'],owner=self.ledger['owner'],binding=self.ledger['binding'],
                   sequence=self.ledger['sequence']+1,usage=usage)
        event['id']=digest(event)
        self.ledger=charge(self.ledger,event,owner=self.ledger['owner'])
        self.last_wall_ns=wall;self.last_work=self.work
        return event


    def checkpoint(self):
        return dict(super().checkpoint(),parent_ledger=self.ledger,unknown_costs=list(self.unknown_costs),
                    last_wall_ns=self.last_wall_ns,last_work=self.last_work)


class AtomicBudgetLease:
    """P1-compatible view of one owner; neither time nor work is reallocated."""
    def __init__(self,owner,seconds):
        import math
        if not math.isfinite(seconds) or seconds<=0:raise ValueError('lease quota')
        owner.check();self.owner=owner;self.started=owner.elapsed
        self.limit=min(float(seconds),max(0.,owner.limit-self.started))
        if self.limit<=0:raise AtomicDeadline('empty_lease')
        from uuid import uuid4
        self.lease_id=uuid4().hex
    @property
    def elapsed(self):return self.owner.elapsed-self.started
    @property
    def remaining(self):return max(0.,min(self.limit-self.elapsed,self.owner.limit-self.owner.elapsed))
    def check(self,work=0):
        self.owner.check()
        if self.elapsed>=self.limit:raise AtomicDeadline('lease_deadline')
        if work:self.owner.check(work)
    def charge(self,work=1):self.check(work)
    @contextmanager
    def phase(self,name):
        self.check()
        with self.owner.phase(name):yield
        self.check()
    def lease(self,seconds):return AtomicBudgetLease(self,seconds)

    def run_child(self,argv,*,seconds,**kwargs):
        """Execute within this lease and every ancestor; owner wall is not recharged.

        stdout/stderr are ordinary Popen file descriptors or open files. Use
        files for potentially large output; PIPE is refused to avoid deadlock.
        """
        import math,subprocess
        if not math.isfinite(seconds) or seconds<=0:raise ValueError('child quota')
        if kwargs.get('stdout')==subprocess.PIPE or kwargs.get('stderr')==subprocess.PIPE:
            raise ValueError('use files for supervised stdout/stderr')
        self.check()
        return self.owner.run_child(argv,seconds=min(seconds,self.remaining),**kwargs)

    def checkpoint(self):
        return dict(schema='atomic-budget-lease-v1',lease_id=self.lease_id,
                    seconds=self.limit,spent=self.elapsed,owner=self.owner.checkpoint())

    @classmethod
    def from_checkpoint(cls,record,*,owner=None):
        import math
        if record['schema']!='atomic-budget-lease-v1':raise ValueError('lease version')
        if any(type(record[k]) not in (int,float) or not math.isfinite(record[k]) or record[k]<0 for k in ('seconds','spent')) or record['seconds']<=0:
            raise ValueError('lease checkpoint budget')
        prior=record['owner']
        if owner is None:
            owner=cls.from_checkpoint(prior) if prior['schema']=='atomic-budget-lease-v1' else AtomicBudget.from_checkpoint(prior)
        actual=owner.checkpoint()
        # Compare the complete chain, including identity, work and ceilings.
        def compatible(old,new):
            if old['schema']!=new['schema']:raise ValueError('lease owner version')
            identity='lease_id' if old['schema']=='atomic-budget-lease-v1' else 'budget_id'
            if identity not in old or old[identity]!=new.get(identity):raise ValueError('lease owner identity')
            if new['seconds']>old['seconds'] or new['spent']<old['spent']:raise ValueError('lease resets parent budget')
            if identity=='lease_id':compatible(old['owner'],new['owner'])
            elif new['spent_work']<old['spent_work'] or new['maximum_work']>old['maximum_work']:raise ValueError('lease resets work budget')
        compatible(prior,actual)
        lease=cls.__new__(cls);lease.owner=owner;lease.limit=record['seconds'];lease.lease_id=record['lease_id']
        # Restored parent time beyond the checkpoint belongs to the lease too.
        lease.started=prior['spent']-record['spent']
        return lease

    def recover_child(self,record,*,trusted_handle,binding):
        return self.owner.recover_child(record,trusted_handle=trusted_handle,binding=binding)
