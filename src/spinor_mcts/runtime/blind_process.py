"""Parent-owned cross-root broker; workers exchange data, never commands.

The parent owns the resource lock. Delegates join the parent's cgroup, but
have separate Landlock roots, bootstraps, outputs and input capabilities.
"""
import argparse, json, os, signal, subprocess, time
from pathlib import Path
from .blind_contract import digest, file_hash, require
from .blind_registry import read_record, validate_call, validate_atomic_result


def atomic_record(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def request_call(entry_id, payload, binding, *, sequence, seconds=30):
    """Used by S1/S2 adapters; no executable or filesystem path in payload API."""
    c = require()
    if c.get('schema') != 'blind-run-contract-v2' or not c.get('broker_enabled'):
        raise PermissionError('registered parent broker required')
    mailbox = Path(c['output']) / '.s0/calls'
    request = dict(schema='s0-process-call-v1',run_id=c['run_id'],attempt_id=c['attempt_id'],
        parent_owner=c['attempt_id'],sequence=sequence,registry_sha256=c['registry_sha256'],
        entry_id=entry_id,payload=payload,payload_sha256=digest(payload),binding=binding,seconds=seconds)
    path = mailbox / f'{sequence:06d}.request.json'
    if path.exists():
        raise ValueError('call sequence already used')
    atomic_record(path, request)
    response = mailbox / f'{sequence:06d}.response.json'
    while time.monotonic() < c['deadline']:
        if response.exists():
            result = read_record(response)
            if result['request_sha256'] != digest(request):
                raise ValueError('response binding')
            return result
        time.sleep(.02)
    raise TimeoutError('parent owner deadline')


class ParentBroker:
    def __init__(self, owner, registry, registry_digest, private_root):
        self.owner, self.registry, self.registry_digest = owner, registry, registry_digest
        self.private_root = Path(private_root)
        self.private_root.mkdir(parents=True, exist_ok=False)
        self.mailbox = Path(owner['output']) / '.s0/calls'
        self.mailbox.mkdir()
        self.seen = set()
        self.sequence = 0
        self.receipts = []

    def poll(self):
        for path in sorted(self.mailbox.glob('*.request.json')):
            if path.name in self.seen:
                continue
            self.seen.add(path.name)
            started = time.monotonic()
            result = {'schema':'s0-process-result-v1','status':'rejected','error':None,
                      'request_sha256':None,'sequence':self.sequence,'parent_owner':self.owner['attempt_id'],
                      'run_id':self.owner['run_id'],'registry_sha256':self.registry_digest,
                      'verified_result':None,'charged_to_parent':True}
            try:
                request = read_record(path)
                result['request_sha256'] = digest(request)
                if path.name != f'{self.sequence:06d}.request.json':
                    raise ValueError('request filename/sequence')
                entry = validate_call(request,self.owner,self.registry,self.registry_digest,self.sequence)
                result.update(self.execute(request,entry))
            except (ValueError, PermissionError) as error:
                result.update(status='rejected',error=str(error))
            except TimeoutError as error:
                result.update(status='censored',error=str(error))
            except Exception as error:
                result.update(status='error',error=type(error).__name__+': '+str(error))
            finally:
                result['child_owner_seconds'] = time.monotonic()-started
                self.receipts.append(result)
                atomic_record(self.private_root/f'{self.sequence:06d}.receipt.json',result)
                atomic_record(path.with_name(path.name.replace('.request.','.response.')),result)
                self.sequence += 1

    def execute(self, request, entry):
        from .blind_launch import encode
        remaining = min(request['seconds'],self.owner['deadline']-time.monotonic())
        if remaining <= 0:
            raise TimeoutError('parent budget exhausted before launch')
        child_root = self.private_root/f'call-{self.sequence:06d}'
        child_root.mkdir()
        output = child_root/'output';output.mkdir()
        private = output/'.s0';private.mkdir()
        bootstrap = private/'bootstrap';bootstrap.mkdir()
        (bootstrap/'sitecustomize.py').write_text('from spinor_mcts.runtime.blind_launch import startup\nstartup()\n')
        payload = child_root/'input.json';atomic_record(payload,request['payload'])
        inputs = {str(payload):file_hash(payload),**entry.get('model_files',{})}
        deadline = min(self.owner['deadline'],time.monotonic()+remaining)
        contract = dict(self.owner, schema='blind-run-contract-v2',output=str(output),inputs=inputs,
            implementation=entry['implementation'],entry=entry['entry'],ancestors=[],broker_enabled=False,
            parent_owner=self.owner['attempt_id'],call_sequence=self.sequence,call_binding=entry['binding'],
            deadline=deadline,total_seconds=remaining,prior_consumed_seconds=0.,
            binding=digest(request),mode='cold',attempt_id=self.owner['attempt_id']+f'-c{self.sequence}')
        args = argparse.Namespace(input=payload,output=output,seconds=remaining)
        request_path = private/'request.json'
        atomic_record(request_path,{'contract':contract,'args':encode(args)})
        paths = [str(bootstrap),entry['source_root']]
        if entry.get('dependency_root'):
            paths.insert(1,entry['dependency_root'])
        env = {k:v for k,v in os.environ.items() if k in ('PATH','LANG','LC_ALL','XDG_RUNTIME_DIR','DBUS_SESSION_BUS_ADDRESS')}
        env.update(PYTHONPATH=os.pathsep.join(paths),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
                   SPINOR_RUN_REQUEST=str(request_path),SPINOR_GENERIC_ONLY='1',OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR=str(private),XDG_CACHE_HOME=str(private/'cache'))
        # Parent is outside the cgroup; join before any child Python executes.
        code='import sys;assert sys.stdin.buffer.read(1)==b\"1\";sys.path[:0]='+repr(paths)+';from spinor_mcts.runtime.blind_launch import child;child()'
        status='error';returncode=None;cleanup_error=None
        group_file=Path(self.owner['cgroup'])/'cgroup.procs'
        original_pids=set(group_file.read_text().split())
        with (child_root/'worker.log').open('w') as log:
            proc = subprocess.Popen([entry['python'],'-B','-I','-c',code],env=env,stdout=log,stderr=subprocess.STDOUT,close_fds=True,start_new_session=True,stdin=subprocess.PIPE)
            try:
                attached=subprocess.run(['/usr/bin/busctl','--user','call','org.freedesktop.systemd1','/org/freedesktop/systemd1','org.freedesktop.systemd1.Manager','AttachProcessesToUnit','ssau',Path(self.owner['cgroup']).name,'','1',str(proc.pid)],capture_output=True,timeout=max(.001,min(2,deadline-time.monotonic())))
                if attached.returncode or str(proc.pid) not in group_file.read_text().split():
                    raise RuntimeError('missing_capability: systemd delegate attachment: '+attached.stderr.decode(errors='replace'))
                proc.stdin.write(b'1');proc.stdin.flush();proc.stdin.close()
                returncode=proc.wait(timeout=max(.001,deadline-time.monotonic()))
                status='completed' if returncode==0 else 'error'
            except subprocess.TimeoutExpired:
                status='censored'
            finally:
                try:
                    # Dedicated process group also contains normally spawned grandchildren.
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                for pid in set(group_file.read_text().split())-original_pids:
                    try:os.kill(int(pid),signal.SIGKILL)
                    except ProcessLookupError:pass
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    cleanup_error='delegate process group did not terminate'
        base=dict(status=status,returncode=returncode,error=cleanup_error,
                  implementation=entry['implementation'],entry_id=request['entry_id'],deadline=deadline,
                  binding=request['binding'],payload_sha256=request['payload_sha256'])
        if cleanup_error:
            base['status']='error'
        if base['status']!='completed':
            return base
        result=read_record(output/entry['result_file'])
        if entry['kind']=='physical_validator':
            if result.get('bundle_sha256')!=request['payload_sha256'] or result.get('exact_replay') is not True or result.get('physical_ready') is not True or result.get('validator',{}).get('implementation')!=entry['implementation']:
                raise ValueError('validator result identity/math rejection')
        else:
            # Business adapters must supply a schema and explicit output allowlist.
            if entry['kind']=='atomic_worker':validate_atomic_result(result,entry['binding'])
            if result.get('schema')!=entry['output_schema']:
                raise ValueError('delegate result schema')
        base['verified_result']={k:result[k] for k in entry['return_fields'] if k in result}
        return base
