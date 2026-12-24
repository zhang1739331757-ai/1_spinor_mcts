"""Owned source-only algebra subprocess protocol, separate from Native direct.

No case identifier, process information, answer target, explicit chart/axis or
historical trajectory is accepted.  The caller must supply the complete guards
of the actual action prefix, including canceled intermediate denominators.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import platform
import secrets
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spinor_mcts.dataio.cut_dag import CutDAG
from spinor_simplify.core.kernel import legacy_algebra as algebra

SCHEMA = 'source-algebra-invocation-v1'
STEP_FIELDS = frozenset(('kind','source','endpoint','artifact','invocation_sha256','domain_guards'))
ARTIFACT_NAMES = ('input.json','config.json','INVOCATION.json','endpoint.json','proof.json',
                  'local-domain.json','result.json','CHILD_EXIT.json','BINDING.json')
MAX_FILE_BYTES = 64*1024**2
MAX_CLOSURE_BYTES = 128*1024**2
PORTABLE_SHA = '0d83df77222393243bdcf2762c3e94eb4a4be8c7953fcce01dffbef9f919b21f'
SETUP_SHA = '4649c338a2df39826533dec27e806483709ab5c5d7b6663e30f3e4777f0f8e6d'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path,check=lambda:None):
    path=Path(path);before=path.stat();h=hashlib.sha256()
    if before.st_size>MAX_FILE_BYTES:raise ValueError('bounded artifact size exceeded')
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024**2),b''):check();h.update(chunk)
    after=path.stat()
    if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):
        raise ValueError('artifact changed while hashing')
    check();return h.hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def write_new(path,value):
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)>MAX_FILE_BYTES:raise ValueError('bounded artifact size exceeded')
    with Path(path).open('xb') as stream:stream.write(raw)


def _positive(value):return type(value) in (int,float) and math.isfinite(value) and value>0


_FALLBACK_BOOT_ID = str(uuid.uuid4())
_FALLBACK_START_NS = time.time_ns()


def _boot():
    if platform.system() == 'Linux':
        boot_path = Path('/proc/sys/kernel/random/boot_id')
        if boot_path.is_file():
            return boot_path.read_text().strip()
    return _FALLBACK_BOOT_ID


def _identity():
    if platform.system() == 'Linux':
        stat_path = Path('/proc/self/stat')
        if stat_path.is_file():
            fields = stat_path.read_text().rsplit(')', 1)[1].split()
            return dict(pid=os.getpid(), start_ticks=int(fields[19]), boot_id=_boot())
    return dict(pid=os.getpid(), start_ticks=_FALLBACK_START_NS, boot_id=_boot())


def _metadata(dag):return {k:v for k,v in dag.record.items() if k not in ('nodes','root')}


def canonical_guards(source,guards):
    if type(guards) is not list or len(guards)>4096:raise ValueError('bounded explicit prefix guards required')
    unique={}
    for raw in guards:
        guard=CutDAG(raw)
        if _metadata(guard)!=_metadata(source):raise ValueError('foreign prefix guard context')
        unique[guard.digest]=guard.record
    return [unique[key] for key in sorted(unique)]


def _dependencies(check=lambda:None):
    from spinor_mcts.search.experimental import general_spinor_chart_v2_2, rational_residue_lift_v1, partial_fractions_v1
    from spinor_simplify.core.kernel import bracket_contractions, presentation_metric
    from spinor_egraph_mcts import certificate
    paths=[Path(__file__),Path(algebra.__file__),Path(bracket_contractions.__file__),
           Path(certificate.__file__),Path(presentation_metric.__file__),Path(__file__).resolve().parent/'term_metrics.py',*(Path(m.__file__) for m in
        (general_spinor_chart_v2_2,rational_residue_lift_v1,partial_fractions_v1))]
    # Relative names bind the new actual-file runtime; no previous checkout is imported.
    return {str(p.resolve().relative_to(ROOT)):sha(p,check) for p in paths}


def _regular(run,name):
    relative=Path(name)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('owned relative artifact required')
    path=run/relative
    if not path.is_file() or not path.resolve().is_relative_to(run.resolve()):raise ValueError('missing owned artifact')
    cursor=path
    while cursor!=run:
        if cursor.is_symlink():raise ValueError('artifact aliases refused')
        cursor=cursor.parent
    if path.stat().st_size>MAX_FILE_BYTES:raise ValueError('bounded artifact size exceeded')
    return path


def _step(step):
    if (type(step) is not dict or set(step)-{'origin'}!=STEP_FIELDS
            or step.get('kind')!='source_algebra'):
        raise ValueError('closed source_algebra step required')


def artifact_files(run,step,check=lambda:None):
    _step(step);run=Path(run);folder=Path(step['artifact'])
    if folder.is_absolute() or '..' in folder.parts:raise ValueError('foreign algebra artifact')
    files={str(folder/name):_regular(run,str(folder/name)) for name in ARTIFACT_NAMES}
    check()
    if sum(p.stat().st_size for p in files.values())>MAX_CLOSURE_BYTES:raise ValueError('bounded algebra closure exceeded')
    return files


def _domain(source,endpoint,replay,check):
    from spinor_egraph_mcts.domain_witness import common_point
    domains=[(CutDAG(item['source']),item['chart'],item['point']) for item in replay['projective_domain_sources']]
    guards=[CutDAG(g) for g in replay['retained_guards']]
    witness=common_point(domains,[source,endpoint],guards,check=check,allow_covariant_orbit=False)
    if witness.get('accepted') is not True or witness.get('exact_common_domain_nonempty') is not True:
        raise ValueError('local common nonzero domain unproved')
    return witness


def bind_artifact(run,step,*,prefix_guards,check=lambda:None,require_current_identity=False):
    """Bind published invocation bytes; fresh mathematical replay is separate."""
    files=artifact_files(run,step,check);run=Path(run);folder=run/step['artifact']
    records={name:read(files[str(Path(step['artifact'])/name)]) for name in ARTIFACT_NAMES}
    packet,config,invocation,proof,result,exit_record,binding=(records[n] for n in
        ('input.json','config.json','INVOCATION.json','proof.json','result.json','CHILD_EXIT.json','BINDING.json'))
    source,endpoint=CutDAG(step['source']),CutDAG(step['endpoint'])
    guards=canonical_guards(source,prefix_guards)
    if (set(packet)!={'schema','source_dag','source_nonzero_guards'} or packet['schema']!='source-algebra-input-v1'
            or packet['source_dag']!=source.record or packet['source_nonzero_guards']!=guards
            or records['endpoint.json']!=endpoint.record):raise ValueError('actual algebra source/endpoint/prefix guards differ')
    _config(config)
    if (set(invocation)!={'schema','nonce','input_sha256','config_sha256','source','prefix_guards_sha256',
            'directory_device_inode','dependencies','clock'} or invocation['schema']!=SCHEMA
            or not isinstance(invocation['nonce'],str) or len(invocation['nonce'])!=32):
        raise ValueError('closed algebra invocation required')
    if invocation['dependencies']!=_dependencies(check):raise ValueError('algebra implementation/runtime differs')
    clock=invocation['clock']
    if (set(clock)!={'boot_id','cutoff_monotonic','cutoff_unix'}
            or not _positive(clock['cutoff_monotonic']) or not _positive(clock['cutoff_unix'])):
        raise ValueError('closed finite invocation clock required')
    if invocation['source']!=source.digest or invocation['prefix_guards_sha256']!=digest(guards):
        raise ValueError('invocation current source/guard binding differs')
    if (sha(folder/'input.json',check)!=invocation['input_sha256']
            or sha(folder/'config.json',check)!=invocation['config_sha256']
            or sha(folder/'INVOCATION.json',check)!=step['invocation_sha256']):
        raise ValueError('algebra input/config/invocation bytes differ')
    expected_result={'schema','status','source','endpoint','method','invocation_sha256','proof_sha256','domain_sha256','child_identity'}
    if set(result)!=expected_result or result['schema']!='source-algebra-result-v1' or result['status']!='local_verified':
        raise ValueError('complete positive algebra result required')
    if (result['source']!=source.digest or result['endpoint']!=endpoint.digest or result['method']!=config['method']
            or result['invocation_sha256']!=step['invocation_sha256'] or proof.get('method')!=config['method']
            or result['proof_sha256']!=sha(folder/'proof.json',check)
            or result['domain_sha256']!=sha(folder/'local-domain.json',check)):
        raise ValueError('algebra result/proof source binding differs')
    if canonical_guards(source,proof['retained_guards'])!=step['domain_guards']:
        raise ValueError('selected tool guards differ')
    child=result['child_identity'];pid=exit_record.get('process_identity') or {}
    if (exit_record.get('returncode')!=0 or exit_record.get('reason') is not None
            or exit_record.get('cleanup',{}).get('verified') is not True
            or set(child)!={'pid','start_ticks','boot_id'}
            or any(child.get(k)!=pid.get(k) for k in ('pid','start_ticks'))
            or child['boot_id']!=clock['boot_id'] or child['boot_id']!=exit_record.get('boot_id')):
        raise ValueError('same child identity/clean exit/cleanup unverified')
    if (not _positive(exit_record.get('finished_monotonic'))
            or exit_record['finished_monotonic']>clock['cutoff_monotonic']
            or not _positive(exit_record.get('phase_deadline_monotonic'))
            or exit_record['phase_deadline_monotonic']>clock['cutoff_monotonic']):
        raise ValueError('algebra child exceeded inherited tool cutoff')
    if (records['local-domain.json'].get('accepted') is not True
            or records['local-domain.json'].get('exact_common_domain_nonempty') is not True
            or records['local-domain.json'].get('identity_verified_by_this_point') is not False):
        raise ValueError('domain witness cannot replace identity')
    expected_binding={'schema','accepted','source','endpoint','method','invocation_sha256',
                      'prefix_guards_sha256','domain_guards_sha256','directory_device_inode','files_sha256','bound_monotonic'}
    if set(binding)!=expected_binding or binding['schema']!='source-algebra-parent-binding-v1' or binding['accepted'] is not True:
        raise ValueError('closed parent invocation binding required')
    if (not _positive(binding['bound_monotonic'])
            or not exit_record['finished_monotonic']<=binding['bound_monotonic']<=clock['cutoff_monotonic']):
        raise ValueError('parent binding outside inherited tool cutoff')
    if any(binding[k]!=v for k,v in dict(source=source.digest,endpoint=endpoint.digest,method=config['method'],
            invocation_sha256=step['invocation_sha256'],prefix_guards_sha256=digest(guards),
            domain_guards_sha256=digest(step['domain_guards']),directory_device_inode=invocation['directory_device_inode']).items()):
        raise ValueError('parent source/endpoint/guard/invocation differs')
    manifest={name:sha(folder/name,check) for name in ARTIFACT_NAMES if name!='BINDING.json'}
    if binding['files_sha256']!=manifest:raise ValueError('published algebra evidence changed')
    if require_current_identity and invocation['directory_device_inode']!=[folder.stat().st_dev,folder.stat().st_ino]:
        raise ValueError('original invocation directory identity differs')
    check();return dict(binding=binding,proof=proof,configuration=config,packet=packet,
                        files_sha256=manifest,domain_guards=step['domain_guards'])


def replay_step(run,step,*,prefix_guards,deadline):
    if not _positive(deadline):raise ValueError('finite inherited audit deadline required')
    def check():
        if time.monotonic()>=deadline:raise TimeoutError('source algebra replay budget exhausted')
    bound=bind_artifact(run,step,prefix_guards=prefix_guards,check=check)
    source,endpoint=CutDAG(step['source']),CutDAG(step['endpoint'])
    replay=algebra.verify(source,endpoint,canonical_guards(source,prefix_guards),bound['proof'],deadline=deadline)
    replay['retained_guards']=canonical_guards(source,replay['retained_guards'])
    if replay['retained_guards']!=step['domain_guards']:raise ValueError('fresh selected algebra guards differ')
    replay['invocation_binding']=bound['binding'];check();return replay


def _config(config):
    if (type(config) is not dict or set(config)!={'schema','method','compute_seconds'}
            or config['schema']!='source-algebra-config-v1' or config['method'] not in algebra.METHODS
            or not _positive(config['compute_seconds']) or config['compute_seconds']>600):
        raise ValueError('closed source-only method and bounded compute time required')


def _compute_child(folder):
    folder=Path(folder);packet=read(folder/'input.json');config=read(folder/'config.json');_config(config)
    invocation=read(folder/'INVOCATION.json');clock=invocation['clock']
    if clock['boot_id']!=_boot() or invocation['dependencies']!=_dependencies():raise ValueError('child runtime/boot binding differs')
    if (sha(folder/'input.json')!=invocation['input_sha256'] or sha(folder/'config.json')!=invocation['config_sha256']
            or invocation['directory_device_inode']!=[folder.stat().st_dev,folder.stat().st_ino]):
        raise ValueError('child admission bytes/identity differ')
    if set(packet)!={'schema','source_dag','source_nonzero_guards'} or packet['schema']!='source-algebra-input-v1':
        raise ValueError('closed source-only child input required')
    source=CutDAG(packet['source_dag']);guards=canonical_guards(source,packet['source_nonzero_guards'])
    if packet['source_nonzero_guards']!=guards or source.digest!=invocation['source'] or digest(guards)!=invocation['prefix_guards_sha256']:
        raise ValueError('child source/prefix guards differ')
    if not _positive(clock['cutoff_monotonic']) or not _positive(clock['cutoff_unix']):raise ValueError('finite child clock required')
    cutoff=min(clock['cutoff_monotonic']-3.,time.monotonic()+config['compute_seconds'],
               time.monotonic()+max(0.,clock['cutoff_unix']-time.time())-3.)
    def check():
        if time.monotonic()>=cutoff:raise TimeoutError('source algebra computation deadline')
    result=algebra.propose(source,guards,method=config['method'],deadline=cutoff-1.)
    check()
    if result['status']!='identity_verified_domain_pending':
        write_new(folder/'result.json',dict(schema='source-algebra-unknown-v1',status=result['status'],
            reason=result.get('reason'),source=source.digest,endpoint=source.record));return
    endpoint=CutDAG(result['endpoint']);witness=_domain(source,endpoint,result['replay'],check)
    write_new(folder/'endpoint.json',endpoint.record);write_new(folder/'proof.json',result['proof'])
    write_new(folder/'local-domain.json',witness)
    check()
    if sha(folder/'input.json')!=invocation['input_sha256'] or sha(folder/'config.json')!=invocation['config_sha256']:
        raise ValueError('child admission changed before publication')
    write_new(folder/'result.json',dict(schema='source-algebra-result-v1',status='local_verified',source=source.digest,
        endpoint=endpoint.digest,method=config['method'],invocation_sha256=sha(folder/'INVOCATION.json'),
        proof_sha256=sha(folder/'proof.json'),domain_sha256=sha(folder/'local-domain.json'),child_identity=_identity()))
    check()


def child_main(folder):
    """Expected lack of a proved candidate is an explicit preserved-source result."""
    folder=Path(folder)
    try:
        _compute_child(folder)
    except (TimeoutError,algebra.ExpansionLimit,algebra.RationalBudgetExceeded) as error:
        if (folder/'result.json').exists():raise
        packet=read(folder/'input.json');source=CutDAG(packet['source_dag'])
        write_new(folder/'result.json',dict(schema='source-algebra-unknown-v1',status='censored',
            reason=str(error),source=source.digest,endpoint=source.record))


class _ToolOwner:
    def __init__(self,seconds,deadline):
        self.start=time.monotonic();self.cutoff=min(deadline,self.start+seconds)
        self.absolute=time.time()+max(0.,self.cutoff-self.start)
    def check(self,reserve=0.):
        self.cutoff=min(self.cutoff,time.monotonic()+max(0.,self.absolute-time.time()))
        if time.monotonic()+reserve>=self.cutoff:raise TimeoutError('source algebra complete tool slot exhausted')


def _portable():
    # Import only pinned utility definitions from this new checkout. Never use
    # its historical Owner/setup/master constants or execution entrypoints.
    directory=ROOT/'provenance/sixpoint_control'
    if not (directory/'portable_owner.py').is_file() or not (directory/'setup_slotrepair.py').is_file():
        raise RuntimeError(
            'Legacy subprocess helper source_algebra._portable() is an internal historical harness '
            'and is not part of the public spinor-simplify CLI/API (use spinor-simplify --sandbox instead).'
        )
    for name,expected in (('portable_owner.py',PORTABLE_SHA),('setup_slotrepair.py',SETUP_SHA)):
        if sha(directory/name)!=expected:raise ValueError('pinned process utility differs')
    # The Landlock worker can read these two files but cannot list their
    # directory. Resolve both by exact filename, including the helper's
    # ordinary sibling import, without granting access to owner metadata.
    setup_spec=importlib.util.spec_from_file_location('setup_slotrepair',directory/'setup_slotrepair.py')
    setup=importlib.util.module_from_spec(setup_spec)
    setup_spec.loader.exec_module(setup)
    previous=sys.modules.get('setup_slotrepair')
    old_path=sys.path[:]
    try:
        sys.modules['setup_slotrepair']=setup
        spec=importlib.util.spec_from_file_location('source_algebra_process_utility',directory/'portable_owner.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:]=old_path
        if previous is None:
            sys.modules.pop('setup_slotrepair',None)
        else:
            sys.modules['setup_slotrepair']=previous
    if module.setup is not setup:raise ValueError('foreign process helper setup module')
    return module


def _invoke(source,prefix_guards,folder,owner_output,*,method,seconds,deadline):
    """One hard subprocess slot, including preparation, proof, cleanup and bind."""
    if method not in algebra.METHODS or not _positive(seconds) or not _positive(deadline):
        raise ValueError('explicit source method and finite owner slot required')
    began=time.monotonic();owner=_ToolOwner(seconds,deadline)
    folder,owner_output=Path(folder),Path(owner_output)
    if owner.cutoff-time.monotonic()<=12.:
        return dict(tool_kind='source_algebra',method=method,source=source.digest,endpoint=source.record,
            source_C=source.stats()['expanded_structure_nodes'],endpoint_C=source.stats()['expanded_structure_nodes'],
            artifact=str(folder.relative_to(owner_output)),invocation_sha256=None,
            domain_guards=canonical_guards(source,prefix_guards),binding_artifact=None,binding_sha256=None,
            bound_for_search=False,strict_gain=False,verified_gain=False,unknown=True,finite_scan_complete=False,
            status='censored',reason='insufficient complete algebra tool slot',charged_seconds=time.monotonic()-began)
    if folder.exists() or not folder.parent.resolve().is_relative_to(owner_output.resolve()):
        raise ValueError('new owned algebra folder required')
    folder.mkdir();guards=canonical_guards(source,prefix_guards)
    packet=dict(schema='source-algebra-input-v1',source_dag=source.record,source_nonzero_guards=guards)
    compute=min(600.,owner.cutoff-time.monotonic()-10.)
    config=dict(schema='source-algebra-config-v1',method=method,compute_seconds=compute);_config(config)
    write_new(folder/'input.json',packet);write_new(folder/'config.json',config)
    invocation=dict(schema=SCHEMA,nonce=secrets.token_hex(16),input_sha256=sha(folder/'input.json',owner.check),
        config_sha256=sha(folder/'config.json',owner.check),source=source.digest,prefix_guards_sha256=digest(guards),
        directory_device_inode=[folder.stat().st_dev,folder.stat().st_ino],dependencies=_dependencies(owner.check),
        clock=dict(boot_id=_boot(),cutoff_monotonic=owner.cutoff,cutoff_unix=owner.absolute))
    write_new(folder/'INVOCATION.json',invocation)
    portable=_portable();portable.enable_subreaper()
    processes=portable.load_module('source_algebra_owned_processes',ROOT/'runtime/lib/python3.10/site-packages/spinor_egraph_mcts/process_cleanup.py')
    if any(pid!=os.getpid() and row['state'] not in ('Z','X') for pid,row in processes.owned_processes(os.getpid()).items()):
        raise ValueError('source algebra owner requires no concurrent child')
    class Guard:
        def check(self,**unused):owner.check()
    exit_record={}
    command=[sys.executable,'-I','-B',str(Path(__file__).resolve()),'--child',str(folder)]
    try:
        portable.run_child(command,owner=owner,guard=Guard(),processes=processes,
            seconds=min(compute,owner.cutoff-time.monotonic()-8.),log_path=folder/'child.log',
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),cwd=folder,record=exit_record,scope_output=folder)
    except TimeoutError:
        if not exit_record:
            exit_record.update(status='not_started',returncode=None,reason='owner_budget_before_spawn',
                cleanup=dict(verified=True,no_child_started=True))
        raise
    except RuntimeError:
        if (exit_record.get('cleanup',{}).get('verified') is not True
                or not str(exit_record.get('reason','')).startswith('TimeoutError:')):
            raise
    finally:
        write_new(folder/'CHILD_EXIT.json',exit_record)
    observation=dict(tool_kind='source_algebra',method=method,source=source.digest,endpoint=source.record,
        source_C=source.stats()['expanded_structure_nodes'],endpoint_C=source.stats()['expanded_structure_nodes'],
        artifact=str(folder.relative_to(owner_output)),invocation_sha256=sha(folder/'INVOCATION.json'),
        domain_guards=guards,binding_artifact=None,binding_sha256=None,bound_for_search=False,
        strict_gain=False,verified_gain=False,unknown=True,finite_scan_complete=False,
        status='unknown',charged_seconds=time.monotonic()-began)
    result=read(folder/'result.json') if (folder/'result.json').is_file() else {}
    if exit_record.get('returncode')!=0 or exit_record.get('reason') or result.get('status')!='local_verified':
        timeout=(exit_record.get('reason')=='phase_budget_exhausted'
                 or str(exit_record.get('reason','')).startswith('TimeoutError:'))
        observation.update(status=result.get('status','censored' if timeout else 'unknown'),
            reason=result.get('reason',exit_record.get('reason')))
        owner.check();observation['charged_seconds']=time.monotonic()-began;return observation
    endpoint=CutDAG(read(folder/'endpoint.json'));proof=read(folder/'proof.json')
    domain_guards=canonical_guards(source,proof['retained_guards'])
    step=dict(kind='source_algebra',source=source.record,endpoint=endpoint.record,artifact=observation['artifact'],
        invocation_sha256=observation['invocation_sha256'],domain_guards=domain_guards)
    manifest={name:sha(folder/name,owner.check) for name in ARTIFACT_NAMES if name!='BINDING.json'}
    binding=dict(schema='source-algebra-parent-binding-v1',accepted=True,source=source.digest,endpoint=endpoint.digest,
        method=method,invocation_sha256=step['invocation_sha256'],prefix_guards_sha256=digest(guards),
        domain_guards_sha256=digest(domain_guards),directory_device_inode=invocation['directory_device_inode'],
        files_sha256=manifest,bound_monotonic=time.monotonic())
    write_new(folder/'BINDING.json',binding)
    bind_artifact(owner_output,step,prefix_guards=guards,check=owner.check,require_current_identity=True)
    gain=endpoint.stats()['expanded_structure_nodes']<source.stats()['expanded_structure_nodes']
    observation.update(endpoint=endpoint.record,endpoint_C=endpoint.stats()['expanded_structure_nodes'],domain_guards=domain_guards,
        binding_artifact=str((folder/'BINDING.json').relative_to(owner_output)),binding_sha256=sha(folder/'BINDING.json',owner.check),
        bound_for_search=True,strict_gain=gain,verified_gain=gain,unknown=False,status='local_verified')
    owner.check();observation['charged_seconds']=time.monotonic()-began;return observation


def invoke(source,prefix_guards,folder,owner_output,*,method,seconds,deadline):
    if method not in algebra.METHODS or not _positive(seconds) or not _positive(deadline):
        raise ValueError('explicit source method and finite owner slot required')
    began=time.monotonic()
    old_handler=signal.getsignal(signal.SIGALRM);old_timer=signal.getitimer(signal.ITIMER_REAL)
    cutoff=min(deadline,began+seconds)
    if old_timer[0]:cutoff=min(cutoff,began+old_timer[0])
    def expired(*unused):raise TimeoutError('complete source algebra wrapper deadline')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.001,cutoff-time.monotonic()))
    try:
        return _invoke(source,prefix_guards,folder,owner_output,method=method,seconds=seconds,deadline=cutoff)
    except TimeoutError as error:
        # run_child always completes identity-safe cleanup in its finally block
        # before propagating a timeout. Preparation/publication timeouts have no
        # live child; never promote a previously prepared candidate after expiry.
        folder=Path(folder);owner_output=Path(owner_output)
        exit_path=folder/'CHILD_EXIT.json'
        if exit_path.exists() and read(exit_path).get('cleanup',{}).get('verified') is not True:
            raise RuntimeError('algebra timeout cleanup is unverified') from error
        return dict(tool_kind='source_algebra',method=method,source=source.digest,endpoint=source.record,
            source_C=source.stats()['expanded_structure_nodes'],endpoint_C=source.stats()['expanded_structure_nodes'],
            artifact=str(folder.relative_to(owner_output)),invocation_sha256=sha(folder/'INVOCATION.json') if (folder/'INVOCATION.json').exists() else None,
            domain_guards=canonical_guards(source,prefix_guards),binding_artifact=None,binding_sha256=None,
            bound_for_search=False,strict_gain=False,verified_gain=False,unknown=True,finite_scan_complete=False,
            status='censored',reason=str(error),charged_seconds=time.monotonic()-began)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)
        if old_timer[0]:
            signal.setitimer(signal.ITIMER_REAL,max(.001,began+old_timer[0]-time.monotonic()),old_timer[1])


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--child':raise SystemExit('only explicit owned child mode is supported')
    child_main(Path(sys.argv[2]))
