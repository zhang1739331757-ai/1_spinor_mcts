"""Versioned source-only execution identity; no CLI or training dependencies."""
import hashlib,json,os,time
from pathlib import Path
SCHEMA='blind-run-contract-v1'
_ACTIVE=None
HISTORICAL=False
FORBIDDEN=('factor_chart','factor_domain','factor_zero','loop_super_cut_native','loop_super_cut_probe','loop_tree_cut_probe','loop_final_delivery','loop_factor_prefix_replay')
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def current():return _ACTIVE

def require():
    if _ACTIVE is None:raise PermissionError('formal execution requires the blind supervisor; environment flags are not authorization')
    return _ACTIVE

def activate(contract):
    global _ACTIVE
    required={'schema','run_id','attempt_id','mode','generic_only','inputs','output','implementation','binding','deadline','total_seconds','prior_consumed_seconds','cgroup'}
    if not required.issubset(contract):raise ValueError('incomplete supervisor contract')
    group=Path(contract['cgroup'])
    if str(os.getpid()) not in (group/'cgroup.procs').read_text().split() or (group/'memory.max').read_text().strip()!='8589934592':raise PermissionError('contract lacks kernel owner identity')
    if contract.get('schema') not in (SCHEMA,'blind-run-contract-v2') or contract.get('mode') not in ('cold','continuation'):raise ValueError('blind contract schema/mode')
    if contract.get('generic_only') is not True:raise ValueError('generic-only required')
    if _ACTIVE is not None and _ACTIVE['run_id']!=contract['run_id']:raise ValueError('run identity changed')
    for name,sha in contract['inputs'].items():
        if file_hash(name)!=sha:raise ValueError('declared input changed')
    if contract['schema']=='blind-run-contract-v2':
        if not {'registry_sha256','broker_enabled'}.issubset(contract):raise ValueError('incomplete v2 registry binding')
    _ACTIVE=contract
    return contract

def require_historical():
    if _ACTIVE is not None or not HISTORICAL:raise PermissionError('historical audit only; no formal candidate export')

def owned(path):
    c=require();p=Path(path).resolve();root=Path(c['output']).resolve()
    if p!=root and root not in p.parents:raise PermissionError('foreign run artifact')
    return p

def bind_directory(path,source):
    p=owned(path);p.mkdir(parents=True,exist_ok=True);marker=p/'.blind-owner.json'
    expected={'schema':SCHEMA,'run_id':require()['run_id'],'source':source,'implementation':require()['implementation']}
    if marker.exists():
        if json.loads(marker.read_text())!=expected:raise PermissionError('foreign cache owner')
    else:
        if any(p.iterdir()):raise PermissionError('unowned pre-existing stage cache')
        marker.write_text(json.dumps(expected,sort_keys=True))
    return expected

def check_resume(path):
    c=require();p=owned(path)
    # Current-run memoization is allowed; cross-attempt imports are supervisor-verified.
    if not p.exists():raise ValueError('missing current-run checkpoint')
    return c['run_id']
