"""Exact current-owner map compilation under the existing request lease.

Only process startup changes. Each input is freshly read and hashed; the same
producer recomputes all coefficients, and independent native auditors still
verify the resulting map and domain. No map/result cache or new endpoint is
introduced here.
"""
import argparse,hashlib,json,time
from pathlib import Path

_BUILD_MAP=None

def warm_imports():
    global _BUILD_MAP
    if _BUILD_MAP is None:
        from .loop_minor_map import build_map
        _BUILD_MAP=build_map

def parse_arguments(arguments):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--physical-infinity',type=int)
    parser.add_argument('--pivot-columns',type=int,nargs='+')
    try:return parser.parse_args(list(map(str,arguments)))
    except SystemExit as error:raise ValueError('unsupported exact-map compiler arguments') from error

def compile_owned_map(arguments,lease,stream):
    from ..runtime.blind_contract import require,owned
    started=time.monotonic_ns();contract=require()
    if lease is None:raise ValueError('inline map requires the active request lease')
    lease.check();before=lease.elapsed;args=parse_arguments(arguments)
    source=args.source.resolve();target=owned(args.output)
    if source==target:raise ValueError('map output cannot overwrite its source')
    declared=None
    try:owned(source)
    except PermissionError:
        declared=contract.get('inputs',{}).get(str(source))
        if declared is None:raise PermissionError('map source is neither current-run owned nor declared')
    raw=source.read_bytes();input_sha=hashlib.sha256(raw).hexdigest()
    if declared is not None and declared!=input_sha:raise ValueError('declared map input changed')
    warm_imports();lease.check()
    record,diagnostic=_BUILD_MAP(raw,physical_infinity=args.physical_infinity,pivot_columns=args.pivot_columns)
    if record['input_sha256']!=input_sha:raise ValueError('fresh map source binding')
    lease.check();data=json.dumps(record,indent=2).encode();target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.inline-tmp')
    try:temporary.write_bytes(data);lease.check();temporary.replace(target)
    finally:
        if temporary.exists():temporary.unlink()
    lease.check();event=dict(schema='native-inline-exact-map-event-v1',run_id=contract['run_id'],
        source_sha256=input_sha,certificate_sha256=hashlib.sha256(data).hexdigest(),
        source=str(source),output=str(target),elapsed_ns=time.monotonic_ns()-started,
        request_elapsed_before=before,request_elapsed_after=lease.elapsed,
        child_process_started=False,exact_work=None,independent_auditor_unchanged=True)
    stream.write((json.dumps(event,sort_keys=True)+'\n').encode());stream.flush()
    return record
