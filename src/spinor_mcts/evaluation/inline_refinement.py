"""Current-owner exact factor refinement, with no input or result cache."""
import argparse,hashlib,json,time
from pathlib import Path
_REFINE=None


def warm_imports():
    global _REFINE
    if _REFINE is None:
        from .loop_factor_refine import refine_record
        _REFINE=refine_record


def compile_owned_refinement(arguments,lease,stream):
    from ..runtime.blind_contract import require,owned
    started=time.monotonic_ns();contract=require()
    if lease is None:raise ValueError('inline refinement requires the active request lease')
    lease.check();before=lease.elapsed
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    try:args=parser.parse_args(list(map(str,arguments)))
    except SystemExit as error:raise ValueError('unsupported exact-refinement arguments') from error
    source=args.input.resolve();target=owned(args.output)
    if source==target:raise ValueError('refinement cannot overwrite its input')
    declared=None
    try:owned(source)
    except PermissionError:
        declared=contract.get('inputs',{}).get(str(source))
        if declared is None:raise PermissionError('refinement input is neither current-run owned nor declared')
    raw=source.read_bytes();input_sha=hashlib.sha256(raw).hexdigest()
    if declared is not None and declared!=input_sha:raise ValueError('declared refinement input changed')
    warm_imports();lease.check()
    def report(row,elapsed):stream.write((str(row)+' '+str(elapsed)+'\n').encode());stream.flush()
    record=_REFINE(raw,check=lease.check,report=report)
    if record['factor_refinement']['input_sha256']!=input_sha or not record['factor_refinement']['every_factorization_multiplied_back']:raise ValueError('refinement source/multiplyback binding')
    lease.check();data=json.dumps(record).encode();target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_name(target.name+'.inline-tmp')
    try:temporary.write_bytes(data);lease.check();temporary.replace(target)
    finally:
        if temporary.exists():temporary.unlink()
    lease.check();event=dict(schema='native-inline-exact-refinement-event-v1',run_id=contract['run_id'],source=str(source),output=str(target),source_sha256=input_sha,result_sha256=hashlib.sha256(data).hexdigest(),elapsed_ns=time.monotonic_ns()-started,request_elapsed_before=before,request_elapsed_after=lease.elapsed,child_process_started=False,exact_work=None,every_factorization_multiplied_back=True,independent_auditor_unchanged=True)
    stream.write((json.dumps(event,sort_keys=True)+'\n').encode());stream.flush();return record
