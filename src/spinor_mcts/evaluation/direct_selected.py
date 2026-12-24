"""Closed source-bound selected-region service under the existing formal owner."""
import hashlib,json
from ..runtime.blind_contract import require
from ..dataio.bridge_regions import selected_region
from ..core.tool_task_v2 import ToolSpec,RESOURCES
from .direct_tools import VERSION
from ..dataio.factor_trace import atomic_json


def execute_selected(service,source,carrier,path,method,seconds,budget,*,parameters=None):
    owner=require();budget.check();raw=path.read_bytes()
    if owner['inputs'].get(str(path.resolve()))!=hashlib.sha256(raw).hexdigest():raise ValueError('selected request is not an immutable supervisor input')
    request=json.loads(raw)
    if type(request) is not dict:raise ValueError('closed selected request object required')
    if request.get('schema')=='direct-selected-region-batch-request-v1':
        return execute_batch(service,source,carrier,request,method,seconds,budget,parameters=parameters)
    if type(request) is not dict or set(request)!={'schema','source','selection','region'} or request['schema']!='direct-selected-region-request-v1' or request['source']!=source.digest:raise ValueError('selected request source/schema differs')
    region=selected_region(source,request['selection'],carrier=carrier,check=budget.check)
    if region!=request['region']:raise ValueError('selected request full actual context differs')
    parameters={} if parameters is None else dict(parameters)
    if method!='chart' and parameters:raise ValueError('non-chart selected parameters must be empty')
    if method=='chart':
        allowed={'direction','execution_policy','coefficient_order','coordinate_depth','maximum_terms'}
        if set(parameters)-allowed or parameters.get('direction','auto') not in ('auto','angle','square') or parameters.get('execution_policy','legacy-v30') not in ('legacy-v30','measured-chunks-v1') or parameters.get('coefficient_order','source') not in ('source','structure-ascending') or type(parameters.get('coordinate_depth',2)) is not int or parameters.get('coordinate_depth',2) not in (2,3) or type(parameters.get('maximum_terms',2000000)) is not int or parameters.get('maximum_terms',2000000) not in (2000000,8000000,16000000):raise ValueError('closed selected chart parameters')
    limits={k:0 for k in RESOURCES};limits.update(wall_ns=int(seconds*1e9),exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=parameters.get('maximum_terms',2000000),candidates=4096)
    spec=ToolSpec(method,VERSION,'native-factor-dag',parameters,[region['id']],'standard',limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
    result=service.apply(dict(run_id=service.run_id,source=source.record,region=region,tool_spec=spec),budget)
    complete=result['status'] in ('completed_no_improvement','completed_improvement','completed')
    report=dict(schema='direct-selected-region-report-v1',status='selected_region_completed' if complete else 'selected_region_incomplete',events=[result],roots=[dict(root=source.digest,enumeration_complete=False,selected_region_only=True,region=region['id'])],complete_full_scan=False,platform_certified=False)
    atomic_json(service.output/'selected-report.json',report);return report


def execute_batch(service,source,carrier,request,method,seconds,budget,*,parameters=None):
    """Serial current-root execution; source changes terminate the batch."""
    if set(request)!={'schema','source','items'} or request['source']!=source.digest:
        raise ValueError('closed selected batch source binding')
    items=request['items']
    if type(items) is not list or not 1<=len(items)<=256:raise ValueError('explicit complete batch capacity')
    regions=[]
    for item in items:
        budget.check()
        if type(item) is not dict or set(item)!={'selection','region'}:raise ValueError('closed batch region item')
        region=selected_region(source,item['selection'],carrier=carrier,check=budget.check)
        if region!=item['region']:raise ValueError('batch actual full context differs')
        regions.append(region)
    if len({r['id'] for r in regions})!=len(regions):raise ValueError('duplicate selected batch region')
    parameters={} if parameters is None else dict(parameters)
    if method not in ('closure','factor','chart'):raise ValueError('closed batch method')
    if method!='chart' and parameters:raise ValueError('non-chart selected parameters must be empty')
    if method=='chart':
        allowed={'direction','execution_policy','coefficient_order','coordinate_depth','maximum_terms'}
        if set(parameters)-allowed or parameters.get('direction','auto') not in ('auto','angle','square') or parameters.get('execution_policy','legacy-v30') not in ('legacy-v30','measured-chunks-v1') or parameters.get('coefficient_order','source') not in ('source','structure-ascending') or type(parameters.get('coordinate_depth',2)) is not int or parameters.get('coordinate_depth',2) not in (2,3) or type(parameters.get('maximum_terms',2000000)) is not int or parameters.get('maximum_terms',2000000) not in (2000000,8000000,16000000):raise ValueError('closed selected batch chart parameters')
    events=[];reason=None
    for region in regions:
        budget.check()
        # Leave publication time; an unstarted item remains unknown/pending.
        if budget.limit-budget.elapsed<=seconds+1:
            reason='remaining_owner_budget';break
        limits={k:0 for k in RESOURCES};limits.update(wall_ns=int(seconds*1e9),exact_work=1000000,memory_bytes=8*1024**3,peak_C=2000000,peak_T=4096,peak_blocks=100000,peak_coordinate_terms=parameters.get('maximum_terms',2000000),candidates=4096)
        spec=ToolSpec(method,VERSION,'native-factor-dag',parameters,[region['id']],'standard',limits,'direct-independent-replay-v1','finite-region-scan-v1').record()
        result=service.apply(dict(run_id=service.run_id,source=source.record,region=region,tool_spec=spec),budget)
        events.append(result)
        if result['accepted']:
            reason='literal_root_changed';break
    complete=len(events)==len(regions)
    report=dict(schema='direct-selected-region-batch-report-v1',status='selected_batch_complete' if complete else 'selected_batch_incomplete',
        events=events,roots=[dict(root=source.digest,enumeration_complete=False,selected_region_only=True,regions=[r['id'] for r in regions])],
        requested=len(regions),attempted=len(events),unattempted=len(regions)-len(events),all_requests_attempted=complete,
        all_results_complete=complete and all(e['status'] in ('completed_no_improvement','completed_improvement') for e in events),
        stop_reason=reason,complete_full_scan=False,platform_certified=False)
    atomic_json(service.output/'selected-report.json',report);return report
