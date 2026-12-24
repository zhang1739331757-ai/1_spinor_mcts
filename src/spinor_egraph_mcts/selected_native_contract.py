"""Exact-parent preparation binding for a same-invocation selected API call.

This consumes actual supervisor input files; it is not an external verifier
or a source of runtime attestations. Standard scans retain their normalizer.
"""
from pathlib import Path
import hashlib,json
from spinor_mcts.dataio.bridge_regions import selected_region
from spinor_mcts.dataio.physical_carrier import load


def exact_parent_binding(root,source,summary):
    root=Path(root).resolve();request=json.loads((root/'request.json').read_bytes())
    expected={'source','output','runtime_root','configuration','selected_region'}
    if set(request) not in (expected,expected|{'carrier'}):raise ValueError('closed selected API invocation')
    location=root/'selected-region.json';input_file=root/'input.json'
    if Path(request['selected_region']).resolve()!=location or Path(request['source']).resolve()!=input_file or Path(request['output']).resolve()!=root/'solve':raise ValueError('selected API local input paths differ')
    if json.loads(input_file.read_bytes())!=source.record:raise ValueError('selected exact parent differs from actual source')
    raw=location.read_bytes();identity=hashlib.sha256(raw).hexdigest();contract=json.loads((root/'solve/.s0/contract.json').read_bytes())
    if contract.get('entry')!=['spinor_mcts.cli.solve_bridge','run'] or contract.get('inputs',{}).get(str(location))!=identity or summary.get('selected_region_request_sha256')!=identity or contract.get('inputs',{}).get(str(input_file))!=hashlib.sha256(input_file.read_bytes()).hexdigest():raise ValueError('selected input lacks actual supervisor binding')
    carrier=None
    if request.get('carrier'):
        f=root/'carrier.json'
        if Path(request['carrier']).resolve()!=f or contract['inputs'].get(str(f))!=hashlib.sha256(f.read_bytes()).hexdigest():raise ValueError('selected actual carrier binding differs')
        carrier=load(f,hashlib.sha256(input_file.read_bytes()).hexdigest())
    selected=json.loads(raw)
    if selected.get('schema')=='direct-selected-region-batch-request-v1':
        if set(selected)!={'schema','source','items'} or selected['source']!=source.digest or type(selected['items']) is not list or not 1<=len(selected['items'])<=256:raise ValueError('closed selected batch input')
        ids=[]
        for item in selected['items']:
            if type(item) is not dict or set(item)!={'selection','region'} or selected_region(source,item['selection'],carrier=carrier)!=item['region']:raise ValueError('batch full actual region context differs')
            ids.append(item['region']['id'])
        if len(set(ids))!=len(ids):raise ValueError('duplicate selected batch region')
        if summary.get('root')!=source.stats() or summary.get('source_structure')!=source.stats():raise ValueError('selected batch exact parent metric differs')
        return dict(profile='exact-parent-selected-region-v1',request_sha256=identity,regions=ids,
            scope='same-invocation exact parent;explicit batch only;not complete method coverage')
    if set(selected)!={'schema','source','selection','region'} or selected['schema']!='direct-selected-region-request-v1' or selected['source']!=source.digest or selected_region(source,selected['selection'],carrier=carrier)!=selected['region']:raise ValueError('selected full actual region context differs')
    if summary.get('root')!=source.stats() or summary.get('source_structure')!=source.stats():raise ValueError('selected exact parent metric differs')
    return dict(profile='exact-parent-selected-region-v1',request_sha256=identity,region=selected['region']['id'],scope='same-invocation exact parent;single region only;not complete method coverage')
