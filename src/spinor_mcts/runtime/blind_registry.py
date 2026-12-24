"""Application-installed trust, separate from untrusted request checksums."""
import json, math
from pathlib import Path
from .blind_contract import digest, file_hash

MAX_BYTES = 16 * 1024 * 1024

def read_record(path):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError('unsafe or oversized record')
    return json.loads(path.read_bytes(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))

def runtime_pin(source):
    root = Path(source) / 'spinor_mcts'
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob('*.py'))})

def installed(checkout):
    """No request, environment variable, or CLI argument selects this file."""
    anchor = Path(checkout) / '.s0-installed-registry.json'
    if not anchor.exists():
        return None
    trust = read_record(anchor)
    registry = read_record(trust['path'])
    if digest(registry) != trust['sha256'] or registry['schema'] != 's0-interface-registry-v1':
        raise ValueError('registry drift')
    expected=registry['runtime_roots'].get(str(Path(checkout).resolve()))
    if expected is None or runtime_pin(Path(checkout)/'spinor/code/src') != expected:
        raise ValueError('installed runtime drift')
    return registry, trust['sha256']

def validate_entry(registry, entry_id):
    entry = registry['entries'].get(entry_id)
    if entry is None or not entry.get('enabled'):
        raise ValueError('unregistered_or_pending_entry')
    if file_hash(entry['python']) != entry['python_sha256']:
        raise ValueError('interpreter drift')
    if runtime_pin(entry['source_root']) != entry['implementation']:
        raise ValueError('source drift')
    for path, expected in entry['dependency_files'].items():
        if file_hash(path) != expected:
            raise ValueError('dependency drift')
    for path, expected in entry.get('model_files', {}).items():
        if file_hash(path) != expected:
            raise ValueError('model drift')
    return entry

def validate_call(request, owner, registry, registry_digest, expected_sequence):
    fields = {'schema','run_id','attempt_id','parent_owner','sequence','registry_sha256',
              'entry_id','payload','payload_sha256','binding','seconds'}
    if set(request) != fields or request['schema'] != 's0-process-call-v1':
        raise ValueError('call schema')
    if any(request[k] != owner[k] for k in ('run_id','attempt_id')):
        raise ValueError('foreign run')
    if request['parent_owner'] != owner['attempt_id'] or request['registry_sha256'] != registry_digest:
        raise ValueError('owner or registry binding')
    if type(request['sequence']) is not int or request['sequence'] != expected_sequence:
        raise ValueError('duplicate or out-of-order call')
    seconds = request['seconds']
    if isinstance(seconds,bool) or not isinstance(seconds,(float,int)) or not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError('call budget')
    if digest(request['payload']) != request['payload_sha256']:
        raise ValueError('payload binding')
    allowed = registry['callers'].get(':'.join(owner['entry']), [])
    if request['entry_id'] not in allowed:
        raise ValueError('caller not authorized for entry')
    entry = validate_entry(registry, request['entry_id'])
    if request['binding'] != entry['binding']:
        raise ValueError('model/behavior/action binding')
    if request['payload'].get('schema') != entry['input_schema']:
        raise ValueError('input schema')
    if entry.get('kind')=='physical_validator':
        producer=request['payload'].get('certification',{}).get('binding',{}).get('implementation')
        if producer not in entry['approved_producer_pins']:raise ValueError('unregistered producer')
    return entry


def validate_atomic_result(result, binding):
    """S1 adapter admission: unpromoted value-off is allowed, model substitution is not."""
    required={'schema','binding','gnn_forwards','effective_value_mode','actual_value_enabled',
              'complete_action_domain','exact_replay','best_verified_region','status'}
    if not required.issubset(result) or result['schema']!='s0-atomic-result-v1':
        raise ValueError('atomic result schema')
    if result['binding']!=binding:
        raise ValueError('atomic result model/behavior identity')
    if type(result['gnn_forwards']) is not int or result['gnn_forwards']<0:raise ValueError('invalid GNN count')
    if result['status'] in ('censored','incompatible_action'):
        if result['effective_value_mode']!='zero' or result['actual_value_enabled'] is not False:raise ValueError('value-off contract violated')
        if result['best_verified_region'] is not None and result['exact_replay'] is not True:raise ValueError('unverified censored endpoint')
        return result
    if result['status']!='completed':raise ValueError('unknown atomic status')
    if type(result['gnn_forwards']) is not int or result['gnn_forwards']<=0:
        raise ValueError('real GNN forward missing')
    if result['effective_value_mode']!='zero' or result['actual_value_enabled'] is not False:
        raise ValueError('value-off contract violated')
    if result['complete_action_domain'] is not True or result['exact_replay'] is not True:
        raise ValueError('incomplete action domain or missing exact replay')
    return result
