"""Bounded JSON input. Source paths never authorize code execution."""
import json
from pathlib import Path
from ..core.physical_cut import PhysicsError, PhysicalCutSpec, canonical

MAX_BYTES = 2 * 1024 * 1024

def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise PhysicsError('invalid_schema', key, 'duplicate JSON key')
        result[key] = value
    return result

def decode(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise PhysicsError('invalid_schema', '$', 'input must be bounded UTF-8 bytes')
    def constant(value):
        raise PhysicsError('invalid_schema', '$', 'nonfinite JSON number: ' + value)
    try:
        record = json.loads(raw, object_pairs_hook=_pairs, parse_constant=constant)
        from ..frontend.physics.validate import validate
        validate(record)
        return PhysicalCutSpec(canonical(record))
    except PhysicsError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise PhysicsError('invalid_schema', '$', str(exc)) from exc

def load(path):
    with Path(path).open('rb') as stream:
        return decode(stream.read(MAX_BYTES + 1))
