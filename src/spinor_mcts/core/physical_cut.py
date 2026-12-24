"""Dependency-free physical cut contracts. No inferred physics defaults."""
from dataclasses import dataclass
from hashlib import sha256
import json

SCHEMA = 'physical-cut-spec-v1'
PROFILES = {'ym4-ordered-v1': 'YM', 'n4-ordered-v1': 'N4_SYM'}

class PhysicsError(ValueError):
    def __init__(self, code, path, detail):
        self.code, self.path, self.detail = code, path, detail
        super().__init__(f'{code} at {path}: {detail}')
    def record(self):
        return dict(status=self.code, path=self.path, detail=self.detail)

def canonical(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')

def digest(record):
    return sha256(canonical(record)).hexdigest()

@dataclass(frozen=True)
class PhysicalCutSpec:
    """Immutable bytes avoid mutable nested dictionaries changing identity."""
    encoded: bytes
    @property
    def record(self):
        return json.loads(self.encoded)
    @property
    def digest(self):
        return sha256(self.encoded).hexdigest()
