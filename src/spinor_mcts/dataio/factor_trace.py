"""Lossless compressed content-addressed search logs, with atomic checkpoints."""
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import time
from ..core.factor_search import canonical


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        f.write(canonical(value)); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


class TraceStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        (self.directory / 'objects').mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.events = 0
        self.pending = []

    def put(self, value):
        raw = canonical(value); key = sha256(raw).hexdigest()
        path = self.directory / 'objects' / (key + '.json.gz')
        if not path.exists():
            temp = path.with_suffix('.tmp')
            temp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
            temp.replace(path)
        return key

    def get(self, key):
        if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('invalid object key')
        with gzip.open(self.directory / 'objects' / (key + '.json.gz'),'rb') as stream:
            raw=stream.read(128*1024*1024+1)
        if len(raw)>128*1024*1024:raise ValueError('trace object allocation bound')
        if sha256(raw).hexdigest() != key:
            raise ValueError('corrupt content-addressed object')
        return json.loads(raw)

    def emit(self, kind, payload):
        if kind=='atomic_prediction':
            payload=dict(payload);refs={}
            for field in ('state','actions','fingerprints','constraints','task'):
                if field in payload:refs[field]=self.put(payload.pop(field))
            payload['_content_refs']=refs
        key = self.put(payload)
        self.pending.append(canonical(dict(kind=kind, object=key, elapsed=time.monotonic()-self.started))+b'\n')
        if len(self.pending)>=64:self.flush()
        self.events += 1
        return key

    def flush(self):
        if self.pending:
            with (self.directory/'events.jsonl.gz').open('ab') as f:
                f.write(gzip.compress(b''.join(self.pending),compresslevel=3,mtime=0))
            self.pending.clear()

    def read_events(self):
        self.flush()
        path = self.directory / 'events.jsonl.gz'
        if path.exists():
            with gzip.open(path, 'rt') as f:
                for line in f:
                    row = json.loads(line)
                    value=self.get(row['object'])
                    if isinstance(value,dict) and '_content_refs' in value:
                        value=dict(value);refs=value.pop('_content_refs');value.update({k:self.get(v) for k,v in refs.items()})
                    yield row,value

