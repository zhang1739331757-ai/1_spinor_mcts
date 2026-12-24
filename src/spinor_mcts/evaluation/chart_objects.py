"""Immutable polynomial chunks scoped to one sealed arithmetic checkpoint."""
import hashlib
import json
import os
from pathlib import Path
from ..core.tool_task_v2 import canonical


class FactorObjects:
    def __init__(self, checkpoint,engine=None):
        self.engine=engine
        self.root=Path(checkpoint).parent/'factor-objects'
        if self.root.is_symlink():raise ValueError('factor object boundary')
        self.root.mkdir(exist_ok=True)

    def path(self, identity):
        if not isinstance(identity,str) or len(identity)!=64 or any(c not in '0123456789abcdef' for c in identity):raise ValueError('factor object identity')
        path=self.root/(identity+'.json')
        if path.is_symlink():raise ValueError('factor object boundary')
        return path

    def put(self, terms):
        from .chart_frontier import _phase
        with _phase(self.engine,"object-encoding"):raw=canonical(terms)
        identity=hashlib.sha256(raw).hexdigest();path=self.path(identity)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=identity:raise ValueError('factor object collision')
        else:
            temporary=path.with_suffix('.tmp')
            with _phase(self.engine,'object-write'):
                with temporary.open('wb') as stream:
                    stream.write(raw);stream.flush();os.fsync(stream.fileno())
                temporary.replace(path)
        return identity

    def get(self, identity, *, maximum_terms):
        path=self.path(identity)
        if path.stat().st_size>512*1024**2:raise ValueError('factor object byte capacity')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=identity:raise ValueError('factor object digest')
        terms=json.loads(raw)
        if not isinstance(terms,list) or len(terms)>maximum_terms:raise ValueError('factor object term capacity')
        return terms
