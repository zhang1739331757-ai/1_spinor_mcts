"""Content pins for reproducible factor-search runs, without optional imports."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from ..core.factor_search import canonical


@lru_cache(maxsize=1)
def implementation_pin():
    root = Path(__file__).resolve().parents[1]
    files = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob('*.py'))}
    return dict(schema='factor-python-source-pin-v1',purpose='source_hash_only_not_candidate_input',
                sha256=sha256(canonical(files)).hexdigest(), files=files)


def file_pin(path):
    p = Path(path)
    return dict(path=str(p.resolve()), sha256=sha256(p.read_bytes()).hexdigest())
