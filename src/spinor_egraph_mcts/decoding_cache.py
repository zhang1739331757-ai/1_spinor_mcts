"""Exact JSON-keyed, invocation-local DAG decoding reuse.

No digest is an equality oracle. Each lookup serializes the current complete
JSON record, so mutation and context/domain metadata changes cannot reuse a
different record's validated result. Non-JSON Python containers bypass reuse.
"""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json

_ACTIVE = ContextVar('spinor_exact_decoding_cache', default=None)


def _json_tree(value):
    if type(value) in (str, int, bool, float, type(None)):
        return True
    if type(value) is list:
        return all(_json_tree(v) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _json_tree(v) for k, v in value.items())
    return False


class DecodeMemo:
    def __init__(self, maximum_entries=32, maximum_key_bytes=8*1024*1024,
                 maximum_tuples=100000):
        bounds = (maximum_entries, maximum_key_bytes, maximum_tuples)
        if any(type(x) is not int or x < 0 for x in bounds):
            raise ValueError('nonnegative exact decode cache bounds required')
        self.maximum_entries, self.maximum_key_bytes, self.maximum_tuples = bounds
        self.entries = OrderedDict()
        self.key_bytes = self.tuples = self.hits = self.misses = 0

    def key(self, record):
        if not _json_tree(record):
            return None
        try:
            result = json.dumps(record, sort_keys=True, separators=(',', ':'),
                                ensure_ascii=True, allow_nan=False)
        except (ValueError, OverflowError):
            return None
        return result if len(result) <= self.maximum_key_bytes else None

    def decode(self, record, decoder):
        key = self.key(record)
        if key is not None and key in self.entries:
            self.hits += 1
            values, context, _ = self.entries[key]
            self.entries.move_to_end(key)
            return list(values), context
        self.misses += 1
        values, context = decoder(record)  # cache only successfully validated input
        if key is None or not self.maximum_entries:
            return values, context
        pending = list(values); seen = set()
        while pending:
            value = pending.pop()
            if type(value) is not tuple or id(value) in seen:
                continue
            seen.add(id(value))
            if len(seen) > self.maximum_tuples:
                return values, context
            pending.extend(value)
        count = len(seen)
        while self.entries and (len(self.entries) >= self.maximum_entries
                or self.key_bytes + len(key) > self.maximum_key_bytes
                or self.tuples + count > self.maximum_tuples):
            old_key, (_, _, old_count) = self.entries.popitem(last=False)
            self.key_bytes -= len(old_key); self.tuples -= old_count
        self.entries[key] = (tuple(values), context, count)
        self.key_bytes += len(key); self.tuples += count
        return list(values), context


@contextmanager
def decoding_cache(**bounds):
    existing = _ACTIVE.get()
    if existing is not None:
        yield existing
        return
    memo = DecodeMemo(**bounds); token = _ACTIVE.set(memo)
    try:
        yield memo
    finally:
        _ACTIVE.reset(token)


def cached_decode(function):
    @wraps(function)
    def run(record):
        memo = _ACTIVE.get()
        return function(record) if memo is None else memo.decode(record, function)
    return run


def memoized_decoding(function):
    @wraps(function)
    def run(*args, **kwargs):
        with decoding_cache():
            return function(*args, **kwargs)
    return run
