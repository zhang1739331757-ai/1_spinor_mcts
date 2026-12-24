"""Invocation-scoped exact tuple repr memoization; no persistent AST cache."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import sys

_ACTIVE=ContextVar('spinor_exact_normalization_cache',default=None)


class ReprMemo:
    def __init__(self,maximum_bytes=64*1024*1024,maximum_entries=16384):
        if type(maximum_bytes) is not int or maximum_bytes<0 or type(maximum_entries) is not int or maximum_entries<0:
            raise ValueError('nonnegative exact repr cache bounds required')
        self.maximum_bytes=maximum_bytes;self.maximum_entries=maximum_entries
        self.entries=OrderedDict();self.bytes=0;self.peak_bytes=0;self.hits=0;self.misses=0;self.fast_leaves=0

    def render(self,value):
        if type(value) is not tuple:return repr(value)
        # These shallow immutable AST atoms need no recursive Python tuple
        # renderer. Avoid filling the bounded subtree LRU with the numerous
        # freshly constructed rational/bracket atoms produced while collecting
        # coefficients. Builtin repr preserves the exact existing sort key.
        if (value and type(value[0]) is str and value[0] in ('q','bracket','parameter')
                and all(type(part) in (str,int) for part in value)):
            self.fast_leaves+=1;return repr(value)
        identity=id(value);cached=self.entries.get(identity)
        if cached is not None and cached[0] is value:
            self.hits+=1;self.entries.move_to_end(identity);return cached[1]
        self.misses+=1
        # Exact Python tuple punctuation and primitive repr, including strings,
        # empty tuples and singleton commas. Shared tuple children are rendered
        # once, rather than traversed afresh by every surrounding builtin repr.
        text='('+', '.join(self.render(part) for part in value)+(',' if len(value)==1 else '')+')'
        size=sys.getsizeof(text)
        if size<=self.maximum_bytes and self.maximum_entries:
            while self.entries and (self.bytes+size>self.maximum_bytes or len(self.entries)>=self.maximum_entries):
                _,(_,_,old_size)=self.entries.popitem(last=False);self.bytes-=old_size
            self.entries[identity]=(value,text,size);self.bytes+=size;self.peak_bytes=max(self.peak_bytes,self.bytes)
        return text


@contextmanager
def normalization_cache(*,maximum_bytes=64*1024*1024,maximum_entries=16384):
    existing=_ACTIVE.get()
    if existing is not None:
        yield existing;return
    memo=ReprMemo(maximum_bytes,maximum_entries);token=_ACTIVE.set(memo)
    try:yield memo
    finally:_ACTIVE.reset(token)


def repr_key(expression):
    memo=_ACTIVE.get()
    return repr(expression) if memo is None else memo.render(expression)


def memoized_normalization(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with normalization_cache():return function(*args,**kwargs)
    return wrapped
