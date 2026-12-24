"""Optional synchronous observation of native symbolic operations.

This lower-layer boundary owns no search policy, ledger or files. An installed
observer must admit work before construction and finish output reservations
after the native operation returns. No historical source is ever executed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


_observer = ContextVar('spinor_native_work_observer', default=None)
_closure = ContextVar('spinor_native_work_closure', default=False)
_in_callback = ContextVar('spinor_native_work_callback', default=False)


class WorkObservationError(RuntimeError):
    """An observer attempted to replace its owner or execute symbolic work."""


@contextmanager
def observe_native_work(observer):
    """Bind one trusted observer to this execution context, without globals.

    Bindings are restored on every exit. Nested replacement, even by the same
    observer, is rejected so a callback cannot hide work from the owning ledger.
    """
    if observer is None or _observer.get() is not None or _in_callback.get():
        raise WorkObservationError('native work observation already has an owner')
    if not all(callable(getattr(observer, method, None)) for method in
               ('count', 'begin_output', 'end_output')):
        raise TypeError('native observer is missing an operation callback')
    token = _observer.set(observer)
    try:
        yield observer
    finally:
        _observer.reset(token)


def _callback(method, *args):
    if _in_callback.get():
        raise WorkObservationError('observer callbacks cannot perform symbolic work')
    token = _in_callback.set(True)
    try:
        return method(*args)
    finally:
        _in_callback.reset(token)


def count_native_work(kind):
    """Admit one native operation, including a fused cached primitive apply."""
    observer = _observer.get()
    if observer is not None:
        _callback(observer.count, kind, _closure.get())


def propagate_observed_exception(error):
    """Keep original failures across a native engine's broad error adapter.

    Unobserved engines retain their existing exception translation. Observed
    execution must not turn a ledger stop, OOM or program error into a native
    provider-failure result. This helper does not classify or rescue failures.
    """
    if _observer.get() is not None:
        raise error


def native_output(kind, operation, /, *args, **kwargs):
    """Reserve one exact output before invoking a synchronous operation.

    Exceptions deliberately leave the reservation unfinished. The ledger owner
    must reject publication of unfinished work; this helper never substitutes a
    result or converts an algebra/program failure into a budget stop.
    """
    observer = _observer.get()
    if observer is None:
        return operation(*args, **kwargs)
    ticket = _callback(observer.begin_output, kind, _closure.get())
    result = operation(*args, **kwargs)
    _callback(observer.end_output, ticket, result)
    return result


def reserve_native_inventory(kind, count):
    """Reserve a complete eager candidate inventory before its construction.

    This optional extension requires inventory callbacks only when the native
    operation actually constructs such an inventory. The matching finish call
    must receive the complete tuple, even if the engine later selects a prefix.
    """
    observer = _observer.get()
    if observer is None:
        return None
    if not all(callable(getattr(observer, name, None)) for name in ('begin_inventory', 'end_inventory')):
        raise TypeError('native observer lacks eager-inventory callbacks')
    ticket = _callback(observer.begin_inventory, kind, count, _closure.get())
    return observer, ticket


def finish_native_inventory(reservation, inventory):
    """Commit the admitted complete inventory, preserving failed reservations."""
    observer = _observer.get()
    if reservation is None:
        if observer is not None:
            raise WorkObservationError('native inventory observation changed owners')
        return
    if type(reservation) is not tuple or len(reservation) != 2 or reservation[0] is not observer:
        raise WorkObservationError('native inventory belongs to another observer')
    _callback(observer.end_inventory, reservation[1], inventory)


def observed_output(kind):
    """Decorate an atomic native operation that returns one exact state."""
    def decorate(operation):
        @wraps(operation)
        def observed(*args, **kwargs):
            return native_output(kind, operation, *args, **kwargs)
        return observed
    return decorate


def closure_operation(*, scan=False, when_keyword=None):
    """Mark closure work without charging descriptor/application work twice."""
    if type(scan) is not bool:
        raise TypeError('closure scan flag must be boolean')
    if when_keyword is not None and (type(when_keyword) is not tuple or len(when_keyword) != 2
            or any(type(value) is not str for value in when_keyword)):
        raise TypeError('conditional closure observation requires a keyword/value pair')
    def decorate(operation):
        @wraps(operation)
        def observed(*args, **kwargs):
            if _observer.get() is None or (when_keyword is not None
                    and kwargs.get(when_keyword[0]) != when_keyword[1]):
                return operation(*args, **kwargs)
            if scan:
                count_native_work('closure_scan')
            token = _closure.set(True)
            try:
                return operation(*args, **kwargs)
            finally:
                _closure.reset(token)
        return observed
    return decorate
