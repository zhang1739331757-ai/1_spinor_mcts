"""Scoped public P2 command lease shared by computation and independent replay."""
from contextlib import contextmanager
from contextvars import ContextVar

_current=ContextVar('direct_command_lease',default=None)
_parameters=ContextVar('direct_execution_parameters',default=None)

@contextmanager
def command_lease(lease,parameters=None):
    token=_current.set(lease);configuration=_parameters.set(dict(parameters or {}))
    try:yield lease
    finally:_current.reset(token);_parameters.reset(configuration)


def current_lease():return _current.get()


def current_parameters():return dict(_parameters.get() or {})
