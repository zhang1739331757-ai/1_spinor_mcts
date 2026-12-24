"""Optional synchronous admission of exact rational arithmetic events.

The owner supplies a callback to its existing work ledger. This boundary owns
no budget, policy, model or file. Unobserved algebra retains its canonical
semantics. Events count coefficient operations, polynomial contributions,
power entries and division iterations, rather than processor instructions.
"""
from contextlib import contextmanager
from contextvars import ContextVar

VERSION = 'exact-rational-arithmetic-events-v1'
KINDS = frozenset(('validate', 'laurent_add', 'laurent_product', 'laurent_scale',
                   'gaussian_inverse', 'gaussian_product', 'gaussian_add',
                   'gaussian_subtract', 'gaussian_map', 'materialize',
                   'division_step', 'normal_form_step'))
_owner = ContextVar('spinor_rational_work_owner', default=None)
_callback = ContextVar('spinor_rational_work_callback', default=False)


@contextmanager
def observe_rational_work(admit):
    if not callable(admit):
        raise TypeError('rational work admission must be callable')
    if _owner.get() is not None or _callback.get():
        raise RuntimeError('rational work observation already has an owner')
    token = _owner.set(admit)
    try:
        yield
    finally:
        _owner.reset(token)


def count_rational_work(kind, amount=1):
    admit = _owner.get()
    if admit is None:
        return
    if _callback.get():
        raise RuntimeError('rational work callback cannot execute symbolic work')
    if kind not in KINDS or type(amount) is not int or amount < 0:
        raise ValueError('invalid rational arithmetic event')
    token = _callback.set(True)
    try:
        admit(kind, amount)
    finally:
        _callback.reset(token)
