"""Lazy exports of the experimental algebra modules in this solver image."""
from importlib import import_module

__all__ = ("general_spinor_chart_v2_2", "partial_fractions_v1",
           "rational_residue_lift_v1", "spinor_chart")

def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module("." + name, __name__)
    globals()[name] = module
    return module
