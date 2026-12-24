"""Runtime services loaded only when requested by a caller.

Version and exact algebra imports do not require configuration parsers or
platform directory discovery. The public configuration exports stay available.
"""
from .version import __version__

__all__ = [
    "ConfigError",
    "PathConfig",
    "ResolvedConfig",
    "__version__",
    "available_profiles",
    "resolve_config",
]

_EXPORT_MODULES = {
    "ConfigError": ".config",
    "ResolvedConfig": ".config",
    "available_profiles": ".config",
    "resolve_config": ".config",
    "PathConfig": ".paths",
}


def __getattr__(name):
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
