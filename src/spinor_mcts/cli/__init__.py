"""Command-line exports without loading configuration for unrelated tools."""
__all__ = ["main"]


def __getattr__(name):
    if name != 'main':
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = import_module('.main', __name__).main
    globals()['main'] = value
    return value
