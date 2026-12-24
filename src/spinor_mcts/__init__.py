"""The import-safe public surface of :mod:`spinor_mcts`.

M1 intentionally exposes only version metadata.  Importing this package must
not create a workspace, inspect a Git checkout, or import optional ML stacks.
"""

from .runtime.version import __version__

__all__ = ["__version__"]

