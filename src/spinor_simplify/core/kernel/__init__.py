"""Frozen verified algebraic and GNN-MCTS kernel adapters.

All kernel modules are imported via their package-qualified path
``spinor_simplify.core.kernel.<module>`` without modifying ``sys.path``,
avoiding collisions with user modules such as a top-level ``core`` package.
"""
from pathlib import Path

KERNEL_DIR = str(Path(__file__).resolve().parent)
