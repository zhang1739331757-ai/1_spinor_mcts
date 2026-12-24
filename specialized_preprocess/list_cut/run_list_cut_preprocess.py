#!/usr/bin/env python3
"""Cross-platform launcher for registered three-loop five-point N=4 cut preprocessing.

Reduces the bundled 134,577-term three-vertex quintuple cut
(`inputs/loop3_5pt_list2_134577.json.gz`, i.e., `list2_blind_X`) to the certified
85-term (C = 234) representation with exact zero-difference and 55-guard domain proof.

Scope note:
  This is an explicit historical N=4 cut reconstruction kept completely separate from
  unknown-expression forward solving (`Simplifier.simplify`) and training. Results are
  tagged with schema `known-list-cut-v1` and rejected by the standard blind packet loader.
  Requires optional SymPy (`pip install ".[list-cut]"` or `pip install sympy>=1.12`).

Usage (from the unpacked release root):
  # Preprocess bundled 134,577-term list2 cut -> certified 85-term representation
  python specialized_preprocess/list_cut/run_list_cut_preprocess.py --output runs/list2_preproc

  # Independently replay & verify a completed output directory
  python specialized_preprocess/list_cut/run_list_cut_preprocess.py --verify runs/list2_preproc
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ADDON_DIR = HERE / "known_cut_addon"
DEFAULT_INPUT = HERE / "inputs" / "loop3_5pt_list2_134577.json.gz"


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Registered three-loop five-point N=4 cut preprocessing (134,577 -> 85 terms)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to a registered complete source packet (default: bundled 134,577-term list2 cut).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Fresh output directory for expression.txt, result.json.gz, VERIFIED.json.")
    group.add_argument("--verify", type=Path, help="Existing output directory to replay and verify from --input.")
    args = parser.parse_args()

    try:
        import sympy  # noqa: F401
    except ModuleNotFoundError:
        print(
            "Error: optional dependency 'sympy>=1.12' is required for specialized_preprocess/list_cut.\n"
            "Install it via: python -m pip install \".[list-cut]\"  (or: python -m pip install \"sympy>=1.12\")",
            file=sys.stderr,
        )
        return 2

    if str(ADDON_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_DIR))

    repo_src = HERE.parents[1] / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))

    from spinor_simplify.cli import main as cli_main

    cli_argv = ["preprocess-list-cut", "--input", str(args.input)]
    if args.output is not None:
        cli_argv.extend(["--output", str(args.output)])
    else:
        cli_argv.extend(["--verify", str(args.verify)])
    return int(cli_main(cli_argv))


if __name__ == "__main__":
    raise SystemExit(main())
