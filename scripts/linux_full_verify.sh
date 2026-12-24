#!/usr/bin/env bash
# End-to-end Linux verification script (wheel install, inspect, fast 4/5/6-pt & 1L/2L/3L-5pt, V4 GNN-MCTS, offline sandbox, pytest).
# Usage: bash scripts/linux_full_verify.sh
# Optional: PYTHON_BIN=/path/to/python3.10+ bash scripts/linux_full_verify.sh
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/spinor_linux_verify.XXXXXX")"
VENV_DIR="$WORK_ROOT/venv"
WORK_DIR="$WORK_ROOT/out"
trap 'rm -rf "$WORK_ROOT"' EXIT
mkdir -p "$WORK_DIR"

pick_python() {
  if [ -n "${PYTHON_BIN:-}" ]; then
    echo "$PYTHON_BIN"
    return 0
  fi
  for cand in python3 python3.13 python3.12 python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  echo "Error: Python >= 3.10 is required. Set PYTHON_BIN=/path/to/python3.10+." >&2
  return 1
}

PY_HOST="$(pick_python)"
echo "[1/7] Creating clean Python venv on Linux ($(uname -m)) using $PY_HOST..."
"$PY_HOST" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip build pytest

echo "[2/7] Building standalone wheel and installing from wheel..."
python -m build --wheel "$REPO_ROOT" --outdir "$WORK_DIR/dist"
python -m pip install "$WORK_DIR"/dist/spinor_simplify-*.whl

echo "[3/7] Checking environment, accelerators, model registry, and presets..."
(cd "$WORK_DIR" && spinor-simplify doctor)
(cd "$WORK_DIR" && spinor-simplify list-presets)

echo "[4/7] Testing amplitude inspection (inspect)..."
(
  cd "$WORK_DIR"
  spinor-simplify inspect "$REPO_ROOT/examples/inputs/tree4_mhv.json" --full
  spinor-simplify inspect "$REPO_ROOT/examples/inputs/tree6_mhv_full.json.gz"
  spinor-simplify inspect "$REPO_ROOT/examples/inputs/loop3_5pt_list12.json.gz"
)

echo "[5/7] Running fast 4/5/6-pt tree + 1L/2L/3L-5pt target-blind simplify & verify..."
(
  cd "$WORK_DIR"
  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/tree4_mhv.json" --preset fast_tree_direct --output "$WORK_DIR/tree4"
  spinor-simplify verify "$WORK_DIR/tree4" "$REPO_ROOT/examples/inputs/tree4_mhv.json"

  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/tree5_mhv.json" --preset fast_tree_direct --output "$WORK_DIR/tree5"
  spinor-simplify verify "$WORK_DIR/tree5" "$REPO_ROOT/examples/inputs/tree5_mhv.json"

  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/tree6_mhv_full.json.gz" --preset cascade_pole_bridge --output "$WORK_DIR/tree6_mhv"
  spinor-simplify verify "$WORK_DIR/tree6_mhv" "$REPO_ROOT/examples/inputs/tree6_mhv_full.json.gz"

  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/loop1_cut_4g.json" --preset cascade_gnn_default --no-exact-chart --device auto --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 --output "$WORK_DIR/loop1"
  spinor-simplify verify "$WORK_DIR/loop1" "$REPO_ROOT/examples/inputs/loop1_cut_4g.json"

  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/loop2_cut_4g.json" --preset cascade_gnn_default --no-exact-chart --device auto --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 --output "$WORK_DIR/loop2"
  spinor-simplify verify "$WORK_DIR/loop2" "$REPO_ROOT/examples/inputs/loop2_cut_4g.json"

  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/loop3_5pt_parametric.json" --preset loop_cut_preprocess --output "$WORK_DIR/loop3_param"
  spinor-simplify verify "$WORK_DIR/loop3_param" "$REPO_ROOT/examples/inputs/loop3_5pt_parametric.json"
)

echo "[6/7] Running Linux offline Landlock+seccomp sandbox blind solve + V4 GNN-MCTS smoke..."
(
  cd "$WORK_DIR"
  spinor-simplify simplify --input "$REPO_ROOT/examples/inputs/tree5_mhv.json" --preset fast_tree_direct --output "$WORK_DIR/sandbox_tree5" --sandbox
  spinor-simplify verify "$WORK_DIR/sandbox_tree5" "$REPO_ROOT/examples/inputs/tree5_mhv.json"

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/tree6_opaque.json" \
    --preset cascade_gnn_default --device auto \
    --max-rounds 1 --root-visits 6 --horizon 2 --round-seconds 20 \
    --output "$WORK_DIR/opaque_v4"
  spinor-simplify verify "$WORK_DIR/opaque_v4" "$REPO_ROOT/examples/inputs/tree6_opaque.json"
)

echo "[7/7] Running full pytest suite..."
python -m pytest "$REPO_ROOT/tests" -v

echo "=== Linux full verification PASSED ==="
