#!/usr/bin/env bash
# End-to-end macOS (Apple Silicon M1/M2/M3/M4 MPS or Intel CPU) verification script.
# Usage: bash scripts/mac_smoke_verify.sh
# Optional: PYTHON_BIN=/opt/homebrew/bin/python3 bash scripts/mac_smoke_verify.sh
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/spinor_mac_verify.XXXXXX")"
VENV_DIR="$WORK_ROOT/venv"
WORK_DIR="$WORK_ROOT/out"
trap 'rm -rf "$WORK_ROOT"' EXIT
mkdir -p "$WORK_DIR"

pick_python() {
  if [ -n "${PYTHON_BIN:-}" ]; then
    echo "$PYTHON_BIN"
    return 0
  fi
  for cand in /opt/homebrew/bin/python3 /usr/local/bin/python3 python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  echo "Error: Python >= 3.10 is required (macOS /usr/bin/python3 may be 3.9). Install via Homebrew/conda or set PYTHON_BIN." >&2
  return 1
}

PY_HOST="$(pick_python)"
echo "[1/7] Creating clean Python venv on macOS ($(uname -m)) using $PY_HOST..."
"$PY_HOST" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip build pytest

echo "[2/7] Building standalone wheel and installing from wheel..."
python -m build --wheel "$REPO_ROOT" --outdir "$WORK_DIR/dist"
python -m pip install "$WORK_DIR"/dist/spinor_simplify-*.whl

echo "[3/7] Checking hardware, model registry, and presets..."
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
  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/tree4_mhv.json" \
    --preset fast_tree_direct --output "$WORK_DIR/tree4_out"
  spinor-simplify verify "$WORK_DIR/tree4_out" "$REPO_ROOT/examples/inputs/tree4_mhv.json"
  spinor-simplify inspect "$WORK_DIR/tree4_out" --full

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/tree5_mhv.json" \
    --preset fast_tree_direct --output "$WORK_DIR/tree5_out"
  spinor-simplify verify "$WORK_DIR/tree5_out" "$REPO_ROOT/examples/inputs/tree5_mhv.json"

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/tree6_mhv_full.json.gz" \
    --preset cascade_pole_bridge --device cpu --output "$WORK_DIR/mhv6_out"
  spinor-simplify verify "$WORK_DIR/mhv6_out" "$REPO_ROOT/examples/inputs/tree6_mhv_full.json.gz"

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/loop1_cut_4g.json" \
    --preset cascade_gnn_default --no-exact-chart --device cpu \
    --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 \
    --output "$WORK_DIR/loop1_out"
  spinor-simplify verify "$WORK_DIR/loop1_out" "$REPO_ROOT/examples/inputs/loop1_cut_4g.json"

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/loop2_cut_4g.json" \
    --preset cascade_gnn_default --no-exact-chart --device cpu \
    --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 \
    --output "$WORK_DIR/loop2_out"
  spinor-simplify verify "$WORK_DIR/loop2_out" "$REPO_ROOT/examples/inputs/loop2_cut_4g.json"

  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/loop3_5pt_parametric.json" \
    --preset loop_cut_preprocess --output "$WORK_DIR/loop3_param_out"
  spinor-simplify verify "$WORK_DIR/loop3_param_out" "$REPO_ROOT/examples/inputs/loop3_5pt_parametric.json"
)

echo "[6/7] Testing PositionModelV4 GNN-MCTS inference on Apple MPS (or CPU fallback)..."
(
  cd "$WORK_DIR"
  DEVICE=$(python -c "import torch; print('mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu')")
  echo "Selected PyTorch device: $DEVICE"
  spinor-simplify simplify \
    --input "$REPO_ROOT/examples/inputs/tree6_opaque.json" \
    --preset cascade_gnn_default --device "$DEVICE" \
    --max-rounds 1 --root-visits 6 --horizon 2 --round-seconds 20 \
    --output "$WORK_DIR/opaque_v4_out"
  spinor-simplify verify "$WORK_DIR/opaque_v4_out" "$REPO_ROOT/examples/inputs/tree6_opaque.json"
)

echo "[7/7] Running full pytest suite..."
python -m pytest "$REPO_ROOT/tests" -v

echo "=== macOS verification PASSED ==="
