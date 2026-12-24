"""Optional cross-interpreter CUDA GPU inference sidecar for PositionModel (V1-V4).

When the active runtime environment (e.g. ``.venv-runtime`` with FLINT) has CPU-only
PyTorch while another Python interpreter on the machine (e.g. ``/usr/bin/python3``)
has CUDA-enabled PyTorch, ``GPUWorkerModel`` lazily launches a persistent subprocess
that holds the model weights on GPU and serves forward passes over a zero-disk binary
pipe (raw contiguous NumPy/tensor buffers).

This avoids creating any duplicate virtual environments while delivering ~15-20x
faster V4 Transformer inference on large NMHV expressions.
"""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
from typing import Any

import torch


def _dtype_tables():
    import numpy as np

    to_code = {
        np.dtype(np.float32): 0,
        np.dtype(np.int64): 1,
        np.dtype(np.int32): 2,
        np.dtype(np.float64): 3,
        np.dtype(np.bool_): 4,
    }
    return np, to_code, {v: k for k, v in to_code.items()}


_HEADER_FMT = "<I"  # number of tensors (or 0xFFFFFFFF for shutdown)
_TENSOR_META_FMT = "<BB"  # dtype_code, ndim


def _write_exact(stream, data: bytes) -> None:
    stream.write(data)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("GPU inference worker pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _send_tensors(stream, tensors: tuple[torch.Tensor, ...]) -> None:
    np, to_code, _ = _dtype_tables()
    _write_exact(stream, struct.pack(_HEADER_FMT, len(tensors)))
    for t in tensors:
        arr = np.ascontiguousarray(t.detach().cpu().numpy())
        code = to_code[arr.dtype]
        shape = arr.shape
        _write_exact(stream, struct.pack(_TENSOR_META_FMT, code, len(shape)))
        if shape:
            _write_exact(stream, struct.pack(f"<{len(shape)}q", *shape))
        raw = arr.tobytes()
        _write_exact(stream, struct.pack("<Q", len(raw)))
        if raw:
            _write_exact(stream, raw)
    stream.flush()


def _recv_tensors(stream) -> tuple[torch.Tensor, ...] | None:
    np, _, from_code = _dtype_tables()
    hdr = _read_exact(stream, 4)
    (count,) = struct.unpack(_HEADER_FMT, hdr)
    if count == 0xFFFFFFFF:
        return None
    out: list[torch.Tensor] = []
    for _ in range(count):
        code, ndim = struct.unpack(_TENSOR_META_FMT, _read_exact(stream, 2))
        dtype = from_code[code]
        shape = struct.unpack(f"<{ndim}q", _read_exact(stream, 8 * ndim)) if ndim else ()
        (nbytes,) = struct.unpack("<Q", _read_exact(stream, 8))
        raw = _read_exact(stream, nbytes) if nbytes else b""
        arr = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        out.append(torch.from_numpy(arr))
    return tuple(out)


def find_cuda_python(preferred: str | None = None) -> str | None:
    """Locate a Python interpreter with working CUDA PyTorch without mutating environments."""
    if platform.system() == "Darwin":
        return None
    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    env_py = os.environ.get("SPINOR_GPU_PYTHON")
    if env_py:
        candidates.append(env_py)
    for p in ("/usr/bin/python3", shutil.which("python3")):
        if p and p not in candidates and os.path.abspath(p) != os.path.abspath(sys.executable):
            candidates.append(p)
    for py in candidates:
        if not py or not Path(py).exists():
            continue
        try:
            res = subprocess.run(
                [py, "-c", "import torch; print(1 if torch.cuda.is_available() else 0)"],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip().splitlines()[-1].strip() == "1":
                return py
        except Exception:
            continue
    return None


class GPUWorkerModel:
    """Drop-in PositionModel proxy that executes forward passes on a CUDA subprocess."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        python_exe: str,
        device: str = "cuda",
        src_root: str | Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        spec = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.schema = spec.get("schema")
        self.forwards = 0
        self.device_label = f"{device} (worker:{python_exe})"

        if src_root is None:
            # Resolve src_override root containing spinor_simplify/
            src_root = Path(__file__).resolve().parents[2]
        self.src_root = Path(src_root).resolve()
        self._proc = subprocess.Popen(
            [
                python_exe,
                "-u",
                str(Path(__file__).resolve()),
                "--serve",
                "--checkpoint",
                str(self.checkpoint_path),
                "--device",
                device,
                "--src-root",
                str(self.src_root),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        # Wait for ready handshake (1-byte ack 'R')
        ack = self._proc.stdout.read(1)  # type: ignore[union-attr]
        if ack != b"R":
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"GPU inference worker failed to start ({python_exe}): {err}")
        atexit.register(self.close)

    def __call__(self, data: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("GPU inference worker is not running")
        self.forwards += 1
        _send_tensors(self._proc.stdin, data)
        res = _recv_tensors(self._proc.stdout)
        if res is None or len(res) != 2:
            raise RuntimeError("GPU inference worker returned malformed output")
        return res[0], res[1]

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                _write_exact(proc.stdin, struct.pack(_HEADER_FMT, 0xFFFFFFFF))
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for st in (proc.stdout, proc.stderr):
            try:
                if st is not None:
                    st.close()
            except Exception:
                pass


def _serve_main(checkpoint: str, device_spec: str, src_root: str) -> None:
    import types

    root = Path(src_root)
    sys.path.insert(0, str(root))
    # Pre-register lightweight package stubs so the CUDA-only worker loads
    # position_network without executing spinor_simplify/__init__.py (which
    # imports python-flint, absent in CUDA-only system interpreters).
    for pkg_name, rel_path in (
        ("spinor_simplify", "spinor_simplify"),
        ("spinor_simplify.core", "spinor_simplify/core"),
        ("spinor_simplify.core.kernel", "spinor_simplify/core/kernel"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(root / rel_path)]
            sys.modules[pkg_name] = pkg
    from spinor_simplify.core.kernel import position_network  # type: ignore

    dev = torch.device(device_spec if torch.cuda.is_available() else "cpu")
    model = position_network.load(Path(checkpoint)).to(dev).eval()
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    stdout.write(b"R")
    stdout.flush()

    with torch.no_grad():
        while True:
            req = _recv_tensors(stdin)
            if req is None:
                break
            gpu_in = tuple(t.to(dev, non_blocking=True) for t in req)
            logits, gains = model(gpu_in)
            _send_tensors(stdout, (logits.detach().cpu(), gains.detach().cpu()))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--src-root", type=str, required=True)
    args = ap.parse_args()
    if args.serve:
        _serve_main(args.checkpoint, args.device, args.src_root)
