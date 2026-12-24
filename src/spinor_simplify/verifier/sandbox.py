"""Offline network-namespace + Landlock + seccomp sandbox runner for blind solving."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
try:
    import resource
except ImportError:  # pragma: no cover - Windows does not provide POSIX resource module
    resource = None  # type: ignore[assignment]
import subprocess
import sys
from typing import Any

from spinor_simplify.core import kernel as _kernel


class SandboxUnsupportedError(RuntimeError):
    """Raised when Linux unshare/Landlock/seccomp isolation is requested on a non-Linux platform."""


def run_in_sandbox(
    command: list[str],
    *,
    read_paths: list[str | Path],
    write_dir: str | Path,
    deny_probes: list[str | Path] = (),
    timeout_seconds: float = 300.0,
    max_file_bytes: int = 32 << 20,
    python_executable: str | Path | None = None,
    allow_gpu: bool = False,
) -> dict[str, Any]:
    """Execute ``command`` under ``unshare -Un`` + Landlock ABI>=3 + seccomp AF_UNIX-only filter.

    Writes ``sandbox.json`` and ``ISOLATION.json`` into ``write_dir`` and returns
    the parsed isolation receipt. Linux x86_64 only; on macOS/Windows run
    without ``--sandbox`` (core simplification, verification, and MPS/CUDA run natively).
    """
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SandboxUnsupportedError(
            f"Offline Landlock/seccomp sandbox requires Linux x86_64 (detected {platform.system()} {platform.machine()}). "
            "Run without --sandbox on macOS/Apple Silicon or Windows."
        )
    out = Path(write_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    py = Path(python_executable or sys.executable)
    sandbox_script = Path(_kernel.KERNEL_DIR) / "sandbox.py"

    system_paths = [
        Path(p)
        for p in (
            "/usr",
            "/lib",
            "/lib64",
            "/proc",
            "/sys",
            "/etc/ld.so.cache",
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
        )
        if Path(p).exists()
    ]
    py_roots = [py.resolve().parents[1]]
    if py.parent.parent != py.resolve().parents[1]:
        py_roots.append(py.parent.parent)

    allowed_reads = [
        str(Path(p).resolve())
        for p in [*system_paths, *py_roots, *[Path(x) for x in read_paths]]
        if Path(p).exists()
    ]
    # Keep only existing deny probes so negative probes are genuinely tested
    existing_denies = [str(Path(p).resolve()) for p in deny_probes if Path(p).exists()]

    env = {
        "PATH": "/usr/bin:/bin",
        "TMPDIR": str(out),
        "HOME": str(out),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "") if allow_gpu else "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]

    receipt_path = out / "ISOLATION.json"
    if receipt_path.exists():
        receipt_path.unlink()

    config = {
        "read_paths": sorted(set(allowed_reads)),
        "write_paths": [str(out)],
        "deny_probes": existing_denies,
        "receipt": str(receipt_path),
        "cwd": str(out),
        "command": [str(x) for x in command],
        "env": env,
    }
    config_path = out / "sandbox.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def _apply_rlimit() -> None:
        if resource is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))

    proc = subprocess.run(
        ["unshare", "-Un", "--map-current-user", str(py), "-I", "-B", str(sandbox_script), str(config_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        preexec_fn=_apply_rlimit,
    )
    if proc.returncode != 0:
        err_low = proc.stderr.lower()
        if (
            not receipt_path.exists()
            and "unshare:" in err_low
            and ("operation not permitted" in err_low or "permission denied" in err_low)
        ):
            raise SandboxUnsupportedError(
                "Host Linux kernel/AppArmor blocked unprivileged user namespaces (`unshare -Un`). "
                "On Ubuntu 24.04+ either enable userns (`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`) "
                f"or run without --sandbox.\nSTDERR:\n{proc.stderr}"
            )
        raise RuntimeError(
            f"Sandboxed worker failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    receipt = json.loads(receipt_path.read_bytes())
    return {"receipt": receipt, "stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode}
