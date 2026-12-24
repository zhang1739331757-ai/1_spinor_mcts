"""Cross-platform PyTorch device selection for CPU, NVIDIA CUDA, Linux AMD ROCm, and Apple Silicon MPS."""
from __future__ import annotations

import platform
from typing import Any

import torch


def has_cuda() -> bool:
    return bool(torch.cuda.is_available())


def has_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None)) and bool(torch.cuda.is_available())


def has_mps() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto | auto_gpu | cpu | cuda | cuda:N | rocm | mps`` into a validated ``torch.device``."""
    spec = (requested or "auto").strip().lower()
    if spec in ("auto", "auto_gpu"):
        if has_cuda():
            return torch.device("cuda")
        if has_mps():
            return torch.device("mps")
        return torch.device("cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "rocm":
        if not has_rocm():
            raise RuntimeError(
                "Requested device 'rocm', but ROCm-enabled PyTorch (torch.version.hip) is not available."
            )
        return torch.device("cuda")
    if spec == "cuda" or spec.startswith("cuda:"):
        if not has_cuda():
            raise RuntimeError(
                f"Requested device {requested!r}, but CUDA/ROCm GPU is not available in this PyTorch build."
            )
        return torch.device(spec)
    if spec == "mps":
        if not has_mps():
            raise RuntimeError(
                "Requested device 'mps', but Apple Silicon MPS is not available on this machine."
            )
        return torch.device("mps")
    raise ValueError(f"Unsupported device specification {requested!r}; expected auto, cpu, cuda, rocm, or mps")


def move_position_inputs(data: tuple[torch.Tensor, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Move the 5-tuple ``(x, edges, nodes, parents, rows)`` to ``device``."""
    return tuple(t.to(device) for t in data)


def device_diagnostics() -> dict[str, Any]:
    """Return runtime platform, FLINT, and PyTorch accelerator diagnostics."""
    import flint  # type: ignore

    cuda_avail = has_cuda()
    rocm_avail = has_rocm()
    mps_avail = has_mps()
    gpu_name = None
    if cuda_avail:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "unknown"
    cuda_worker = None
    if not cuda_avail and platform.system() == "Linux":
        try:
            from spinor_simplify.search.gpu_worker import find_cuda_python

            cuda_worker = find_cuda_python()
        except Exception:
            cuda_worker = None
    return {
        "os": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "python_flint": getattr(flint, "__version__", "installed"),
        "cuda_available": cuda_avail,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_worker_python": cuda_worker,
        "rocm_available": rocm_avail,
        "rocm_hip_version": getattr(torch.version, "hip", None),
        "mps_available": mps_avail,
        "gpu_name": gpu_name,
        "auto_device": str(resolve_device("auto")),
        "linux_sandbox_supported": platform.system() == "Linux" and platform.machine() == "x86_64",
    }
