"""Public GNN policy/value model wrappers with mandatory SHA-256 registry verification and device support."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.search.device import resolve_device
from spinor_simplify.core.kernel.network import PolicyValue, action_features, graph  # type: ignore
from spinor_simplify.core.kernel import position_network  # type: ignore
from spinor_simplify.core.kernel.position_network import (  # type: ignore
    KINDS as ACTION_KINDS,
    PositionModel,
    PositionModelV4,
    SCHEMA as POSITION_SCHEMA,
    SCHEMA_V4 as POSITION_SCHEMA_V4,
    inputs as position_inputs,
)

__all__ = [
    "ACTION_KINDS",
    "POSITION_SCHEMA",
    "POSITION_SCHEMA_V4",
    "PolicyValue",
    "PositionModel",
    "PositionModelV4",
    "action_features",
    "enforce_checkpoint_integrity",
    "graph",
    "load_position_model",
    "position_inputs",
    "resolve_model_dir",
    "save_position_model",
    "sha256_file",
    "verify_registry",
]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enforce_checkpoint_integrity(model_dir: str | Path, filename: str = "position_whole.pt") -> str:
    """Verify ``model_dir/filename`` against ``model_dir/registry.json`` whenever a registry is present.

    Fails closed with ``ValueError`` if a registered checkpoint's SHA-256 digest
    does not match. Returns the verified SHA-256 digest of the checkpoint file.
    """
    directory = Path(model_dir)
    ckpt = directory / filename
    if not ckpt.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt}")
    actual = sha256_file(ckpt)
    registry_path = directory / "registry.json"
    if registry_path.is_file():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        for entry in reg.get("models", {}).values():
            if entry.get("file") == filename:
                expected = entry.get("sha256")
                if expected != actual:
                    raise ValueError(
                        f"Model checkpoint SHA-256 mismatch for {ckpt}: expected {expected}, got {actual}"
                    )
                break
    return actual


def load_position_model(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    device: str = "cpu",
) -> Any:
    """Load a ``PositionModel`` (V1/V2/V3/V4) checkpoint with integrity verification onto ``device``."""
    file_path = Path(path)
    actual = enforce_checkpoint_integrity(file_path.parent, file_path.name)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Model checkpoint SHA-256 mismatch for {file_path}: expected {expected_sha256}, got {actual}")
    target_device = resolve_device(device)
    model = position_network.load(file_path)
    return model.to(target_device).eval()


def save_position_model(
    model: PositionModel,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist a ``PositionModel`` checkpoint (CPU state_dict) using the standard schema."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, Any] = {
        "schema": POSITION_SCHEMA,
        "width": int(model.width),
        "weights": cpu_state,
    }
    if metadata:
        payload.update(metadata)
    torch.save(payload, out)
    return out


def resolve_model_dir(model_path_or_dir: str | Path | None) -> Path:
    """Resolve a checkpoint file or directory into a directory containing ``position_whole.pt``."""
    if model_path_or_dir is None:
        from spinor_simplify.config import get_default_models_dir

        candidate = get_default_models_dir()
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"Default packaged model directory not found: {candidate}")
    p = Path(model_path_or_dir)
    if p.is_file():
        return p.parent
    if p.is_dir():
        return p
    raise FileNotFoundError(f"Model path does not exist: {p}")


def verify_registry(registry_path: str | Path | None = None) -> dict[str, Any]:
    """Verify every registered checkpoint file matches its pinned SHA-256 digest."""
    if registry_path is None:
        from spinor_simplify.config import get_default_models_dir

        reg_file = get_default_models_dir() / "registry.json"
    else:
        reg_file = Path(registry_path)
    data = json.loads(reg_file.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    for name, entry in data.get("models", {}).items():
        target = (reg_file.parent / entry["file"]).resolve()
        exists = target.is_file()
        actual = sha256_file(target) if exists else None
        results[name] = {
            "path": str(target),
            "exists": exists,
            "expected_sha256": entry["sha256"],
            "actual_sha256": actual,
            "verified": exists and actual == entry["sha256"],
        }
    return results
