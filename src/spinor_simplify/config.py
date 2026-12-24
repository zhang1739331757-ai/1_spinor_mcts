"""Configuration dataclasses, wheel-safe packaged preset loader, and budget overrides."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from importlib import resources
import json
from pathlib import Path
from typing import Any

from spinor_simplify.preprocess.pipeline import PreprocessConfig
from spinor_simplify.search.mcts_bridge import SearchBudget

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
PRESETS_DIR = ASSETS_DIR / "presets"
DEFAULT_MODELS_DIR = ASSETS_DIR / "models"


def get_presets_dir() -> Path:
    """Return the installed package presets directory (works from source tree or wheel)."""
    if PRESETS_DIR.is_dir():
        return PRESETS_DIR
    ref = resources.files("spinor_simplify").joinpath("assets/presets")
    return Path(str(ref))


def get_default_models_dir() -> Path:
    """Return the installed package models directory containing pinned checkpoints and registry.json."""
    if DEFAULT_MODELS_DIR.is_dir():
        return DEFAULT_MODELS_DIR
    ref = resources.files("spinor_simplify").joinpath("assets/models")
    return Path(str(ref))


@dataclass(frozen=True)
class DirectConfig:
    allow_exact_chart: bool = True
    allow_legacy_chart: bool = False
    allow_pole_groups: bool = False
    pole_group_seconds: float = 180.0
    pole_group_pairwise_merge: bool = False
    allow_generic_closure: bool = False
    closure_seconds: float = 35.0
    allow_mandelstam: bool = False
    mandelstam_seconds: float = 15.0
    chart_seconds: float = 45.0
    leaf_schouten_seconds: float = 6.0
    leaf_momentum_seconds: float = 6.0
    leaf_chart_seconds: float = 3.0
    allow_sparse_chart: bool = False
    sparse_step_seconds: float = 150.0


@dataclass(frozen=True)
class SimplifierConfig:
    name: str = "cascade_gnn_default"
    description: str = "Preprocess -> gated exact_chart -> GNN-MCTS bridge"
    total_seconds: float = 400.0
    verify_after_solve: bool = True
    verify_seconds: float = 90.0
    model_dir: str | None = None
    device: str = "auto"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    direct: DirectConfig = field(default_factory=DirectConfig)
    search: SearchBudget = field(default_factory=SearchBudget)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SimplifierConfig":
        pre = PreprocessConfig(**raw.get("preprocess", {}))
        direct = DirectConfig(**raw.get("direct", {}))
        if direct.allow_sparse_chart or getattr(pre, "enable_sparse_zero", False):
            from spinor_simplify.core.packet import reject_hints
            reject_hints(raw)
            if type(raw.get("verify_after_solve", True)) is not bool:
                raise ValueError("sparse verification flag must be boolean")
        search_raw = dict(raw.get("search", {}))
        device = str(raw.get("device", search_raw.get("device", "auto")))
        search_raw.setdefault("device", device)
        if "dynamic_short_routes" in search_raw and isinstance(search_raw["dynamic_short_routes"], list):
            search_raw["dynamic_short_routes"] = tuple(str(x) for x in search_raw["dynamic_short_routes"])
        search = SearchBudget(**search_raw)
        return cls(
            name=str(raw.get("name", "custom")),
            description=str(raw.get("description", "")),
            total_seconds=float(raw.get("total_seconds", 400.0)),
            verify_after_solve=bool(raw.get("verify_after_solve", True)),
            verify_seconds=float(raw.get("verify_seconds", 90.0)),
            model_dir=raw.get("model_dir"),
            device=device,
            preprocess=pre,
            direct=direct,
            search=search,
        )

    def with_budget(
        self,
        *,
        total_seconds: float | None = None,
        max_rounds: int | None = None,
        root_visits_per_round: int | None = None,
        horizon: int | None = None,
        tool_calls_per_round: int | None = None,
        round_seconds: float | None = None,
        search_enabled: bool | None = None,
        search_mode: str | None = None,
        allow_exact_chart: bool | None = None,
        model_dir: str | None = None,
        device: str | None = None,
        seed: int | None = None,
        root_prior_temperature: float | None = None,
        root_dirichlet_alpha: float | None = None,
        root_dirichlet_epsilon: float | None = None,
        consistent_tree_value: bool | None = None,
        gpu_worker_python: str | None = None,
    ) -> "SimplifierConfig":
        """Return a new config with user-specified budget/model/device overrides applied."""
        search_updates: dict[str, Any] = {}
        if max_rounds is not None:
            search_updates["max_rounds"] = max_rounds
        if root_visits_per_round is not None:
            search_updates["root_visits_per_round"] = root_visits_per_round
        if horizon is not None:
            search_updates["horizon"] = horizon
        if tool_calls_per_round is not None:
            search_updates["tool_calls_per_round"] = tool_calls_per_round
        if round_seconds is not None:
            search_updates["round_seconds"] = round_seconds
        if search_enabled is not None:
            search_updates["enabled"] = search_enabled
        if search_mode is not None:
            search_updates["mode"] = search_mode
        if device is not None:
            search_updates["device"] = device
        if seed is not None:
            search_updates["seed"] = seed
        if root_prior_temperature is not None:
            search_updates["root_prior_temperature"] = root_prior_temperature
        if root_dirichlet_alpha is not None:
            search_updates["root_dirichlet_alpha"] = root_dirichlet_alpha
        if root_dirichlet_epsilon is not None:
            search_updates["root_dirichlet_epsilon"] = root_dirichlet_epsilon
        if consistent_tree_value is not None:
            search_updates["consistent_tree_value"] = consistent_tree_value
        if gpu_worker_python is not None:
            search_updates["gpu_worker_python"] = gpu_worker_python

        direct_updates: dict[str, Any] = {}
        if allow_exact_chart is not None:
            direct_updates["allow_exact_chart"] = allow_exact_chart

        return replace(
            self,
            total_seconds=total_seconds if total_seconds is not None else self.total_seconds,
            model_dir=model_dir if model_dir is not None else self.model_dir,
            device=device if device is not None else self.device,
            direct=replace(self.direct, **direct_updates) if direct_updates else self.direct,
            search=replace(self.search, **search_updates) if search_updates else self.search,
        )


def list_presets(presets_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """List available built-in configuration presets (packaged inside wheel)."""
    directory = presets_dir if presets_dir is not None else get_presets_dir()
    out: dict[str, dict[str, Any]] = {}
    if not directory.is_dir():
        return out
    for p in sorted(directory.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        kind = data.get("kind", "simplifier")
        out[p.stem] = {
            "path": str(p),
            "name": data.get("name", p.stem),
            "description": data.get("description", ""),
            "kind": kind,
            "usable_with_simplify": kind != "training",
        }
    return out


def load_preset(name: str, presets_dir: Path | None = None) -> SimplifierConfig:
    """Load a named simplifier preset from packaged ``assets/presets/<name>.json``."""
    directory = presets_dir if presets_dir is not None else get_presets_dir()
    path = directory / f"{name}.json"
    usable = sorted(k for k, v in list_presets(directory).items() if v.get("usable_with_simplify"))
    if not path.is_file():
        raise FileNotFoundError(f"Unknown preset {name!r}. Valid simplifier presets: {usable}")
    try:
        return load_config(path)
    except ValueError as exc:
        raise ValueError(f"{exc}. Valid simplifier presets: {usable}") from exc


def load_config(path: str | Path) -> SimplifierConfig:
    """Load a ``SimplifierConfig`` from a JSON config file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("kind") == "training":
        raise ValueError(f"{path} is a training preset, not a simplifier preset")
    return SimplifierConfig.from_dict(raw)
