"""Synthetic curriculum generator, forward-certified bridge curriculum generator, and GNN trainer."""
from spinor_simplify.training.bridge_curriculum import (
    BridgeCurriculumConfig,
    build_bridge_curriculum,
    probe_bridge_state,
    select_balanced_candidates,
)
from spinor_simplify.training.synthetic_curriculum import (
    CURRICULUM_LEVELS,
    SyntheticCurriculumConfig,
    build_synthetic_curriculum,
    generate_synthetic_dag,
)
from spinor_simplify.training.trainer import TrainingConfig, train_position_model

__all__ = [
    "BridgeCurriculumConfig",
    "CURRICULUM_LEVELS",
    "SyntheticCurriculumConfig",
    "TrainingConfig",
    "build_bridge_curriculum",
    "build_synthetic_curriculum",
    "generate_synthetic_dag",
    "probe_bridge_state",
    "select_balanced_candidates",
    "train_position_model",
]
