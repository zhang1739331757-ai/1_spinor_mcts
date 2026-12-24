"""spinor-simplify: Target-blind spinor-helicity simplification with preprocessing, exact algebra, and GNN-MCTS."""
from spinor_simplify.config import DirectConfig, SimplifierConfig, list_presets, load_config, load_preset
from spinor_simplify.core import (
    CutDAG,
    SourcePacket,
    format_expression,
    load_packet,
    parse_expression,
    parse_packet,
    validate_and_strip_packet,
)
from spinor_simplify.preprocess import PreprocessConfig
from spinor_simplify.search import (
    PositionModel,
    PositionModelV4,
    SearchBudget,
    SignedZeroNet,
    ZeroNet,
    load_position_model,
    load_zero_model,
)
from spinor_simplify.solver import SimplificationResult, Simplifier, simplify_expression, simplify_file
from spinor_simplify.verifier import audit_sealed_run, verify_path_and_domain

__version__ = "2.0.6"

__all__ = [
    "CutDAG",
    "DirectConfig",
    "PositionModel",
    "PositionModelV4",
    "PreprocessConfig",
    "SearchBudget",
    "SignedZeroNet",
    "SimplificationResult",
    "Simplifier",
    "SimplifierConfig",
    "SourcePacket",
    "ZeroNet",
    "__version__",
    "audit_sealed_run",
    "format_expression",
    "list_presets",
    "load_config",
    "load_packet",
    "load_position_model",
    "load_preset",
    "load_zero_model",
    "parse_expression",
    "parse_packet",
    "simplify_expression",
    "simplify_file",
    "verify_path_and_domain",
]
