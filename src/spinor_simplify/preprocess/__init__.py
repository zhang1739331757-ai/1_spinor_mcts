"""Source-derived unknown-expression preprocessing modules."""
from spinor_simplify.preprocess.grouped_contraction import (
    contract_momentum,
    grouped_transform,
    momentum_relations,
    split_composite_groups,
    verify_grouped_step,
)
from spinor_simplify.preprocess.infinity_elimination import (
    pull_back_chart_guards,
    select_finite_frames,
    select_infinity_charts,
    simplify_parametric_infinity,
    verify_infinity_elimination,
)
from spinor_simplify.preprocess.little_group_split import (
    reassemble_sectors,
    simplify_by_little_group,
    split_by_little_group,
    verify_little_group_split,
)
from spinor_simplify.preprocess.loop_topology import (
    derive_vertex_incidence,
    lift_from_local_relation,
    project_to_local_relation,
    separate_loop_factors,
    simplify_loop_factors,
    verify_loop_factor_step,
)
from spinor_simplify.preprocess.parameter_split import (
    reassemble_from_parameters,
    simplify_by_parameter_split,
    split_by_parameters,
    verify_parameter_split,
)
from spinor_simplify.preprocess.pipeline import PreprocessConfig, run_preprocessing
from spinor_simplify.preprocess.ring_factor import (
    pull_factors,
    ring_factor_loop,
    verify_ring_factor_step,
)
from spinor_simplify.preprocess.three_loop_cascade import preprocess_parametric_multiloop

__all__ = [
    "PreprocessConfig",
    "contract_momentum",
    "derive_vertex_incidence",
    "grouped_transform",
    "lift_from_local_relation",
    "momentum_relations",
    "preprocess_parametric_multiloop",
    "project_to_local_relation",
    "pull_back_chart_guards",
    "pull_factors",
    "reassemble_from_parameters",
    "reassemble_sectors",
    "ring_factor_loop",
    "run_preprocessing",
    "select_finite_frames",
    "select_infinity_charts",
    "separate_loop_factors",
    "simplify_by_little_group",
    "simplify_by_parameter_split",
    "simplify_loop_factors",
    "simplify_parametric_infinity",
    "split_by_little_group",
    "split_by_parameters",
    "split_composite_groups",
    "verify_grouped_step",
    "verify_infinity_elimination",
    "verify_little_group_split",
    "verify_loop_factor_step",
    "verify_parameter_split",
    "verify_ring_factor_step",
]
