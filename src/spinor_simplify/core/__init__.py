"""Core CutDAG data structures, I/O, metrics, and strict source-only packet validation."""
from spinor_simplify.core.dag import (
    CutDAG,
    MetricUnavailable,
    compact_text,
    cost,
    digest,
    expression_text,
    extract_guards,
    fragment,
    measure_laurent,
    metric,
    metric_key,
    normalize,
    profile_dag,
)
from spinor_simplify.core.io import (
    adapt_feyncalc_record,
    format_expression,
    parse_expression,
    parse_packet,
    save_packet,
)
from spinor_simplify.core.packet import (
    SourcePacket,
    load_packet,
    packet_from_dag,
    validate_and_strip_packet,
)

__all__ = [
    "CutDAG",
    "MetricUnavailable",
    "SourcePacket",
    "adapt_feyncalc_record",
    "compact_text",
    "cost",
    "digest",
    "expression_text",
    "extract_guards",
    "format_expression",
    "fragment",
    "load_packet",
    "measure_laurent",
    "metric",
    "metric_key",
    "normalize",
    "packet_from_dag",
    "parse_expression",
    "parse_packet",
    "profile_dag",
    "save_packet",
    "validate_and_strip_packet",
]
