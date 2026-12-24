"""Independent symbolic replay, common-domain witness, offline sandbox, and attribution."""
from spinor_simplify.verifier.attribution import build_attribution_report, classify_termination
from spinor_simplify.verifier.domain import audit_sealed_run, verify_path_and_domain
from spinor_simplify.verifier.replay import replay_edges
from spinor_simplify.verifier.sandbox import run_in_sandbox

__all__ = [
    "audit_sealed_run",
    "build_attribution_report",
    "classify_termination",
    "replay_edges",
    "run_in_sandbox",
    "verify_path_and_domain",
]
