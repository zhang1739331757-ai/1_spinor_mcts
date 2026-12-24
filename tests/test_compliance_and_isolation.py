"""Automated compliance, generic-preprocessing, and train-test isolation regression tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

from spinor_simplify import list_presets, load_preset
from spinor_simplify.core.packet import reject_hints, validate_and_strip_packet

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_blind_solver_never_imports_known_cut_or_templates():
    """Verify spinor_simplify blind solver never imports specialized known-cut reconstruction."""
    import audit_compliance_and_isolation as aud

    res = aud.audit_preprocessing_and_isolation()
    assert res["strict_isolation_pass"] is True, f"Isolation violation: {res}"
    assert res["blind_imports_of_list_cut"] == []
    assert res["blind_imports_of_spinor_known_cut"] == []
    assert res["preset_references_to_known_cut"] == []


def test_packet_ingress_strips_process_and_rejects_answer_hints():
    """Verify packet loader strips process/helicity metadata and rejects forbidden answer hints."""
    valid_raw = {
        "schema": "paper-forward-input-v1",
        "process": "6g_nmhv",
        "source_dag": {
            "schema": "spinor-factor-dag-v1",
            "labels": ["1", "2", "3", "4"],
            "relations": [[1, 1, 1, 1]],
            "references": [],
            "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
            "root": 0,
        },
        "source_nonzero_guards": [],
    }
    pkt = validate_and_strip_packet(valid_raw)
    rec = pkt.to_record()
    assert "process" not in rec

    for forbidden in ("helicity", "target", "bcfw", "csw", "r_invariant", "parke_taylor", "reference_answer"):
        bad = dict(valid_raw, **{forbidden: "forbidden"})
        try:
            validate_and_strip_packet(bad)
            raise AssertionError(f"Expected validate_and_strip_packet to reject key {forbidden!r}")
        except ValueError:
            pass


def test_three_network_train_test_digest_isolation():
    """Run compliance & digest isolation check and verify non-empty training pools and archived receipt."""
    import audit_compliance_and_isolation as aud

    rep = aud.run_audit(write_report=False)
    assert rep["all_checks_passed"] is True
    assert rep["non_empty_training_pools"] is True
    assert rep["empty_training_pools"] == []
    assert rep["non_empty_core_test_suites"] is True
    assert rep["total_exact_digest_overlaps"] == 0
    for pname in aud.REQUIRED_TRAINING_POOLS:
        assert rep["training_pools"][pname]["unique_digests"] > 0, f"Pool {pname} unexpectedly empty"
    # Verify bundled test suites were actually scanned
    assert rep["test_suites_counts"]["repo_bundled_15_examples"] == 15
    assert rep["test_suites_counts"]["sec61_constructed_2000"] == 2000
    receipt_path = REPO_ROOT / "reports" / "COMPLIANCE_AND_ISOLATION_AUDIT.json"
    assert receipt_path.is_file()
    archived = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert archived["all_checks_passed"] is True
    assert archived["non_empty_training_pools"] is True
    assert archived["total_exact_digest_overlaps"] == 0
    assert "/home/cy" not in receipt_path.read_text(encoding="utf-8")


def test_compliance_audit_fails_closed_when_pools_empty(monkeypatch):
    """Verify the audit NEVER returns all_checks_passed=True when training pools are missing/empty."""
    import audit_compliance_and_isolation as aud

    monkeypatch.delenv("SPINOR_RUNS_ROOT", raising=False)
    rep = aud.run_audit(write_report=False, bundled_digests_path=None)
    assert rep["non_empty_training_pools"] is False
    assert len(rep["empty_training_pools"]) == len(aud.REQUIRED_TRAINING_POOLS)
    assert rep["all_checks_passed"] is False


def test_sec61_bucket_classification_and_plateau85_guards():
    """Verify Sec. 6.1 metadata buckets (1200 simple / 800 complex) and explicit plateau85 guards."""
    sec61_dir = REPO_ROOT / "legacy_demos" / "case_sec61_fivepoint_2000"
    if str(sec61_dir) not in sys.path:
        sys.path.insert(0, str(sec61_dir))
    import run_unified_sec61 as r61

    meta = r61.load_eval_metadata()
    assert len(meta) == 2000
    n_simple = sum(1 for v in meta.values() if v["bucket"] == "simple")
    n_complex = sum(1 for v in meta.values() if v["bucket"] == "complex")
    assert n_simple == 1200
    assert n_complex == 800

    p85 = json.loads((REPO_ROOT / "examples" / "inputs" / "loop3_5pt_plateau85.json").read_text(encoding="utf-8"))
    assert len(p85.get("source_nonzero_guards", [])) == 20
