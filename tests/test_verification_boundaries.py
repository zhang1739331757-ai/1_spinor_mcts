"""Regression tests for v2.0.1 verification boundaries (C1-C5)."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from spinor_simplify import Simplifier, audit_sealed_run, parse_packet
from spinor_simplify.cli import main as cli_main
from spinor_simplify.core.io import save_packet
from spinor_simplify.verifier.domain import verify_path_and_domain


def test_inline_expr_preserves_original_denominator_guards():
    for expr in ("0 / <1 2>", "1 / <1 2> - 1 / <1 2>"):
        pkt = parse_packet(expr, labels=["1", "2", "3", "4"])
        assert len(pkt.source_nonzero_guards) == 1, f"Lost original guard for {expr!r}"
        receipt = verify_path_and_domain(pkt, [])
        assert receipt["accepted"] is True
        assert receipt["exact_common_domain_nonempty"] is True
        assert receipt["complete_nonzero_conditions"] >= 1


def test_verify_rejects_tampered_endpoint_text(example_inputs: Path, tmp_path: Path):
    out = tmp_path / "tree4"
    src = example_inputs / "tree4_mhv.json"
    Simplifier("fast_tree_direct").simplify_file(src, output_dir=out, verify=True)

    # Valid run passes
    ok = audit_sealed_run(out, src)
    assert ok["accepted"] is True
    assert ok["full_source_binding_verified"] is True

    # Tampering only display string endpoint_text must fail closed
    seal_path = out / "SEALED.json"
    sealed = json.loads(seal_path.read_text(encoding="utf-8"))
    sealed["endpoint_text"] = "0"
    seal_path.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="endpoint_text differs"):
        audit_sealed_run(out, src)


def test_reused_output_dir_with_no_verify_does_not_show_stale_audit(
    example_inputs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    shared_dir = tmp_path / "reused"
    t4 = example_inputs / "tree4_mhv.json"
    t5 = example_inputs / "tree5_mhv.json"

    Simplifier("fast_tree_direct").simplify_file(t4, output_dir=shared_dir, verify=True)
    assert (shared_dir / "PATH_AUDIT.json").is_file()
    old_audit = (shared_dir / "PATH_AUDIT.json").read_text(encoding="utf-8")

    # Second run into same dir with --no-verify must remove stale PATH_AUDIT.json
    Simplifier("fast_tree_direct").simplify_file(t5, output_dir=shared_dir, verify=False)
    assert not (shared_dir / "PATH_AUDIT.json").exists()

    cli_main(["inspect", str(shared_dir), "--json"])
    info = json.loads(capsys.readouterr().out)
    assert info["audit_status"] == "unverified"
    assert info["audit_accepted"] is None
    assert info["verified_common_domain"] is None

    # Even if an old PATH_AUDIT.json is manually placed back, inspect must detect seal mismatch
    (shared_dir / "PATH_AUDIT.json").write_text(old_audit, encoding="utf-8")
    cli_main(["inspect", str(shared_dir), "--json"])
    info2 = json.loads(capsys.readouterr().out)
    assert info2["audit_status"] == "stale_audit_mismatch"
    assert info2["audit_accepted"] is None
    assert info2["verified_common_domain"] is None


def test_canonical_vs_raw_file_binding_distinction(example_inputs: Path, tmp_path: Path):
    # 1. File-based --input checks both canonical binding and raw file bytes
    src = example_inputs / "tree4_mhv.json"
    out_file = tmp_path / "from_file"
    Simplifier("fast_tree_direct").simplify_file(src, output_dir=out_file, verify=True)
    rec = audit_sealed_run(out_file, src)
    assert rec["canonical_source_binding_verified"] is True
    assert rec["raw_source_file_sha256_verified"] is True
    assert rec["full_source_binding_verified"] is True

    # Appending a single newline alters raw bytes and must fail closed
    src_nl = tmp_path / "tree4_nl.json"
    src_nl.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source file SHA-256 differs"):
        audit_sealed_run(out_file, src_nl)

    # 2. Inline --expr has no original file SHA; canonical passes, raw file byte check is None
    pkt = parse_packet("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>", labels=["1", "2", "3", "4"])
    out_expr = tmp_path / "from_expr"
    Simplifier("fast_tree_direct").simplify(pkt, output_dir=out_expr, verify=True)

    compact_json = tmp_path / "expr_compact.json"
    compact_json.write_text(json.dumps(pkt.to_record(), separators=(",", ":")), encoding="utf-8")
    pretty_json = tmp_path / "expr_pretty.json"
    save_packet(pkt, pretty_json)

    for candidate in (compact_json, pretty_json):
        rec_e = audit_sealed_run(out_expr, candidate)
        assert rec_e["accepted"] is True
        assert rec_e["canonical_source_binding_verified"] is True
        assert rec_e["raw_source_file_sha256_verified"] is None
        assert rec_e["full_source_binding_verified"] is False


def test_config_verify_after_solve_false_and_search_status_exposed(
    example_inputs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    cfg_path = tmp_path / "no_verify_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "custom_no_verify",
                "total_seconds": 30.0,
                "verify_after_solve": False,
                "search": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out_cfg"
    cli_main(
        [
            "simplify",
            "--input",
            str(example_inputs / "tree4_mhv.json"),
            "--config",
            str(cfg_path),
            "--output",
            str(out),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["verified_common_domain"] is None
    assert summary["search_status"] == "not_run"
    assert summary["search_visits"] == 0
    assert not (out / "PATH_AUDIT.json").exists()
