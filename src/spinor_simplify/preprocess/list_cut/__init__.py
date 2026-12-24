"""Explicit historical regression on published three-vertex cuts.

This module is intentionally absent from the source-only pipeline. A
returned record binds the known-cut provenance, DAG, guards and evidence.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from spinor_simplify.core.dag import CutDAG, compact_text
from spinor_simplify.core.packet import validate_and_strip_packet
from ._proof import require, split_and_verify, verify_end
from ._registered import REGISTERED_INPUTS

__all__ = ["preprocess_list_cut", "verify_list_cut"]


def _packet(path):
    require(__debug__, "use Python with assertions enabled")
    data = Path(path).read_bytes()
    raw = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
    packet = validate_and_strip_packet(raw, source_sha256=hashlib.sha256(data).hexdigest())
    require(set(raw) == {"schema", "source_dag", "source_nonzero_guards"}
            and packet.schema == "paper-forward-input-v1", "expected a complete original packet")
    require(packet.canonical_packet_sha256 in REGISTERED_INPUTS,
            "known-cut replay is restricted to registered full inputs with their guards")
    names = {n["name"] for n in packet.source_dag.nodes if n["type"] == "parameter"}
    require(names == {f"x1[{j}]" for j in range(1, 6)}, "requires five raw affine parameters")
    return packet


def preprocess_list_cut(source: str | Path) -> dict[str, Any]:
    """Run from a registered raw file to the verified cut expression in one call.

    No intermediate expression is supplied by the caller. A failed gate raises
    an exception and does not yield a substitute expression.
    """
    packet = _packet(source)
    try:
        from spinor_known_cut import rebuild
    except ModuleNotFoundError as exc:
        if exc.name != "spinor_known_cut":
            raise
        raise ValueError("this explicit reproduction requires the separate spinor-known-cut extension") from exc
    parts, affine, gates = split_and_verify(packet)
    end, recipe = rebuild(packet, parts)
    verified, guards = verify_end(packet, parts, end, gates)
    return dict(schema="known-list-cut-v1", scope="exposed_historical_reproduction",
                source_sha256=packet.source_sha256, input_packet=packet.canonical_packet_sha256,
                unknown_forward_discovery=False, physics_origin_proven=False,
                gnn_forwards=0, mcts_visits=0, accepted=True, affine=affine, recipe=recipe,
                verification=verified, expression=end.record, nonzero_guards=guards)


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _artifacts(record):
    body = _canonical(record)
    text = (compact_text(CutDAG(record["expression"])) + "\n").encode()
    report = {k: v for k, v in record.items() if k not in ("expression", "nonzero_guards")}
    report.update(record_sha256=hashlib.sha256(body).hexdigest(),
                  text_sha256=hashlib.sha256(text).hexdigest())
    return {"result.json.gz": gzip.compress(body, mtime=0),
            "expression.txt": text, "VERIFIED.json": (json.dumps(report, indent=2, sort_keys=True)+"\n").encode()}


def verify_list_cut(source: str | Path, directory: str | Path) -> dict[str, Any]:
    """Rebuild the whole receipt from the original source and compare all files."""
    path = Path(directory)
    sealed = (path/"result.json.gz").read_bytes()
    record = json.loads(gzip.decompress(sealed))
    require(isinstance(record, dict) and record.get("schema") == "known-list-cut-v1"
            and record.get("accepted") is True
            and record.get("scope") == "exposed_historical_reproduction"
            and record.get("unknown_forward_discovery") is False, "wrong historical result type")
    require(record.get("source_sha256") == hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "original file changed")
    companions = {name: (path / name).read_bytes() for name in ("VERIFIED.json", "expression.txt")}
    report = json.loads(companions["VERIFIED.json"])
    require(isinstance(report, dict)
            and report.get("record_sha256") == hashlib.sha256(_canonical(record)).hexdigest()
            and report.get("text_sha256") == hashlib.sha256(companions["expression.txt"]).hexdigest(),
            "result or expression digest mismatch")
    fresh = preprocess_list_cut(source)
    require(_canonical(fresh) == _canonical(record), "recomputed result or certificate mismatch")
    for name, data in _artifacts(fresh).items():
        if name != "result.json.gz":
            require(companions[name] == data, "companion file changed: "+name)
    return fresh


def command(args):
    if args.verify:
        directory = Path(args.verify)
        record = verify_list_cut(args.input, directory)
    else:
        directory = Path(args.output)
        require(not directory.exists(), "please choose a fresh output directory")
        record = preprocess_list_cut(args.input)
        files = _artifacts(record)
        directory.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            with (directory/name).open("xb") as h:
                h.write(data)
    blocks = record["affine"]
    proof = record["verification"]
    print(json.dumps(dict(output=str(directory), scope=record["scope"],
                          T=[blocks["source"]["T"], blocks["blocks"]["0"]["T"], proof["endpoint"]["T"]],
                          C=[blocks["source"]["C"], blocks["blocks"]["0"]["C"], proof["endpoint"]["C"]],
                          branches=proof["branch_terms"], guards=proof["domain_guard_count"],
                          exact=proof["difference"]["exact_difference_zero"],
                          gnn_forwards=record["gnn_forwards"], mcts_visits=record["mcts_visits"])))
    return 0
