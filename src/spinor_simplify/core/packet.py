"""Strict source-only input packet handling with complete cryptographic input/guard digests."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from spinor_simplify.core.dag import CutDAG, digest, extract_guards

ALLOWED_PACKET_KEYS = frozenset({"schema", "source_dag", "source_nonzero_guards", "process", "topology"})
GUARDED_PROBLEM_KEYS = frozenset(
    {
        "schema",
        "source_dag",
        "guard_dags",
        "context",
        "vertices",
        "original_poles",
        "kinematics",
        "provenance",
        "process",
        "topology",
    }
)
FORBIDDEN_LEAK_KEYS = frozenset(
    {
        "target",
        "target_dag",
        "reference",
        "reference_dag",
        "answer",
        "expected",
        "goal_C",
        "target_C",
        "teacher_path",
        "old_endpoint",
        "parke_taylor",
    }
)


@dataclass(frozen=True)
class SourcePacket:
    """Validated unknown-expression input packet with cryptographic input & guard hashes.

    Any optional ``process`` metadata present in an input file is explicitly
    dropped here so the unknown-expression solver can never inspect helicity,
    ordering, or target-amplitude labels.
    """

    source_dag: CutDAG
    source_nonzero_guards: tuple[dict[str, Any], ...]
    schema: str = "paper-forward-input-v1"
    topology: dict[str, Any] | None = None
    source_sha256: str | None = None

    def to_record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "schema": self.schema,
            "source_dag": self.source_dag.record,
            "source_nonzero_guards": list(self.source_nonzero_guards),
        }
        if self.topology is not None:
            rec["topology"] = self.topology
        return rec

    @property
    def guards_sha256(self) -> str:
        """Order-normalized cryptographic digest of the complete declared nonzero guard set."""
        return digest(sorted(digest(g) for g in self.source_nonzero_guards))

    @property
    def canonical_packet_sha256(self) -> str:
        """Complete canonical digest binding source_dag, all nonzero guards, and optional topology."""
        payload = {
            "source_dag_digest": self.source_dag.digest,
            "guards_sha256": self.guards_sha256,
            "guard_count": len(self.source_nonzero_guards),
            "topology": self.topology,
        }
        return digest(payload)


_DENIED = {k.lower() for k in FORBIDDEN_LEAK_KEYS} | {
    "old_path", "reference_path", "teacher", "teacher_trace", "endpoint", "encoding_endpoint",
    "solution", "target_complexity", "stop_at", "goal", "goal_t", "target_t", "bcfw", "csw",
    "r_invariant", "superamplitude", "selected_path", "expected_endpoint", "expected_path",
}


def reject_hints(value: Any) -> None:
    """Check all levels, including discarded metadata and direct Python inputs."""
    if isinstance(value, dict):
        bad = [k for k in value if str(k).lower().replace("-", "_") in _DENIED]
        if bad:
            raise ValueError(f"Forbidden target/answer keys present in solver input: {bad}")
        for v in value.values():
            reject_hints(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            reject_hints(v)


def validate_and_strip_packet(raw: dict[str, Any], *, source_sha256: str | None = None) -> SourcePacket:
    """Validate packet structure, reject answer/target keys, and strip ``process`` metadata."""
    if not isinstance(raw, dict):
        raise ValueError("Input packet must be a JSON object")
    reject_hints(raw)

    if "source_dag" in raw:
        if raw.get("schema") == "spinor-egraph-guarded-problem-v1" and "guard_dags" in raw:
            extra = set(raw.keys()) - GUARDED_PROBLEM_KEYS
            if extra:
                raise ValueError(f"Unrecognized guarded-problem packet keys: {sorted(extra)}")
            dag = CutDAG(raw["source_dag"])
            gd = raw["guard_dags"]
            if isinstance(gd, dict):
                guards = tuple(gd[k] for k in sorted(gd.keys()))
            elif isinstance(gd, list):
                guards = tuple(gd)
            else:
                raise ValueError("guard_dags must be a dict or list")
            schema = "paper-forward-input-v1"
            topology = _sanitize_topology(raw.get("topology"))
        else:
            extra = set(raw.keys()) - ALLOWED_PACKET_KEYS
            if extra:
                raise ValueError(f"Unrecognized packet keys: {sorted(extra)}")
            dag = CutDAG(raw["source_dag"])
            if "source_nonzero_guards" in raw:
                if not isinstance(raw["source_nonzero_guards"], list):
                    raise ValueError("source_nonzero_guards must be a list")
                guards = tuple(raw["source_nonzero_guards"])
            else:
                guards = tuple(extract_guards(dag))
            schema = str(raw.get("schema", "paper-forward-input-v1"))
            topology = _sanitize_topology(raw.get("topology"))
    elif raw.get("schema") == "spinor-factor-dag-v1":
        dag = CutDAG(raw)
        guards = tuple(extract_guards(dag))
        schema = "paper-forward-input-v1"
        topology = None
    else:
        raise ValueError("Unsupported input format: expected source-only packet or spinor-factor-dag-v1")

    for g in guards:
        gdag = CutDAG(g)
        if gdag.constraints != dag.constraints:
            raise ValueError("Source nonzero guard constraints differ from source_dag")

    return SourcePacket(
        source_dag=dag,
        source_nonzero_guards=guards,
        schema=schema,
        topology=topology,
        source_sha256=source_sha256,
    )


def _sanitize_topology(topo: Any) -> dict[str, Any] | None:
    if topo is None:
        return None
    if not isinstance(topo, dict):
        raise ValueError("topology must be a dict when provided")
    allowed = {"vertices", "external_legs", "internal_edges"}
    if not allowed <= set(topo.keys()):
        raise ValueError("topology requires vertices, external_legs, and internal_edges")
    return {
        "vertices": list(topo["vertices"]),
        "external_legs": [list(x) for x in topo["external_legs"]],
        "internal_edges": [list(x) for x in topo["internal_edges"]],
    }


def load_packet(path: str | Path) -> SourcePacket:
    """Read and validate a source-only ``.json`` or ``.json.gz`` packet from disk."""
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if file_path.suffix == ".gz":
        payload = json.loads(gzip.decompress(raw_bytes))
    else:
        payload = json.loads(raw_bytes)
    return validate_and_strip_packet(payload, source_sha256=sha)


def packet_from_dag(
    dag: CutDAG,
    *,
    guards: list[dict[str, Any]] | None = None,
    topology: dict[str, Any] | None = None,
) -> SourcePacket:
    """Construct a validated source-only packet directly from a CutDAG."""
    return SourcePacket(
        source_dag=dag,
        source_nonzero_guards=tuple(guards if guards is not None else extract_guards(dag)),
        topology=_sanitize_topology(topology),
    )
