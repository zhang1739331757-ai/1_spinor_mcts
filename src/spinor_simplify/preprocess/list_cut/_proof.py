"""Current algebra only. The coefficient identities do not depend on the cut recipe."""
from __future__ import annotations

import json
import time

from spinor_mcts.dataio.cut_structure import Builder
from spinor_mcts.replay.cut_structure import verify_affine
from spinor_simplify.core.dag import CutDAG, cost, extract_guards, fragment
from spinor_simplify.core.kernel.term_metrics import laurent
from spinor_simplify.core.packet import packet_from_dag
from spinor_simplify.direct.sparse_chart import chart, delayed_combine
from spinor_simplify.verifier.domain import common_point

CAP = 13_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _expand(dag):
    # Avoid caching large term dictionaries in both the raw DAG and its six blocks.
    return laurent(dag.record, cap=400_000, work_cap=96_000_000,
                   factored_denominators=True, deadline=time.monotonic()+240)


def metric(dag, terms=None):
    return dict(T=len(_expand(dag)) if terms is None else terms,
                C=cost(dag), nodes=len(dag.nodes), digest=dag.digest)


def branch_terms(end):
    root = end.nodes[end.root]
    if root["type"] == "multiply":
        sums = [j for j in root["children"] if end.nodes[j]["type"] == "add"]
        if len(sums) == 1:
            root = end.nodes[sums[0]]
    if root["type"] != "add":
        return []
    return [metric(fragment(end, j))["T"] for j in root["children"]]


def _reassemble(src, parts):
    """Check all free Laurent coefficients independently of the affine recurrence."""
    remaining = _expand(src)
    raw = metric(src, len(remaining))
    blocks = {}
    for k, block in sorted(parts.items()):
        token = json.dumps(["parameter", dict(type="parameter", name=f"x1[{k}]")],
                           sort_keys=True, separators=(",", ":"))
        expanded = _expand(block)
        blocks[str(k)] = metric(block, len(expanded))
        for monomial, value in expanded.items():
            key = tuple(sorted((*monomial, (token, 1)))) if k else monomial
            require(remaining.pop(key, None) == value, "free-ring reconstruction mismatch")
        del expanded
    require(not remaining, "extra source terms")
    return raw, blocks


def _grouped_frame(block, *, constant=False):
    """Manual paired-column coordinates for expensive proof arithmetic.

    Use three pairs of columns from the signed rows. The paired columns
    eliminate the corresponding cut lines by two-spinor minors. These
    coordinates never enter the order screen or the symbolic state sum.
    The release map checker proves every pivot and original momentum row.
    """
    rows = block.record["relations"]
    sizes = [sum(bool(x) for x in row) for row in rows]
    columns = list(zip(*rows))
    groups = {}
    for i, col in enumerate(columns, 1):
        groups.setdefault(col, []).append(i)
    pairs = [p for col, p in groups.items() if len(p) == 2 and sorted(col) == [-1, 0, 1]]
    if len(pairs) != 2:
        return None
    # In the registered convention the first two external legs on the
    # first vertex carry the negative helicities.
    anchors = groups.get((1, 0, 0), [])[:2]
    if len(anchors) != 2:
        return None
    if sizes == [5, 5, 5]:
        # Use the two external pairs and the pair shared by the last two vertices.
        shared = groups.get((0, 1, -1), [])
        last = groups.get((0, 0, 1), [])
        if len(shared) != 2 or len(last) != 2:
            return None
        pivots = sorted(shared + anchors + last)
        infinity = shared[-1]
    elif constant and sizes == [6, 4, 5]:
        # Only the constant comparison requires the heavier pole grouping.
        six = [pair for pair in pairs if columns[pair[0]-1][0]]
        if len(six) != 1:
            return None
        infinity = six[0][-1]
        pivots = sorted(pairs[0] + pairs[1] + anchors)
    else:
        return None
    free = [i for i in range(1, len(columns)+1) if i not in pivots]
    return dict(direction="square", infinity=infinity, anchors=anchors, pivots=pivots, free=free)


def _identity(block, end, *, constant=False):
    """Exact common-chart equality, no call to the sparse-chart lift or to refine."""
    spec = _grouped_frame(block, constant=constant)
    stop = time.monotonic() + (2700 if spec else 720)
    if spec:
        from spinor_simplify.verifier import _cut_poles
        algorithm, schema = _cut_poles.prove, _cut_poles.SCHEMA
    else:
        _, spec = chart.frames(block, stop)[0]
        if block.record.get("references"):
            algorithm, schema = delayed_combine._same, "source-sparse-euclidean-r7"
        else:
            algorithm, schema = chart._prove, "source-minor-sparse-r7"
    gates, peak = algorithm(block, end, spec, stop, CAP)
    proof = dict(schema=schema, source=block.digest,
                 endpoint=end.digest, spec=spec, cap=CAP, peak=peak,
                 guards=[g.digest for g in gates], exact_difference_zero=True)
    return proof, gates


def split_and_verify(packet):
    src = packet.source_dag
    parts = src.affine_coefficients()
    require(verify_affine(src, parts), "affine recurrence failed")
    raw, blocks = _reassemble(src, parts)
    zeros, gates = {}, []
    for k, block in sorted(parts.items()):
        if not k:
            continue
        b = Builder()
        zero = b.export(block, b.zero)
        if block.record == zero.record:
            zeros[str(k)] = dict(method="literal_zero", source=block.digest)
            continue
        proof, conditions = _identity(block, zero)
        zeros[str(k)] = proof
        gates.extend(conditions)
    evidence = dict(source=raw, blocks=blocks, recurrence_verified=True,
                    free_ring_reassembled=True, exact_zeros=zeros)
    return parts, evidence, gates


def verify_end(packet, parts, end, gates):
    c0 = parts[0]
    require(c0.constraints == end.constraints, "cut constraints changed")
    grading = chart.degrees_and_weights(c0.record)
    require(grading == chart.degrees_and_weights(end.record), "homogeneous sector changed")
    difference, extra = _identity(c0, end, constant=True)
    guards = {CutDAG(g).digest: g for g in packet.source_nonzero_guards}
    for d in (packet.source_dag, *parts.values(), end):
        for g in extract_guards(d):
            guards.setdefault(CutDAG(g).digest, g)
    guards.update({g.digest: g.record for g in (*gates, *extra)})
    prepared = packet_from_dag(end, guards=[guards[k] for k in sorted(guards)])
    witness = common_point([], [packet.source_dag, *parts.values(), end],
                           [CutDAG(g) for g in prepared.source_nonzero_guards])
    require(witness["accepted"] and witness["exact_common_domain_nonempty"],
            "no nonempty common chart certified")
    counts = branch_terms(end)
    endpoint = metric(end)
    require(counts and sum(counts) == endpoint["T"], "branch and whole-expression counts differ")
    return dict(difference=difference, common_domain=witness, domain_guard_count=len(guards),
                input_guard_count=len(packet.source_nonzero_guards),
                domain="rational identity on the common nonempty guarded chart",
                pointwise_extension=False, prepared_digest=prepared.canonical_packet_sha256,
                endpoint=endpoint, branch_terms=counts), list(prepared.source_nonzero_guards)
