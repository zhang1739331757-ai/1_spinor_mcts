"""Small graph/Transformer policy and state value for source-only Spinor search.

No child DAGs, tool results, target metrics or particle numbers enter the
features. Particle IDs are graph indices only. The Transformer sees four state
tokens and eight learned pools over the entire action set, even on large trees.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn

_SCHEMA = "spinor-dual-zero-v1"
_SIGNED = "spinor-dual-zero-signed-v2"
_KINDS = ("rational", "a", "s", "parameter", "add", "multiply", "power", "leg", "row")
_NODE_DIM = len(_KINDS) + 5
_ACTION_DIM = 32
_WIDTH = 48


def _scale(n):
    return min(math.log1p(min(n, 10**8)) / 5, 3.0)


def _graph(dag):
    """Directed edges from legs to constraints/brackets, then children to parents."""
    x, edges, sizes = [], [], []
    offset = len(dag.nodes) - 1
    for i, node in enumerate(dag.nodes):
        kind = node["type"]
        exponent = node.get("exponent", 0)
        refs = node.get("children", ())
        coeff = 0.0
        if kind == "bracket":
            kind = node["kind"]
            edges.extend((offset + dag.labels[label], i) for label in node["labels"])
        elif kind == "power":
            refs = (node["base"],)
        elif kind == "rational":
            coeff = _scale(abs(int(node["numerator"]))) - _scale(abs(int(node["denominator"])))
        edges.extend((j, i) for j in refs)
        sizes.append(min(10**8, 1 + sum(sizes[j] for j in refs)))
        x.append([kind == k for k in _KINDS] + [
            i == dag.root, _scale(len(refs)), _scale(sizes[i]), math.tanh(exponent / 3), coeff,
        ])
    rows = [tuple(j for j, c in enumerate(row, 1) if c) for row in dag.constraints.relations]
    degree = Counter(j for row in rows for j in row)
    for j in range(1, len(dag.labels) + 1):
        x.append([k == "leg" for k in _KINDS] + [0, _scale(degree[j]), 0, 0, 0])
    for row in rows:
        edges.extend((offset + j, len(x)) for j in row)
        x.append([k == "row" for k in _KINDS] + [0, _scale(len(row)), 0, 0, 0])
    return x, edges, sizes, rows, degree


def _group(dag, node, *, wide=False):
    """Index the same bounded local Laurent group used by core.domain."""
    terms = dag.sparse(node, maximum_terms=1024 if wide else 256, maximum_products=100000).terms
    by_id, signatures, poles, freq = {}, {}, Counter(), Counter()
    for term in terms:
        p = {(a.kind, a.i, a.j): n for a, n in term.powers}
        den = frozenset((a, n) for a, n in p.items() if n < 0)
        poles[den] += 1
        freq.update(p.keys())
        signatures[frozenset(p.items())] = term.coefficient
        c = term.coefficient
        by_id[term.term_id.hex()] = (p, den, _scale(abs(c.numerator)) - _scale(c.denominator))
    return by_id, signatures, poles, freq


def _key(k, i, j):
    return (k, i, j) if i < j else (k, j, i)


def _native(group, r, rows, degree, relations=None):
    # Compare local bracket supports with the existing group. These features
    # include signed coefficient coincidences in v2. No child DAG is built.
    by_id, signatures, poles, freq = group
    p, den, coeff = by_id[r[3]]
    if r[0] == "schouten.isolate":
        _, k, i, j = r[1]
        a, b = r[2]
        anchors = (_key(k, i, j), _key(k, a, b))
        pairs = ((_key(k, i, a), _key(k, j, b)), (_key(k, i, b), _key(k, j, a)))
        legs = (i, j, a, b)
        flags = (1, 0, 0, 0, k == "s")
    elif r[0] == "momentum.signed-pair-v1":
        i, m, j = r[4:]
        anchors = (_key("a", i, m), _key("s", m, j))
        pairs = [(_key("a", i, v), _key("s", v, j)) for v in rows[r[2]] if v not in (i, m, j)]
        legs = (i, j, m, m)
        flags = (0, 1, 0, 0, i == j)
    else:
        raise ValueError("unrecognized native action")

    hits = pole_hits = overlaps = inverse = repeated = 0
    n = len(by_id)
    k = max(1, len(pairs))
    anchor, pivot = anchors
    pivot_power = p.get(pivot, 0)
    signed = relations is not None
    cancels = opposes = matches = 0
    if signed:
        coefficient = signatures[frozenset(p.items())]
    for slot, (a, b) in enumerate(pairs):
        overlaps += freq[a] + freq[b]
        u, v = p.get(a, 0), p.get(b, 0)
        inverse += (u < 0) + (v < 0)
        repeated += (u > 0) + (v > 0)
        if not (freq[pivot] or u < 0 or v < 0):
            continue
        if pivot_power > 0 and u >= 0 and v >= 0:
            pole_hits += 1
            if not (freq[a] and freq[b]):
                continue
        q = p.copy()
        for key, delta in ((anchor, -1), (pivot, -1), (a, 1), (b, 1)):
            power = q.get(key, 0) + delta
            if power:
                q[key] = power
            else:
                q.pop(key)
        old = signatures.get(frozenset(q.items()))
        hits += old is not None
        if signed and old is not None:
            # Orientation matters in both identities. Only compare with
            # coefficients already present in this same Laurent group.
            def sign(x, y):
                return 1 if x < y else -1
            if r[0] == "schouten.isolate":
                c, d = r[2]
                u1, v1 = (d, c) if slot else (c, d)
                factor = sign(i, u1) * sign(j, v1) * sign(u1, v1)
            else:
                v1 = next(v for v in rows[r[2]] if v not in (i, m, j) and _key("a", i, v) == a)
                row = relations[r[2]]
                factor = (-row[v1-1] / row[m-1] * sign(i, m) * sign(m, j)
                          * sign(i, v1) * sign(v1, j))
            delta = factor * coefficient
            cancels += delta == -old
            opposes += delta * old < 0
            matches += delta == old
        if pivot_power <= 0 or u < 0 or v < 0:
            pole_hits += frozenset((key, e) for key, e in q.items() if e < 0) in poles
    return legs, [
        *flags, _scale(n), _scale(len(p)), _scale(len(den)), coeff, poles[den] / n,
        _scale(poles[den]), _scale(len(pairs)), len(pairs) <= 1, pivot_power > 0,
        pivot_power < 0, p[anchor] > 1, freq[anchor] / n, freq[pivot] / n,
        overlaps / (2 * n * k), inverse / k, repeated / k, hits / k,
        hits > 0, hits == k, pole_hits / k, sum(degree[j] > 1 for j in legs) / 4,
    ] + [0] * 6 + ([
        cancels / k, cancels > 0, cancels == k, opposes / k,
        matches / k, (hits - cancels) / k, (len(pairs) - hits) / 4,
        (len(pairs) - hits - cancels) / 4,
    ] if signed else [])


def _structural(dag, action, sizes):
    node = action["node"]
    children = dag.nodes[node]["children"]
    selected = [children[p] for p in action["positions"]]
    method = action["method"]
    if method not in ("collect_common_factor", "collect_common_denominator"):
        raise ValueError("unrecognized structural action")
    factors = [set(dag.nodes[i]["children"]) if dag.nodes[i]["type"] == "multiply" else {i}
               for i in selected]
    shared = set.intersection(*factors)
    return (node,) * 4, [
        0, 0, method == "collect_common_factor", method == "collect_common_denominator",
        *([0] * 22), _scale(len(action["occurrence"])), len(selected) / len(children),
        _scale(len(selected)), _scale(sum(sizes[j] for j in selected)),
        _scale(sum(sizes[j] for j in shared)), _scale(len(shared)),
    ]


def encode(dag, actions: list[dict], horizon: int, *, signed=False, wide=False) -> tuple[torch.Tensor, ...]:
    """CPU tensor packet, independent of the source object and its caches."""
    if type(horizon) is not int or horizon < 0:
        raise ValueError("invalid horizon")
    x, edges, sizes, rows, degree = _graph(dag)
    groups, features, sites = {}, [], []
    for action in actions:
        node = action["node"]
        if "native" in action:
            if node not in groups:
                groups[node] = _group(dag, node, wide=wide)
            legs, f = _native(groups[node], action["native"], rows, degree,
                              dag.constraints.relations if signed else None)
            refs = [len(dag.nodes) - 1 + j for j in legs]
        elif action.get("kind") == "structural":
            refs, f = _structural(dag, action, sizes)
            if signed:
                f.extend([0] * 8)
        else:
            raise ValueError("unknown action family")
        features.append(f)
        sites.append((node, *refs))
    context = [_scale(horizon), horizon > 1, _scale(len(actions)), _scale(len(dag.nodes))]
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2),
        torch.tensor(dag.root, dtype=torch.long),
        torch.tensor(sites, dtype=torch.long).reshape(-1, 5),
        torch.tensor(features, dtype=torch.float32).reshape(-1, _ACTION_DIM + 8 * signed),
        torch.tensor(context, dtype=torch.float32),
    )


class ZeroNet(nn.Module):
    """One independent expert. Policy scores all actions, V scores the state."""
    schema = _SCHEMA
    signed = False

    def __init__(self, series: str):
        super().__init__()
        if series not in ("large", "bridge"):
            raise ValueError("unknown ZeroNet series")
        self.series = series
        w = _WIDTH
        self.input = nn.Linear(_NODE_DIM, w)
        self.up = nn.ModuleList(nn.Linear(w, w, bias=False) for _ in range(2))
        self.down = nn.ModuleList(nn.Linear(w, w, bias=False) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(w) for _ in range(2))
        self.context = nn.Linear(4, w)
        self.local = nn.Linear(_ACTION_DIM + 8 * self.signed, w)
        self.graph = nn.Linear(w * 3, w)
        self.pool = nn.Linear(w, 8, bias=False)
        self.transformer = nn.TransformerEncoderLayer(
            w, 4, dim_feedforward=2 * w, dropout=0, batch_first=True, norm_first=True, activation="gelu",
        )
        self.policy = nn.Sequential(nn.SiLU(), nn.Linear(w, 1, bias=False))
        self.value = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 1), nn.Sigmoid())

    def forward(self, packet):
        x, edges, root, sites, features, context = packet
        h = self.input(x)
        src, dst = edges.unbind(1)
        scale = (1 + torch.bincount(edges.flatten(), minlength=len(h))).to(h.dtype).rsqrt()[:, None]
        for up, down, norm in zip(self.up, self.down, self.norm):
            messages = torch.zeros_like(h)
            messages.index_add_(0, dst, up(h)[src])
            messages.index_add_(0, src, down(h)[dst])
            h = norm(h + torch.nn.functional.silu(scale * messages))
        node, i, j, a, b = sites.unbind(1)
        local = self.local(features)
        graph = self.graph(torch.cat((h[node], (h[i] + h[j]) / 2, (h[a] + h[b]) / 2), 1))
        z = local + 0.25 * graph
        # The eight soft pools are permutation invariant and cost O(actions).
        tokens = self.pool(z).softmax(dim=0).T @ z
        state = torch.stack((self.context(context), h[root], h.mean(0), h.amax(0)))
        sequence = torch.cat((state, tokens), 0).unsqueeze(0)
        query = self.transformer(sequence)[0, 0]
        logits = self.policy(z + query).flatten()
        return logits, self.value(query).reshape(())


class SignedZeroNet(ZeroNet):
    """Expand v1 by eight signed support channels. Initialization preserves logits."""
    schema = _SIGNED
    signed = True

    @classmethod
    def from_incumbent(cls, old):
        model = cls(old.series)
        weights = old.state_dict()
        weights["local.weight"] = torch.nn.functional.pad(weights["local.weight"], (0, 8))
        model.load_state_dict(weights, strict=True)
        return model.eval()


def _check_weights(weights):
    if not isinstance(weights, dict) or not all(
        type(t) is torch.Tensor and t.dtype == torch.float32 and torch.isfinite(t).all()
        for t in weights.values()
    ):
        raise ValueError("invalid or nonfinite ZeroNet weights")


def save_model(model: ZeroNet, path: str | Path) -> str:
    """Return a content pin. No optimizer state, replay buffer, or run metadata."""
    weights = model.state_dict()
    _check_weights(weights)
    buf = io.BytesIO()
    torch.save(dict(schema=model.schema, series=model.series, weights=weights), buf)
    data = buf.getvalue()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("refusing to overwrite a linked checkpoint")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def load_model(path: str | Path, series: str, expected_sha256: str) -> ZeroNet:
    """Check pin before deserializing the same bytes. Do not advance training RNG."""
    data = Path(path).read_bytes()
    if type(expected_sha256) is not str or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("ZeroNet checkpoint SHA-256 mismatch")
    spec = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if (not isinstance(spec, dict) or set(spec) != {"schema", "series", "weights"}
            or spec["schema"] not in (_SCHEMA, _SIGNED) or spec["series"] != series):
        raise ValueError("ZeroNet checkpoint schema or series mismatch")
    _check_weights(spec["weights"])
    with torch.random.fork_rng(devices=[]):
        model = (SignedZeroNet if spec["schema"] == _SIGNED else ZeroNet)(series)
    model.load_state_dict(spec["weights"], strict=True)
    return model.eval()
