"""Source-position policy and a separately fitted short-horizon whole-gain readout."""
from collections import Counter
import math
import torch
from torch import nn
from spinor_simplify.core.kernel.network import graph, action_features
from spinor_simplify.core.kernel.core import cost, digest

KINDS = ('schouten.isolate', 'momentum.signed-pair-v1', 'collect_common_factor', 'collect_common_denominator')
SCHEMA = 'forward-position-whole-gain-v1'
SCHEMA_V2 = 'forward-position-whole-gain-v2'
SCHEMA_V3 = 'forward-position-whole-gain-v3'
SCHEMA_V4 = 'forward-position-graph-transformer-v4'
V2_ACTION_DIM = 36
V3_ACTION_DIM = 40
V4_ACTION_DIM = 46
V4_NODE_DIM = 16


def kind(action):
    return action['method'] if action.get('kind') == 'structural' else action['native'][0]


def validate(options):
    if not isinstance(options, dict) or set(options) != {'policy','value','window'}:
        raise ValueError('factorized learning requires policy, value and window')
    if (options['policy'] not in ('position','old','uniform','heuristic')
            or options['value'] not in ('constant','whole_gain')
            or options['window'] not in ('hash','topk','mixed')):
        raise ValueError('unregistered factorized inference option')
    if options['window'] != 'hash' and options['policy'] != 'position':
        raise ValueError('learned windows require a position network')
    return dict(options)


def _node_leaves(dag):
    cached = getattr(dag, '_leaves_cache', None)
    if cached is not None:
        return cached
    leaves = []
    for n in dag.nodes:
        k = n['type']
        if k in ('add', 'multiply'):
            leaves.append(sum(leaves[j] for j in n['children']) + 1)
        elif k == 'power':
            leaves.append(leaves[n['base']] + 2)
        else:
            leaves.append(1)
    try:
        dag._leaves_cache = leaves
    except Exception:
        pass
    return leaves


def _record_root_C(rec):
    leaves = []
    for n in rec['nodes']:
        k = n['type']
        if k in ('add', 'multiply'):
            leaves.append(sum(leaves[j] for j in n['children']) + 1)
        elif k == 'power':
            leaves.append(leaves[n['base']] + 2)
        else:
            leaves.append(1)
    return leaves[rec['root']]


def _apply_deltas_sig(base_dict, deltas):
    """Apply a small list of ((kind, i, j), delta) to a power dict and return (full_sig, den_sig)."""
    d = dict(base_dict)
    for key, delta in deltas:
        nv = d.get(key, 0) + delta
        if nv:
            d[key] = nv
        else:
            d.pop(key, None)
    items = sorted(d.items())
    full_sig = tuple((k[0], k[1], k[2], p) for k, p in items)
    den_sig = tuple((k[0], k[1], k[2], p) for k, p in items if p < 0)
    return full_sig, den_sig


def _node_algebraic_summary(dag, node):
    cache = getattr(dag, '_v2_node_summary', None)
    if cache is None:
        cache = {}
        try:
            dag._v2_node_summary = cache
        except Exception:
            pass
    if node in cache:
        return cache[node]
    s = dag.sparse(node, maximum_terms=256, maximum_products=100000)
    n_terms = max(1, len(s.terms))
    term_sigs = set()
    den_counts = Counter()
    br_freq = Counter()
    den_brs = set()
    term_info = {}
    for term in s.terms:
        hexid = term.term_id.hex()
        pdict = {}
        full_list = []
        den_list = []
        pos_sum = 0
        neg_sum = 0
        for a, p in term.powers:
            bk = (a.kind, a.i, a.j)
            pdict[bk] = p
            full_list.append((a.kind, a.i, a.j, p))
            br_freq[bk] += 1
            if p > 0:
                pos_sum += p
            elif p < 0:
                neg_sum -= p
                den_list.append((a.kind, a.i, a.j, p))
                den_brs.add(bk)
        full_sig = tuple(full_list)
        den_sig = tuple(den_list)
        term_sigs.add(full_sig)
        den_counts[den_sig] += 1
        if hexid not in term_info:
            coeff = float(term.coefficient)
            base_feat = (
                len(term.powers) / 20.0,
                pos_sum / 20.0,
                neg_sum / 20.0,
                float(term.coefficient > 0),
                math.log1p(abs(coeff)) / 8.0,
            )
            term_info[hexid] = (pdict, den_sig, base_feat)
    summary = (n_terms, term_sigs, den_counts, br_freq, den_brs, term_info)
    cache[node] = summary
    return summary


def inputs_v2(dag, actions):
    """Build rich 36-dim algebraic-bridge & structural-gain features for PositionModelV2."""
    x, edges = graph(dag)
    leaves = _node_leaves(dag)
    total_C = max(1, leaves[dag.root])
    inv_n = 1.0 / max(1, len(dag.labels))
    relations = dag.constraints.relations
    nodes_idx, parents_idx, rows = [], [], []
    for a in actions:
        node = a['node']
        if 'native' in a:
            parent = node
            r = a['native']
            n_terms, term_sigs, den_counts, br_freq, den_brs, term_info = _node_algebraic_summary(dag, node)
            inv_nt = 1.0 / n_terms
            tid = r[3]
            info = term_info.get(tid)
            if info is None:
                raise StopIteration from None
            pdict, den_sig, tf = info
            dg_sz = den_counts.get(den_sig, 1)
            f16 = math.log1p(dg_sz) / 6.0
            f17 = dg_sz * inv_nt
            if r[0] == 'schouten.isolate':
                atom = r[1]; ps = r[2]
                bk = atom[1]; i, j = atom[2], atom[3]; c, d = ps[0], ps[1]
                # Canon keys
                k_ij = (bk, i, j) if i < j else (bk, j, i)
                k_cd = (bk, c, d) if c < d else (bk, d, c)
                k_ic = (bk, i, c) if i < c else (bk, c, i)
                k_jd = (bk, j, d) if j < d else (bk, d, j)
                k_id = (bk, i, d) if i < d else (bk, d, i)
                k_jc = (bk, j, c) if j < c else (bk, c, j)
                # Two generated monomials
                sig1, dsig1 = _apply_deltas_sig(pdict, [(k_ij, -1), (k_cd, -1), (k_ic, 1), (k_jd, 1)])
                sig2, dsig2 = _apply_deltas_sig(pdict, [(k_ij, -1), (k_cd, -1), (k_id, 1), (k_jc, 1)])
                hits = int(sig1 in term_sigs) + int(sig2 in term_sigs)
                den_hits = int(dsig1 in den_counts) + int(dsig2 in den_counts)
                pivot_in_den = float(k_cd in den_brs or pdict.get(k_cd, 0) < 0)
                pivot_cancels_num = float(pdict.get(k_cd, 0) > 0)
                rem_freq = br_freq.get(k_ij, 0) * inv_nt
                new_freq = 0.25 * (br_freq.get(k_ic, 0) + br_freq.get(k_jd, 0) + br_freq.get(k_id, 0) + br_freq.get(k_jc, 0)) * inv_nt
                net_delta = (2 - hits - 1) / 4.0
                deg_delta = (0.0 if pivot_cancels_num else 2.0) / 4.0
                row = (
                    1.0, 0.0, 0.0, 0.0,
                    1.0, float(bk == 's'), i * inv_n, j * inv_n, c * inv_n, d * inv_n, 0.0,
                    tf[0], tf[1], tf[2], tf[3], tf[4],
                    f16, f17, hits * 0.5, float(hits > 0), net_delta, den_hits * 0.5,
                    pivot_in_den, pivot_cancels_num, rem_freq, new_freq, deg_delta, 1.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            else:
                rel_idx, left, mid, right = r[2], r[4], r[5], r[6]
                row_coefs = relations[rel_idx]
                k_lm = ('a', left, mid) if left < mid else ('a', mid, left)
                k_mr = ('s', mid, right) if mid < right else ('s', right, mid)
                n_total_other = 0
                n_gen = 0
                n_zero = 0
                hits = 0
                den_hits = 0
                nf_sum = 0.0
                for p_idx, coef in enumerate(row_coefs, 1):
                    if p_idx == mid or not coef:
                        continue
                    n_total_other += 1
                    if p_idx == left or p_idx == right:
                        n_zero += 1
                        continue
                    n_gen += 1
                    k1 = ('a', left, p_idx) if left < p_idx else ('a', p_idx, left)
                    k2 = ('s', p_idx, right) if p_idx < right else ('s', right, p_idx)
                    sig, dsig = _apply_deltas_sig(pdict, [(k_lm, -1), (k_mr, -1), (k1, 1), (k2, 1)])
                    if sig in term_sigs:
                        hits += 1
                    if dsig in den_counts:
                        den_hits += 1
                    nf_sum += 0.5 * (br_freq.get(k1, 0) + br_freq.get(k2, 0)) * inv_nt
                denom_gen = max(1, n_gen)
                rem_freq = 0.5 * (br_freq.get(k_lm, 0) + br_freq.get(k_mr, 0)) * inv_nt
                new_freq = nf_sum / denom_gen
                net_delta = (n_gen - hits - 1) / 4.0
                zero_frac = n_zero / max(1, n_total_other)
                row = (
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, left * inv_n, mid * inv_n, right * inv_n, 0.0, 1.0,
                    tf[0], tf[1], tf[2], tf[3], tf[4],
                    f16, f17, hits / denom_gen, float(hits > 0), net_delta, den_hits / denom_gen,
                    1.0, zero_frac, rem_freq, new_freq, 0.0, float(n_gen <= 2),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
        else:
            parent = dag.root
            for index in a['occurrence'][:-1]:
                n = dag.nodes[parent]
                parent = n['children'][index] if 'children' in n else n['base']
            positions = a['positions']
            ch = dag.nodes[node]['children']
            arity = len(ch)
            c_before = sum(leaves[ch[p]] for p in positions) + 1
            rep = a['replacement']
            c_after = _record_root_C(rep)
            c_gain = c_before - c_after
            rep_root = rep['nodes'][rep['root']]
            outer_cnt = len(rep_root.get('children', [])) if rep_root['type'] == 'multiply' else 1
            is_cf = float(a['method'] == 'collect_common_factor')
            is_cd = float(a['method'] == 'collect_common_denominator')
            row = (
                0.0, 0.0, is_cf, is_cd,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                math.log1p(len(a['occurrence'])) / 4.0,
                len(positions) / max(1, arity),
                math.log1p(arity) / 6.0,
                math.log1p(len(positions)) / 4.0,
                max(-1.0, min(1.0, c_gain / max(1, c_before))),
                math.log1p(max(0, c_gain)) / 8.0,
                max(-1.0, min(1.0, c_gain / total_C)),
                min(1.0, outer_cnt / 6.0),
            )
        nodes_idx.append(node)
        parents_idx.append(parent)
        rows.append(row)
    return (
        x,
        edges,
        torch.tensor(nodes_idx, dtype=torch.long),
        torch.tensor(parents_idx, dtype=torch.long),
        torch.tensor(rows, dtype=torch.float32).reshape(-1, V2_ACTION_DIM),
    )


def inputs(dag, actions):
    x, edges = graph(dag)
    native = [a for a in actions if 'native' in a]
    native_features = iter(action_features(dag,native).tolist()) if native else iter(())
    nodes, parents, rows = [], [], []
    for a in actions:
        node = a['node']
        flags = [float(kind(a) == k) for k in KINDS]
        if 'native' in a:
            parent = node
            vector = next(native_features)
            structural = [0.,0.,0.,0.]
        else:
            parent = dag.root
            for index in a['occurrence'][:-1]:
                n = dag.nodes[parent]
                parent = n['children'][index] if 'children' in n else n['base']
            positions = a['positions']
            arity = len(dag.nodes[node]['children'])
            vector = [0.] * 12
            structural = [math.log1p(len(a['occurrence'])), len(positions)/max(1,arity),
                          math.log1p(arity), sum(positions)/max(1,arity*len(positions))]
        nodes.append(node)
        parents.append(parent)
        rows.append(flags + vector + structural)
    return x, edges, torch.tensor(nodes,dtype=torch.long), torch.tensor(parents,dtype=torch.long), torch.tensor(rows,dtype=torch.float).reshape(-1,20)


class PositionModel(nn.Module):
    schema = SCHEMA

    def __init__(self, width=32):
        super().__init__()
        self.width = width
        self.project = nn.Linear(12,width)
        self.up = nn.ModuleList(nn.Linear(width,width) for _ in range(2))
        self.down = nn.ModuleList(nn.Linear(width,width) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.encode = nn.Sequential(nn.Linear(3*width+20,width),nn.ReLU())
        self.policy = nn.Linear(width,1)
        self.gain = nn.Linear(width,1)
        self.forwards = 0

    def forward(self, data):
        self.forwards += 1
        device = next(self.parameters()).device
        x,edges,nodes,parents,rows = (t.to(device) if t.device != device else t for t in data)
        h = self.project(x).relu()
        for up,down,norm in zip(self.up,self.down,self.norm):
            messages = torch.zeros_like(h)
            if edges.numel():
                source,dest = edges.unbind(1)
                messages.index_add_(0,dest,up(h[source]))
                messages.index_add_(0,source,down(h[dest]))
            h = norm((h+messages).relu())
        features = self.encode(torch.cat((h[nodes],h[parents],h.mean(0).expand(len(rows),-1),rows), dim=1))
        return self.policy(features).flatten(), self.gain(features).flatten()


class PositionModelV2(nn.Module):
    """Deeper residual directional GNN with algebraic-bridge & structural-gain action encoder."""
    schema = SCHEMA_V2

    def __init__(self, width=64, num_layers=4):
        super().__init__()
        self.width = width
        self.num_layers = num_layers
        self.project = nn.Sequential(nn.Linear(12, width), nn.LayerNorm(width), nn.SiLU())
        self.up = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.down = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_layers))
        self.encode = nn.Sequential(
            nn.Linear(4 * width + V2_ACTION_DIM, width * 2),
            nn.LayerNorm(width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.policy = nn.Linear(width, 1)
        self.gain = nn.Linear(width, 1)
        self.forwards = 0

    def forward(self, data):
        self.forwards += 1
        device = next(self.parameters()).device
        x, edges, nodes, parents, rows = (t.to(device) if t.device != device else t for t in data)
        h = self.project(x)
        if edges.numel():
            source, dest = edges.unbind(1)
            deg = torch.ones(len(h), 1, device=device, dtype=h.dtype)
            deg.index_add_(0, dest, torch.ones(len(dest), 1, device=device, dtype=h.dtype))
            deg.index_add_(0, source, torch.ones(len(source), 1, device=device, dtype=h.dtype))
            inv_sqrt_deg = deg.rsqrt()
        else:
            source = dest = inv_sqrt_deg = None
        for up, down, norm in zip(self.up, self.down, self.norm):
            messages = torch.zeros_like(h)
            if source is not None:
                messages.index_add_(0, dest, up(h[source]))
                messages.index_add_(0, source, down(h[dest]))
                messages = messages * inv_sqrt_deg
            h = norm(h + torch.nn.functional.silu(messages))
        g_mean = h.mean(0).expand(len(rows), -1)
        g_max = h.max(0).values.expand(len(rows), -1)
        features = self.encode(torch.cat((h[nodes], h[parents], g_mean, g_max, rows), dim=1))
        return self.policy(features).flatten(), self.gain(features).flatten()


def _composite_den_context(dag):
    """Identify which add nodes sit inside composite-denominator products (e.g., 1/S_ijk) and their brackets."""
    cached = getattr(dag, '_v3_comp_ctx', None)
    if cached is not None:
        return cached
    nodes = dag.nodes
    # Find all inverse-sum nodes: power(base, e < 0) where base is an add node
    inv_sum_nodes = {}
    for i, n in enumerate(nodes):
        if n['type'] == 'power' and n['exponent'] < 0 and nodes[n['base']]['type'] == 'add':
            # Collect bracket keys appearing inside this composite denominator
            brs = set()
            stack = [n['base']]
            while stack:
                cur = stack.pop()
                cn = nodes[cur]
                ct = cn['type']
                if ct == 'bracket':
                    a, b = dag.labels[cn['labels'][0]], dag.labels[cn['labels'][1]]
                    brs.add((cn['kind'], min(a, b), max(a, b)))
                elif ct in ('add', 'multiply'):
                    stack.extend(cn['children'])
                elif ct == 'power':
                    stack.append(cn['base'])
            inv_sum_nodes[i] = brs
    # Map add nodes that are siblings of an inverse-sum node inside a multiply
    add_comp_brs = {}
    for n in nodes:
        if n['type'] == 'multiply':
            ch = n['children']
            comp_brs = set()
            for j in ch:
                if j in inv_sum_nodes:
                    comp_brs |= inv_sum_nodes[j]
            if comp_brs:
                for j in ch:
                    if nodes[j]['type'] == 'add':
                        add_comp_brs[j] = add_comp_brs.get(j, set()) | comp_brs
    res = (inv_sum_nodes, add_comp_brs)
    try:
        dag._v3_comp_ctx = res
    except Exception:
        pass
    return res


def inputs_v3(dag, actions):
    """Build 40-dim algebraic-bridge + cross-group + multi-relation features for PositionModelV3."""
    x, edges, nodes_t, parents_t, v2_rows = inputs_v2(dag, actions)
    inv_sum_nodes, add_comp_brs = _composite_den_context(dag)
    n_rels = min(1.0, len(dag.constraints.relations) / 4.0)
    extra = []
    for a in actions:
        node = a['node']
        comp_brs = add_comp_brs.get(node)
        in_comp = 1.0 if comp_brs else 0.0
        arity = len(dag.nodes[node].get('children', []))
        arity_f = math.log1p(arity) / 6.0
        # Does this action touch brackets belonging to the enclosing composite denominator S_ijk?
        comp_overlap = 0.0
        if 'native' in a and comp_brs:
            r = a['native']
            if r[0] == 'schouten.isolate':
                bk = r[1][1]; i, j = r[1][2], r[1][3]; c, d = r[2][0], r[2][1]
                ks = [
                    (bk, min(i, c), max(i, c)), (bk, min(j, d), max(j, d)),
                    (bk, min(i, d), max(i, d)), (bk, min(j, c), max(j, c)),
                ]
                comp_overlap = sum(1.0 for k in ks if k in comp_brs) * 0.25
            else:
                left, mid, right = r[4], r[5], r[6]
                k1 = ('a', min(left, mid), max(left, mid))
                k2 = ('s', min(mid, right), max(mid, right))
                comp_overlap = 0.5 * (float(k1 in comp_brs) + float(k2 in comp_brs))
        elif 'kind' in a and a['kind'] == 'structural':
            # For structural actions on composite-group numerators, signal whether sub-sum becomes small enough for local Schouten
            comp_overlap = 1.0 if (in_comp and len(a['positions']) <= 8) else 0.0
        extra.append((in_comp, arity_f, n_rels, comp_overlap))
    extra_t = torch.tensor(extra, dtype=torch.float32).reshape(-1, 4)
    return x, edges, nodes_t, parents_t, torch.cat((v2_rows, extra_t), dim=1)


class PositionModelV3(nn.Module):
    """High-capacity 4-layer residual directional GNN with 40-dim cross-group & loop-cut bridge features."""
    schema = SCHEMA_V3

    def __init__(self, width=96, num_layers=4):
        super().__init__()
        self.width = width
        self.num_layers = num_layers
        self.project = nn.Sequential(nn.Linear(12, width), nn.LayerNorm(width), nn.SiLU())
        self.up = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.down = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_layers))
        self.encode = nn.Sequential(
            nn.Linear(4 * width + V3_ACTION_DIM, width * 2),
            nn.LayerNorm(width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.policy = nn.Linear(width, 1)
        self.gain = nn.Linear(width, 1)
        self.forwards = 0

    def forward(self, data):
        self.forwards += 1
        device = next(self.parameters()).device
        x, edges, nodes, parents, rows = (t.to(device) if t.device != device else t for t in data)
        h = self.project(x)
        if edges.numel():
            source, dest = edges.unbind(1)
            deg = torch.ones(len(h), 1, device=device, dtype=h.dtype)
            deg.index_add_(0, dest, torch.ones(len(dest), 1, device=device, dtype=h.dtype))
            deg.index_add_(0, source, torch.ones(len(source), 1, device=device, dtype=h.dtype))
            inv_sqrt_deg = deg.rsqrt()
        else:
            source = dest = inv_sqrt_deg = None
        for up, down, norm in zip(self.up, self.down, self.norm):
            messages = torch.zeros_like(h)
            if source is not None:
                messages.index_add_(0, dest, up(h[source]))
                messages.index_add_(0, source, down(h[dest]))
                messages = messages * inv_sqrt_deg
            h = norm(h + torch.nn.functional.silu(messages))
        g_mean = h.mean(0).expand(len(rows), -1)
        g_max = h.max(0).values.expand(len(rows), -1)
        features = self.encode(torch.cat((h[nodes], h[parents], g_mean, g_max, rows), dim=1))
        return self.policy(features).flatten(), self.gain(features).flatten()


def _relation_leg_info(dag):
    """Precompute per-leg momentum-relation incidence for arbitrary n and multi-vertex loop cuts."""
    cached = getattr(dag, '_v4_rel_info', None)
    if cached is not None:
        return cached
    rels = dag.constraints.relations
    n = len(dag.constraints.labels)
    leg_rels = {i: [] for i in range(1, n + 1)}
    rel_sizes = []
    for r_idx, row in enumerate(rels):
        sz = sum(1 for c in row if c)
        rel_sizes.append(sz)
        for i, c in enumerate(row, 1):
            if c:
                leg_rels[i].append(r_idx)
    res = (leg_rels, rel_sizes)
    try:
        dag._v4_rel_info = res
    except Exception:
        pass
    return res


def graph_v4(dag):
    """Build 16-dim relation-aware DAG node features + edge index."""
    cached = getattr(dag, '_v4_graph_cache', None)
    if cached is not None:
        return cached
    x12, edges = graph(dag)
    leg_rels, rel_sizes = _relation_leg_info(dag)
    extra = []
    label_idx = dag.labels
    for node in dag.nodes:
        if node['type'] == 'bracket':
            a = label_idx[node['labels'][0]]
            b = label_idx[node['labels'][1]]
            ra = set(leg_rels.get(a, ()))
            rb = set(leg_rels.get(b, ()))
            shared = ra & rb
            same_rel = 1.0 if shared else 0.0
            cut_frac = 0.5 * (float(len(ra) >= 2) + float(len(rb) >= 2))
            min_sz = min((rel_sizes[r] for r in (shared if shared else (ra | rb))), default=len(label_idx))
            overlap = min(1.0, len(shared) / 4.0)
            extra.append((same_rel, cut_frac, min(1.0, min_sz / 8.0), overlap))
        else:
            extra.append((0.0, 0.0, min(1.0, len(label_idx) / 8.0), min(1.0, len(rel_sizes) / 4.0)))
    x16 = torch.cat((x12, torch.tensor(extra, dtype=torch.float32)), dim=1)
    res = (x16, edges)
    try:
        dag._v4_graph_cache = res
    except Exception:
        pass
    return res


def _term_context_table(dag, max_terms=256):
    """Identify summand term nodes across all add nodes and map (add_node, term_id_hex) -> term_slot."""
    cached = getattr(dag, '_v4_term_table', None)
    if cached is not None:
        return cached
    nodes = dag.nodes
    leaves = _node_leaves(dag)
    _, add_comp_brs = _composite_den_context(dag)
    term_dag_ids = []
    term_group_feats = []
    dag_id_to_slot = {}
    # Collect summand children of non-trivial add nodes, prioritizing largest add nodes first
    add_nodes = sorted(
        [i for i, n in enumerate(nodes) if n['type'] == 'add' and len(n['children']) >= 2],
        key=lambda i: (-len(nodes[i]['children']), i),
    )
    for add_i in add_nodes:
        ch = nodes[add_i]['children']
        in_comp = 1.0 if add_i in add_comp_brs else 0.0
        g_sz = math.log1p(len(ch)) / 6.0
        is_root = 1.0 if add_i == dag.root else 0.0
        for c_id in ch:
            if c_id in dag_id_to_slot:
                continue
            if len(term_dag_ids) >= max_terms:
                break
            dag_id_to_slot[c_id] = len(term_dag_ids)
            term_dag_ids.append(c_id)
            term_group_feats.append((in_comp, g_sz, math.log1p(leaves[c_id]) / 6.0, is_root))
        if len(term_dag_ids) >= max_terms:
            break
    # Build fast lookup from (add_node, term_id_hex) -> child dag_id for single-term children
    add_tid_to_child = {}
    for add_i in add_nodes:
        tmap = {}
        for c_id in nodes[add_i]['children']:
            if c_id not in dag_id_to_slot:
                continue
            try:
                sp = dag.sparse(c_id, maximum_terms=2, maximum_products=2048)
                if len(sp.terms) == 1:
                    tmap.setdefault(sp.terms[0].term_id.hex(), c_id)
            except Exception:
                pass
        add_tid_to_child[add_i] = tmap
    res = (
        torch.tensor(term_dag_ids, dtype=torch.long) if term_dag_ids else torch.zeros(0, dtype=torch.long),
        torch.tensor(term_group_feats, dtype=torch.float32).reshape(-1, 4),
        dag_id_to_slot,
        add_tid_to_child,
    )
    try:
        dag._v4_term_table = res
    except Exception:
        pass
    return res


def inputs_v4(dag, actions, remaining=1):
    """Build full relation-aware + Term-Transformer + Candidate-Transformer + horizon inputs for PositionModelV4."""
    x16, edges = graph_v4(dag)
    _, _, nodes_t, parents_t, v3_rows = inputs_v3(dag, actions)
    term_dag_ids, term_group_feats, dag_id_to_slot, add_tid_to_child = _term_context_table(dag)
    leg_rels, rel_sizes = _relation_leg_info(dag)
    leaves = _node_leaves(dag)
    rem_val = max(1, int(remaining) if remaining is not None else 1)
    rem_norm = min(1.0, rem_val / 4.0)
    is_multi = 1.0 if rem_val >= 2 else 0.0

    # Per-action target term node index (or -1 to fall back to h_ctx[node]) + 6 extra V4 features
    action_term_slots = []
    extra6 = []
    for a in actions:
        node = a['node']
        if 'native' in a:
            r = a['native']
            tid = r[3]
            c_id = add_tid_to_child.get(node, {}).get(tid)
            slot = dag_id_to_slot.get(c_id, -1) if c_id is not None else -1
            term_C_log = math.log1p(leaves[c_id]) / 6.0 if c_id is not None else math.log1p(leaves[node]) / 6.0
            if r[0] == 'schouten.isolate':
                i, j = r[1][2], r[1][3]; c, d = r[2][0], r[2][1]
                ri, rj, rc, rd = set(leg_rels.get(i, ())), set(leg_rels.get(j, ())), set(leg_rels.get(c, ())), set(leg_rels.get(d, ()))
                piv_cut = 0.5 * (float(len(rc) >= 2) + float(len(rd) >= 2))
                cross_v = 0.0 if (ri & rj) else 1.0
                rel_sz = min((rel_sizes[k] for k in (ri | rj | rc | rd)), default=len(dag.labels))
            else:
                rel_idx, left, mid, right = r[2], r[4], r[5], r[6]
                rel_sz = rel_sizes[rel_idx] if rel_idx < len(rel_sizes) else len(dag.labels)
                piv_cut = 1.0 if len(leg_rels.get(mid, ())) >= 2 else 0.0
                cross_v = 0.0 if (set(leg_rels.get(left, ())) & set(leg_rels.get(right, ()))) else 1.0
            action_term_slots.append(slot)
            extra6.append((min(1.0, rel_sz / 8.0), piv_cut, cross_v, term_C_log, rem_norm, is_multi))
        else:
            # Structural action: point to first selected child slot (or -1) + mean C of selected terms
            ch = dag.nodes[node]['children']
            pos = a['positions']
            slots = [dag_id_to_slot[ch[p]] for p in pos if ch[p] in dag_id_to_slot]
            slot = slots[0] if slots else -1
            mean_c = sum(leaves[ch[p]] for p in pos) / max(1, len(pos))
            min_rel = min(rel_sizes) if rel_sizes else len(dag.labels)
            action_term_slots.append(slot)
            extra6.append((min(1.0, min_rel / 8.0), 0.0, 0.0, math.log1p(mean_c) / 6.0, rem_norm, is_multi))

    rows46 = torch.cat((v3_rows, torch.tensor(extra6, dtype=torch.float32).reshape(-1, 6)), dim=1)
    return (
        x16,
        edges,
        nodes_t,
        parents_t,
        rows46,
        term_dag_ids,
        term_group_feats,
        torch.tensor(action_term_slots, dtype=torch.long),
        torch.tensor([rem_norm, is_multi], dtype=torch.float32),
    )


class _PreLNTransformerBlock(nn.Module):
    """Compact Pre-LN Multi-Head Self-Attention block for Term and Candidate Transformers."""
    def __init__(self, d_model=128, n_heads=4, ffn_mult=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x):
        # x: [1, L, D]
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class PositionModelV4(nn.Module):
    """Hybrid Relation-Aware GNN + Term-Level Transformer + Candidate-Level Transformer + Horizon Value Head."""
    schema = SCHEMA_V4

    def __init__(self, width=128, num_layers=4, n_heads=4, term_layers=2, cand_layers=2, cand_attn_cap=128):
        super().__init__()
        self.width = width
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.term_layers = term_layers
        self.cand_layers = cand_layers
        self.cand_attn_cap = cand_attn_cap

        # Stage A: Relation-aware 4-layer residual directional GNN
        self.project = nn.Sequential(nn.Linear(V4_NODE_DIM, width), nn.LayerNorm(width), nn.SiLU())
        self.up = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.down = nn.ModuleList(nn.Linear(width, width) for _ in range(num_layers))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_layers))

        # Stage B: Term-Level Global Self-Attention Transformer
        self.term_group_proj = nn.Linear(4, width)
        self.term_blocks = nn.ModuleList(_PreLNTransformerBlock(width, n_heads, ffn_mult=2) for _ in range(term_layers))
        self.term_out_norm = nn.LayerNorm(width)

        # Stage C: Action Token Encoder + Fast Pre-Scorer + Listwise Candidate Self-Attention Transformer
        self.action_encode = nn.Sequential(
            nn.Linear(5 * width + V4_ACTION_DIM, width * 2),
            nn.LayerNorm(width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.pre_policy = nn.Linear(width, 1)
        self.cand_blocks = nn.ModuleList(_PreLNTransformerBlock(width, n_heads, ffn_mult=2) for _ in range(cand_layers))
        self.cand_out_norm = nn.LayerNorm(width)

        # Stage D: Policy head + Horizon-Conditioned Value head
        self.policy = nn.Linear(width, 1)
        self.horizon_embed = nn.Sequential(nn.Linear(2, width // 2), nn.GELU(), nn.Linear(width // 2, width // 2))
        self.gain = nn.Sequential(
            nn.Linear(width + width // 2, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        self.forwards = 0

    def forward(self, data):
        self.forwards += 1
        device = next(self.parameters()).device
        (
            x,
            edges,
            nodes,
            parents,
            rows,
            term_dag_ids,
            term_group_feats,
            action_term_slots,
            horizon_vec,
        ) = (t.to(device) if t.device != device else t for t in data)

        # Stage A: Residual directional GNN
        h = self.project(x)
        if edges.numel():
            source, dest = edges.unbind(1)
            deg = torch.ones(len(h), 1, device=device, dtype=h.dtype)
            deg.index_add_(0, dest, torch.ones(len(dest), 1, device=device, dtype=h.dtype))
            deg.index_add_(0, source, torch.ones(len(source), 1, device=device, dtype=h.dtype))
            inv_sqrt_deg = deg.rsqrt()
        else:
            source = dest = inv_sqrt_deg = None
        for up, down, norm in zip(self.up, self.down, self.norm):
            messages = torch.zeros_like(h)
            if source is not None:
                messages.index_add_(0, dest, up(h[source]))
                messages.index_add_(0, source, down(h[dest]))
                messages = messages * inv_sqrt_deg
            h = norm(h + torch.nn.functional.silu(messages))

        # Stage B: Term-Level Global Self-Attention Transformer
        if term_dag_ids.numel() > 0:
            t_tok = h[term_dag_ids] + self.term_group_proj(term_group_feats)
            t_seq = t_tok.unsqueeze(0)  # [1, M, D]
            for blk in self.term_blocks:
                t_seq = blk(t_seq)
            t_ctx = self.term_out_norm(t_seq.squeeze(0))  # [M, D]
            # Contextualize DAG term embeddings and pool into action-specific term vectors
            h_ctx = h.clone()
            h_ctx[term_dag_ids] = h[term_dag_ids] + t_ctx
            valid = action_term_slots >= 0
            safe_slots = action_term_slots.clamp(min=0)
            h_term = torch.where(valid.unsqueeze(1), t_ctx[safe_slots], h_ctx[nodes])
        else:
            h_ctx = h
            h_term = h[nodes]

        # Stage C: Action Token Encoding + Listwise Candidate Self-Attention Transformer
        n_act = len(rows)
        if n_act == 0:
            empty = torch.zeros(0, device=device, dtype=h.dtype)
            return empty, empty

        g_mean = h_ctx.mean(0).expand(n_act, -1)
        g_max = h_ctx.max(0).values.expand(n_act, -1)
        z0 = self.action_encode(torch.cat((h_ctx[nodes], h_ctx[parents], h_term, g_mean, g_max, rows), dim=1))
        h_emb = self.horizon_embed(horizon_vec).unsqueeze(0)  # [1, D/2]

        if n_act <= self.cand_attn_cap:
            c_seq = z0.unsqueeze(0)
            for blk in self.cand_blocks:
                c_seq = blk(c_seq)
            z = self.cand_out_norm(c_seq.squeeze(0))
            logits = self.policy(z).flatten()
            gains = self.gain(torch.cat((z, h_emb.expand(n_act, -1)), dim=1)).flatten()
            self._last_pre_logits = self.pre_policy(z0).flatten()
            return logits, gains
        else:
            # Fast two-stage candidate attention for large action pools (>128):
            # pre-score all N actions, then run full Candidate Transformer on top cand_attn_cap actions
            pre_logits = self.pre_policy(z0).flatten()
            # Always include structural actions (rows[:, 2] + rows[:, 3] > 0) + top native actions
            is_struct = (rows[:, 2] + rows[:, 3]) > 0.5
            struct_idx = torch.nonzero(is_struct, as_tuple=False).flatten()
            native_idx = torch.nonzero(~is_struct, as_tuple=False).flatten()
            k_nat = max(1, self.cand_attn_cap - len(struct_idx))
            if len(native_idx) > k_nat:
                top_local = torch.topk(pre_logits[native_idx], k=k_nat).indices
                sel_idx = torch.cat((native_idx[top_local], struct_idx))
            else:
                sel_idx = torch.arange(n_act, device=device)

            c_seq = z0[sel_idx].unsqueeze(0)
            for blk in self.cand_blocks:
                c_seq = blk(c_seq)
            z_sel = self.cand_out_norm(c_seq.squeeze(0))
            logits_sel = self.policy(z_sel).flatten()
            gains_sel = self.gain(torch.cat((z_sel, h_emb.expand(len(sel_idx), -1)), dim=1)).flatten()

            # Shift unselected tail below min(logits_sel) - 2.0 so top-window always picks Transformer-refined candidates
            tail_shift = logits_sel.min().detach() - 2.0 - pre_logits.max().detach()
            logits = pre_logits + tail_shift
            logits[sel_idx] = logits_sel
            gains = self.gain(torch.cat((z0, h_emb.expand(n_act, -1)), dim=1)).flatten()
            gains[sel_idx] = gains_sel
            return logits, gains


def inputs_for_model(model, dag, actions, remaining=1):
    sc = getattr(model, 'schema', SCHEMA)
    if sc == SCHEMA_V4:
        return inputs_v4(dag, actions, remaining=remaining)
    if sc == SCHEMA_V3:
        return inputs_v3(dag, actions)
    if sc == SCHEMA_V2:
        return inputs_v2(dag, actions)
    return inputs(dag, actions)


def load(path):
    spec = torch.load(path, map_location='cpu', weights_only=True)
    sc = spec.get('schema')
    if sc == SCHEMA:
        model = PositionModel(spec['width'])
    elif sc == SCHEMA_V2:
        model = PositionModelV2(spec['width'], int(spec.get('num_layers', 4)))
    elif sc == SCHEMA_V3:
        model = PositionModelV3(spec['width'], int(spec.get('num_layers', 4)))
    elif sc == SCHEMA_V4:
        model = PositionModelV4(
            width=int(spec['width']),
            num_layers=int(spec.get('num_layers', 4)),
            n_heads=int(spec.get('n_heads', 4)),
            term_layers=int(spec.get('term_layers', 2)),
            cand_layers=int(spec.get('cand_layers', 2)),
            cand_attn_cap=int(spec.get('cand_attn_cap', 128)),
        )
    else:
        raise ValueError(f'position network schema: {sc}')
    model.load_state_dict(spec['weights'])
    return model.eval()


def heuristic(dag,action):
    node=dag.nodes[action['node']]
    if 'native' in action:
        return math.log1p(len(node.get('children',[])))/8
    # Number of original operands collected; identical scores retain seeded PUCT ties.
    return math.log1p(len(action['positions']))


def window_indices(actions,native,structural,nk,sk,seed,state,mode,scores):
    from spinor_simplify.core.kernel.visit_control import select_indices
    if mode=='hash': return select_indices(actions,native,structural,nk,sk,seed,state)
    def select(group,limit):
        ordered=sorted(group,key=lambda i:(-scores[i],digest([seed,state,actions[i]])))
        nlearn=limit if mode=='topk' else (limit+1)//2
        result=ordered[:nlearn]
        if len(result)<limit:
            rest=sorted(ordered[nlearn:],key=lambda i:digest(['fixed-state-pool-v1',seed,state,digest(actions[i])]))
            result+=rest[:limit-len(result)]
        return result
    return sorted(select(native,nk)+select(structural,sk))


class Runtime:
    def __init__(self,options,model_dir,emit):
        from spinor_simplify.core.kernel.forward import load_model
        self.options=validate(options)
        self.old=load_model(model_dir/'joint.pt') if options['policy']=='old' else None
        self.model=load(model_dir/'position_whole.pt') if ('position'==options['policy'] or options['value']=='whole_gain') else None
        self.emit=emit
        self.policy_forwards=0
        self.value_forwards=0
        self.last_receipt=None

    @property
    def forwards(self):
        return (self.old.forwards if self.old else 0)+(self.model.forwards if self.model else 0)

    def predict(self,dag,actions,mass,goal,remaining,limit,seed):
        native=[i for i,a in enumerate(actions) if 'native' in a]
        structural=[i for i,a in enumerate(actions) if 'native' not in a]
        sk=min(len(structural),max(1,limit//2)) if native and structural else min(len(structural),limit)
        nk=min(len(native),limit-sk)
        sk=min(len(structural),limit-nk)
        options=self.options
        scores=[0.]*len(actions)
        chosen=window_indices(actions,native,structural,nk,sk,seed,dag.digest,'hash',scores) if options['window']=='hash' else list(range(len(actions)))
        pool=[actions[i] for i in chosen]
        with torch.no_grad():
            q={}
            if self.model is not None:
                logits,gains=self.model(inputs(dag,pool))
                if options['policy']=='position':
                    for i,s in zip(chosen,logits.tolist()): scores[i]=s
                    self.policy_forwards+=1
                if options['value']=='whole_gain':
                    q=dict(zip(chosen,gains.sigmoid().tolist()))
                    self.value_forwards+=1
            if self.old:
                ns=[i for i in chosen if 'native' in actions[i]]
                logits,_,_=self.old(dag,[actions[i] for i in ns],goal,remaining)
                for i,s in zip(ns,logits.tolist()): scores[i]=s
                self.policy_forwards+=1
            if options['policy']=='heuristic':
                for i in chosen:scores[i]=heuristic(dag,actions[i])
            if options['window']!='hash':
                chosen=window_indices(actions,native,structural,nk,sk,seed,dag.digest,options['window'],scores)
        probs={}
        for group,weight in (([i for i in chosen if 'native' in actions[i]],1-mass),
                             ([i for i in chosen if 'native' not in actions[i]],mass)):
            if group:
                p=torch.tensor([scores[i] for i in group]).softmax(0).tolist()
                probs.update({i:weight*v for i,v in zip(group,p)})
        value=.5 if options['value']=='constant' else sum(probs[i]*q[i] for i in chosen)
        selected=[actions[i] for i in chosen]
        row=dict(state_digest=dag.digest,goal=goal,remaining=remaining,actions_sha256=digest(selected),
                 action_count=len(selected),forward_index=self.forwards,value=value,action_scope='factorized_window',
                 policy=options['policy'],value_mode=options['value'],window=options['window'],
                 policy_forwards=self.policy_forwards,value_forwards=self.value_forwards,
                 shared_forward=(self.model is not None and options['policy']=='position' and options['value']=='whole_gain'))
        self.last_receipt=row
        if self.old or self.model:self.emit(row)
        return selected,[probs[i] for i in chosen],value,0.
