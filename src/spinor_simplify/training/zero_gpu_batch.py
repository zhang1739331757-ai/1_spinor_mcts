"""Variable-size ZeroNet batches for training and inference on one device.

Prepare static CPU encodings once. Message passing uses a disjoint union of
graphs, and attention sees exactly twelve tokens per graph. Padding is local
to the reductions, never to the graph or policy head. No global tensor cache.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class _Layout:
    groups: tuple[tuple[int, int], ...]
    gather: Tensor
    ignored: Tensor
    restore: Tensor

    def padded(self, flat):
        # The sentinel row also gives an empty menu a zero-valued pool.
        sentinel = flat.new_zeros((1, flat.shape[1]))
        return torch.cat((flat, sentinel), dim=0).index_select(0, self.gather)


def _layout(lengths, device):
    """Use at most twice the occupied slots, counting an empty menu as one."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    total = sum(lengths)
    largest = max(1, lengths[order[0]])
    if largest * len(lengths) <= 2 * sum(max(1, n) for n in lengths):
        groups = [(len(lengths), largest)]
        order = list(range(len(lengths)))
    else:
        groups = []
        for i in order:
            n = max(1, lengths[i])
            if not groups or groups[-1][1] > 2 * n:
                groups.append((1, n))
            else:
                size, width = groups[-1]
                groups[-1] = (size + 1, width)
    starts = torch.tensor(lengths).cumsum(0) - torch.tensor(lengths)
    ids = torch.tensor(order)
    gather, ignored = [], []
    for indices, (_, width) in zip(ids.split([n for n, _ in groups]), groups):
        slot = torch.arange(width)[None, :]
        size = torch.tensor(lengths)[indices, None]
        gather.append(torch.where(slot < size, starts[indices, None] + slot, total).flatten())
        # Leave one zero sentinel unmasked when a graph has no legal actions.
        ignored.append((slot >= size.clamp_min(1)).reshape(-1, 1))
    return _Layout(tuple(groups), torch.cat(gather).to(device, non_blocking=True),
                   torch.cat(ignored).to(device, non_blocking=True),
                   ids.argsort().to(device, non_blocking=True))


@dataclass(frozen=True)
class PreparedBatch:
    x: Tensor
    edges: Tensor
    roots: Tensor
    sites: Tensor
    features: Tensor
    context: Tensor
    degrees: Tensor
    node_counts: Tensor
    action_owner: Tensor
    action_counts: tuple[int, ...]
    nodes: _Layout
    actions: _Layout


@torch.no_grad()
def prepare_batch(packets, device):
    """Collate CPU outputs of encode(), retaining only model-independent data."""
    packets = list(packets)
    if not packets:
        raise ValueError("empty Zero batch")
    device = torch.device(device)
    nodes, edges, roots, sites, features, contexts = [], [], [], [], [], []
    offset = 0
    for packet in packets:
        x, edge, root, site, local, context = packet
        if any(t.device.type != "cpu" for t in packet):
            raise ValueError("prepare_batch expects CPU encodings")
        if (x.ndim != 2 or not len(x) or x.shape[1] != 14 or context.shape != (4,)
                or root.ndim != 0 or edge.ndim != 2 or edge.shape[1] != 2
                or site.ndim != 2 or site.shape[1] != 5 or local.ndim != 2
                or len(local) != len(site) or local.shape[1] not in (32, 40)
                or features and local.shape[1] != features[0].shape[1]):
            raise ValueError("inconsistent Zero packet shapes or mixed action schemas")
        for idx in (root, edge, site):
            if idx.dtype != torch.long or idx.numel() and (idx.min() < 0 or idx.max() >= len(x)):
                raise ValueError("index outside its local graph")
        nodes.append(x)
        edges.append(edge + offset)
        roots.append(root + offset)
        sites.append(site + offset)
        features.append(local)
        contexts.append(context)
        offset += len(x)
    node_counts = tuple(map(len, nodes))
    action_counts = tuple(map(len, features))
    union = torch.cat(edges)
    # No device-side bincount or data-dependent output allocation at forward time.
    degrees = 1 + torch.bincount(union.flatten(), minlength=offset)
    owner = torch.arange(len(packets)).repeat_interleave(torch.tensor(action_counts))
    data = (torch.cat(nodes), union, torch.stack(roots), torch.cat(sites), torch.cat(features),
            torch.stack(contexts), degrees[:, None], torch.tensor(node_counts)[:, None], owner)
    return PreparedBatch(*(t.to(device, non_blocking=True) for t in data), action_counts,
                         _layout(node_counts, device), _layout(action_counts, device))


def _node_stats(h, batch):
    layout = batch.nodes
    padded = layout.padded(h)
    masked = padded.masked_fill(layout.ignored, -torch.inf)
    sums, maxima = [], []
    start = 0
    for graphs, width in layout.groups:
        stop = start + graphs * width
        sums.append(padded[start:stop].view(graphs, width, -1).sum(1))
        # amax splits the derivative across tied nodes, including negative gradients.
        maxima.append(masked[start:stop].view(graphs, width, -1).amax(1))
        start = stop
    mean = torch.cat(sums).index_select(0, layout.restore) / batch.node_counts
    return mean, torch.cat(maxima).index_select(0, layout.restore)


def _action_tokens(net, z, layout):
    padded = layout.padded(z)
    scores = net.pool(padded).masked_fill(layout.ignored, -torch.inf)
    tokens = []
    start = 0
    for graphs, width in layout.groups:
        stop = start + graphs * width
        weights = scores[start:stop].view(graphs, width, -1).softmax(1)
        tokens.append(torch.bmm(weights.transpose(1, 2), padded[start:stop].view(graphs, width, -1)))
        start = stop
    return torch.cat(tokens).index_select(0, layout.restore)


def forward_prepared(net, prepared):
    """Return one differentiable logit vector per graph plus a flat value vector."""
    b = prepared
    param = next(net.parameters())
    if b.x.device != param.device or b.features.shape[1] != net.local.in_features:
        raise ValueError("prepared batch device or action schema differs from network")
    h = net.input(b.x.to(param.dtype))
    src, dst = b.edges.unbind(1)
    scale = b.degrees.to(h.dtype).rsqrt()
    for up, down, norm in zip(net.up, net.down, net.norm):
        messages = torch.zeros_like(h)
        messages.index_add_(0, dst, up(h)[src])
        messages.index_add_(0, src, down(h)[dst])
        h = norm(h + F.silu(scale * messages))
    node, i, j, a, c = b.sites.unbind(1)
    local = net.local(b.features.to(param.dtype))
    graph = net.graph(torch.cat((h[node], (h[i] + h[j]) / 2, (h[a] + h[c]) / 2), dim=1))
    z = local + 0.25 * graph
    tokens = _action_tokens(net, z, b.actions)
    mean, maximum = _node_stats(h, b)
    state = torch.stack((net.context(b.context.to(param.dtype)), h[b.roots], mean, maximum), dim=1)
    query = net.transformer(torch.cat((state, tokens), dim=1))[:, 0]
    logits = net.policy(z + query.index_select(0, b.action_owner)).flatten()
    return list(logits.split(b.action_counts)), net.value(query).flatten()


def forward_batch(net, packets):
    """Single-use convenience wrapper. Use prepare_batch for cached training."""
    return forward_prepared(net, prepare_batch(packets, next(net.parameters()).device))
