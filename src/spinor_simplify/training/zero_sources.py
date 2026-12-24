"""Synthetic source distributions for single-player search, never a physics test.

These are random Laurent sums, not amplitudes. The generator samples terms
with correlated bracket supports and coefficients, plus distractors. It does
not construct compact expressions, execute rewrites, record paths or supply
any targets. Use different seeds for training and held-out synthetic checks;
these checks still share the training grammar.
"""
from __future__ import annotations

from random import Random

from spinor_simplify.core.io import parse_packet
from spinor_simplify.core.packet import SourcePacket


def _angle(i: str, j: str) -> str:
    return f"<{i} {j}>"


def _square(i: str, j: str) -> str:
    return f"[{i} {j}]"


def _wide(rng: Random, labels: list[str], width: int) -> list[str]:
    """Two overlapping ratios on four legs per block, varied Laurent factors."""
    terms = []
    for _ in range(width // 2):
        a, b, c, d = rng.sample(labels, 4)
        x, y = rng.sample((_angle, _square), 2)
        q = rng.choice((-3, -2, -1, 1, 2, 3))
        # Mix exact and unrelated coefficients. Each term has only one
        # numerator bracket of its chirality, even when the ratio overlaps.
        r = -q if rng.random() < 0.75 else q * rng.choice((1, 2, -2))
        tag = y(*rng.sample(labels, 2))
        power = rng.choice((-1, 1, 2)) if rng.random() < 0.8 else 0
        factor = f"*{tag}^({power})" if power else ""
        terms.extend((f"{q}*{x(a,b)}/{x(a,c)}{factor}", f"{r}*{x(b,d)}/{x(c,d)}{factor}"))
    return terms


def _coupled(rng: Random, labels: list[str], row: list[int], width: int) -> list[str]:
    """Mixed chirality products with overlapping determinant and row support."""
    terms: list[str] = []
    weight = dict(zip(labels, row))
    n = len(labels)
    while width - len(terms) >= (2 if n == 4 else n - 2):
        a, b, c, d, *rest = rng.sample(labels, n)
        x, y = rng.sample((_angle, _square), 2)
        scale = rng.choice((-3, -2, -1, 1, 2, 3))
        # Two determinant pairings with unequal coefficients and some
        # bilinears from the declared linear relation. Swap both chiralities
        # together so the transposed relation is equally represented.
        small = n == 4 and (width - len(terms) == 2 or rng.random() < 0.5)
        k = scale if small else 2 * scale
        block = [
            f"{k*weight[d]}*{x(a,c)}*{x(b,d)}*{y(d,c)}",
            f"{k*weight[b]}*{x(a,b)}*{x(b,c)}*{y(b,c)}",
        ]
        if not small:
            block.append(f"{-scale*weight[d]}*{x(a,b)}*{x(c,d)}*{y(d,c)}")
        if n == 6:
            e = rest[0]
            block.append(f"{k*weight[e]}*{x(a,e)}*{x(b,c)}*{y(e,c)}")
        if terms and rng.random() < 0.7:
            # A common Laurent factor within this block, not the whole sum.
            tag = y(*rng.sample(labels, 2))
            power = rng.choice((1, 2, -1))
            block = [f"{term}*{tag}^({power})" for term in block]
        terms.extend(block)
    while len(terms) < width:
        a, b, c, d = rng.sample(labels, 4)
        x, y = rng.sample((_angle, _square), 2)
        terms.append(f"{rng.choice((-3, -1, 1, 3))}*{x(a,b)}*{x(c,d)}*{y(a,c)}")
    return terms


def make_source(series: str, level: int, seed: int) -> SourcePacket:
    """Return one source packet, including raw poles, with no case metadata.

    Nominal widths before canonicalization are 8/20/50/104 (large) and
    4/6/10/16 (bridge). Actual T can be lower due to coincident monomials
    and direct contractions. No resampling based on solver performance.
    """
    if series not in ("large", "bridge"):
        raise ValueError("expected 'large' or 'bridge'")
    if type(level) is not int or not 0 <= level <= 3:
        raise ValueError("level must be an integer in [0, 3]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = Random(seed)
    n = rng.choice(((4,), (4, 5), (5, 5, 4), (5, 6))[level])
    labels = [str(i + 1) for i in range(n)]
    row = [rng.choice((-1, 1)) for _ in labels] if level >= 2 and rng.random() < 0.4 else [1] * n
    if series == "large":
        terms = _wide(rng, labels, (8, 20, 50, 104)[level])
    else:
        terms = _coupled(rng, labels, row, (4, 6, 10, 16)[level])
    rng.shuffle(terms)
    return parse_packet(" + ".join(terms), labels=labels, relations=[row])
