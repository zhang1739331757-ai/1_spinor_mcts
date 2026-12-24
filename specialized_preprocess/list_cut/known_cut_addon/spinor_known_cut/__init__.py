"""Private state-sum recipe for the explicit known-list preprocessing command.

This extension ships separately from the forward solver. Only the main
package can issue a verified result, after the rational difference check.
"""
from __future__ import annotations


def rebuild(packet, parts):
    """Produce a hypothesis on a registered source. Never assert equivalence here."""
    from spinor_simplify.preprocess.list_cut._registered import REGISTERED_INPUTS
    from spinor_mcts.replay.cut_structure import verify_affine

    if packet.canonical_packet_sha256 not in REGISTERED_INPUTS:
        raise ValueError("the historical state sum requires a registered full input")
    if not verify_affine(packet.source_dag, parts):
        raise ValueError("the affine coefficient binding changed")
    from ._screen import screen, select_full

    c0 = parts[0]
    screening = screen(c0, packet)
    selected = select_full(screening)
    if [len(o) for o in selected["orders"]] == [4, 6, 5]:
        # Preserve the original factorization (and therefore the presentation cost).
        from ._historical import build
        end, projection = build(c0, selected["orders"])
        if selected["scale_mod_prime"] != 1:
            raise ValueError("unexpected historical normalization")
        projection["method"] = "historical-native"
    else:
        from ._sewing import project
        end, projection = project(c0, selected)
    if selected["orders"] != projection["orders"]:
        raise ValueError("inconsistent leg order")
    from ._historical import evaluate, sample
    for point in screening["checks"]:
        prime = screening["prime"]
        args = sample(c0.constraints, prime, point["seed"])
        if evaluate(end, *args, prime) != point["source_value"]:
            raise ValueError("the symbolic projection disagrees with the finite-field screen")
    return end, dict(screen=screening, selected=selected, projection=projection,
                     projection_matches_screen=True)
