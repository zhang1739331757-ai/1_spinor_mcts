"""Quickstart demo: simplify unknown spinor expressions via Python API and inspect replay checks."""
from __future__ import annotations

from spinor_simplify import Simplifier, load_preset, simplify_expression


def _report(title: str, res) -> None:
    src = res.attribution["source"]
    end = res.attribution["endpoint"]
    audit = res.audit or {}
    endpoint_match = audit.get("replayed_endpoint") == res.endpoint.digest
    print(f"{title}:")
    print(f"  T/C            : {src['T']}/{src['C']} -> {end['T']}/{end['C']} ({res.attribution['termination_status']})")
    print(f"  Endpoint       : {res.endpoint_text}")
    print(
        f"  Inline replay  : accepted={audit.get('accepted')}, "
        f"endpoint_digest_match={endpoint_match}, "
        f"exact_common_domain_nonempty={audit.get('exact_common_domain_nonempty')}"
    )


def main() -> None:
    # 1. Simplify a human-readable unknown expression (Schouten cancellation + monomial)
    res1 = simplify_expression(
        "<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3> + <1 2>^3 / (<1 4> * <2 3>)",
        labels=["1", "2", "3", "4"],
        preset="fast_tree_direct",
    )
    _report("Demo 1 (4-pt string)", res1)

    # 2. Simplify a mixed little-group linear combination (MHV-like + NMHV-like sectors)
    expr_mixed = (
        "(<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3>) * <1 2> / <3 4>"
        " + <1 2>^3 / (<1 4> * <2 3>)"
        " + [1 2] * <3 4> / <1 3>"
    )
    cfg = load_preset("fast_tree_direct").with_budget(total_seconds=30.0)
    res2 = Simplifier(cfg).simplify_expression(expr_mixed, labels=["1", "2", "3", "4"])
    _report("Demo 2 (mixed sectors)", res2)


if __name__ == "__main__":
    main()
