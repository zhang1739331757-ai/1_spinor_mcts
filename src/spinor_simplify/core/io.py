"""Human-readable spinor expression parser/formatter and FeynCalc lowering adapter."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, compact_text, extract_guards, normalize
from spinor_simplify.core.packet import SourcePacket, packet_from_dag
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<ANGLE><\s*([A-Za-z0-9_]+)\s*[, ]+\s*([A-Za-z0-9_]+)\s*>) |
        (?P<SQUARE>\[\s*([A-Za-z0-9_]+)\s*[, ]+\s*([A-Za-z0-9_]+)\s*\]) |
        (?P<PARAM>[A-Za-z][A-Za-z0-9_]*(?:\[[0-9]+\])?) |
        (?P<INT>[0-9]+) |
        (?P<OP>\*\*|[+\-*/^()])
    )
    """,
    re.VERBOSE,
)


def _tokenize(text: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"Unexpected token at position {pos}: {text[pos:pos+24]!r}")
        kind = m.lastgroup
        if kind == "ANGLE":
            tokens.append(("ANGLE", (m.group(2), m.group(3))))
        elif kind == "SQUARE":
            tokens.append(("SQUARE", (m.group(5), m.group(6))))
        elif kind == "PARAM":
            tokens.append(("PARAM", m.group("PARAM")))
        elif kind == "INT":
            tokens.append(("INT", int(m.group("INT"))))
        elif kind == "OP":
            op = m.group("OP")
            tokens.append(("OP", "^" if op == "**" else op))
        pos = m.end()
    tokens.append(("EOF", None))
    return tokens


def _parse_expression_with_raw_guards(
    text: str,
    *,
    labels: list[str] | None = None,
    relations: list[list[int | str | Fraction]] | None = None,
    references: list[str] | None = None,
    do_normalize: bool = True,
) -> tuple[CutDAG, list[dict[str, Any]]]:
    """Parse ``text`` into ``(dag, raw_denominator_guards)`` collecting denominators before normalization."""
    tokens = _tokenize(text)
    inferred_labels: set[str] = set()
    for kind, val in tokens:
        if kind in ("ANGLE", "SQUARE"):
            inferred_labels.update(val)

    final_labels = list(labels) if labels is not None else sorted(inferred_labels)
    if not final_labels:
        raise ValueError("Cannot infer particle labels from a bracket-free expression; pass labels=[...]")

    label_set = set(final_labels)
    for lbl in inferred_labels:
        if lbl not in label_set:
            raise ValueError(f"Bracket label {lbl!r} is not in declared labels {final_labels}")

    if relations is None:
        final_relations = [[1] * len(final_labels)] if len(final_labels) >= 4 else []
    else:
        final_relations = [[int(x) if isinstance(x, int) else str(x) for x in row] for row in relations]

    template = CutDAG(
        {
            "schema": "spinor-factor-dag-v1",
            "labels": final_labels,
            "relations": final_relations,
            "references": list(references or []),
            "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
            "root": 0,
        }
    )

    builder = Builder()
    raw_den_nodes: list[int] = []
    cursor = 0

    def peek() -> tuple[str, Any]:
        return tokens[cursor]

    def consume() -> tuple[str, Any]:
        nonlocal cursor
        tok = tokens[cursor]
        cursor += 1
        return tok

    def parse_add() -> int:
        terms = [parse_mul()]
        while peek()[0] == "OP" and peek()[1] in ("+", "-"):
            op = consume()[1]
            rhs = parse_mul()
            if op == "-":
                rhs = builder.mul([builder.rat(-1), rhs])
            terms.append(rhs)
        return terms[0] if len(terms) == 1 else builder.add(terms)

    def parse_mul() -> int:
        factors = [parse_unary()]
        while peek()[0] == "OP" and peek()[1] in ("*", "/"):
            op = consume()[1]
            rhs = parse_unary()
            if op == "/":
                raw_den_nodes.append(rhs)
                rhs = builder.power(rhs, -1)
            factors.append(rhs)
        return factors[0] if len(factors) == 1 else builder.mul(factors)

    def parse_unary() -> int:
        if peek()[0] == "OP" and peek()[1] in ("+", "-"):
            op = consume()[1]
            val = parse_unary()
            return builder.mul([builder.rat(-1), val]) if op == "-" else val
        return parse_power()

    def parse_power() -> int:
        base = parse_primary()
        if peek()[0] == "OP" and peek()[1] == "^":
            consume()
            exp = parse_int_exponent()
            if exp < 0:
                raw_den_nodes.append(base)
            return builder.power(base, exp)
        return base

    def parse_int_exponent() -> int:
        if peek() == ("OP", "("):
            consume()
            val = parse_int_exponent()
            if consume() != ("OP", ")"):
                raise ValueError("Expected closing ')' in exponent")
            return val
        sign = 1
        while peek()[0] == "OP" and peek()[1] in ("+", "-"):
            if consume()[1] == "-":
                sign *= -1
        kind, val = consume()
        if kind != "INT":
            raise ValueError(f"Expected integer exponent, got {kind}:{val}")
        return sign * int(val)

    def parse_primary() -> int:
        kind, val = peek()
        if kind == "OP" and val == "(":
            consume()
            node = parse_add()
            if consume() != ("OP", ")"):
                raise ValueError("Unmatched '(' in spinor expression")
            return node
        if kind == "INT":
            consume()
            return builder.rat(int(val))
        if kind == "ANGLE":
            consume()
            return builder.intern({"type": "bracket", "kind": "a", "labels": [val[0], val[1]]})
        if kind == "SQUARE":
            consume()
            return builder.intern({"type": "bracket", "kind": "s", "labels": [val[0], val[1]]})
        if kind == "PARAM":
            consume()
            return builder.intern({"type": "parameter", "name": val})
        raise ValueError(f"Unexpected token in expression: {kind}:{val}")

    root = parse_add()
    if peek()[0] != "EOF":
        raise ValueError(f"Trailing tokens after expression: {tokens[cursor:]}")
    raw_dag = builder.export(template, root)
    dag = normalize(raw_dag) if do_normalize else raw_dag

    seen_guards: dict[str, dict[str, Any]] = {}
    for g_rec in extract_guards(dag):
        gd = CutDAG(g_rec)
        seen_guards.setdefault(gd.digest, gd.record)
    for den_id in raw_den_nodes:
        den_dag = normalize(builder.export(template, den_id))
        root_node = den_dag.nodes[den_dag.root]
        # Skip trivial nonzero constant integers (e.g. 1/2), but keep all symbolic factors and 0 itself
        if root_node["type"] == "rational" and str(root_node["numerator"]) != "0":
            continue
        seen_guards.setdefault(den_dag.digest, den_dag.record)
    guards = [seen_guards[k] for k in sorted(seen_guards)]
    return dag, guards


def parse_expression(
    text: str,
    *,
    labels: list[str] | None = None,
    relations: list[list[int | str | Fraction]] | None = None,
    references: list[str] | None = None,
    do_normalize: bool = True,
) -> CutDAG:
    """Parse a human-readable spinor expression into a validated ``CutDAG``.

    Supported syntax:
      - Angle brackets: ``<1 2>`` or ``<1,2>``
      - Square brackets: ``[3 4]`` or ``[3,4]``
      - Scalar parameters: ``x1[1]``, ``c1``, etc.
      - Rational integers, ``+``, ``-``, ``*``, ``/``, ``^`` (or ``**``), parentheses.

    If ``labels`` is omitted, labels are inferred in sorted order from brackets.
    If ``relations`` is omitted, a single standard momentum-conservation row
    ``[[1, ..., 1]]`` is attached when ``len(labels) >= 4``.
    """
    dag, _ = _parse_expression_with_raw_guards(
        text,
        labels=labels,
        relations=relations,
        references=references,
        do_normalize=do_normalize,
    )
    return dag


def parse_packet(
    text: str,
    *,
    labels: list[str] | None = None,
    relations: list[list[int | str | Fraction]] | None = None,
    references: list[str] | None = None,
    topology: dict[str, Any] | None = None,
) -> SourcePacket:
    """Parse a human-readable spinor expression directly into a ``SourcePacket``.

    Preserves all original symbolic denominator nonzero guards encountered in the
    input text even if algebraic cancellation (such as ``0 / <1 2>`` or
    ``1/<1 2> - 1/<1 2>``) simplifies the expression to zero during parsing.
    """
    dag, guards = _parse_expression_with_raw_guards(
        text,
        labels=labels,
        relations=relations,
        references=references,
    )
    return packet_from_dag(dag, guards=guards, topology=topology)


def format_expression(dag: CutDAG) -> str:
    """Format a CutDAG as a compact human-readable bracket string."""
    return compact_text(dag)


def save_packet(packet: SourcePacket, path: str | Path) -> Path:
    """Write a validated source-only packet to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(packet.to_record(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def adapt_feyncalc_record(raw_json_path: str | Path) -> SourcePacket:
    """Load an already-lowered FeynCalc neutral/CutDAG JSON artifact as a strict source-only packet.

    Explicitly strips any process/helicity metadata so downstream simplification
    remains target-blind.
    """
    from spinor_simplify.core.packet import load_packet

    return load_packet(raw_json_path)
