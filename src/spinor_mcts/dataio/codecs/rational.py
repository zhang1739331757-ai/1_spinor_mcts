"""Bounded canonical codec for formal rational block sums.

Migrated from tools/exact_rational_sidecar.py; local-migration-only provenance
is recorded in docs/rational_migration.md. No legacy runtime dependency.
"""
from __future__ import annotations

from spinor_mcts.core.ir import CANONICALIZATION_VERSION
from spinor_mcts.core.ir import IR_VERSION
from spinor_mcts.core.rational.ir import DenominatorFactor
from spinor_mcts.core.rational.ir import RATIONAL_CANONICALIZATION_VERSION
from spinor_mcts.core.rational.ir import RATIONAL_IR_VERSION
from spinor_mcts.core.rational.ir import RationalBlock
from spinor_mcts.core.rational.ir import RationalBudgetExceeded
from spinor_mcts.core.rational.ir import RationalCanonicalInputError
from spinor_mcts.core.rational.ir import RationalExpression
from spinor_mcts.core.rational.ir import RationalIRBudget
from spinor_mcts.core.rational.ir import rational_single_pass_enabled
from spinor_mcts.frontend.lowering.typed_adapter import AdapterLimits
from spinor_mcts.frontend.lowering.typed_adapter import expression_from_document
import json
import math


def _adapter_limits(budget: RationalIRBudget) -> AdapterLimits:
    return AdapterLimits(
        max_bytes=budget.max_json_bytes,
        max_terms=budget.max_polynomial_terms,
        max_power_entries=budget.max_polynomial_atoms,
        max_labels_per_atom=4_096,
        max_abs_exponent=budget.max_atom_exponent,
        max_integer_bits=budget.max_integer_bits,
        max_particles=budget.max_particles,
        max_prepared_terms=budget.max_polynomial_terms,
        max_prepared_atoms=budget.max_polynomial_atoms,
        max_json_depth=budget.max_json_depth,
        max_json_structural_tokens=budget.max_json_structural_tokens,
    )


def _preflight_json(text: str, budget: RationalIRBudget) -> None:
    depth = 0
    tokens = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            tokens += 1
            if depth > budget.max_json_depth:
                raise RationalCanonicalInputError("JSON depth limit exceeded")
        elif character in "]}":
            depth -= 1
            tokens += 1
            if depth < 0:
                raise RationalCanonicalInputError("unbalanced JSON containers")
        elif character in ",:":
            tokens += 1
        if tokens > budget.max_json_structural_tokens:
            raise RationalCanonicalInputError("JSON structural-token limit exceeded")
    if in_string or depth != 0:
        raise RationalCanonicalInputError("unterminated JSON string or container")


def rational_expression_from_document(
    value: object,
    *,
    budget: RationalIRBudget | None = None,
) -> RationalExpression:
    """Strictly reconstruct one trusted/formal canonical block-sum record.

    Canonical JSON integrity is checked exactly; it is not a quotient-nonzero
    certificate for arbitrary caller-supplied denominator polynomials.
    """

    active = budget or RationalIRBudget()
    if not isinstance(value, dict) or set(value) != {
        "ir",
        "canonicalization",
        "context",
        "blocks",
    }:
        raise RationalCanonicalInputError("rational record has unexpected top-level keys")
    if value.get("ir") != RATIONAL_IR_VERSION:
        raise RationalCanonicalInputError("unsupported rational IR version")
    if value.get("canonicalization") != RATIONAL_CANONICALIZATION_VERSION:
        raise RationalCanonicalInputError("unsupported rational canonicalization")

    context_document = {
        "ir": IR_VERSION,
        "canonicalization": CANONICALIZATION_VERSION,
        "context": value.get("context"),
        "terms": [],
    }
    try:
        context = expression_from_document(
            context_document,
            limits=_adapter_limits(active),
        ).context
    except (TypeError, ValueError) as error:
        raise RationalCanonicalInputError("invalid rational context") from error

    raw_blocks = value.get("blocks")
    if not isinstance(raw_blocks, list):
        raise RationalCanonicalInputError("blocks must be a JSON array")
    if len(raw_blocks) > active.max_source_terms:
        raise RationalBudgetExceeded("raw JSON block count exceeded")
    blocks = []
    single_pass = rational_single_pass_enabled()
    for block_index, raw_block in enumerate(raw_blocks):
        if not isinstance(raw_block, dict) or set(raw_block) != {
            "numerator",
            "denominator",
        }:
            raise RationalCanonicalInputError(
                f"block {block_index} has unexpected keys"
            )
        try:
            numerator = expression_from_document(
                raw_block["numerator"],
                limits=_adapter_limits(active),
            )
        except (TypeError, ValueError) as error:
            raise RationalCanonicalInputError(
                f"block {block_index} numerator is invalid"
            ) from error
        if numerator.context != context:
            raise RationalCanonicalInputError("block numerator context mismatch")
        raw_denominator = raw_block["denominator"]
        if not isinstance(raw_denominator, list):
            raise RationalCanonicalInputError("block denominator must be an array")
        if len(raw_denominator) > active.max_factors_per_block:
            raise RationalBudgetExceeded("raw JSON factor count exceeded")
        factors = []
        for factor_index, raw_factor in enumerate(raw_denominator):
            if not isinstance(raw_factor, dict) or set(raw_factor) != {
                "polynomial",
                "exponent",
            }:
                raise RationalCanonicalInputError(
                    f"factor {block_index}:{factor_index} has unexpected keys"
                )
            exponent = raw_factor["exponent"]
            if isinstance(exponent, bool) or not isinstance(exponent, int):
                raise RationalCanonicalInputError("factor exponent must be an integer")
            try:
                polynomial = expression_from_document(
                    raw_factor["polynomial"],
                    limits=_adapter_limits(active),
                )
                factors.append(DenominatorFactor(polynomial, exponent))
            except (TypeError, ValueError, ZeroDivisionError) as error:
                raise RationalCanonicalInputError(
                    f"factor {block_index}:{factor_index} is invalid"
                ) from error
        blocks.append((numerator, factors) if single_pass else RationalBlock(numerator, factors, budget=active))

    expression = (RationalExpression.from_components(blocks, context=context, budget=active)
                  if single_pass else RationalExpression(blocks, context=context, budget=active))
    if expression.record != value:
        raise RationalCanonicalInputError(
            "rational record is not canonical (block/factor ordering, duplicate "
            "denominator key, scalar factor, zero block, or power normalization differs)"
        )
    return expression


def rational_expression_from_canonical_json(
    source: str | bytes,
    *,
    budget: RationalIRBudget | None = None,
) -> RationalExpression:
    """Parse bounded duplicate-free trusted/formal canonical rational JSON."""

    active = budget or RationalIRBudget()
    if isinstance(source, str):
        try:
            raw = source.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise RationalCanonicalInputError("input is not strict UTF-8") from error
    elif isinstance(source, bytes):
        raw = source
    else:
        raise TypeError("source must be str or bytes")
    if not 1 <= len(raw) <= active.max_json_bytes:
        raise RationalBudgetExceeded("rational JSON byte limit exceeded")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RationalCanonicalInputError("input is not strict UTF-8") from error
    _preflight_json(text, active)

    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise RationalCanonicalInputError(f"duplicate JSON key: {key}")
            result[key] = item
        return result

    def parse_integer(token: str) -> int:
        max_digits = math.ceil(active.max_integer_bits * math.log10(2)) + 1
        if len(token.lstrip("-")) > max_digits:
            raise RationalBudgetExceeded("JSON integer digit bound exceeded")
        value = int(token)
        if value.bit_length() > active.max_integer_bits:
            raise RationalBudgetExceeded("JSON integer bit bound exceeded")
        return value

    def reject_float(token: str) -> object:
        raise RationalCanonicalInputError(
            f"floating-point JSON number is forbidden: {token}"
        )

    try:
        document = json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_int=parse_integer,
            parse_float=reject_float,
            parse_constant=reject_float,
        )
    except (RationalCanonicalInputError, RationalBudgetExceeded):
        raise
    except (json.JSONDecodeError, RecursionError, UnicodeError, ValueError) as error:
        raise RationalCanonicalInputError("invalid bounded rational JSON") from error
    return rational_expression_from_document(document, budget=active)
