'Strict, non-executable adapter for the complete typed frontend IR. Full notes: docs/native_support_packaging_notes_v1.md.'
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any, Mapping, Sequence

from ...core.algebra import Bracket
from ...core.ir import (
    CANONICALIZATION_VERSION,
    IR_VERSION,
    Atom,
    DotProduct,
    Epsilon4,
    I,
    KinematicContext,
    LaurentMonomial,
    MomentumSquare,
    SparseExpression,
    SpinorChain,
    SpinorTrace,
)
from .search_preparation import (
    NonLaurentFrontendDenominatorError,
    SEARCH_PREPARATION_SCHEMA,
    prepare_for_search,
)
from ...rewrite.identities import (
    FRONTEND_RULESET,
    SHIH_CORE_RULESET,
    momentum_sum_normal_form,
)


ADAPTER_SCHEMA = "spinor-typed-frontend-adapter-v1"
MALFORMED_INPUT_CODE = "malformed_canonical_typed_expression"
UNSUPPORTED_DOMAIN_CODE = "unsupported_typed_frontend_domain"
LOWERING_BUDGET_CODE = "typed_frontend_lowering_budget_exceeded"
# The old sidecar computed this value by reading ``__file__`` during import.
# Keep a stable provenance pointer without import-time filesystem access.  The
# new migration receipt will separately bind the packaged implementation.
UPSTREAM_ADAPTER_SOURCE_SHA256 = (
    "f109744a14dd40512d219da329bbef94169417db5cb785159af28dee5e1bd6ae"
)
ADAPTER_SOURCE_SHA256 = UPSTREAM_ADAPTER_SOURCE_SHA256


class TypedFrontendInputError(ValueError):
    """The input is not one bounded canonical typed-IR document."""

    code = MALFORMED_INPUT_CODE


@dataclass(frozen=True)
class AdapterLimits:
    """Resource limits applied before the expression reaches production code."""

    max_bytes: int = 16 * 1024 * 1024
    max_terms: int = 16_384
    max_power_entries: int = 2_000_000
    max_labels_per_atom: int = 4_096
    max_abs_exponent: int = 256
    max_integer_bits: int = 4_096
    max_particles: int = 256
    max_prepared_terms: int = 65_536
    max_prepared_atoms: int = 4_000_000
    max_json_depth: int = 64
    max_json_structural_tokens: int = 2_000_000

    def __post_init__(self) -> None:
        for field in (
            "max_bytes",
            "max_terms",
            "max_power_entries",
            "max_labels_per_atom",
            "max_abs_exponent",
            "max_integer_bits",
            "max_particles",
            "max_prepared_terms",
            "max_prepared_atoms",
            "max_json_depth",
            "max_json_structural_tokens",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")

    def to_payload(self) -> dict[str, int]:
        return {
            field: getattr(self, field)
            for field in (
                "max_bytes",
                "max_terms",
                "max_power_entries",
                "max_labels_per_atom",
                "max_abs_exponent",
                "max_integer_bits",
                "max_particles",
                "max_prepared_terms",
                "max_prepared_atoms",
                "max_json_depth",
                "max_json_structural_tokens",
            )
        }


@dataclass(frozen=True)
class AdaptedFrontend:
    """One authenticated source and its optional bracket-Laurent lowering."""

    source: SparseExpression
    prepared: SparseExpression | None
    status: str
    diagnostic: Mapping[str, object] | None = None
    limits: AdapterLimits = AdapterLimits()

    def __post_init__(self) -> None:
        if self.status == "prepared":
            if self.prepared is None or not self.prepared.is_bracket_only:
                raise ValueError("prepared status needs a bracket-only expression")
            if self.diagnostic is not None:
                raise ValueError("prepared status cannot carry a failure diagnostic")
        elif self.status in {
            "requires_rationalization",
            "unsupported_frontend_domain",
            "lowering_budget_exceeded",
        }:
            if self.prepared is not None or self.diagnostic is None:
                raise ValueError("failure status needs only a diagnostic")
        else:
            raise ValueError("unknown adapter status")

    def report(self, *, input_file_sha256: str | None = None) -> dict[str, object]:
        atom_entries: Counter[str] = Counter()
        signed_multiplicity: Counter[str] = Counter()
        for term in self.source.terms:
            for atom, exponent in term.powers:
                name = type(atom).__name__
                atom_entries[name] += 1
                signed_multiplicity[name] += abs(exponent)
        payload: dict[str, object] = {
            "schema": ADAPTER_SCHEMA,
            "status": self.status,
            "accepted_canonical_typed_input": True,
            "source_expression_sha256": self.source.digest_hex,
            "source_terms": self.source.term_count,
            "source_atom_entries_by_type": dict(sorted(atom_entries.items())),
            "source_abs_exponent_sum_by_type": dict(
                sorted(signed_multiplicity.items())
            ),
            "prepared_for_search": self.prepared is not None,
            "contracts": {
                "ir": IR_VERSION,
                "canonicalization": CANONICALIZATION_VERSION,
                "search_preparation_schema": SEARCH_PREPARATION_SCHEMA,
                "frontend_ruleset": FRONTEND_RULESET,
                "core_ruleset": SHIH_CORE_RULESET,
                "adapter_source_sha256": ADAPTER_SOURCE_SHA256,
            },
            "limits": self.limits.to_payload(),
        }
        if input_file_sha256 is not None:
            payload["input_file_sha256"] = input_file_sha256
        if self.prepared is not None:
            payload.update(
                {
                    "prepared_expression_sha256": self.prepared.digest_hex,
                    "prepared_terms": self.prepared.term_count,
                    "prepared_atoms": self.prepared.atom_count,
                    "prepared_is_bracket_only": self.prepared.is_bracket_only,
                }
            )
        else:
            payload["diagnostic"] = dict(self.diagnostic or {})
        return payload


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _strict_int(value: object, where: str, *, limits: AdapterLimits) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypedFrontendInputError(f"{where} must be an integer, not a boolean")
    if value.bit_length() > limits.max_integer_bits:
        raise TypedFrontendInputError(f"{where} exceeds the integer bit limit")
    return value


def _positive_label(
    value: object,
    where: str,
    *,
    context: KinematicContext,
    limits: AdapterLimits,
) -> int:
    label = _strict_int(value, where, limits=limits)
    if not 1 <= label <= context.n_particles:
        raise TypedFrontendInputError(
            f"{where}={label} is outside 1..{context.n_particles}"
        )
    return label


def _record_list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise TypedFrontendInputError(f"{where} must be a JSON array")
    return value


def _label_list(
    value: object,
    where: str,
    *,
    context: KinematicContext,
    limits: AdapterLimits,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    record = _record_list(value, where)
    if len(record) > limits.max_labels_per_atom:
        raise TypedFrontendInputError(f"{where} exceeds the label-count limit")
    if not record and not allow_empty:
        raise TypedFrontendInputError(f"{where} may not be empty")
    return tuple(
        _positive_label(
            label,
            f"{where}[{index}]",
            context=context,
            limits=limits,
        )
        for index, label in enumerate(record)
    )


def _parse_atom(
    value: object,
    where: str,
    *,
    context: KinematicContext,
    limits: AdapterLimits,
) -> Atom:
    record = _record_list(value, where)
    if not record or not isinstance(record[0], str):
        raise TypedFrontendInputError(f"{where}[0] must be an atom tag")
    tag = record[0]

    try:
        if tag == "bracket":
            if len(record) != 4 or record[1] not in {"a", "s"}:
                raise TypedFrontendInputError(
                    f"{where} bracket record must be ['bracket','a|s',i,j]"
                )
            left = _positive_label(
                record[2], f"{where}[2]", context=context, limits=limits
            )
            right = _positive_label(
                record[3], f"{where}[3]", context=context, limits=limits
            )
            return Bracket(record[1], left, right)

        if tag == "momentum_square":
            if len(record) < 2:
                raise TypedFrontendInputError(
                    f"{where} momentum square needs at least one label"
                )
            labels = _label_list(
                record[1:], f"{where}[1:]", context=context, limits=limits
            )
            return MomentumSquare(labels)

        if tag == "dot":
            if len(record) != 3:
                raise TypedFrontendInputError(
                    f"{where} dot record must contain two momentum sums"
                )
            left = _label_list(
                record[1], f"{where}[1]", context=context, limits=limits
            )
            right = _label_list(
                record[2], f"{where}[2]", context=context, limits=limits
            )
            return DotProduct(left, right)

        if tag == "chain":
            if len(record) != 5 or record[1] not in {"a", "s"}:
                raise TypedFrontendInputError(
                    f"{where} chain record must be ['chain','a|s',left,sums,right]"
                )
            left = _positive_label(
                record[2], f"{where}[2]", context=context, limits=limits
            )
            raw_insertions = _record_list(record[3], f"{where}[3]")
            if not raw_insertions:
                raise TypedFrontendInputError(f"{where} chain needs an insertion")
            if len(raw_insertions) > limits.max_labels_per_atom:
                raise TypedFrontendInputError(
                    f"{where} exceeds the insertion-count limit"
                )
            insertions = tuple(
                _label_list(
                    raw,
                    f"{where}[3][{index}]",
                    context=context,
                    limits=limits,
                )
                for index, raw in enumerate(raw_insertions)
            )
            right = _positive_label(
                record[4], f"{where}[4]", context=context, limits=limits
            )
            return SpinorChain(record[1], left, insertions, right)

        if tag == "trace":
            if len(record) < 3 or record[1] not in {
                "+",
                "-",
                "dirac",
                "gamma5",
            }:
                raise TypedFrontendInputError(
                    f"{where} trace record needs a valid chirality and labels"
                )
            labels = _label_list(
                record[2:], f"{where}[2:]", context=context, limits=limits
            )
            return SpinorTrace(record[1], labels)

        if tag == "epsilon4":
            if len(record) != 5:
                raise TypedFrontendInputError(
                    f"{where} epsilon4 record needs exactly four labels"
                )
            labels = _label_list(
                record[1:], f"{where}[1:]", context=context, limits=limits
            )
            return Epsilon4(labels)  # type: ignore[arg-type]

        if tag == "imaginary_unit":
            if record != ["imaginary_unit"]:
                raise TypedFrontendInputError(
                    f"{where} imaginary-unit record has extra fields"
                )
            return I
    except (TypeError, ValueError) as error:
        if isinstance(error, TypedFrontendInputError):
            raise
        raise TypedFrontendInputError(f"invalid canonical atom at {where}: {error}") from error

    raise TypedFrontendInputError(f"unsupported atom tag {tag!r} at {where}")


def _parse_context(
    value: object, *, limits: AdapterLimits
) -> KinematicContext:
    record = _record_list(value, "context")
    if len(record) != 6:
        raise TypedFrontendInputError("context must have exactly six fields")
    n_particles = _strict_int(record[0], "context[0]", limits=limits)
    if n_particles < 2:
        raise TypedFrontendInputError("context particle count must be at least two")
    if n_particles > limits.max_particles:
        raise TypedFrontendInputError(
            "context particle count exceeds the configured limit"
        )
    if type(record[1]) is not bool or type(record[2]) is not bool:
        raise TypedFrontendInputError("context massless/conservation fields must be booleans")
    dimension = _strict_int(record[3], "context[3]", limits=limits)
    if not isinstance(record[4], str):
        raise TypedFrontendInputError("context metric must be a string")
    epsilon0123 = _strict_int(record[5], "context[5]", limits=limits)
    try:
        return KinematicContext(
            n_particles=n_particles,
            massless=record[1],
            total_momentum_zero=record[2],
            dimension=dimension,
            metric=record[4],
            epsilon0123=epsilon0123,
        )
    except (TypeError, ValueError) as error:
        raise TypedFrontendInputError(f"invalid kinematic context: {error}") from error


def expression_from_document(
    value: object,
    *,
    limits: AdapterLimits | None = None,
) -> SparseExpression:
    """Authenticate and reconstruct one canonical typed expression record."""

    limits = limits or AdapterLimits()
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise TypedFrontendInputError("top-level document must be a JSON object")
    required = {"ir", "canonicalization", "context", "terms"}
    if set(value) != required:
        raise TypedFrontendInputError(
            f"top-level keys must be exactly {sorted(required)!r}"
        )
    if value["ir"] != IR_VERSION:
        raise TypedFrontendInputError("unsupported IR version")
    if value["canonicalization"] != CANONICALIZATION_VERSION:
        raise TypedFrontendInputError("unsupported canonicalization version")

    context = _parse_context(value["context"], limits=limits)
    raw_terms = _record_list(value["terms"], "terms")
    if len(raw_terms) > limits.max_terms:
        raise TypedFrontendInputError("raw term count exceeds the configured limit")

    parsed_terms: list[LaurentMonomial] = []
    power_entry_count = 0
    for term_index, raw_term in enumerate(raw_terms):
        where = f"terms[{term_index}]"
        term = _record_list(raw_term, where)
        if len(term) != 3:
            raise TypedFrontendInputError(f"{where} must have coefficient num/den/powers")
        numerator = _strict_int(term[0], f"{where}[0]", limits=limits)
        denominator = _strict_int(term[1], f"{where}[1]", limits=limits)
        if denominator <= 0:
            raise TypedFrontendInputError(f"{where} denominator must be positive")
        raw_powers = _record_list(term[2], f"{where}[2]")
        power_entry_count += len(raw_powers)
        if power_entry_count > limits.max_power_entries:
            raise TypedFrontendInputError(
                "power-entry count exceeds the configured limit"
            )
        powers: list[tuple[Atom, int]] = []
        for power_index, raw_power in enumerate(raw_powers):
            power_where = f"{where}[2][{power_index}]"
            power = _record_list(raw_power, power_where)
            if len(power) != 2:
                raise TypedFrontendInputError(
                    f"{power_where} must contain atom record and exponent"
                )
            atom = _parse_atom(
                power[0],
                f"{power_where}[0]",
                context=context,
                limits=limits,
            )
            exponent = _strict_int(
                power[1], f"{power_where}[1]", limits=limits
            )
            if exponent == 0 or abs(exponent) > limits.max_abs_exponent:
                raise TypedFrontendInputError(
                    f"{power_where} exponent must be nonzero and bounded"
                )
            powers.append((atom, exponent))
        parsed_terms.append(
            LaurentMonomial(Fraction(numerator, denominator), tuple(powers))
        )

    expression = SparseExpression(parsed_terms, context=context)
    # Constructors canonicalize labels, fractions, I powers, duplicate factors
    # and like terms.  Re-encoding must therefore exactly reproduce the parsed
    # JSON tree; otherwise the external record was ambiguous/non-canonical.
    if expression.canonical_bytes != _canonical_json_bytes(value):
        raise TypedFrontendInputError(
            "input record is not canonical (ordering, coefficient, atom, power, "
            "or like-term normalization differs)"
        )
    return expression


def expression_from_canonical_json(
    source: str | bytes,
    *,
    limits: AdapterLimits | None = None,
) -> SparseExpression:
    """Strictly parse canonical JSON without accepting executable syntax."""

    limits = limits or AdapterLimits()
    if isinstance(source, str):
        try:
            raw = source.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise TypedFrontendInputError("input string is not valid UTF-8 text") from error
    elif isinstance(source, bytes):
        raw = source
    else:
        raise TypeError("source must be str or bytes")
    if not 1 <= len(raw) <= limits.max_bytes:
        raise TypedFrontendInputError(
            f"input size must lie in 1..{limits.max_bytes} bytes"
        )
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise TypedFrontendInputError("input is not strict UTF-8") from error
    _preflight_json_structure(text, limits)

    def reject_duplicate_keys(pairs: Sequence[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise TypedFrontendInputError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def parse_integer(token: str) -> int:
        # Decimal digits are a cheap pre-allocation bound; the exact bit bound
        # is applied once Python has produced the integer.
        max_digits = math.ceil(limits.max_integer_bits * math.log10(2)) + 1
        if len(token.lstrip("-")) > max_digits:
            raise TypedFrontendInputError("JSON integer exceeds the digit limit")
        value = int(token)
        if value.bit_length() > limits.max_integer_bits:
            raise TypedFrontendInputError("JSON integer exceeds the bit limit")
        return value

    def reject_float(token: str) -> object:
        raise TypedFrontendInputError(f"floating-point JSON number is forbidden: {token}")

    def reject_constant(token: str) -> object:
        raise TypedFrontendInputError(f"non-finite JSON constant is forbidden: {token}")

    try:
        document = json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_int=parse_integer,
            parse_float=reject_float,
            parse_constant=reject_constant,
        )
    except TypedFrontendInputError:
        raise
    except (json.JSONDecodeError, RecursionError, UnicodeError, ValueError) as error:
        raise TypedFrontendInputError(f"invalid bounded JSON: {error}") from error
    return expression_from_document(document, limits=limits)


def _preflight_json_structure(text: str, limits: AdapterLimits) -> None:
    """Bound nesting/container syntax before ``json.loads`` allocates objects."""

    depth = 0
    structural_tokens = 0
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
            continue
        if character in "[{":
            depth += 1
            structural_tokens += 1
            if depth > limits.max_json_depth:
                raise TypedFrontendInputError(
                    "JSON nesting exceeds the configured depth limit"
                )
        elif character in "]}":
            depth -= 1
            structural_tokens += 1
            if depth < 0:
                raise TypedFrontendInputError("JSON closes a container before opening it")
        elif character in ",:":
            structural_tokens += 1
        if structural_tokens > limits.max_json_structural_tokens:
            raise TypedFrontendInputError(
                "JSON structure exceeds the configured token limit"
            )
    if in_string:
        raise TypedFrontendInputError("JSON contains an unterminated string")
    if depth:
        raise TypedFrontendInputError("JSON contains an unterminated container")


def _bounded_product(left: int, right: int, limit: int) -> int:
    """Multiply nonnegative bounds, returning ``limit + 1`` on overflow."""

    if not left or not right:
        return 0
    if left > limit // right:
        return limit + 1
    return left * right


def _bounded_power(base: int, exponent: int, limit: int) -> int:
    result = 1
    for _ in range(exponent):
        result = _bounded_product(result, base, limit)
        if result > limit:
            return limit + 1
    return result


def _atom_lowering_shape(
    context: KinematicContext,
    atom: Atom,
    *,
    term_limit: int,
) -> tuple[int, int]:
    """Return a non-materializing (term count, max atoms/term) upper bound."""

    if isinstance(atom, (Bracket, type(I))):
        return 1, 1
    if isinstance(atom, MomentumSquare):
        _, labels = momentum_sum_normal_form(context, atom.labels)
        return len(labels) * (len(labels) - 1) // 2, 2
    if isinstance(atom, DotProduct):
        _, left = momentum_sum_normal_form(context, atom.left)
        _, right = momentum_sum_normal_form(context, atom.right)
        if not left or not right:
            return 0, 0
        # Diagonal p_i.p_i contributions vanish.  Like terms may merge, so
        # this remains a conservative bound without opening the dot product.
        overlap = len(set(left) & set(right))
        return len(left) * len(right) - overlap, 2
    if isinstance(atom, SpinorChain):
        branch_count = 1
        for insertion in atom.insertions:
            _, normalized = momentum_sum_normal_form(context, insertion)
            if not normalized:
                return 0, 0
            branch_count = _bounded_product(
                branch_count, len(normalized), term_limit
            )
            if branch_count > term_limit:
                break
        return branch_count, len(atom.insertions) + 1
    if isinstance(atom, SpinorTrace):
        if len(atom.labels) % 2:
            return 0, 0
        return (1 if atom.chirality in {"+", "-"} else 2), len(atom.labels)
    if isinstance(atom, Epsilon4):
        # gamma5 gives two four-bracket words, each multiplied by exact I.
        return 2, 5
    raise TypeError(type(atom))


def _lowering_budget_diagnostic(
    expression: SparseExpression,
    limits: AdapterLimits,
) -> dict[str, object] | None:
    """Preflight deterministic frontend expansion without materializing it."""

    if expression.context.n_particles > limits.max_particles:
        return {
            "schema": ADAPTER_SCHEMA,
            "code": LOWERING_BUDGET_CODE,
            "reason": "particle_count",
            "limit": limits.max_particles,
            "observed": expression.context.n_particles,
        }

    total_terms = 0
    total_atoms = 0
    denominator_atoms_seen: set[Atom] = set()
    denominator_cache_terms = 0
    denominator_cache_atoms = 0
    for source_index, term in enumerate(expression.terms):
        term_bound = 1
        atoms_per_term = 0
        for atom, exponent in term.powers:
            atom_terms, atom_width = _atom_lowering_shape(
                expression.context,
                atom,
                term_limit=limits.max_prepared_terms,
            )
            if atom_terms > limits.max_prepared_terms:
                return {
                    "schema": ADAPTER_SCHEMA,
                    "code": LOWERING_BUDGET_CODE,
                    "reason": "atom_lowering_term_bound",
                    "source_term_index": source_index,
                    "atom_type": type(atom).__name__,
                    "bound": atom_terms,
                    "limit": limits.max_prepared_terms,
                }
            atom_lowering_atoms = _bounded_product(
                atom_terms,
                atom_width,
                limits.max_prepared_atoms,
            )
            if atom_lowering_atoms > limits.max_prepared_atoms:
                return {
                    "schema": ADAPTER_SCHEMA,
                    "code": LOWERING_BUDGET_CODE,
                    "reason": "atom_lowering_atom_bound",
                    "source_term_index": source_index,
                    "atom_type": type(atom).__name__,
                    "bound": atom_lowering_atoms,
                    "limit": limits.max_prepared_atoms,
                }

            is_plain_laurent_atom = isinstance(atom, (Bracket, type(I)))
            if (
                exponent < 0
                and not is_plain_laurent_atom
                and atom not in denominator_atoms_seen
            ):
                # ``_denominator_issues`` caches every unique exact lowering
                # until its scan completes.  Account for that temporary live
                # set even when the atom will ultimately be rejected as a
                # polynomial denominator.
                denominator_atoms_seen.add(atom)
                denominator_cache_terms += atom_terms
                denominator_cache_atoms += atom_lowering_atoms
                if denominator_cache_terms > limits.max_prepared_terms:
                    return {
                        "schema": ADAPTER_SCHEMA,
                        "code": LOWERING_BUDGET_CODE,
                        "reason": "denominator_cache_term_bound",
                        "bound": denominator_cache_terms,
                        "limit": limits.max_prepared_terms,
                    }
                if denominator_cache_atoms > limits.max_prepared_atoms:
                    return {
                        "schema": ADAPTER_SCHEMA,
                        "code": LOWERING_BUDGET_CODE,
                        "reason": "denominator_cache_atom_bound",
                        "bound": denominator_cache_atoms,
                        "limit": limits.max_prepared_atoms,
                    }

            if exponent < 0:
                # The conservative shape may contain several terms that
                # canonicalize to one (e.g. a length-two Dirac trace).  If the
                # production gate accepts it, inversion never branches but
                # can retain up to ``atom_width*abs(exponent)`` atoms.
                factor_bound = 1
            else:
                factor_bound = _bounded_power(
                    atom_terms,
                    exponent,
                    limits.max_prepared_terms,
                )
                factor_atom_bound = _bounded_product(
                    factor_bound,
                    atom_width * exponent,
                    limits.max_prepared_atoms,
                )
                if factor_atom_bound > limits.max_prepared_atoms:
                    return {
                        "schema": ADAPTER_SCHEMA,
                        "code": LOWERING_BUDGET_CODE,
                        "reason": "atom_power_atom_bound",
                        "source_term_index": source_index,
                        "atom_type": type(atom).__name__,
                        "bound": factor_atom_bound,
                        "limit": limits.max_prepared_atoms,
                    }
            term_bound = _bounded_product(
                term_bound,
                factor_bound,
                limits.max_prepared_terms,
            )
            atoms_per_term += atom_width * abs(exponent)
            if term_bound > limits.max_prepared_terms:
                return {
                    "schema": ADAPTER_SCHEMA,
                    "code": LOWERING_BUDGET_CODE,
                    "reason": "prepared_term_bound",
                    "source_term_index": source_index,
                    "bound": term_bound,
                    "limit": limits.max_prepared_terms,
                }
        total_terms += term_bound
        if total_terms > limits.max_prepared_terms:
            return {
                "schema": ADAPTER_SCHEMA,
                "code": LOWERING_BUDGET_CODE,
                "reason": "prepared_term_bound",
                "bound": total_terms,
                "limit": limits.max_prepared_terms,
            }
        term_atoms = _bounded_product(
            term_bound,
            atoms_per_term,
            limits.max_prepared_atoms,
        )
        total_atoms += term_atoms
        if total_atoms > limits.max_prepared_atoms:
            return {
                "schema": ADAPTER_SCHEMA,
                "code": LOWERING_BUDGET_CODE,
                "reason": "prepared_atom_bound",
                "bound": total_atoms,
                "limit": limits.max_prepared_atoms,
            }
    return None


def adapt_expression(
    expression: SparseExpression,
    *,
    limits: AdapterLimits | None = None,
) -> AdaptedFrontend:
    """Authenticate a Python object, then apply the production search gate."""

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    limits = limits or AdapterLimits()
    # ``adapt_expression`` is also public, so do not let callers bypass the
    # strict JSON boundary with a directly constructed dataclass containing
    # float/bool fields.  Authenticating the object's own canonical record
    # enforces the same type and equality/digest contract on both entry paths.
    authenticated = expression_from_canonical_json(
        expression.canonical_bytes,
        limits=limits,
    )
    if authenticated.canonical_bytes != expression.canonical_bytes:
        raise TypedFrontendInputError(
            "direct expression does not round-trip through the canonical schema"
        )
    return _adapt_authenticated_expression(authenticated, limits)


def _adapt_authenticated_expression(
    expression: SparseExpression,
    limits: AdapterLimits,
) -> AdaptedFrontend:
    """Lower an expression already reconstructed by the strict loader."""

    # The frozen core currently leaves linear momentum-conservation actions
    # enabled in a declared massive context even though its bracket RHS uses
    # p_j=|j><j|.  The current IR has no massive little-group sum that could
    # justify that factorization.  Refuse the whole domain at this external
    # adapter until the post-E2 core gate can be tightened; bracket-only input
    # must not bypass this safety boundary merely because it needs no lowering.
    if not expression.context.massless:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="unsupported_frontend_domain",
            diagnostic={
                "schema": ADAPTER_SCHEMA,
                "code": UNSUPPORTED_DOMAIN_CODE,
                "error_type": "UnsupportedKinematicContext",
                "message": (
                    "the current exact search adapter supports only massless "
                    "external momenta"
                ),
            },
            limits=limits,
        )
    budget_diagnostic = _lowering_budget_diagnostic(expression, limits)
    if budget_diagnostic is not None:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="lowering_budget_exceeded",
            diagnostic=budget_diagnostic,
            limits=limits,
        )
    try:
        prepared = prepare_for_search(expression)
    except NonLaurentFrontendDenominatorError as error:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="requires_rationalization",
            diagnostic=error.to_payload(),
            limits=limits,
        )
    except ValueError as error:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="unsupported_frontend_domain",
            diagnostic={
                "schema": ADAPTER_SCHEMA,
                "code": UNSUPPORTED_DOMAIN_CODE,
                "error_type": type(error).__name__,
                "message": str(error),
            },
            limits=limits,
        )
    if prepared.term_count > limits.max_prepared_terms:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="lowering_budget_exceeded",
            diagnostic={
                "schema": ADAPTER_SCHEMA,
                "code": LOWERING_BUDGET_CODE,
                "reason": "actual_prepared_terms",
                "observed": prepared.term_count,
                "limit": limits.max_prepared_terms,
            },
            limits=limits,
        )
    if prepared.atom_count > limits.max_prepared_atoms:
        return AdaptedFrontend(
            source=expression,
            prepared=None,
            status="lowering_budget_exceeded",
            diagnostic={
                "schema": ADAPTER_SCHEMA,
                "code": LOWERING_BUDGET_CODE,
                "reason": "actual_prepared_atoms",
                "observed": prepared.atom_count,
                "limit": limits.max_prepared_atoms,
            },
            limits=limits,
        )
    return AdaptedFrontend(expression, prepared, "prepared", limits=limits)


def adapt_canonical_json(
    source: str | bytes,
    *,
    limits: AdapterLimits | None = None,
) -> AdaptedFrontend:
    resolved_limits = limits or AdapterLimits()
    return _adapt_authenticated_expression(
        expression_from_canonical_json(source, limits=resolved_limits),
        resolved_limits,
    )


__all__ = [
    "ADAPTER_SCHEMA",
    "ADAPTER_SOURCE_SHA256",
    "LOWERING_BUDGET_CODE",
    "MALFORMED_INPUT_CODE",
    "UNSUPPORTED_DOMAIN_CODE",
    "UPSTREAM_ADAPTER_SOURCE_SHA256",
    "AdaptedFrontend",
    "AdapterLimits",
    "TypedFrontendInputError",
    "adapt_canonical_json",
    "adapt_expression",
    "expression_from_canonical_json",
    "expression_from_document",
]

