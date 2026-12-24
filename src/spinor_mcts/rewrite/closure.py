'Target-blind, rule-aware closure reduction for sparse amplitudes. Full notes: docs/native_support_packaging_notes_v1.md.'
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
import hashlib
import json
from types import FunctionType, ModuleType
from typing import Iterable, Sequence, Tuple

from ..runtime.work_observer import closure_operation, native_output

from . import identities as _identities
from .identities import (
    CORE_RULES,
    ActionRef,
    _action_replacement_terms,
    apply_action,
    core_action_count_up_to,
    iter_core_actions,
)
from ..core.ir import (
    LaurentMonomial,
    Powers,
    SparseExpression,
    require_exact_laurent_monomial,
    require_exact_sparse_expression,
)
from ..core import algebra as _algebra, exact_types as _exact_types, ir as _ir


CLOSURE_RECORD_VALIDATION_V1 = "native-closure-record-validation-v1"
_record_validation_mode = ContextVar("spinor_closure_record_validation", default=None)


@contextmanager
def use_closure_record_validation_v1():
    """Explicitly fuse native monomial validation and record generation.

    This context-local execution policy changes no rule, candidate, budget or
    trace format. It also covers a caller's fresh replay inside the context.
    Outside it the existing checked path is unchanged. Non-bracket inputs and
    non-native validation surfaces retain the existing path; drift during a
    fused scan fails closed.
    Callers must record ``CLOSURE_RECORD_VALIDATION_V1`` in their run provenance.
    """
    token = _record_validation_mode.set(CLOSURE_RECORD_VALIDATION_V1)
    try:
        yield CLOSURE_RECORD_VALIDATION_V1
    finally:
        _record_validation_mode.reset(token)


def _record_callable_binding_v1(value):
    """Bind code as well as identity; changing function.__code__ is a rebind."""
    if type(value) is property:
        return tuple(_record_callable_binding_v1(item) for item in
                     (value.fget, value.fset, value.fdel))
    if type(value) is FunctionType:
        return (value.__code__, value.__defaults__,
                None if value.__kwdefaults__ is None else
                dict(value.__kwdefaults__),
                tuple(cell.cell_contents for cell in value.__closure__ or ()))
    return None


def _record_attribute_v1(owner, name):
    """Read raw namespace entries without executing a descriptor or getattr hook."""
    if isinstance(owner, type):
        # Use the native type descriptors, including for ABCMeta-owned Fraction.
        # A metaclass __getattribute__ or a lookalike descriptor must not run.
        lineage = type.__dict__["__mro__"].__get__(owner)
        for parent in lineage:
            namespace = type.__dict__["__dict__"].__get__(parent)
            if name in namespace:
                return namespace[name]
        return None
    if isinstance(owner, ModuleType):
        return ModuleType.__getattribute__(owner, "__dict__").get(name)
    raise TypeError("closure record binding owner must be a class or module")


def _build_record_surface_v1():
    # Only this bounded bracket-validation call graph is eligible for fusion.
    # Other atom families use the original pair of full checks. In particular
    # a monkeypatched validator or property must never lose its callback.
    targets = (
        (_ir, "_validated_laurent_monomial_record"),
        (_ir, "require_exact_laurent_monomial"),
        (_ir, "_require_exact_tuple"),
        (_ir, "_validated_atom_record_and_sort_key"),
        (_ir, "atom_record"), (_ir, "require_exact_atom"),
        (_ir, "_bracket_sort_key_from_fields"),
        (_ir, "_validate_bracket_sort_key_fields"),
        (_ir, "require_exact_int"), (_ir, "require_exact_label"),
        (_ir, "require_exact_str"),
        (_exact_types, "require_exact_int"),
        (_algebra, "require_exact_label"), (_algebra, "require_exact_str"),
        (_ir, "LaurentMonomial"), (_ir, "Bracket"), (_ir, "Fraction"),
        (LaurentMonomial, "record"), (LaurentMonomial, "__getattribute__"),
        (_algebra.Bracket, "__post_init__"),
        (_algebra.Bracket, "__getattribute__"),
        (Fraction, "numerator"), (Fraction, "denominator"),
        (Fraction, "__getattribute__"), (Fraction, "__eq__"),
        (Fraction, "__bool__"),
        (json, "dumps"), (json, "JSONEncoder"),
        (json.JSONEncoder, "encode"), (json.JSONEncoder, "iterencode"),
    )
    return tuple((owner, name, _record_attribute_v1(owner, name),
                  _record_callable_binding_v1(_record_attribute_v1(owner, name)))
                 for owner, name in targets)


_RECORD_SURFACE_V1 = _build_record_surface_v1()
_RECORD_NATIVE_VALIDATOR_V1 = require_exact_laurent_monomial
_RECORD_NATIVE_GETTER_V1 = LaurentMonomial.record.fget


def _record_surface_matches_v1():
    for owner, name, expected, binding in _RECORD_SURFACE_V1:
        if _record_attribute_v1(owner, name) is not expected:
            return False
        if type(expected) is FunctionType:
            code, defaults, keyword_defaults, cells = binding
            if expected.__code__ is not code or expected.__defaults__ is not defaults:
                return False
            current_keywords = expected.__kwdefaults__
            if keyword_defaults is None:
                if current_keywords is not None:
                    return False
            elif (type(current_keywords) is not dict or
                  len(current_keywords) != len(keyword_defaults) or
                  any(type(key) is not str for key in current_keywords) or
                  any(key not in current_keywords or current_keywords[key] is not value
                      for key, value in keyword_defaults.items())):
                return False
            if cells and any(cell.cell_contents is not value for cell, value in
                             zip(expected.__closure__, cells)):
                return False
        elif type(expected) is property:
            for function, saved in zip((expected.fget, expected.fset, expected.fdel), binding):
                if function is not None and _record_callable_binding_v1(function) != saved:
                    return False
    return True


def _fused_record_reader_v1(validator, getter, expression):
    if (_record_validation_mode.get() != CLOSURE_RECORD_VALIDATION_V1 or
            validator is not _RECORD_NATIVE_VALIDATOR_V1 or
            getter is not _RECORD_NATIVE_GETTER_V1 or
            not _record_surface_matches_v1()):
        return None
    if any(type(atom) is not _algebra.Bracket for term in expression.terms
           for atom, _exponent in term.powers):
        return None
    if any(type(term.coefficient.numerator) is not int or
           type(term.coefficient.denominator) is not int or term.coefficient.denominator <= 0
           for term in expression.terms):
        return None
    surface_checker = _record_surface_matches_v1
    surface_checker_code = surface_checker.__code__
    binding_helper = _record_callable_binding_v1
    binding_helper_code = binding_helper.__code__
    attribute_reader = _record_attribute_v1
    attribute_reader_code = attribute_reader.__code__
    bound_surface = _RECORD_SURFACE_V1

    def verify_surface():
        if (_record_surface_matches_v1 is not surface_checker or
                surface_checker.__code__ is not surface_checker_code or
                _record_callable_binding_v1 is not binding_helper or
                binding_helper.__code__ is not binding_helper_code or
                _record_attribute_v1 is not attribute_reader or
                attribute_reader.__code__ is not attribute_reader_code or
                _RECORD_SURFACE_V1 is not bound_surface or
                not surface_checker()):
            raise RuntimeError("closure fused-record validation surface changed")

    def checked_record(monomial):
        # Validate the live dependency surface before every reused record, not
        # merely when opening a context: RHS/multiply callbacks can rebind it.
        verify_surface()
        if (type(monomial) is LaurentMonomial and
                type(monomial.powers) is tuple and
                all(type(pair) is tuple and len(pair) == 2 and
                    type(pair[0]) is _algebra.Bracket for pair in monomial.powers)):
            # The native getter invokes the very same complete recursive
            # validator as require_exact_laurent_monomial and returns its record.
            record = getter(monomial)
            # Fraction comparisons between this read and the original record
            # position must operate on exact integers, not reflective callbacks.
            if type(record[0]) is not int or type(record[1]) is not int or record[1] <= 0:
                raise TypeError("closure fused-record fraction fields must be exact integers")
        else:
            # Native CORE bracket identities cannot introduce other atoms.
            # A foreign RHS callback is not authorized to extend this policy.
            raise TypeError("closure fused-record execution requires exact bracket monomials")
        return record

    return checked_record, verify_surface


CLOSURE_SUPPORT_REJECTION_V1 = 'native-closure-support-rejection-v1'
_support_rejection_mode = ContextVar('spinor_closure_support_rejection', default=None)


@contextmanager
def use_closure_support_rejection_v1():
    """Opt in to a coefficient-free, conservative support rejection screen.

    Complete action counting and positive candidate order are unchanged. Only
    authenticated native bracket multiplication can be omitted; foreign or
    patched execution surfaces retain the checked path. Counters are diagnostic
    and do not authorize work or certify a plateau. See the execution contract.
    """
    statistics = dict(schema=CLOSURE_SUPPORT_REJECTION_V1, scans=0,
        fallback_scans=0, screened_actions=0, rejected_actions=0,
        omitted_products=0)
    token = _support_rejection_mode.set(statistics)
    try:
        yield statistics
    finally:
        _support_rejection_mode.reset(token)


def _build_support_surface_v1():
    # The screen substitutes only multiplication of fully checked, nonzero
    # native bracket monomials. Bind the complete multiplication/validation
    # surface, including generated class methods and Fraction arithmetic.
    targets = tuple((owner, name) for owner, name, _value, _binding in _RECORD_SURFACE_V1)
    targets += (
        (_ir, 'require_exact_rational'), (_exact_types, 'require_exact_rational'),
        (_ir, 'atom_sort_key'),
        (LaurentMonomial, '__init__'), (LaurentMonomial, '__post_init__'),
        (LaurentMonomial, 'multiply'), (LaurentMonomial, 'with_power_delta'),
        (_algebra.Bracket, '__hash__'), (_algebra.Bracket, '__eq__'),
        (Fraction, '__new__'), (Fraction, '__mul__'), (Fraction, '__rmul__'),
        (Fraction, '_mul'), (Fraction, '__hash__'),
        (_identities, '_action_replacement_terms'),
        (_identities, 'schouten_replacement'),
        (_identities, 'momentum_replacement'),
        (_identities, 'momentum_square_replacement'),
    )
    return tuple((owner, name, _record_attribute_v1(owner, name),
        _record_callable_binding_v1(_record_attribute_v1(owner, name)))
        for owner, name in targets)


_SUPPORT_SURFACE_V1 = _build_support_surface_v1()
_SUPPORT_NATIVE_MULTIPLY_V1 = LaurentMonomial.multiply
_SUPPORT_NATIVE_REPLACEMENT_V1 = _action_replacement_terms
_SUPPORT_NATIVE_ITERATOR_V1 = iter_core_actions
_SUPPORT_NATIVE_VALIDATOR_V1 = require_exact_laurent_monomial


def _support_surface_matches_v1():
    for owner, name, expected, binding in _SUPPORT_SURFACE_V1:
        if (_record_attribute_v1(owner, name) is not expected
                or _record_callable_binding_v1(expected) != binding):
            return False
    return True


def _bracket_support_key_v1(powers):
    """Canonical scalar powers; no coefficient arithmetic or object hashing."""
    return tuple(sorted(((atom.kind, atom.i, atom.j), exponent)
                        for atom, exponent in powers))


def _product_support_key_v1(left, right):
    merged = dict(left)
    for atom, exponent in right:
        merged[atom] = merged.get(atom, 0) + exponent
    return tuple(sorted((atom, exponent) for atom, exponent in merged.items() if exponent))


_SUPPORT_HELPERS_V1 = tuple((name, globals()[name],
    _record_callable_binding_v1(globals()[name])) for name in (
        '_support_surface_matches_v1', '_bracket_support_key_v1',
        '_product_support_key_v1', '_record_attribute_v1',
        '_record_callable_binding_v1'))


MAX_CLOSURE_ACTIONS_PER_SCAN = 1_000_000
MAX_CLOSURE_ACTIONS_PER_TRACE = 1_000_000


class ExactSearchWorkBudgetExceeded(RuntimeError):
    """Exact search stopped before a trusted work budget was exceeded."""
MAX_EXACT_SEARCH_RETAINED_STATES = 10_000
MAX_EXACT_SEARCH_MATERIALIZED_STATES = 20_000


class ExactSearchWorkMeter:
    """Process-local trusted counter shared by one exact search/replay."""

    __slots__ = (
        "enumerated_actions",
        "maximum_actions",
        "retained_states",
        "materialized_states",
    )

    def __init__(self, *, maximum_actions=MAX_CLOSURE_ACTIONS_PER_TRACE) -> None:
        if type(maximum_actions) is not int or not 1 <= maximum_actions <= 1_000_000_000:
            raise ValueError("invalid explicit exact-search action ceiling")
        self.maximum_actions = maximum_actions
        self.enumerated_actions = 0
        self.retained_states = 0
        self.materialized_states = 0

    def require_valid(self) -> "ExactSearchWorkMeter":
        """Reject corrupted counters before any exact-search work begins."""
        if type(self.maximum_actions) is not int or not 1 <= self.maximum_actions <= 1_000_000_000:
            raise AssertionError("invalid exact-search action ceiling")
        maxima = (
            ("enumerated_actions", self.maximum_actions),
            ("retained_states", MAX_EXACT_SEARCH_RETAINED_STATES),
            ("materialized_states", MAX_EXACT_SEARCH_MATERIALIZED_STATES),
        )
        for field, maximum in maxima:
            current = getattr(self, field)
            if (
                type(current) is not int
                or current < 0
                or current > maximum
            ):
                raise AssertionError(
                    f"exact-search {field} counter is invalid"
                )
        return self

    @property
    def remaining_actions(self) -> int:
        self.require_valid()
        current = self.enumerated_actions
        if (
            type(current) is not int
            or current < 0
            or current > self.maximum_actions
        ):
            raise AssertionError("exact-search action counter is invalid")
        return self.maximum_actions - current

    def _charge(
        self,
        field: str,
        amount: int,
        maximum: int,
        where: str,
    ) -> None:
        if type(amount) is not int or amount < 0:
            raise AssertionError("exact-search work charge is invalid")
        self.require_valid()
        current = getattr(self, field)
        if (
            type(current) is not int
            or current < 0
            or current > maximum
        ):
            raise AssertionError("exact-search work counter is invalid")
        if amount > maximum - current:
            raise ExactSearchWorkBudgetExceeded(
                f"{where} exceeds its trusted exact-search work budget"
            )
        setattr(self, field, current + amount)

    def charge_actions(self, amount: int, where: str) -> None:
        self._charge(
            "enumerated_actions",
            amount,
            self.maximum_actions,
            where,
        )

    def charge_retained(self, amount: int, where: str) -> None:
        self._charge(
            "retained_states",
            amount,
            MAX_EXACT_SEARCH_RETAINED_STATES,
            where,
        )

    def charge_materialized(self, amount: int, where: str) -> None:
        self._charge(
            "materialized_states",
            amount,
            MAX_EXACT_SEARCH_MATERIALIZED_STATES,
            where,
        )


def _require_work_meter(
    work_meter: ExactSearchWorkMeter | None,
) -> ExactSearchWorkMeter:
    if work_meter is None:
        return ExactSearchWorkMeter()
    if type(work_meter) is not ExactSearchWorkMeter:
        raise TypeError("work meter must have exact type ExactSearchWorkMeter")
    return work_meter.require_valid()


def _normalize_closure_rules(rules: Sequence[str]) -> Tuple[str, ...]:
    """Return one canonical, replay-bindable subset of ``CORE_RULES``."""

    if isinstance(rules, (str, bytes, bytearray, memoryview)):
        raise TypeError("closure rules must be a sequence of rule identifiers")
    try:
        supplied = tuple(rules)
    except TypeError as error:
        raise TypeError(
            "closure rules must be a sequence of rule identifiers"
        ) from error
    if any(type(rule) is not str for rule in supplied):
        raise TypeError("closure rule identifiers must be exact strings")
    unknown = set(supplied) - set(CORE_RULES)
    if unknown:
        raise ValueError(f"unknown core rules: {sorted(unknown)}")
    if len(supplied) != len(set(supplied)):
        raise ValueError("closure rules must not contain duplicates")
    selected = set(supplied)
    return tuple(rule for rule in CORE_RULES if rule in selected)


@dataclass(frozen=True)
class ClosureCandidate:
    """One exactly certified positive-gain local closure."""

    action: ActionRef
    support_term_ids: Tuple[bytes, ...]
    local_after_term_count: int
    gain: int

    def __post_init__(self) -> None:
        if type(self.action) is not ActionRef:
            raise TypeError("closure action must be an exact ActionRef")
        self.action.__post_init__()
        if type(self.support_term_ids) is not tuple:
            raise TypeError("closure support IDs must be an exact tuple")
        for term_id in self.support_term_ids:
            if type(term_id) is not bytes:
                raise TypeError("closure support IDs must have exact type bytes")
            if len(term_id) != 32:
                raise ValueError("closure support IDs must contain 32 bytes")
        if type(self.local_after_term_count) is not int:
            raise TypeError("local_after_term_count must be an exact integer")
        if type(self.gain) is not int:
            raise TypeError("closure gain must be an exact integer")
        canonical_support = tuple(sorted(set(self.support_term_ids)))
        if canonical_support != self.support_term_ids:
            raise ValueError("closure support IDs must be sorted and unique")
        if not canonical_support:
            raise ValueError("a closure needs a non-empty support")
        if self.action.scope != "term" or self.action.term_id is None:
            raise ValueError("closure candidates require a term-scoped action")
        if self.action.term_id not in canonical_support:
            raise ValueError("closure support must contain the action source")
        if self.local_after_term_count < 0:
            raise ValueError("local_after_term_count must be non-negative")
        if self.gain != len(canonical_support) - self.local_after_term_count:
            raise ValueError("closure gain is inconsistent with its support")
        if self.gain <= 0:
            raise ValueError("only positive-gain closures are candidates")

    @property
    def fingerprint(self) -> bytes:
        return self.action.fingerprint

    @property
    def support_size(self) -> int:
        return len(self.support_term_ids)

    @property
    def sort_key(self) -> tuple[object, ...]:
        """Stable priority used by the greedy disjoint set packing."""

        return (
            -self.gain,
            self.support_size,
            self.support_term_ids,
            self.fingerprint,
        )


@dataclass(frozen=True)
class ClosureEnumerationAudit:
    """Complete counters and support representatives from one rule scan."""

    expression_digest: bytes
    action_count: int
    improving_action_count: int
    candidates: Tuple[ClosureCandidate, ...]

    def __post_init__(self) -> None:
        if type(self.expression_digest) is not bytes:
            raise TypeError("closure enumeration digest must have exact type bytes")
        if len(self.expression_digest) != 32:
            raise ValueError("closure enumeration digest must contain 32 bytes")
        for name in ("action_count", "improving_action_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise TypeError(f"{name} must be a non-negative exact integer")
        if self.improving_action_count > self.action_count:
            raise ValueError("improving action count exceeds action count")
        if type(self.candidates) is not tuple:
            raise TypeError("closure candidates must be an exact tuple")
        if len(self.candidates) > self.improving_action_count:
            raise ValueError("unique support count exceeds improving action count")
        for candidate in self.candidates:
            if type(candidate) is not ClosureCandidate:
                raise TypeError("closure candidate has the wrong exact type")
            candidate.__post_init__()

    @property
    def unique_support_count(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True)
class ClosureRoundAudit:
    """Replay certificate for one scan and optional batch reduction."""

    round_index: int
    before_digest: bytes
    after_digest: bytes
    before_term_count: int
    after_term_count: int
    action_count: int
    improving_action_count: int
    unique_support_count: int
    selected: Tuple[ClosureCandidate, ...]
    predicted_term_count: int

    def __post_init__(self) -> None:
        if type(self.round_index) is not int or self.round_index < 0:
            raise TypeError("closure round index must be a non-negative exact integer")
        for name in ("before_digest", "after_digest"):
            value = getattr(self, name)
            if type(value) is not bytes:
                raise TypeError(f"{name} must have exact type bytes")
            if len(value) != 32:
                raise ValueError(f"{name} must contain 32 bytes")
        for name in (
            "before_term_count",
            "after_term_count",
            "action_count",
            "improving_action_count",
            "unique_support_count",
            "predicted_term_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise TypeError(f"{name} must be a non-negative exact integer")
        if self.improving_action_count > self.action_count:
            raise ValueError("improving action count exceeds action count")
        if self.unique_support_count > self.improving_action_count:
            raise ValueError("unique support count exceeds improving action count")
        if type(self.selected) is not tuple:
            raise TypeError("selected closures must be an exact tuple")
        if len(self.selected) > self.unique_support_count:
            raise ValueError("selected closure count exceeds unique support count")
        used: set[bytes] = set()
        for candidate in self.selected:
            if type(candidate) is not ClosureCandidate:
                raise TypeError("selected closure has the wrong exact type")
            candidate.__post_init__()
            support = set(candidate.support_term_ids)
            if not used.isdisjoint(support):
                raise ValueError("selected closure supports overlap")
            used.update(support)

    @property
    def selected_action_count(self) -> int:
        return len(self.selected)

    @property
    def selected_support_size(self) -> int:
        return sum(candidate.support_size for candidate in self.selected)

    @property
    def predicted_gain(self) -> int:
        return self.before_term_count - self.predicted_term_count

    @property
    def actual_gain(self) -> int:
        return self.before_term_count - self.after_term_count

    @property
    def cross_group_gain(self) -> int:
        return self.predicted_term_count - self.after_term_count

    @property
    def is_plateau(self) -> bool:
        return not self.selected


@dataclass(frozen=True)
class ClosureResult:
    """Reduced expression plus a fully replayable sequence of round audits."""

    expression: SparseExpression
    rounds: Tuple[ClosureRoundAudit, ...]
    reached_plateau: bool
    rules: Tuple[str, ...] = CORE_RULES

    def __post_init__(self) -> None:
        if type(self.expression) is not SparseExpression:
            raise TypeError("closure result expression must be an exact SparseExpression")
        if type(self.rounds) is not tuple:
            raise TypeError("closure result rounds must be an exact tuple")
        for round_ in self.rounds:
            if type(round_) is not ClosureRoundAudit:
                raise TypeError("closure result round has the wrong exact type")
            round_.__post_init__()
        if type(self.reached_plateau) is not bool:
            raise TypeError("reached_plateau must be an exact boolean")
        object.__setattr__(self, "rules", _normalize_closure_rules(self.rules))

    @property
    def applied_action_count(self) -> int:
        return sum(round_.selected_action_count for round_ in self.rounds)

    @property
    def reduction_round_count(self) -> int:
        return sum(not round_.is_plateau for round_ in self.rounds)

    @property
    def scan_count(self) -> int:
        return len(self.rounds)

    @property
    def term_count_trace(self) -> Tuple[int, ...]:
        if not self.rounds:
            return (self.expression.term_count,)
        return tuple(round_.before_term_count for round_ in self.rounds) + (
            self.rounds[-1].after_term_count,
        )


@closure_operation(scan=True)
def enumerate_closures(
    expression: SparseExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    _work_meter: ExactSearchWorkMeter | None = None,
    _checkpoint=None,
) -> ClosureEnumerationAudit:
    """Enumerate every positive-gain closure with scan-local exact caches."""

    rules = _normalize_closure_rules(rules)
    work_meter = _require_work_meter(_work_meter)
    if _checkpoint is not None:
        if not callable(_checkpoint):
            raise TypeError("closure checkpoint must be callable or null")
        _checkpoint()

    # Capture every callable used after a cache boundary.  A callback may run
    # inside an identity helper or monomial multiplication; a mid-scan rebind
    # must invalidate the scan before an audit object can escape.
    replacement_helper = _action_replacement_terms
    multiply_method = LaurentMonomial.multiply
    monomial_validator = require_exact_laurent_monomial
    sparse_validator = require_exact_sparse_expression
    json_dumps = json.dumps
    sha256 = hashlib.sha256
    action_counter = core_action_count_up_to
    action_iterator = iter_core_actions
    canonical_bytes_descriptor = SparseExpression.canonical_bytes
    canonical_bytes_getter = canonical_bytes_descriptor.fget
    monomial_record_descriptor = LaurentMonomial.record
    monomial_record_getter = monomial_record_descriptor.fget
    if canonical_bytes_getter is None:
        raise AssertionError("SparseExpression canonical-bytes getter disappeared")
    if monomial_record_getter is None:
        raise AssertionError("LaurentMonomial record getter disappeared")

    sparse_validator(expression)
    fused_binding = _fused_record_reader_v1(monomial_validator, monomial_record_getter, expression)
    fused_record = None if fused_binding is None else fused_binding[0]
    source_context = expression.context
    source_terms = expression.terms
    source_canonical_bytes = canonical_bytes_getter(expression)
    source_digest = sha256(source_canonical_bytes).digest()

    # One exact, immutable binding per source term.  The maps then expose raw
    # powers and the already-computed stable term ID without repeating JSON
    # validation for every product match.
    source_bindings: tuple[
        tuple[LaurentMonomial, Fraction, Powers, bytes, bytes], ...
    ] = tuple(
        (
            term,
            term.coefficient,
            term.powers,
            json_dumps(
                monomial_record_getter(term),
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii"),
            term.term_id,
        )
        for term in source_terms
    )
    by_key: dict[Powers, tuple[LaurentMonomial, bytes]] = {}
    by_id: dict[bytes, LaurentMonomial] = {}
    for term, _coefficient, powers, _record, term_id in source_bindings:
        if powers in by_key:
            raise AssertionError("validated sparse powers unexpectedly collided")
        if term_id in by_id:
            raise ValueError("closure source term IDs are not unique")
        by_key[powers] = (term, term_id)
        by_id[term_id] = term

    screen_statistics = _support_rejection_mode.get()
    screen_surface = _SUPPORT_SURFACE_V1
    screen_helpers = _SUPPORT_HELPERS_V1
    def screen_helpers_unchanged():
        return (_SUPPORT_SURFACE_V1 is screen_surface
            and _SUPPORT_HELPERS_V1 is screen_helpers
            and all(globals()[name] is expected and
                _record_callable_binding_v1(expected) == binding
                for name, expected, binding in screen_helpers))
    support_screen = (screen_statistics is not None
        and multiply_method is _SUPPORT_NATIVE_MULTIPLY_V1
        and replacement_helper is _SUPPORT_NATIVE_REPLACEMENT_V1
        and action_iterator is _SUPPORT_NATIVE_ITERATOR_V1
        and monomial_validator is _SUPPORT_NATIVE_VALIDATOR_V1
        and monomial_record_getter is _RECORD_NATIVE_GETTER_V1
        and screen_helpers_unchanged() and _support_surface_matches_v1()
        and all(type(atom) is _algebra.Bracket for term in source_terms
                for atom, _exponent in term.powers))
    support_keys = ({_bracket_support_key_v1(powers): term_id
        for _term, _coefficient, powers, _record, term_id in source_bindings}
        if support_screen else None)
    if screen_statistics is not None:
        screen_statistics['scans'] += 1
        screen_statistics['fallback_scans'] += int(not support_screen)

    remaining_actions = min(
        MAX_CLOSURE_ACTIONS_PER_SCAN,
        work_meter.remaining_actions,
    )
    predicted_action_count = action_counter(
        expression,
        limit=remaining_actions,
        rules=rules,
        include_whole=False,
    )
    if predicted_action_count > remaining_actions:
        raise ExactSearchWorkBudgetExceeded(
            "closure action domain exceeds its trusted preflight budget"
        )

    best_by_support: dict[Tuple[bytes, ...], ClosureCandidate] = {}
    action_count = 0
    improving_action_count = 0
    previous_site: tuple[bytes, object] | None = None
    previous_rest: LaurentMonomial | None = None
    previous_rest_support = None
    # Products only depend on the fixed ``previous_rest`` for one exact site
    # and the exact RHS monomial.  The cache is deliberately site-local: a
    # source/anchor change invalidates that dependency even when an RHS key is
    # shared.  Keeping only the first 256 misses gives a deterministic bound;
    # later misses take the ordinary exact multiplication path without
    # evicting an earlier binding.
    product_cache_limit = 256
    product_cache: dict[
        tuple[Fraction, Powers],
        tuple[LaurentMonomial, Fraction, Powers, bytes],
    ] = {}

    def revalidate_product_cache() -> None:
        if len(product_cache) > product_cache_limit:
            raise AssertionError("closure product cache exceeded its site bound")
        for cached_product, coefficient, powers, record in product_cache.values():
            if fused_record is None:
                monomial_validator(cached_product)
            else:
                checked_record = fused_record(cached_product)
            if cached_product.coefficient != coefficient:
                raise ValueError("closure cached product coefficient changed")
            if cached_product.powers is not powers or cached_product.powers != powers:
                raise ValueError("closure cached product powers changed")
            current_record = json_dumps(
                monomial_record_getter(cached_product) if fused_record is None else checked_record,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
            if current_record != record:
                raise ValueError("closure cached product record changed")

    replacement_cache: dict[
        tuple[object, str, object, tuple[int, ...]],
        tuple[
            tuple[LaurentMonomial, ...],
            tuple[tuple[LaurentMonomial, Fraction, Powers, bytes], ...],
        ],
    ] = {}

    for action in action_iterator(expression, rules=rules, include_whole=False):
        action_count += 1
        work_meter.charge_actions(1, "closure action enumeration")
        if _checkpoint is not None:
            _checkpoint()
        if action_count > MAX_CLOSURE_ACTIONS_PER_SCAN:
            raise ExactSearchWorkBudgetExceeded(
                "closure action enumeration exceeds its trusted scan budget"
            )
        source_id = action.term_id
        if source_id is None:
            raise AssertionError("closure enumeration yielded a whole action")
        selected = by_id.get(source_id)
        site = (source_id, action.anchor)
        if site != previous_site:
            # Validate every product after the site's final callback before
            # releasing its bindings.  This catches reflective mutation of a
            # product retained by an exact multiplication callback.
            revalidate_product_cache()
            product_cache.clear()
            if selected is None or selected.exponent(action.anchor) <= 0:
                raise ValueError("closure enumeration yielded a stale action")
            previous_rest = selected.with_power_delta(action.anchor, -1)
            previous_site = site
            if support_screen:
                previous_rest_support = _bracket_support_key_v1(previous_rest.powers)
        assert previous_rest is not None

        replacement_key = (
            expression.context,
            action.rule_id,
            action.anchor,
            action.params,
        )
        cached_replacement = replacement_cache.get(replacement_key)
        if cached_replacement is None:
            replacement_terms = replacement_helper(
                expression.context,
                action.rule_id,
                action.anchor,
                action.params,
            )
            if type(replacement_terms) is not tuple:
                raise TypeError("closure replacement terms must be an exact tuple")
            replacement_bindings = []
            for replacement_term in replacement_terms:
                if fused_record is None:
                    monomial_validator(replacement_term)
                else:
                    checked_record = fused_record(replacement_term)
                if not replacement_term.coefficient:
                    raise ValueError("closure replacement terms must be nonzero")
                replacement_bindings.append(
                    (
                        replacement_term,
                        replacement_term.coefficient,
                        replacement_term.powers,
                        json_dumps(
                            monomial_record_getter(replacement_term) if fused_record is None else checked_record,
                            separators=(",", ":"),
                            ensure_ascii=True,
                        ).encode("ascii"),
                    )
                )
            cached_replacement = (
                replacement_terms,
                tuple(replacement_bindings),
            )
            replacement_cache[replacement_key] = cached_replacement
        replacement_terms, _replacement_bindings = cached_replacement

        if support_screen:
            if (not screen_helpers_unchanged() or not _support_surface_matches_v1()
                    or LaurentMonomial.multiply is not multiply_method
                    or _action_replacement_terms is not replacement_helper
                    or iter_core_actions is not action_iterator
                    or require_exact_laurent_monomial is not monomial_validator):
                raise RuntimeError('closure support rejection surface changed')
        if support_screen and all(type(atom) is _algebra.Bracket
                for term in replacement_terms for atom, _exponent in term.powers):
            rhs_keys = tuple(_bracket_support_key_v1(term.powers) for term in replacement_terms)
            if len(set(rhs_keys)) != len(rhs_keys):
                raise AssertionError('closure replacement multiplication produced duplicate powers')
            products = tuple(_product_support_key_v1(previous_rest_support, key) for key in rhs_keys)
            matched = sum(support_keys.get(key) not in (None, source_id) for key in products)
            # Start with the removed source (+1). An unmatched nonzero product
            # costs one term (-1); a distinct existing match contributes at
            # most +1, attained only by exact cancellation. Thus this is an
            # upper bound even when coefficients only partially merge.
            maximum_gain = 1 + 2 * matched - len(products)
            screen_statistics['screened_actions'] += 1
            if maximum_gain <= 0:
                screen_statistics['rejected_actions'] += 1
                screen_statistics['omitted_products'] += len(products)
                continue

        # Multiplication by one fixed nonzero Laurent monomial is injective on
        # canonical power keys.  A duplicate signals corrupted rule output.
        product_powers: set[Powers] = set()
        matched_term_ids: list[bytes] = []
        local_after = 0
        for replacement_term in replacement_terms:
            product_key = (
                replacement_term.coefficient,
                replacement_term.powers,
            )
            cached_product = product_cache.get(product_key)
            if cached_product is None:
                product = multiply_method(previous_rest, replacement_term)
                if fused_record is None:
                    monomial_validator(product)
                else:
                    checked_record = fused_record(product)
                if not product.coefficient:
                    raise ValueError("closure replacement product must be nonzero")
                if len(product_cache) < product_cache_limit:
                    product_record = json_dumps(
                        monomial_record_getter(product) if fused_record is None else checked_record,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("ascii")
                    product_cache[product_key] = (
                        product,
                        product.coefficient,
                        product.powers,
                        product_record,
                    )
            else:
                product, coefficient, cached_powers, cached_record = cached_product
                # A cached product remains an untrusted callback result.  Its
                # exact shape and immutable snapshots are checked on every
                # hit, not merely when the site is released.
                if fused_record is None:
                    monomial_validator(product)
                else:
                    checked_record = fused_record(product)
                if product.coefficient != coefficient:
                    raise ValueError("closure cached product coefficient changed")
                if product.powers is not cached_powers or product.powers != cached_powers:
                    raise ValueError("closure cached product powers changed")
                current_record = json_dumps(
                    monomial_record_getter(product) if fused_record is None else checked_record,
                    separators=(",", ":"),
                    ensure_ascii=True,
                ).encode("ascii")
                if current_record != cached_record:
                    raise ValueError("closure cached product record changed")
                if not product.coefficient:
                    raise ValueError("closure replacement product must be nonzero")
            powers = product.powers
            if powers in product_powers:
                raise AssertionError(
                    "closure replacement multiplication produced duplicate powers"
                )
            product_powers.add(powers)

            existing_row = by_key.get(powers)
            if existing_row is None or existing_row[1] == source_id:
                # The source is removed first.  Reproducing its key therefore
                # leaves the nonzero product rather than cancelling the source.
                local_after += 1
                continue

            existing, existing_id = existing_row
            matched_term_ids.append(existing_id)
            if existing.coefficient + product.coefficient:
                # Partial merging leaves one term; only exact cancellation is
                # absent from the local result.
                local_after += 1

        support = tuple(sorted((source_id, *matched_term_ids)))
        gain = len(support) - local_after
        if gain <= 0:
            continue

        improving_action_count += 1
        candidate = ClosureCandidate(action, support, local_after, gain)
        incumbent = best_by_support.get(support)
        if incumbent is None:
            work_meter.charge_retained(
                1,
                "closure retained candidate support",
            )
        if incumbent is None or (
            candidate.gain > incumbent.gain
            or (
                candidate.gain == incumbent.gain
                and candidate.fingerprint < incumbent.fingerprint
            )
        ):
            best_by_support[support] = candidate

    # The final site has no following boundary at which to discharge its
    # product bindings.
    revalidate_product_cache()

    candidates = tuple(sorted(best_by_support.values(), key=lambda item: item.sort_key))

    # Revalidate all source and RHS bindings after the final callback and
    # before constructing the certificate.  Fresh canonical bytes, rather
    # than the expression digest cache, bind the complete root state.
    if json.dumps is not json_dumps:
        raise RuntimeError("closure JSON encoder changed during enumeration")
    if hashlib.sha256 is not sha256:
        raise RuntimeError("closure SHA-256 helper changed during enumeration")
    if core_action_count_up_to is not action_counter:
        raise RuntimeError("closure action counter changed during enumeration")
    if iter_core_actions is not action_iterator:
        raise RuntimeError("closure action iterator changed during enumeration")
    if _action_replacement_terms is not replacement_helper:
        raise RuntimeError("closure replacement helper changed during enumeration")
    if LaurentMonomial.multiply is not multiply_method:
        raise RuntimeError("closure multiplication helper changed during enumeration")
    if require_exact_laurent_monomial is not monomial_validator:
        raise RuntimeError("closure monomial validator changed during enumeration")
    if require_exact_sparse_expression is not sparse_validator:
        raise RuntimeError("closure sparse validator changed during enumeration")
    if LaurentMonomial.record is not monomial_record_descriptor:
        raise RuntimeError("closure monomial-record getter changed during enumeration")
    if SparseExpression.canonical_bytes is not canonical_bytes_descriptor:
        raise RuntimeError("closure canonical-bytes getter changed during enumeration")
    if expression.context is not source_context:
        raise ValueError("closure source context identity changed during enumeration")
    if expression.terms is not source_terms:
        raise ValueError("closure source terms tuple identity changed during enumeration")

    sparse_validator(expression)
    if len(expression.terms) != len(source_bindings):
        raise ValueError("closure source term count changed during enumeration")
    for current, binding in zip(expression.terms, source_bindings):
        expected, coefficient, powers, record, term_id = binding
        if current is not expected:
            raise ValueError("closure source term identity changed during enumeration")
        if fused_record is None:
            monomial_validator(current)
        else:
            checked_record = fused_record(current)
        if current.coefficient != coefficient:
            raise ValueError("closure source coefficient changed during enumeration")
        if current.powers is not powers or current.powers != powers:
            raise ValueError("closure source powers changed during enumeration")
        current_record = json_dumps(
            monomial_record_getter(current) if fused_record is None else checked_record,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        if current_record != record or current.term_id != term_id:
            raise ValueError("closure source monomial record changed during enumeration")

    for replacement_terms, bindings in replacement_cache.values():
        if len(replacement_terms) != len(bindings):
            raise ValueError("closure replacement cache length changed")
        for current, binding in zip(replacement_terms, bindings):
            expected, coefficient, powers, record = binding
            if current is not expected:
                raise ValueError("closure replacement term identity changed")
            if fused_record is None:
                monomial_validator(current)
            else:
                checked_record = fused_record(current)
            if current.coefficient != coefficient:
                raise ValueError("closure replacement coefficient changed")
            if current.powers is not powers or current.powers != powers:
                raise ValueError("closure replacement powers changed")
            current_record = json_dumps(
                monomial_record_getter(current) if fused_record is None else checked_record,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
            if current_record != record:
                raise ValueError("closure replacement monomial record changed")

    fresh_canonical_bytes = canonical_bytes_getter(expression)
    fresh_digest = sha256(fresh_canonical_bytes).digest()
    if fresh_canonical_bytes != source_canonical_bytes or fresh_digest != source_digest:
        raise ValueError("closure source canonical state changed during enumeration")
    if fused_binding is not None:
        fused_binding[1]()
    if support_screen and (not screen_helpers_unchanged() or not _support_surface_matches_v1()):
        raise RuntimeError('closure support rejection surface changed')
    if _checkpoint is not None:
        _checkpoint()

    return ClosureEnumerationAudit(
        expression_digest=source_digest,
        action_count=action_count,
        improving_action_count=improving_action_count,
        candidates=candidates,
    )

def select_disjoint_closures(
    candidates: Iterable[ClosureCandidate],
) -> Tuple[ClosureCandidate, ...]:
    """Select a stable greedy packing of pairwise-disjoint closure supports."""

    selected: list[ClosureCandidate] = []
    used: set[bytes] = set()
    for candidate in sorted(candidates, key=lambda item: item.sort_key):
        support = set(candidate.support_term_ids)
        if used.isdisjoint(support):
            selected.append(candidate)
            used.update(support)
    return tuple(selected)


@closure_operation()
def _apply_closure_batch(
    expression: SparseExpression,
    selected: Sequence[ClosureCandidate],
) -> SparseExpression:
    """Apply disjoint local actions and perform one global canonical merge."""

    require_exact_sparse_expression(expression)
    by_id = {term.term_id: term for term in expression.terms}
    used: set[bytes] = set()
    local_results: list[LaurentMonomial] = []
    for candidate in selected:
        support = set(candidate.support_term_ids)
        if not used.isdisjoint(support):
            raise ValueError("selected closure supports overlap")
        support_terms = []
        for term_id in candidate.support_term_ids:
            term = by_id.get(term_id)
            if term is None:
                raise ValueError("closure support is stale for this expression")
            support_terms.append(term)
        local_expression = native_output(
            'closure_fragment', SparseExpression, support_terms, context=expression.context)
        local_result = apply_action(local_expression, candidate.action)
        if local_result.term_count != candidate.local_after_term_count:
            raise ValueError("closure local result no longer matches its audit")
        local_results.extend(local_result.terms)
        used.update(support)

    untouched = (term for term in expression.terms if term.term_id not in used)
    return native_output(
        'closure_merge', SparseExpression, (*untouched, *local_results), context=expression.context)


def reduce_closure_round(
    expression: SparseExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    round_index: int = 0,
    _work_meter: ExactSearchWorkMeter | None = None,
    _checkpoint=None,
) -> tuple[SparseExpression, ClosureRoundAudit]:
    """Scan once, greedily pack closures, and apply one canonical batch."""

    if round_index < 0:
        raise ValueError("round_index must be non-negative")
    work_meter = _require_work_meter(_work_meter)
    enumeration = enumerate_closures(
        expression,
        rules=rules,
        _work_meter=work_meter,
        _checkpoint=_checkpoint,
    )
    selected = select_disjoint_closures(enumeration.candidates)
    predicted = expression.term_count - sum(item.gain for item in selected)
    reduced = _apply_closure_batch(expression, selected) if selected else expression
    if _checkpoint is not None:
        _checkpoint()
    if selected and reduced.term_count >= expression.term_count:
        raise AssertionError("positive-gain closure batch did not reduce term count")
    if reduced.term_count > predicted:
        raise AssertionError("canonical batch lost a certified local reduction")

    audit = ClosureRoundAudit(
        round_index=round_index,
        before_digest=expression.digest,
        after_digest=reduced.digest,
        before_term_count=expression.term_count,
        after_term_count=reduced.term_count,
        action_count=enumeration.action_count,
        improving_action_count=enumeration.improving_action_count,
        unique_support_count=enumeration.unique_support_count,
        selected=selected,
        predicted_term_count=predicted,
    )
    return reduced, audit


def reduce_until_plateau(
    expression: SparseExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    max_rounds: int | None = None,
    _work_meter: ExactSearchWorkMeter | None = None,
) -> ClosureResult:
    """Repeat target-blind rule closure until no positive-gain support remains.

    ``max_rounds`` limits reduction batches, not the terminal audit scan.  With
    the default ``None`` every selected batch strictly lowers the number of
    terms, so termination is finite.  A terminal zero-action round is retained
    in the trace when a plateau is proven.
    """

    rules = _normalize_closure_rules(rules)
    work_meter = _require_work_meter(_work_meter)
    if max_rounds is not None and max_rounds < 0:
        raise ValueError("max_rounds must be non-negative or None")

    current = expression
    audits: list[ClosureRoundAudit] = []
    applied_rounds = 0
    total_action_count = 0
    while True:
        if max_rounds is not None and applied_rounds >= max_rounds:
            return ClosureResult(
                current,
                tuple(audits),
                reached_plateau=False,
                rules=rules,
            )
        reduced, audit = reduce_closure_round(
            current,
            rules=rules,
            round_index=len(audits),
            _work_meter=work_meter,
        )
        total_action_count += audit.action_count
        if total_action_count > MAX_CLOSURE_ACTIONS_PER_TRACE:
            raise ExactSearchWorkBudgetExceeded(
                "closure reduction exceeds its trusted total action budget"
            )
        audits.append(audit)
        if audit.is_plateau:
            return ClosureResult(
                current,
                tuple(audits),
                reached_plateau=True,
                rules=rules,
            )
        current = reduced
        applied_rounds += 1


def replay_closure(
    expression: SparseExpression,
    trace: ClosureResult | Sequence[ClosureRoundAudit],
    *,
    rules: Sequence[str] | None = None,
    _work_meter: ExactSearchWorkMeter | None = None,
) -> SparseExpression:
    """Freshly reconstruct and replay a complete closure-domain certificate.

    Saved selections and counters are claims only.  Every round re-enumerates
    the exact candidate domain under the rules bound to ``ClosureResult`` (or
    the explicit ``rules`` argument for a bare round sequence), checks all
    saved counters, and regenerates the deterministic disjoint packing.  In
    particular, an empty terminal round is accepted only after a fresh scan
    proves that no positive-gain closure exists.
    """

    if type(expression) is not SparseExpression:
        raise TypeError("closure replay expression must be an exact SparseExpression")
    if isinstance(trace, ClosureResult):
        if type(trace) is not ClosureResult:
            raise TypeError("closure result must have exact type ClosureResult")
        rounds = trace.rounds
        if type(trace.rounds) is not tuple:
            raise TypeError("closure result rounds must be an exact tuple")
        if type(trace.reached_plateau) is not bool:
            raise TypeError("closure result plateau flag must be an exact boolean")
        bound_rules = _normalize_closure_rules(trace.rules)
        if (
            type(trace.rules) is not tuple or bound_rules != trace.rules
        ):
            raise ValueError("closure result rules are not canonical")
        if rules is not None and _normalize_closure_rules(rules) != bound_rules:
            raise ValueError("closure replay rules differ from the bound rules")
    else:
        if rules is None:
            raise ValueError("bare closure rounds require explicit rules")
        rounds = tuple(trace)
        bound_rules = _normalize_closure_rules(rules)
    current = expression
    work_meter = _require_work_meter(_work_meter)
    total_action_count = 0
    for expected_index, audit in enumerate(rounds):
        if type(audit) is not ClosureRoundAudit:
            raise TypeError("closure replay round has the wrong exact type")
        audit.__post_init__()
        if audit.round_index != expected_index:
            raise ValueError("closure round indices are not contiguous")
        if current.digest != audit.before_digest:
            raise ValueError("closure replay before-digest mismatch")
        if current.term_count != audit.before_term_count:
            raise ValueError("closure replay before-count mismatch")

        enumeration = enumerate_closures(
            current,
            rules=bound_rules,
            _work_meter=work_meter,
        )
        total_action_count += enumeration.action_count
        if total_action_count > MAX_CLOSURE_ACTIONS_PER_TRACE:
            raise ExactSearchWorkBudgetExceeded(
                "closure replay exceeds its trusted total action budget"
            )
        if enumeration.expression_digest != audit.before_digest:
            raise ValueError("closure replay enumeration-digest mismatch")
        if enumeration.action_count != audit.action_count:
            raise ValueError("closure replay action-count mismatch")
        if enumeration.improving_action_count != audit.improving_action_count:
            raise ValueError("closure replay improving-action-count mismatch")
        if enumeration.unique_support_count != audit.unique_support_count:
            raise ValueError("closure replay unique-support-count mismatch")

        selected = select_disjoint_closures(enumeration.candidates)
        if selected != audit.selected:
            raise ValueError("closure replay selected-candidate mismatch")
        predicted = current.term_count - sum(item.gain for item in selected)
        if predicted != audit.predicted_term_count:
            raise ValueError("closure replay predicted-count mismatch")
        replayed = _apply_closure_batch(current, selected) if selected else current
        if replayed.term_count != audit.after_term_count:
            raise ValueError("closure replay after-count mismatch")
        if replayed.digest != audit.after_digest:
            raise ValueError("closure replay after-digest mismatch")
        current = replayed

    if type(trace) is ClosureResult:
        if current != trace.expression:
            raise ValueError("closure replay final expression mismatch")
        if trace.reached_plateau != bool(rounds and rounds[-1].is_plateau):
            raise ValueError("closure replay plateau flag mismatch")
    return current


__all__ = [
    "CLOSURE_SUPPORT_REJECTION_V1",
    "use_closure_support_rejection_v1",
    "CLOSURE_RECORD_VALIDATION_V1",
    "use_closure_record_validation_v1",
    "MAX_CLOSURE_ACTIONS_PER_SCAN",
    "MAX_CLOSURE_ACTIONS_PER_TRACE",
    "MAX_EXACT_SEARCH_RETAINED_STATES",
    "MAX_EXACT_SEARCH_MATERIALIZED_STATES",
    "ExactSearchWorkBudgetExceeded",
    "ExactSearchWorkMeter",
    "ClosureCandidate",
    "ClosureEnumerationAudit",
    "ClosureRoundAudit",
    "ClosureResult",
    "enumerate_closures",
    "select_disjoint_closures",
    "reduce_closure_round",
    "reduce_until_plateau",
    "replay_closure",
]
