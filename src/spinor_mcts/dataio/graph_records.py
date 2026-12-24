"""Canonical record decoding reused from the packaged graph training adapter."""
from fractions import Fraction
import hashlib
import json
from typing import Any, Mapping, Sequence
from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import (CANONICALIZATION_VERSION, IR_VERSION, DotProduct, Epsilon4, ImaginaryUnit, KinematicContext, LaurentMonomial, MomentumSquare, SparseExpression, SpinorChain, SpinorTrace, atom_record)
from spinor_mcts.rewrite.identities import ActionRef
from spinor_mcts.rewrite.linear_pair import LINEAR_PAIR_ACTION_VERSION, RULE_MOMENTUM_LINEAR_PAIR, LinearPairActionRef

def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _exact_int(value: object, where: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{where} must be an exact integer")
    return value


def _hex_digest(value: object, where: str) -> bytes:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{where} must be a 64-character lowercase SHA256")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError(f"{where} is not canonical lowercase hex")
    return result


def atom_from_record(record: Sequence[Any]):
    if type(record) is not list or not record:
        raise TypeError("atom record must be a nonempty JSON list")
    tag = record[0]
    if tag == "bracket" and len(record) == 4:
        atom = Bracket(record[1], _exact_int(record[2], "bracket i"),
                       _exact_int(record[3], "bracket j"))
    elif tag == "momentum_square" and len(record) >= 2:
        atom = MomentumSquare(tuple(record[1:]))
    elif tag == "dot" and len(record) == 3:
        atom = DotProduct(tuple(record[1]), tuple(record[2]))
    elif tag == "chain" and len(record) == 5:
        atom = SpinorChain(record[1], record[2],
                           tuple(tuple(x) for x in record[3]), record[4])
    elif tag == "trace" and len(record) >= 3:
        atom = SpinorTrace(record[1], tuple(record[2:]))
    elif tag == "epsilon4" and len(record) == 5:
        atom = Epsilon4(tuple(record[1:]))
    elif tag == "imaginary_unit" and len(record) == 1:
        atom = ImaginaryUnit()
    else:
        raise ValueError(f"unsupported atom record {record!r}")
    if _json_bytes(atom_record(atom)) != _json_bytes(record):
        raise ValueError("atom conversion changes canonical record")
    return atom


def expression_from_record(record: Mapping[str, Any]) -> SparseExpression:
    """Decode canonical native Laurent JSON and require byte-identical legacy IR."""
    if type(record) is not dict or set(record) != {
        "ir", "canonicalization", "context", "terms"
    }:
        raise ValueError("expected canonical native sparse-expression record")
    if record["ir"] != IR_VERSION or record["canonicalization"] != CANONICALIZATION_VERSION:
        raise ValueError("native and historical IR versions differ")
    context_record = record["context"]
    if type(context_record) is not list or len(context_record) != 6:
        raise ValueError("context must contain six canonical fields")
    context = KinematicContext(*context_record)
    if type(record["terms"]) is not list:
        raise TypeError("terms must be a JSON list")
    terms = []
    for index, term in enumerate(record["terms"]):
        if type(term) is not list or len(term) != 3 or type(term[2]) is not list:
            raise ValueError(f"invalid term record at {index}")
        numerator = _exact_int(term[0], "numerator")
        denominator = _exact_int(term[1], "denominator")
        if denominator <= 0:
            raise ValueError("canonical rational denominator must be positive")
        powers = []
        for pair in term[2]:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("invalid atom/exponent record")
            powers.append((atom_from_record(pair[0]), _exact_int(pair[1], "exponent")))
        converted = LaurentMonomial(Fraction(numerator, denominator), tuple(powers))
        if _json_bytes(converted.record) != _json_bytes(term):
            raise ValueError(f"term {index} changes under historical canonicalization")
        # Native stable term ids are SHA256 over compact canonical powers JSON.
        expected_id = hashlib.sha256(json.dumps(term[2], separators=(",", ":")).encode("ascii")).digest()
        if converted.term_id != expected_id:
            raise ValueError(f"term {index} stable site id changed")
        terms.append(converted)
    expression = SparseExpression(terms, context=context)
    if expression.canonical_bytes != _json_bytes(record):
        raise ValueError("state conversion changes canonical bytes/order/normalization")
    return expression


def action_from_record(record: Sequence[Any]) -> ActionRef | LinearPairActionRef:
    """Decode one action without enumeration, sorting, deduplication or truncation."""
    if type(record) is not list:
        raise TypeError("candidate record must be a JSON list")
    if len(record) == 5:
        action = ActionRef(record[0], atom_from_record(record[1]), tuple(record[2]),
                           None if record[3] is None else _hex_digest(record[3], "term_id"),
                           record[4])
    elif len(record) == 7 and record[:2] == [LINEAR_PAIR_ACTION_VERSION, RULE_MOMENTUM_LINEAR_PAIR]:
        action = LinearPairActionRef(atom_from_record(record[2]), atom_from_record(record[3]),
                                     record[4], _hex_digest(record[5], "term_id"), record[6])
    else:
        raise ValueError(f"unsupported action record {record!r}")
    if _json_bytes(action.record) != _json_bytes(record):
        raise ValueError("action conversion changes semantics or canonical record")
    expected = hashlib.sha256(json.dumps(record, separators=(",", ":")).encode("ascii")).digest()
    if action.fingerprint != expected:
        raise ValueError("action fingerprint changed across the compatibility bridge")
    return action


