"""Strict and resource-bounded canonical JSON.

The exact-data default rejects every floating-point token.  Callers storing
observational metrics may explicitly opt into finite floats; NaN and infinity
remain forbidden.  ``require_canonical=True`` additionally requires the input
bytes to equal :func:`canonical_json_bytes` byte for byte, catching whitespace,
key-order, escaping, and numeric-spelling drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, NoReturn

from ..errors import StrictJSONError


DEFAULT_MAX_DOCUMENT_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_INTEGER_BITS = 4096
DEFAULT_MAX_DEPTH = 128
DEFAULT_MAX_NODES = 2_000_000
DEFAULT_MAX_STRING_BYTES = 8 * 1024 * 1024


def _fail(message: str) -> NoReturn:
    raise StrictJSONError(message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _parse_integer(token: str, *, max_integer_bits: int) -> int:
    if token == "-0":
        _fail("negative zero is not a canonical JSON integer")
    value = int(token, 10)
    if value.bit_length() > max_integer_bits:
        _fail(f"JSON integer exceeds the {max_integer_bits}-bit safety limit")
    return value


def _reject_float(token: str) -> NoReturn:
    _fail(f"floating-point JSON number is forbidden at this boundary: {token!r}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _fail(f"non-finite JSON number is forbidden: {token!r}")
    return value


def _reject_constant(token: str) -> NoReturn:
    _fail(f"non-standard or non-finite JSON constant is forbidden: {token!r}")


def _validate_string(value: str, *, max_string_bytes: int, where: str) -> None:
    # Strict UTF-8 rejects every surrogate code point, including surrogate
    # pairs stored as two Python characters. Reuse the required byte-length
    # encoding instead of scanning every character again in Python.
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        _fail(f"{where} contains an unpaired Unicode surrogate")
    if len(encoded) > max_string_bytes:
        _fail(f"{where} exceeds the {max_string_bytes}-byte string limit")


def _validate_json_value(
    value: Any,
    *,
    allow_floats: bool,
    max_integer_bits: int,
    max_depth: int,
    max_nodes: int,
    max_string_bytes: int,
) -> None:
    remaining_nodes = max_nodes
    stack: list[tuple[Any, int, str]] = [(value, 0, "$")]
    while stack:
        current, depth, where = stack.pop()
        remaining_nodes -= 1
        if remaining_nodes < 0:
            _fail(f"JSON value exceeds the {max_nodes}-node safety limit")
        if depth > max_depth:
            _fail(f"JSON value exceeds the {max_depth}-level nesting limit")

        if current is None or type(current) is bool:
            continue
        if type(current) is int:
            if current.bit_length() > max_integer_bits:
                _fail(
                    f"{where} integer exceeds the {max_integer_bits}-bit safety limit"
                )
            continue
        if type(current) is float:
            if not allow_floats:
                _fail(f"{where} contains a forbidden floating-point value")
            if not math.isfinite(current):
                _fail(f"{where} contains a non-finite floating-point value")
            continue
        if type(current) is str:
            _validate_string(
                current,
                max_string_bytes=max_string_bytes,
                where=where,
            )
            continue
        if type(current) is list:
            for index in range(len(current) - 1, -1, -1):
                stack.append((current[index], depth + 1, f"{where}[{index}]"))
            continue
        if type(current) is dict:
            items = list(current.items())
            for key, item in reversed(items):
                if type(key) is not str:
                    _fail(f"{where} contains a non-string object key")
                _validate_string(
                    key,
                    max_string_bytes=max_string_bytes,
                    where=f"{where} object key",
                )
                stack.append((item, depth + 1, f"{where}.{key}"))
            continue
        _fail(f"{where} has unsupported JSON type {type(current).__name__!r}")


def canonical_json_bytes(
    value: Any,
    *,
    allow_floats: bool = False,
    max_integer_bits: int = DEFAULT_MAX_INTEGER_BITS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_string_bytes: int = DEFAULT_MAX_STRING_BYTES,
) -> bytes:
    """Return the single project-canonical representation of one JSON value."""

    _validate_json_value(
        value,
        allow_floats=allow_floats,
        max_integer_bits=max_integer_bits,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_string_bytes=max_string_bytes,
    )
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise StrictJSONError("value cannot be canonically JSON encoded") from error


def loads_json(
    raw: bytes | bytearray | memoryview | str,
    *,
    where: str = "JSON document",
    require_canonical: bool = False,
    allow_floats: bool = False,
    max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
    max_integer_bits: int = DEFAULT_MAX_INTEGER_BITS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_string_bytes: int = DEFAULT_MAX_STRING_BYTES,
) -> Any:
    """Decode an untrusted JSON document without executable deserialization."""

    if type(raw) is str:
        try:
            raw_bytes = raw.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise StrictJSONError(f"{where} is not valid Unicode") from error
    elif type(raw) in {bytes, bytearray, memoryview}:
        raw_bytes = bytes(raw)
    else:
        raise TypeError("raw JSON must be bytes-like or exact text")
    if len(raw_bytes) > max_bytes:
        _fail(f"{where} exceeds the {max_bytes}-byte safety limit")
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise StrictJSONError(f"{where} is not valid UTF-8") from error

    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=lambda token: _parse_integer(
                token,
                max_integer_bits=max_integer_bits,
            ),
            parse_float=_parse_finite_float if allow_floats else _reject_float,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as error:
        raise StrictJSONError(
            f"invalid JSON in {where} at line {error.lineno}, column {error.colno}"
        ) from error

    _validate_json_value(
        value,
        allow_floats=allow_floats,
        max_integer_bits=max_integer_bits,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_string_bytes=max_string_bytes,
    )
    if require_canonical:
        canonical = canonical_json_bytes(
            value,
            allow_floats=allow_floats,
            max_integer_bits=max_integer_bits,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_string_bytes=max_string_bytes,
        )
        if raw_bytes != canonical:
            _fail(f"{where} is valid JSON but is not project-canonical JSON")
    return value


def load_json(
    path: str | Path,
    **options: Any,
) -> Any:
    """Read one bounded JSON file and pass it through :func:`loads_json`."""

    file_path = Path(path)
    max_bytes = options.get("max_bytes", DEFAULT_MAX_DOCUMENT_BYTES)
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative exact integer")
    with file_path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        _fail(f"{file_path} exceeds the {max_bytes}-byte safety limit")
    return loads_json(raw, where=str(file_path), **options)


def dump_canonical_json(
    value: Any,
    handle: BinaryIO,
    *,
    allow_floats: bool = False,
) -> int:
    """Write canonical bytes to an already-owned binary stream.

    Publication and atomic replacement are intentionally not performed here;
    the artifacts service owns those operations.
    """

    if not hasattr(handle, "write"):
        raise TypeError("handle must be an open binary writer")
    raw = canonical_json_bytes(value, allow_floats=allow_floats)
    written = handle.write(raw)
    if written is None:
        return len(raw)
    if written != len(raw):
        raise OSError(f"short canonical JSON write: {written}/{len(raw)} bytes")
    return written


def iter_jsonl(
    lines: Iterable[bytes | str],
    *,
    where: str = "JSONL stream",
    require_canonical: bool = True,
    allow_floats: bool = False,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> Iterator[Any]:
    """Stream non-empty JSONL records with a hard per-record byte limit."""

    for line_number, raw_line in enumerate(lines, start=1):
        if type(raw_line) is str:
            encoded = raw_line.encode("utf-8", errors="strict")
        elif type(raw_line) is bytes:
            encoded = raw_line
        else:
            raise TypeError("JSONL lines must be exact bytes or text")
        if len(encoded) > max_line_bytes + 1:
            _fail(
                f"{where} line {line_number} exceeds the "
                f"{max_line_bytes}-byte safety limit"
            )
        payload = encoded[:-1] if encoded.endswith(b"\n") else encoded
        if payload.endswith(b"\r"):
            _fail(f"{where} line {line_number} uses non-canonical CRLF")
        if not payload:
            _fail(f"{where} line {line_number} is empty")
        yield loads_json(
            payload,
            where=f"{where} line {line_number}",
            require_canonical=require_canonical,
            allow_floats=allow_floats,
            max_bytes=max_line_bytes,
        )


__all__ = [
    "DEFAULT_MAX_DOCUMENT_BYTES",
    "DEFAULT_MAX_INTEGER_BITS",
    "DEFAULT_MAX_LINE_BYTES",
    "canonical_json_bytes",
    "dump_canonical_json",
    "iter_jsonl",
    "load_json",
    "loads_json",
]
