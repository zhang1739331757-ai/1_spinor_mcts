"""Small exact-type validators shared by versioned DTOs."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Collection, Mapping, NoReturn

from ..errors import SchemaValidationError


def fail(message: str) -> NoReturn:
    raise SchemaValidationError(message)


def exact_object(value: Any, where: str) -> dict[str, Any]:
    if type(value) is not dict:
        fail(f"{where} must be an exact JSON object")
    return value


def exact_fields(
    value: Mapping[str, Any],
    *,
    required: Collection[str],
    optional: Collection[str] = (),
    where: str,
) -> None:
    actual = set(value)
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - actual)
    unknown = sorted(actual - allowed)
    if missing or unknown:
        fail(f"{where} fields differ: missing={missing}, unknown={unknown}")


def exact_text(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str or (not allow_empty and not value):
        qualifier = "exact text" if allow_empty else "non-empty exact text"
        fail(f"{where} must be {qualifier}")
    return value


def identifier(value: Any, where: str) -> str:
    text = exact_text(value, where)
    if any(character.isspace() for character in text):
        fail(f"{where} may not contain whitespace")
    return text


def exact_bool(value: Any, where: str) -> bool:
    if type(value) is not bool:
        fail(f"{where} must be an exact boolean")
    return value


def exact_integer(
    value: Any,
    where: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        fail(f"{where} must be an exact integer")
    if minimum is not None and value < minimum:
        fail(f"{where} must be >= {minimum}")
    if maximum is not None and value > maximum:
        fail(f"{where} must be <= {maximum}")
    return value


def sha256_hex(value: Any, where: str) -> str:
    text = exact_text(value, where)
    if len(text) != 64 or any(
        character not in "0123456789abcdef" for character in text
    ):
        fail(f"{where} must be one lowercase SHA-256 hex digest")
    return text


def optional_sha256(value: Any, where: str) -> str | None:
    return None if value is None else sha256_hex(value, where)


def safe_relative_path(value: Any, where: str) -> str:
    text = exact_text(value, where)
    if "\\" in text:
        fail(f"{where} must use POSIX separators")
    path = PurePosixPath(text)
    if path.is_absolute() or not path.parts:
        fail(f"{where} must be a non-empty relative path")
    if any(part in {"", ".", ".."} for part in path.parts):
        fail(f"{where} contains an unsafe path component")
    canonical = path.as_posix()
    if canonical != text:
        fail(f"{where} is not a canonical relative path")
    return text


def enum_value(enum_type: type, value: Any, where: str) -> Any:
    text = exact_text(value, where)
    try:
        return enum_type(text)
    except ValueError as error:
        allowed = sorted(member.value for member in enum_type)
        raise SchemaValidationError(f"{where} must be one of {allowed}") from error


__all__ = [
    "enum_value",
    "exact_bool",
    "exact_fields",
    "exact_integer",
    "exact_object",
    "exact_text",
    "fail",
    "identifier",
    "optional_sha256",
    "safe_relative_path",
    "sha256_hex",
]
