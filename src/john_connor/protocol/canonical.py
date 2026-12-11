"""RFC 8785-style canonical JSON for identity-bearing protocol payloads.

The canonical form is the byte string that a JCLP digest and an Ed25519 signature cover, so it must
be reproducible across processes, hosts and runtimes. The rules implemented here are deliberately
narrower than general JSON:

* object keys are sorted by **UTF-16 code units**, as RFC 8785 requires (not by Python code
  points, which order astral characters differently from the BMP range above ``U+DFFF``);
* no insignificant whitespace is emitted and the encoding is UTF-8 with ``ensure_ascii=False``,
  while control characters, quotes and backslashes use the short JSON escapes;
* floating point values are **rejected by default**. A binary float has no single portable textual
  form, so an identity payload that cannot be reproduced byte-for-byte elsewhere is not an identity
  payload. Statistics that must travel in an envelope are quantized with :func:`quantize_float`;
* ``NaN`` and ``Infinity`` are rejected even when ``allow_floats=True``; JSON has no representation
  for them and accepting one would make two digests collide on invalid input;
* integers must lie in the IEEE-754 exactly representable range ``[-2**53 + 1, 2**53 - 1]``.
  Outside it a JavaScript consumer would silently round the value and compute a different digest;
* nesting depth and node count are bounded so a hostile payload cannot exhaust the interpreter
  stack or memory inside the canonicalizer.

``allow_floats=True`` exists only for non-identity diagnostics. When enabled, a finite float is
rendered with Python's shortest round-trip representation (normalized exponent form); the float ban
remains the rule for every field that participates in a digest or a signature.

Every rejection is a typed :class:`~john_connor.core.errors.ValidationFailure` carrying the JSON
path of the offending value, never a bare ``TypeError`` or ``RecursionError``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from typing import Final

from john_connor.core.errors import ValidationFailure

__all__ = [
    "MAX_CANONICAL_DEPTH",
    "MAX_CANONICAL_NODES",
    "MAX_QUANTIZE_DECIMALS",
    "MAX_SAFE_INTEGER",
    "MIN_SAFE_INTEGER",
    "canonical_digest",
    "canonical_json_bytes",
    "quantize_float",
    "verify_canonical_digest",
]

#: Maximum container nesting accepted by :func:`canonical_json_bytes`.
MAX_CANONICAL_DEPTH: Final[int] = 64

#: Maximum number of scalar and container values accepted in one canonical payload.
MAX_CANONICAL_NODES: Final[int] = 1_000_000

#: Largest integer exactly representable as an IEEE-754 double (``2**53 - 1``).
MAX_SAFE_INTEGER: Final[int] = (1 << 53) - 1

#: Smallest integer exactly representable as an IEEE-754 double (``-2**53 + 1``).
MIN_SAFE_INTEGER: Final[int] = -(1 << 53) + 1

#: Maximum number of decimal places :func:`quantize_float` may render.
MAX_QUANTIZE_DECIMALS: Final[int] = 12

_SHA256_HEX_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-fA-F]{64}")


class _NodeBudget:
    """Count visited values and reject a payload that exceeds the documented bounds."""

    __slots__ = ("_count",)

    def __init__(self) -> None:
        self._count = 0

    def consume(self, path: str, depth: int) -> None:
        if depth > MAX_CANONICAL_DEPTH:
            raise ValidationFailure(
                "canonical JSON nesting exceeds the permitted depth",
                {
                    "path": path,
                    "depth": depth,
                    "max_depth": MAX_CANONICAL_DEPTH,
                },
            )
        self._count += 1
        if self._count > MAX_CANONICAL_NODES:
            raise ValidationFailure(
                "canonical JSON exceeds the permitted number of values",
                {
                    "path": path,
                    "nodes": self._count,
                    "max_nodes": MAX_CANONICAL_NODES,
                },
            )


def canonical_json_bytes(value: object, *, allow_floats: bool = False) -> bytes:
    """Encode ``value`` as canonical UTF-8 JSON.

    Args:
        value: A JSON-compatible value composed of ``dict``/``list``/``tuple``/``str``/``int``/
            ``bool``/``None``. A ``Mapping`` is accepted and always emitted as an object.
        allow_floats: When ``False`` (the default) any ``float`` is rejected. When ``True`` a finite
            float is serialized; ``NaN`` and infinities are still rejected.

    Returns:
        The canonical UTF-8 byte string.

    Raises:
        ValidationFailure: When the value contains an unsupported type, a non-string object key,
            a lone surrogate, a float while ``allow_floats`` is false, a non-finite float, an
            out-of-range integer, or exceeds the depth/node budget.
    """
    if not isinstance(allow_floats, bool):
        raise ValidationFailure(
            "allow_floats must be a boolean",
            {"field": "allow_floats", "value_type": type(allow_floats).__name__},
        )
    budget = _NodeBudget()
    encoded = _encode_value(
        value,
        path="$",
        depth=0,
        allow_floats=allow_floats,
        budget=budget,
    )
    try:
        return encoded.encode("utf-8")
    except UnicodeEncodeError as exc:  # pragma: no cover - guarded per string below
        raise ValidationFailure(
            "canonical JSON contains a string that is not encodable as UTF-8",
            {"path": "$"},
        ) from exc


def canonical_digest(value: object) -> str:
    """Return the lowercase SHA-256 hex digest of the canonical bytes of ``value``."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def verify_canonical_digest(value: object, expected: str) -> bool:
    """Constant-time check that the canonical bytes of ``value`` hash to ``expected``.

    A malformed expectation (not exactly 64 hexadecimal characters) is a failed verification, not
    an exception: a verifier can never be tricked into accepting a non-digest.

    Raises:
        ValidationFailure: When ``value`` itself cannot be canonicalized.
    """
    if not isinstance(expected, str) or _SHA256_HEX_PATTERN.fullmatch(expected) is None:
        return False
    return hmac.compare_digest(canonical_digest(value), expected.lower())


def quantize_float(value: float, decimals: int = 6) -> str:
    """Return a fixed-point decimal string for a statistic that must travel in an envelope.

    Floats are forbidden in canonical identity payloads, so a statistic is quantized before it is
    placed in a signed document. The rendering is deterministic: Python's correctly rounded
    fixed-point formatting (round-half-to-even on the exact binary value) with exactly
    ``decimals`` fractional digits. Negative zero is normalized to ``"0.000000"``.

    Args:
        value: A finite ``int`` or ``float`` statistic.
        decimals: Number of fractional digits, ``0 <= decimals <= 12`` (default ``6``).

    Returns:
        The quantized value as a string, e.g. ``"0.123457"``.

    Raises:
        ValidationFailure: When ``value`` is not a finite real number or ``decimals`` is out of
            range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            "quantize_float requires an int or float statistic",
            {"field": "value", "value_type": type(value).__name__},
        )
    if isinstance(decimals, bool) or not isinstance(decimals, int):
        raise ValidationFailure(
            "quantize_float decimals must be an integer",
            {"field": "decimals", "value_type": type(decimals).__name__},
        )
    if decimals < 0 or decimals > MAX_QUANTIZE_DECIMALS:
        raise ValidationFailure(
            f"quantize_float decimals must lie in [0, {MAX_QUANTIZE_DECIMALS}]",
            {"field": "decimals", "decimals": decimals},
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValidationFailure(
            "quantize_float rejects NaN and infinity",
            {"field": "value"},
        )
    rendered = format(numeric, f".{decimals}f")
    if rendered.startswith("-") and set(rendered[1:]) <= {"0", "."}:
        return rendered[1:]
    return rendered


def _encode_value(
    value: object,
    *,
    path: str,
    depth: int,
    allow_floats: bool,
    budget: _NodeBudget,
) -> str:
    """Return the canonical JSON text of one value (recursive worker)."""
    budget.consume(path, depth)
    if value is None:
        result = "null"
    elif value is True:
        result = "true"
    elif value is False:
        result = "false"
    elif isinstance(value, str):
        result = _encode_string(value, path=path)
    elif isinstance(value, int):
        result = _encode_integer(value, path=path)
    elif isinstance(value, float):
        result = _encode_float(value, path=path, allow_floats=allow_floats)
    elif isinstance(value, Mapping):
        result = _encode_mapping(
            value,
            path=path,
            depth=depth,
            allow_floats=allow_floats,
            budget=budget,
        )
    elif isinstance(value, (list, tuple)):
        items = [
            _encode_value(
                item,
                path=f"{path}[{index}]",
                depth=depth + 1,
                allow_floats=allow_floats,
                budget=budget,
            )
            for index, item in enumerate(value)
        ]
        result = "[" + ",".join(items) + "]"
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            "bytes are forbidden in canonical JSON; use a hex string or a digest",
            {"path": path, "value_type": type(value).__name__},
        )
    else:
        raise ValidationFailure(
            "unsupported value type in canonical payload",
            {"path": path, "value_type": type(value).__name__},
        )
    return result


def _encode_mapping(
    value: Mapping[object, object],
    *,
    path: str,
    depth: int,
    allow_floats: bool,
    budget: _NodeBudget,
) -> str:
    """Return the canonical object text with keys ordered by UTF-16 code units."""
    entries: list[tuple[str, object]] = []
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValidationFailure(
                "canonical JSON object keys must be strings",
                {"path": path, "key_type": type(key).__name__},
            )
        _require_utf8_string(key, path=path, field="key")
        entries.append((key, item))
    entries.sort(key=lambda pair: pair[0].encode("utf-16-be"))
    members: list[str] = []
    for key, item in entries:
        encoded_key = _encode_string(key, path=path)
        encoded_value = _encode_value(
            item,
            path=f"{path}.{key}",
            depth=depth + 1,
            allow_floats=allow_floats,
            budget=budget,
        )
        members.append(f"{encoded_key}:{encoded_value}")
    return "{" + ",".join(members) + "}"


def _encode_integer(value: int, *, path: str) -> str:
    """Return the decimal text of an integer that fits an IEEE-754 double exactly."""
    if value < MIN_SAFE_INTEGER or value > MAX_SAFE_INTEGER:
        raise ValidationFailure(
            "integers outside the IEEE-754 exact range are forbidden in canonical JSON",
            {
                "path": path,
                "value_type": "int",
                "min": MIN_SAFE_INTEGER,
                "max": MAX_SAFE_INTEGER,
            },
        )
    return str(value)


def _encode_float(value: float, *, path: str, allow_floats: bool) -> str:
    """Return a finite float's text, or reject it under the identity float ban."""
    if not math.isfinite(value):
        raise ValidationFailure(
            "NaN and infinity have no canonical JSON representation",
            {"path": path, "value_type": "float"},
        )
    if not allow_floats:
        raise ValidationFailure(
            "floating point values are forbidden in canonical identity payloads",
            {"path": path, "value_type": "float"},
        )
    if value == 0.0:
        return "0"
    text = repr(value)
    if "e" in text:
        mantissa, _, exponent = text.partition("e")
        exponent_value = int(exponent)
        text = f"{mantissa}e{'+' if exponent_value >= 0 else '-'}{abs(exponent_value)}"
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _encode_string(value: str, *, path: str) -> str:
    """Return a JSON string literal with RFC 8785-style escaping."""
    _require_utf8_string(value, path=path, field="value")
    return json.dumps(value, ensure_ascii=False)


def _require_utf8_string(value: str, *, path: str, field: str) -> None:
    """Reject a string containing lone surrogates, which UTF-8 cannot encode.

    Raises:
        ValidationFailure: When the string cannot be encoded as UTF-8.
    """
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationFailure(
            "canonical JSON strings must be valid Unicode scalar sequences",
            {"path": path, "field": field},
        ) from exc
