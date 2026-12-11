"""Unit tests for RFC 8785-style canonical JSON and identity digests (JC-060, AC-21).

The canonical byte string is what every JCLP digest and signature covers, so these tests pin the
properties that make it reproducible: UTF-16 key ordering, compact separators, UTF-8 output,
float rejection (with a JSON path), finite-only floats when explicitly enabled, bounded nesting,
deterministic digests and deterministic statistic quantization.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import sha256_bytes
from john_connor.protocol import canonical as canonical_module
from john_connor.protocol.canonical import (
    MAX_CANONICAL_DEPTH,
    MAX_QUANTIZE_DECIMALS,
    MAX_SAFE_INTEGER,
    canonical_digest,
    canonical_json_bytes,
    quantize_float,
    verify_canonical_digest,
)

pytestmark = pytest.mark.unit


def test_key_order_invariance_and_float_ban() -> None:
    """AC-21: insertion order cannot change the digest; a float is rejected with its path."""
    first = {
        "b": 2,
        "a": [1, {"z": None, "y": True}],
        "c": "ñandú",
    }
    second = {
        "c": "ñandú",
        "a": [1, {"y": True, "z": None}],
        "b": 2,
    }

    expected = '{"a":[1,{"y":true,"z":null}],"b":2,"c":"ñandú"}'.encode()
    assert canonical_json_bytes(first) == expected
    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert canonical_digest(first) == canonical_digest(second)

    with pytest.raises(ValidationFailure, match="floating point") as excinfo:
        canonical_json_bytes({"outer": {"score": 0.25}})
    assert excinfo.value.details["path"] == "$.outer.score"
    assert excinfo.value.details["value_type"] == "float"


def test_rfc8785_style_vectors() -> None:
    assert canonical_json_bytes(None) == b"null"
    assert canonical_json_bytes(True) == b"true"
    assert canonical_json_bytes(False) == b"false"
    assert canonical_json_bytes(0) == b"0"
    assert canonical_json_bytes({"a": 0, "b": -1, "c": MAX_SAFE_INTEGER}) == (
        b'{"a":0,"b":-1,"c":9007199254740991}'
    )
    assert canonical_json_bytes({"€": "€"}) == b'{"\xe2\x82\xac":"\xe2\x82\xac"}'
    assert canonical_json_bytes({"s": '\b\f\n\r\t"\\'}) == b'{"s":"\\b\\f\\n\\r\\t\\"\\\\"}'
    assert canonical_json_bytes([1, 2, (3, 4)]) == b"[1,2,[3,4]]"
    assert canonical_json_bytes({}) == b"{}"
    assert canonical_json_bytes([]) == b"[]"


def test_keys_sort_by_utf16_code_units_not_code_points() -> None:
    # U+10000 encodes as surrogate pair D800 DC00; U+E000 is a single unit E000.
    # UTF-16 order therefore puts U+10000 first, while code-point order would put U+E000 first.
    encoded = canonical_json_bytes({"\ue000": 1, "\U00010000": 2})

    assert encoded.decode("utf-8") == '{"\U00010000":2,"\ue000":1}'
    assert encoded.index("\U00010000".encode()) < encoded.index("\ue000".encode())


def test_float_is_serialized_only_when_explicitly_allowed() -> None:
    payload = {"score": 1.5, "whole": 1.0, "small": 1e-7, "negative_zero": -0.0}

    encoded = canonical_json_bytes(payload, allow_floats=True)

    assert encoded == b'{"negative_zero":0,"score":1.5,"small":1e-7,"whole":1}'


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected_even_when_floats_are_allowed(value: float) -> None:
    with pytest.raises(ValidationFailure, match="NaN and infinity"):
        canonical_json_bytes({"value": value}, allow_floats=True)


@pytest.mark.parametrize(
    "value",
    [
        {1: "value"},
        {True: "value"},
        b"bytes",
        bytearray(b"bytes"),
        {1, 2},
        frozenset({1, 2}),
        object(),
    ],
)
def test_unsupported_types_are_rejected(value: object) -> None:
    with pytest.raises(ValidationFailure):
        canonical_json_bytes(value)


def test_lone_surrogate_is_rejected() -> None:
    with pytest.raises(ValidationFailure, match="valid Unicode"):
        canonical_json_bytes({"value": "\ud800"})


def test_integer_outside_ieee754_range_is_rejected() -> None:
    with pytest.raises(ValidationFailure, match="IEEE-754"):
        canonical_json_bytes(MAX_SAFE_INTEGER + 1)
    with pytest.raises(ValidationFailure, match="IEEE-754"):
        canonical_json_bytes(-MAX_SAFE_INTEGER - 2)


def test_nesting_depth_is_bounded() -> None:
    nested: object = "leaf"
    for _ in range(MAX_CANONICAL_DEPTH + 2):
        nested = [nested]

    with pytest.raises(ValidationFailure, match="nesting") as excinfo:
        canonical_json_bytes(nested)
    assert excinfo.value.details["max_depth"] == MAX_CANONICAL_DEPTH


def test_node_count_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canonical_module, "MAX_CANONICAL_NODES", 3)

    with pytest.raises(ValidationFailure, match="number of values"):
        canonical_json_bytes([1, 2, 3, 4])


def test_allow_floats_flag_must_be_boolean() -> None:
    with pytest.raises(ValidationFailure, match="allow_floats"):
        canonical_json_bytes({"a": 1}, allow_floats="yes")  # type: ignore[arg-type]


def test_digest_is_stable_and_verifiable() -> None:
    payload = {"b": [1, 2, 3], "a": {"nested": True}}
    digest = canonical_digest(payload)

    assert digest == sha256_bytes(canonical_json_bytes(payload))
    assert verify_canonical_digest(payload, digest) is True
    assert verify_canonical_digest(payload, digest.upper()) is True
    assert verify_canonical_digest({"b": [1, 2, 4], "a": {"nested": True}}, digest) is False
    assert verify_canonical_digest(payload, "not-a-digest") is False
    assert verify_canonical_digest(payload, digest[:-1]) is False


def test_mapping_implementations_are_accepted() -> None:
    from types import MappingProxyType

    payload: Mapping[str, Any] = MappingProxyType({"field": "value"})

    assert canonical_json_bytes(payload) == b'{"field":"value"}'


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [
        (0.123456789, 6, "0.123457"),
        (1.0, 6, "1.000000"),
        (-0.0, 6, "0.000000"),
        (2.5, 0, "2"),
        (3.5, 0, "4"),
        (1e-7, 6, "0.000000"),
        (-1.234567, 3, "-1.235"),
        (7, 2, "7.00"),
    ],
)
def test_quantize_float_is_deterministic(value: float, decimals: int, expected: str) -> None:
    assert quantize_float(value, decimals) == expected
    assert quantize_float(value, decimals) == quantize_float(value, decimals)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_quantize_float_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValidationFailure, match="NaN and infinity"):
        quantize_float(value)


def test_quantize_float_bounds_decimals() -> None:
    with pytest.raises(ValidationFailure, match="decimals"):
        quantize_float(1.0, -1)
    with pytest.raises(ValidationFailure, match="decimals"):
        quantize_float(1.0, MAX_QUANTIZE_DECIMALS + 1)
    with pytest.raises(ValidationFailure, match="decimals must be an integer"):
        quantize_float(1.0, "6")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="int or float"):
        quantize_float(True)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="int or float"):
        quantize_float("1.0")  # type: ignore[arg-type]
