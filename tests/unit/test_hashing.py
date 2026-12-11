"""Unit tests for deterministic hashing and canonical JSON encoding."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from john_connor.core.errors import NotFoundError, ValidationFailure
from john_connor.core.hashing import (
    canonical_digest,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    sha256_stream,
    sha256_text,
    verify_digest,
)

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
PAYLOAD = b"john connor" * 1000


@pytest.mark.unit
def test_sha256_known_vectors() -> None:
    assert sha256_bytes(b"") == EMPTY_SHA256
    assert sha256_bytes(b"abc") == ABC_SHA256


@pytest.mark.unit
def test_sha256_text_matches_utf8_bytes() -> None:
    assert sha256_text("abc") == ABC_SHA256
    assert sha256_text("ñandú") == sha256_bytes("ñandú".encode())


@pytest.mark.unit
def test_sha256_stream_matches_bytes_hash() -> None:
    assert sha256_stream(io.BytesIO(PAYLOAD)) == sha256_bytes(PAYLOAD)
    assert sha256_stream(io.BytesIO(PAYLOAD), chunk_size=7) == sha256_bytes(PAYLOAD)
    assert sha256_stream(io.BytesIO(b"")) == EMPTY_SHA256


@pytest.mark.unit
def test_sha256_file_matches_bytes_hash(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(PAYLOAD)

    assert sha256_file(path) == sha256_bytes(PAYLOAD)
    assert sha256_file(path, chunk_size=1) == sha256_bytes(PAYLOAD)


@pytest.mark.unit
def test_sha256_file_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match="not found"):
        sha256_file(tmp_path / "missing.bin")


@pytest.mark.unit
def test_sha256_file_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ValidationFailure, match="directory"):
        sha256_file(tmp_path)


@pytest.mark.unit
def test_sha256_file_rejects_invalid_chunk_size(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(PAYLOAD)
    with pytest.raises(ValidationFailure, match="chunk_size"):
        sha256_file(path, chunk_size=0)
    with pytest.raises(ValidationFailure, match="chunk_size"):
        sha256_stream(io.BytesIO(PAYLOAD), chunk_size=0)


@pytest.mark.unit
def test_canonical_json_is_key_order_invariant() -> None:
    first = {"b": 2, "a": [1, {"z": None, "y": True}], "c": "ñandú"}
    second = {"c": "ñandú", "a": [1, {"y": True, "z": None}], "b": 2}

    expected = '{"a":[1,{"y":true,"z":null}],"b":2,"c":"ñandú"}'.encode()
    assert canonical_json_bytes(first) == expected
    assert canonical_json_bytes(first) == canonical_json_bytes(second)


@pytest.mark.unit
def test_canonical_json_uses_compact_separators_and_utf8() -> None:
    encoded = canonical_json_bytes({"name": "MuRDoK", "tags": ["a", "b"]})

    assert encoded == b'{"name":"MuRDoK","tags":["a","b"]}'
    assert b" " not in encoded


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        1.5,
        {"score": 0.25},
        {"nested": {"weights": [0.1, 0.2]}},
        [True, {"value": float("inf")}],
    ],
)
def test_canonical_json_rejects_floats_anywhere(value: object) -> None:
    with pytest.raises(ValidationFailure, match="floating point"):
        canonical_json_bytes(value)


@pytest.mark.unit
def test_canonical_json_rejects_non_string_keys() -> None:
    with pytest.raises(ValidationFailure, match="keys must be strings"):
        canonical_json_bytes({1: "value"})


@pytest.mark.unit
@pytest.mark.parametrize("value", [b"bytes", (1, 2), {1, 2}, object()])
def test_canonical_json_rejects_unsupported_types(value: object) -> None:
    with pytest.raises(ValidationFailure, match="unsupported"):
        canonical_json_bytes(value)


@pytest.mark.unit
def test_canonical_json_supports_every_declared_primitive() -> None:
    encoded = canonical_json_bytes(
        {"none": None, "true": True, "false": False, "int": 42, "text": "x", "list": []}
    )
    assert encoded == b'{"false":false,"int":42,"list":[],"none":null,"text":"x","true":true}'


@pytest.mark.unit
def test_canonical_digest_is_sha256_of_canonical_bytes() -> None:
    value = {"b": [1, 2], "a": {"nested": "ñ"}}

    assert canonical_digest(value) == sha256_bytes(canonical_json_bytes(value))
    assert canonical_digest({"a": {"nested": "ñ"}, "b": [1, 2]}) == canonical_digest(value)
    assert len(canonical_digest(value)) == 64


@pytest.mark.unit
def test_verify_digest_accepts_matching_and_uppercase_digest() -> None:
    value = {"b": 1, "a": 2}
    digest = canonical_digest(value)

    assert verify_digest(value, digest) is True
    assert verify_digest(value, digest.upper()) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "expected",
    [
        "0" * 64,
        "",
        "not-a-digest",
        "g" * 64,
        "ab" * 31,
    ],
)
def test_verify_digest_rejects_wrong_or_malformed_expectations(expected: str) -> None:
    value = {"a": 1}
    assert verify_digest(value, expected) is False


@pytest.mark.unit
def test_verify_digest_detects_value_change() -> None:
    digest = canonical_digest({"a": 1})
    assert verify_digest({"a": 2}, digest) is False
