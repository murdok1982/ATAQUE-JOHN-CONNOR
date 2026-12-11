"""Unit tests for ``JCByteTokenizer`` v1 (JC-030, SPEC A.2, protocol limitation 3).

The tokenizer is the experimental instrument that stands in for the subjects' missing vocabulary.
These tests pin the contract that makes it defensible at all: byte identity over ``0..255``,
lossless round trips for arbitrary Unicode, no special tokens, strict validation of both
directions, and a deterministic result for repeated calls and fresh instances.
"""

from __future__ import annotations

import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.instrumentation.tokenizer import (
    BYTE_VOCAB_SIZE,
    JCByteTokenizer,
)

pytestmark = pytest.mark.unit

TOKENIZER = JCByteTokenizer()

ROUND_TRIP_TEXTS = [
    "",
    "plain ascii",
    "line\nbreak\ttab",
    "ñandú, ácido, 日本語",
    "🧬🔬🧪",
    "\x00",
    "a\x00b\x00c",
    "mixed: ascii + ñ + 🧬 + \x1f",
]


def test_vocabulary_is_the_byte_identity_and_has_no_special_tokens() -> None:
    assert BYTE_VOCAB_SIZE == 256
    assert TOKENIZER.vocab_size == 256
    assert len(TOKENIZER) == 256
    assert TOKENIZER.bos_token_id is None
    assert TOKENIZER.eos_token_id is None
    assert TOKENIZER.pad_token_id is None
    assert TOKENIZER.special_tokens == ()
    assert TOKENIZER.version == "v1"


def test_ascii_bytes_map_to_identical_ids_both_directions() -> None:
    for value in range(128):
        assert TOKENIZER.encode(chr(value)) == [value]
        assert TOKENIZER.decode([value]) == chr(value)


@pytest.mark.parametrize("text", ROUND_TRIP_TEXTS)
def test_encode_is_the_utf8_byte_sequence(text: str) -> None:
    assert TOKENIZER.encode(text) == list(text.encode("utf-8"))


@pytest.mark.parametrize("text", ROUND_TRIP_TEXTS)
def test_round_trip_is_lossless(text: str) -> None:
    assert TOKENIZER.decode(TOKENIZER.encode(text)) == text


def test_multibyte_code_points_expand_to_one_id_per_byte() -> None:
    assert TOKENIZER.encode("é") == [0xC3, 0xA9]
    assert TOKENIZER.encode("🧬") == [0xF0, 0x9F, 0xA7, 0xAC]
    assert len(TOKENIZER.encode("🧬")) == 4


def test_nul_byte_is_an_ordinary_token() -> None:
    assert TOKENIZER.encode("\x00") == [0]
    assert TOKENIZER.decode([0]) == "\x00"


def test_encode_returns_plain_python_ints() -> None:
    encoded = TOKENIZER.encode("abc")
    assert encoded == [97, 98, 99]
    assert all(type(token) is int for token in encoded)


def test_empty_inputs_decode_and_encode_to_empty() -> None:
    assert TOKENIZER.encode("") == []
    assert TOKENIZER.decode([]) == ""
    assert TOKENIZER.encode_batch([]) == []
    assert TOKENIZER.decode_batch([]) == []


def test_decode_rejects_an_invalid_utf8_lead_byte() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode([0xFF])

    assert excinfo.value.code == "jc.validation.failed"
    assert excinfo.value.details["field"] == "ids"
    assert excinfo.value.details["offset"] == 0
    assert excinfo.value.details["byte_length"] == 1


def test_decode_rejects_a_truncated_multibyte_sequence() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode([0x61, 0xC3])

    assert excinfo.value.details["offset"] == 1


def test_decode_rejects_the_whole_byte_range_as_invalid_utf8() -> None:
    # 0x80..0xBF are continuation bytes with no lead byte: not a valid UTF-8 string.
    with pytest.raises(ValidationFailure):
        TOKENIZER.decode(list(range(256)))


def test_decode_replace_policy_substitutes_the_replacement_character() -> None:
    assert TOKENIZER.decode([0xFF], errors="replace") == "\ufffd"
    assert TOKENIZER.decode([0x61, 0xFF, 0x62], errors="replace") == "a\ufffdb"


def test_decode_rejects_an_unknown_error_policy() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode([0x61], errors="ignore")  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "errors"


@pytest.mark.parametrize("token_id", [256, 1000, -1, -255])
def test_decode_rejects_ids_outside_the_byte_vocabulary(token_id: int) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode([token_id])

    assert excinfo.value.details["token_id"] == token_id
    assert excinfo.value.details["vocab_size"] == 256


@pytest.mark.parametrize(
    "ids",
    [
        [1.5],
        ["1"],
        [True],
        [None],
        [0x61, 0x100],
    ],
)
def test_decode_rejects_non_integer_or_out_of_range_elements(ids: list[object]) -> None:
    with pytest.raises(ValidationFailure):
        TOKENIZER.decode(ids)  # type: ignore[arg-type]


@pytest.mark.parametrize("ids", ["abc", b"abc", bytearray(b"abc"), 7, None])
def test_decode_rejects_non_sequence_input(ids: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode(ids)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "ids"


@pytest.mark.parametrize("text", [123, b"abc", None, ["a"], 1.5])
def test_encode_rejects_non_str_input(text: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode(text)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "text"


def test_encode_rejects_a_lone_surrogate() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode("\ud800")

    assert excinfo.value.details["field"] == "text"
    assert excinfo.value.details["position"] == 0


def test_max_bytes_is_enforced_before_encoding() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode("abcdef", max_bytes=3)

    assert excinfo.value.details["field"] == "text"
    assert excinfo.value.details["max_bytes"] == 3
    assert excinfo.value.details["characters"] == 6


def test_max_bytes_is_enforced_on_the_exact_byte_length() -> None:
    # Two characters pass the pre-encode check but need four UTF-8 bytes.
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode("éé", max_bytes=3)

    assert excinfo.value.details["byte_length"] == 4
    assert excinfo.value.details["max_bytes"] == 3


def test_max_bytes_boundary_is_inclusive() -> None:
    assert TOKENIZER.encode("éé", max_bytes=4) == [0xC3, 0xA9, 0xC3, 0xA9]
    assert TOKENIZER.encode("abc", max_bytes=3) == [97, 98, 99]
    assert TOKENIZER.encode("", max_bytes=0) == []


def test_max_bytes_zero_rejects_any_content() -> None:
    with pytest.raises(ValidationFailure):
        TOKENIZER.encode("a", max_bytes=0)


@pytest.mark.parametrize("max_bytes", [-1, True, 1.5, "4"])
def test_max_bytes_must_be_a_non_negative_integer(max_bytes: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode("abc", max_bytes=max_bytes)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "max_bytes"


def test_encode_batch_matches_individual_calls() -> None:
    texts = ["", "abc", "é", "🧬", "\x00"]
    assert TOKENIZER.encode_batch(texts) == [TOKENIZER.encode(text) for text in texts]


def test_encode_batch_applies_the_byte_cap_to_every_item() -> None:
    with pytest.raises(ValidationFailure):
        TOKENIZER.encode_batch(["ok", "toolong"], max_bytes=3)


def test_encode_batch_rejects_non_str_items_with_the_index() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode_batch(["ok", 7])  # type: ignore[list-item]

    assert excinfo.value.details["field"] == "texts"
    assert excinfo.value.details["index"] == 1


@pytest.mark.parametrize("texts", ["abc", b"abc", 7, None])
def test_encode_batch_rejects_a_non_sequence(texts: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.encode_batch(texts)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "texts"


def test_decode_batch_round_trips_and_preserves_order() -> None:
    texts = ["first", "", "ñ", "🧬"]
    encoded = TOKENIZER.encode_batch(texts)
    assert TOKENIZER.decode_batch(encoded) == texts


def test_decode_batch_names_the_offending_row() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode_batch([[0x61], [0x100]])

    assert excinfo.value.details["field"] == "batch[1]"


def test_decode_batch_rejects_a_row_that_is_not_a_sequence() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode_batch([7])  # type: ignore[list-item]

    assert excinfo.value.details["field"] == "batch[0]"


@pytest.mark.parametrize("batch", ["abc", b"abc", 7, None])
def test_decode_batch_rejects_a_non_sequence(batch: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        TOKENIZER.decode_batch(batch)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "batch"


def test_encoding_is_deterministic_across_calls_and_instances() -> None:
    text = "deterministic: ñ 🧬 \x00"
    first = TOKENIZER.encode(text)
    second = TOKENIZER.encode(text)
    fresh = JCByteTokenizer().encode(text)

    assert first == second == fresh == list(text.encode("utf-8"))


def test_decode_accepts_a_tuple_of_ids() -> None:
    assert TOKENIZER.decode((0x61, 0x62)) == "ab"
