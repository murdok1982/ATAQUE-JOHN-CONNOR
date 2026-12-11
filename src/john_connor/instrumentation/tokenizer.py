"""``JCByteTokenizer`` v1: a deterministic identity map over UTF-8 bytes.

What this instrument is
-----------------------
The subject checkpoints ship with ``vocab_size = 256`` and no tokenizer files, so the only
admissible encoding in this programme is a byte encoding: UTF-8 bytes in, integer ids out, with
the identity mapping ``id == byte value`` over ``0..255``. Nothing is learned, nothing is merged,
nothing is normalised: ``decode(encode(text)) == text`` for every string Python can represent.

Experimental limitations (SPEC A.2, RESEARCH_PROTOCOL section 13 limitation 3)
-----------------------------------------------------------------------------
1. **This is not the subjects' tokenizer.** It is our instrument, invented because the artifacts
   have no vocabulary file. Any result produced with it describes our input encoding, not the
   encoding the checkpoints were trained with.
2. **No BPE, no subword units, no merges, no normalisation.** A multi-byte UTF-8 sequence is a
   run of several independent ids. There is no notion of a "word" token anywhere in this module.
3. **No vocabulary alignment with the subjects.** If the checkpoints were trained with a different
   byte-to-id mapping (or with any subword vocabulary at all), every string this tokenizer
   produces is a **byte sequence the subject may never have seen**. Such inputs are
   out-of-distribution by construction, and that is a first-order threat to validity that must be
   repeated next to every downstream number.
4. **No special tokens are invented.** ``bos_token_id``, ``eos_token_id`` and
   ``pad_token_id`` are ``None`` and ``special_tokens`` is empty: there is no BOS, no EOS, no PAD
   and no mask token, because adding one would silently change the input contract of artifacts we
   cannot inspect. Padding, if a caller needs it, is the caller's explicit decision and must be
   recorded with the capture.
5. **Every result is labelled ``EXPERIMENTAL``.** The tokenizer never upgrades a result to a
   stronger epistemic state; reports must carry the label and this limitation text.

The class is stateless, thread-safe and side-effect free: every method is a pure function of its
arguments, which is what makes capture reproducible across processes.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Final, Literal

from john_connor.core.errors import ValidationFailure

__all__ = [
    "BYTE_VOCAB_SIZE",
    "DecodeErrorPolicy",
    "JCByteTokenizer",
]

#: The byte vocabulary is fixed by the subjects' ``vocab_size`` (SPEC section 1.1, A.2).
BYTE_VOCAB_SIZE: Final[int] = 256

#: The only two admissible UTF-8 decode policies. ``strict`` is the default everywhere.
DecodeErrorPolicy = Literal["strict", "replace"]


class JCByteTokenizer:
    """Lossless identity tokenizer over UTF-8 bytes, for the 256-symbol subjects.

    There are no special tokens: a caller cannot accidentally prepend a BOS, append an EOS or
    mask a PAD, because none of those ids exist. The vocabulary is closed over ``0..255``; the
    only way to obtain an id outside that range is to corrupt an id list, which :meth:`decode`
    rejects.

    Example:
        >>> tokenizer = JCByteTokenizer()
        >>> tokenizer.encode("JC")
        [74, 67]
        >>> tokenizer.decode([74, 67])
        'JC'
        >>> len(tokenizer)
        256
    """

    __slots__ = ()

    #: Instrument version, recorded in capture manifests.
    version: Final[str] = "v1"
    #: Number of symbols; identical for every subject checkpoint.
    vocab_size: Final[int] = BYTE_VOCAB_SIZE
    #: Deliberately absent: inventing a BOS would alter the subjects' input contract.
    bos_token_id: Final[int | None] = None
    #: Deliberately absent: inventing an EOS would alter the subjects' input contract.
    eos_token_id: Final[int | None] = None
    #: Deliberately absent: padding is a caller decision recorded with the capture.
    pad_token_id: Final[int | None] = None
    #: Empty by construction; see the module docstring, limitation 4.
    special_tokens: Final[tuple[int, ...]] = ()

    def __len__(self) -> int:
        """Return the vocabulary size, ``256``."""
        return BYTE_VOCAB_SIZE

    def __repr__(self) -> str:
        return f"{type(self).__name__}(version={self.version!r}, vocab_size={self.vocab_size})"

    def encode(self, text: str, *, max_bytes: int | None = None) -> list[int]:
        """Encode ``text`` to its UTF-8 bytes, returned as the identity id list.

        Args:
            text: Any ``str``. Bytes are not accepted: decoding bytes to text is an explicit
                decision the caller must make, and guessing an encoding here would hide errors.
            max_bytes: Optional cap on the UTF-8 length, checked against the character count
                before the string is encoded and against the exact byte count before ids are
                produced.

        Returns:
            One integer per UTF-8 byte, each in ``0..255``.

        Raises:
            ValidationFailure: When ``text`` is not a ``str``, contains a code point that UTF-8
                cannot represent (a lone surrogate), or exceeds ``max_bytes``.
        """
        if not isinstance(text, str):
            raise ValidationFailure(
                "text must be a str",
                {"field": "text", "value_type": type(text).__name__},
            )
        cap = _require_max_bytes(max_bytes)
        if cap is not None and len(text) > cap:
            # Every character is at least one byte, so the exact cap is already exceeded here.
            raise ValidationFailure(
                "text exceeds the max_bytes budget before encoding",
                {"field": "text", "characters": len(text), "max_bytes": cap},
            )
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValidationFailure(
                "text contains code points that UTF-8 cannot represent",
                {"field": "text", "position": exc.start, "reason": exc.reason},
            ) from exc
        if cap is not None and len(data) > cap:
            raise ValidationFailure(
                "UTF-8 encoding exceeds the max_bytes budget",
                {"field": "text", "byte_length": len(data), "max_bytes": cap},
            )
        return list(data)

    def decode(
        self,
        ids: Sequence[int],
        *,
        errors: DecodeErrorPolicy = "strict",
    ) -> str:
        """Decode a byte-id sequence back to text.

        Args:
            ids: Integer ids, each in ``0..255``. Empty input decodes to the empty string.
            errors: ``"strict"`` (default) rejects invalid UTF-8; ``"replace"`` substitutes
                U+FFFD, which is useful only for diagnostics and never for measurement.

        Returns:
            The decoded text.

        Raises:
            ValidationFailure: When an id is not an integer in ``0..255``, when ``ids`` is not a
                sequence of integers, or when the bytes are not valid UTF-8 under ``"strict"``.
        """
        policy = _require_error_policy(errors)
        return _decode_ids(_require_token_ids(ids, field="ids"), policy, field="ids")

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        max_bytes: int | None = None,
    ) -> list[list[int]]:
        """Encode several strings, preserving order.

        Raises:
            ValidationFailure: When ``texts`` is not a sequence of strings, or when any item
                fails the same validation :meth:`encode` applies.
        """
        items = _require_texts(texts)
        cap = _require_max_bytes(max_bytes)
        return [self.encode(text, max_bytes=cap) for text in items]

    def decode_batch(
        self,
        batch: Sequence[Sequence[int]],
        *,
        errors: DecodeErrorPolicy = "strict",
    ) -> list[str]:
        """Decode several id sequences, preserving order.

        Raises:
            ValidationFailure: When ``batch`` is not a sequence of id sequences, or when any row
                fails the same validation :meth:`decode` applies. The offending row is named in
                the error details as ``batch[<index>]``.
        """
        if isinstance(batch, (str, bytes, bytearray, memoryview)) or not isinstance(
            batch, Sequence
        ):
            raise ValidationFailure(
                "batch must be a sequence of token-id sequences",
                {"field": "batch", "value_type": type(batch).__name__},
            )
        policy = _require_error_policy(errors)
        decoded: list[str] = []
        for index, ids in enumerate(batch):
            field = f"batch[{index}]"
            token_ids = _require_token_ids(ids, field=field)
            decoded.append(_decode_ids(token_ids, policy, field=field))
        return decoded


def _require_max_bytes(max_bytes: object) -> int | None:
    """Return ``max_bytes`` as an ``int``, or ``None``, rejecting booleans and non-integers.

    The parameter is typed ``object`` because the public annotations promise ``int | None`` while
    the value crossing the boundary may be anything; typing it ``object`` keeps the rejection
    reachable for a strict checker instead of flagging it as dead code.
    """
    if max_bytes is None:
        return None
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, Integral):
        raise ValidationFailure(
            "max_bytes must be an integer or None",
            {"field": "max_bytes", "value_type": type(max_bytes).__name__},
        )
    cap = int(max_bytes)
    if cap < 0:
        raise ValidationFailure(
            "max_bytes cannot be negative",
            {"field": "max_bytes", "max_bytes": cap},
        )
    return cap


def _require_error_policy(errors: str) -> DecodeErrorPolicy:
    """Return the requested decode policy, rejecting anything outside the two supported values."""
    if errors == "strict":
        return "strict"
    if errors == "replace":
        return "replace"
    raise ValidationFailure(
        "errors must be 'strict' or 'replace'",
        {"field": "errors", "value": errors},
    )


def _require_token_ids(ids: Sequence[int], *, field: str) -> list[int]:
    """Return ``ids`` as a plain ``list[int]`` after validating every element is in ``0..255``.

    ``bool`` is rejected even though it subclasses ``int``: ``True`` is not a byte value, and
    silently treating it as ``1`` would hide a caller bug.
    """
    if isinstance(ids, (str, bytes, bytearray, memoryview)) or not isinstance(ids, Sequence):
        raise ValidationFailure(
            f"{field} must be a sequence of integer token ids",
            {"field": field, "value_type": type(ids).__name__},
        )
    token_ids: list[int] = []
    for offset, token in enumerate(ids):
        token_ids.append(_require_token_id(token, field=field, offset=offset))
    return token_ids


def _require_token_id(token: object, *, field: str, offset: int) -> int:
    """Return one validated id in ``0..255``.

    ``token`` is typed ``object`` on purpose: the public annotation says ``Sequence[int]``, but
    the value crossing the boundary may be anything, and a strict checker must be able to model
    that rejection instead of treating it as dead code.
    """
    if isinstance(token, bool) or not isinstance(token, Integral):
        raise ValidationFailure(
            f"{field} must contain integers in 0..255",
            {"field": field, "offset": offset, "value_type": type(token).__name__},
        )
    value = int(token)
    if value < 0 or value > BYTE_VOCAB_SIZE - 1:
        raise ValidationFailure(
            f"{field} token id is outside the byte vocabulary",
            {
                "field": field,
                "offset": offset,
                "token_id": value,
                "vocab_size": BYTE_VOCAB_SIZE,
            },
        )
    return value


def _decode_ids(token_ids: list[int], policy: DecodeErrorPolicy, *, field: str) -> str:
    """Decode already-validated byte ids, converting a UTF-8 failure into a typed error."""
    try:
        return bytes(token_ids).decode("utf-8", errors=policy)
    except UnicodeDecodeError as exc:
        raise ValidationFailure(
            "token ids do not form a valid UTF-8 sequence",
            {
                "field": field,
                "offset": exc.start,
                "end_offset": exc.end,
                "reason": exc.reason,
                "byte_length": len(token_ids),
            },
        ) from exc


def _require_texts(texts: Sequence[str]) -> list[str]:
    """Return ``texts`` as a ``list[str]`` after rejecting a bare string and non-string items."""
    if isinstance(texts, (str, bytes, bytearray, memoryview)) or not isinstance(texts, Sequence):
        raise ValidationFailure(
            "texts must be a sequence of strings",
            {"field": "texts", "value_type": type(texts).__name__},
        )
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValidationFailure(
                "every item in texts must be a str",
                {"field": "texts", "index": index, "value_type": type(text).__name__},
            )
    return list(texts)
