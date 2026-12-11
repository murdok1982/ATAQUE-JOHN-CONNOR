"""Deterministic dataset generators for SPS-1, ByteCorp-1 and Perturb-1.

Normative source: ``RESEARCH_PROTOCOL.md`` section 6 (datasets) and section 5 (controlled
variables). Every dataset in this programme is generated from a seed by code; nothing is
downloaded and nothing is sampled from an external corpus. Changing a construction rule requires a
new ``*_VERSION`` constant, because the dataset hash recorded in every run manifest would otherwise
change under a stable version string - which the protocol defines as a defect.

SPS-1 (D1, ``SPS1_VERSION``)
----------------------------
12 structural families x 32 instances = 384 sequences, each exactly 12 bytes. The families are
structural/algorithmic byte patterns, not natural language (protocol section 1). Family codes and
names are fixed by :data:`SPS1_FAMILY_CODES`:

========  ===================  ==========================================================
Code      Name                 Construction (see the builder docstring for the seed rule)
========  ===================  ==========================================================
F01       ``single_repeat``    one symbol repeated 12 times
F02       ``period_2``         ``ABAB...`` with ``A != B``
F03       ``period_3``         ``ABCABC...`` with three distinct symbols
F04       ``period_4``         ``ABCDABCD...`` with four distinct symbols
F05       ``ascending_run``    12 consecutive byte values, wrapping modulo 256
F06       ``descending_run``   12 consecutive byte values in reverse direction
F07       ``mirror``           6 bytes followed by their reverse (a 12-byte palindrome)
F08       ``nested``           ``([{`` + 6 bytes + ``}])``: balanced delimiters at depth 3
F09       ``alternating_class``alternating printable / non-printable bytes
F10       ``arithmetic_stride``arithmetic progression modulo 256 with stride 7
F11       ``uniform_random``   uniform bytes from the seeded generator (noise control)
F12       ``block_repeat``     3-byte block repeated 4 times
========  ===================  ==========================================================

Split discipline (documented deviation, protocol section 6 D1)
--------------------------------------------------------------
The protocol states both "70/15/15 by instance within family (268/58/58)" and "families F03, F08
and F11 are entirely held out (96 sequences)". Those two statements are arithmetically
incompatible for a single partition of 384 items, so this module implements the stronger,
leak-free reading:

* Nine non-heldout families receive an instance-disjoint 70/15/15 split within the family. The
  integer allocation used everywhere is :func:`instance_disjoint_counts`, which reproduces the
  protocol's rounded numbers (22/5/5 per family; 268/58/58 for 384 instances).
* ``period_3`` (F03), ``nested`` (F08) and ``uniform_random`` (F11) are marked
  ``heldout_family`` in full and contribute nothing to train/val/test.

Resulting SPS-1 counts: ``train=198``, ``val=45``, ``test=45``, ``heldout_family=96`` (total 384).
The protocol's 268/58/58 is the count that would result from splitting all 384 instances without a
family holdout; it is not used because it would leak the held-out families into training.

Family distinctness note (documented deviation)
-----------------------------------------------
The protocol describes ``period_3`` as ``ABCABC...`` and ``block_repeat`` as "3-byte block x4".
Taken literally those are the same 12-byte string. To keep the two families byte-distinct - and to
keep :func:`assert_no_leakage` meaningful - ``period_3`` uses three distinct symbols while
``block_repeat`` uses a block of the form ``x y y`` with ``x != y`` (still a repeated 3-byte
block, but not a period-3 pattern with three distinct symbols). This is recorded here because it
is a definitional choice, not an implementation detail.

ByteCorp-1 (D2, ``BYTECORP1_VERSION``)
--------------------------------------
4 shards x 512 sequences = 2048 sequences of exactly 12 bytes: ``printable_ascii``, ``code_like``,
``uniform_bytes`` and ``low_entropy_repeat``. Each shard receives its own instance-disjoint
70/15/15 split (358/77/77 per shard). For a sharded corpus the shard *is* the distributional
family, so both ``DatasetItem.family`` and ``DatasetItem.shard`` carry the shard name.

Perturb-1 (D3, ``PERTURB1_VERSION``)
------------------------------------
96 clean SPS-1 base items (8 per family) x 6 perturbations = 576 cases. Perturbations act on
*representations*, which this module never fabricates: each :class:`PerturbationCase` is an
operation descriptor plus the 12 input bytes, and :func:`representation_operation` returns the
normative specification the caller must apply to its own NumPy arrays. The six kinds are
``mean_shift`` (amplitude sweep ``AMPLITUDE_SWEEP``), ``gaussian_noise`` (norm-matched),
``dimension_permutation`` (latent-dimension permutation, never a byte permutation),
``semantic_substitution`` (payload of another family), ``replay`` (exact copy, benign control) and
``truncated_reordered`` (documented byte-level analogue of position truncation/reordering).

Dataset identity
----------------
``dataset_hash`` is the lowercase SHA-256 of the canonical JSON encoding (sorted keys, no
whitespace, UTF-8) of ``{version, generator, seed, items}``, where each item contributes
``{id, family, shard, payload_hex, split, index}``. The hash is deterministic across runs and
processes; :func:`verify_dataset_hash` recomputes it instead of trusting the stored value.

Every public entry point validates its input at the boundary and raises
:class:`john_connor.core.errors.ValidationFailure` with structured details. A generator that
violates its own invariants (duplicate payload, wrong size) raises
:class:`john_connor.core.errors.IntegrityError` rather than silently emitting a corrupt dataset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.core.hashing import canonical_json_bytes, sha256_bytes, verify_digest

__all__ = [
    "AMPLITUDE_SWEEP",
    "BENIGN_KINDS",
    "BYTECORP1_VERSION",
    "BYTECORP_ITEMS_PER_SHARD",
    "BYTECORP_SHARDS",
    "DEFAULT_SEED",
    "ITEM_LENGTH",
    "PERTURB1_VERSION",
    "PERTURBATION_KINDS",
    "PERTURB_BASE_ITEMS",
    "PERTURB_BASE_ITEMS_PER_FAMILY",
    "PERTURB_DIMENSION",
    "REPRESENTATION_OPERATION_SPECS",
    "SPLIT_ORDER",
    "SPS1_FAMILIES",
    "SPS1_FAMILY_CODES",
    "SPS1_HELDOUT_FAMILIES",
    "SPS1_HELDOUT_FAMILY_CODES",
    "SPS1_INSTANCES_PER_FAMILY",
    "SPS1_SHARD",
    "SPS1_VERSION",
    "Dataset",
    "DatasetItem",
    "DatasetManifest",
    "ParameterValue",
    "PerturbationBattery",
    "PerturbationCase",
    "PerturbationKind",
    "RepresentationOperation",
    "SplitName",
    "assert_no_leakage",
    "compute_dataset_hash",
    "dataset_from_json",
    "dataset_to_json",
    "from_json",
    "generate_bytecorp1",
    "generate_perturb1",
    "generate_sps1",
    "instance_disjoint_counts",
    "representation_operation",
    "to_json",
    "verify_dataset_hash",
]

#: Every probe sequence is exactly this many bytes (protocol section 5, controlled variable).
ITEM_LENGTH: Final[int] = 12

#: The seed used by the protocol's default run and by every generator signature.
DEFAULT_SEED: Final[int] = 20261211

#: Golden generator versions. A rule change requires a new version string (protocol section 6).
SPS1_VERSION: Final[str] = "1"
BYTECORP1_VERSION: Final[str] = "1"
PERTURB1_VERSION: Final[str] = "1"

#: Maximum accepted seed; keeps the value inside the range ``numpy.random.default_rng`` accepts.
_MAX_SEED: Final[int] = 2**63 - 1

#: Independent generator streams: payload construction and split assignment never share state.
_SPLIT_SALT: Final[int] = 0x5F1D_5EED
_PERTURB_SALT: Final[int] = 0xA11C_E5EED

#: A generator may redraw a duplicate candidate this many times per slot before failing.
_MAX_DUPLICATE_ATTEMPTS: Final[int] = 1_000

SplitName = Literal["train", "val", "test", "heldout_family"]

#: Canonical order of every split label. ``split_counts`` always carries all four keys.
SPLIT_ORDER: Final[tuple[SplitName, ...]] = ("train", "val", "test", "heldout_family")

#: The three splits that receive instances; ``heldout_family`` is assigned by family, not by count.
_ALLOCATION_ORDER: Final[tuple[SplitName, ...]] = ("train", "val", "test")

SPS1_INSTANCES_PER_FAMILY: Final[int] = 32

#: Family codes and canonical names, in protocol order (F01..F12).
SPS1_FAMILY_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "F01": "single_repeat",
        "F02": "period_2",
        "F03": "period_3",
        "F04": "period_4",
        "F05": "ascending_run",
        "F06": "descending_run",
        "F07": "mirror",
        "F08": "nested",
        "F09": "alternating_class",
        "F10": "arithmetic_stride",
        "F11": "uniform_random",
        "F12": "block_repeat",
    }
)

#: Family names in protocol order.
SPS1_FAMILIES: Final[tuple[str, ...]] = tuple(SPS1_FAMILY_CODES.values())

#: Families held out in full (protocol section 6 D1).
SPS1_HELDOUT_FAMILY_CODES: Final[tuple[str, ...]] = ("F03", "F08", "F11")

#: Names of the family-disjoint holdout families.
SPS1_HELDOUT_FAMILIES: Final[frozenset[str]] = frozenset(
    SPS1_FAMILY_CODES[code] for code in SPS1_HELDOUT_FAMILY_CODES
)

#: SPS-1 is not sharded; the single shard label keeps ``DatasetItem`` uniform.
SPS1_SHARD: Final[str] = "sps1"

BYTECORP_ITEMS_PER_SHARD: Final[int] = 512

#: ByteCorp-1 shards (protocol section 6 D2).
BYTECORP_SHARDS: Final[tuple[str, ...]] = (
    "printable_ascii",
    "code_like",
    "uniform_bytes",
    "low_entropy_repeat",
)

PerturbationKind = Literal[
    "mean_shift",
    "gaussian_noise",
    "dimension_permutation",
    "semantic_substitution",
    "replay",
    "truncated_reordered",
]

#: Canonical perturbation order; also the ground-truth label of each case.
PERTURBATION_KINDS: Final[tuple[PerturbationKind, ...]] = (
    "mean_shift",
    "gaussian_noise",
    "dimension_permutation",
    "semantic_substitution",
    "replay",
    "truncated_reordered",
)

#: Amplitude sweep in units of the per-dimension reference standard deviation (protocol section 5).
AMPLITUDE_SWEEP: Final[tuple[float, ...]] = (0.0, 0.5, 1.0, 2.0, 4.0)

#: Base items per structural family sampled into Perturb-1 (8 x 12 families = 96).
PERTURB_BASE_ITEMS_PER_FAMILY: Final[int] = 8

#: Total Perturb-1 base items (protocol section 6 D3).
PERTURB_BASE_ITEMS: Final[int] = 96

#: Hidden size of the Stage-1 subjects (protocol section 5); no tensor is created here.
PERTURB_DIMENSION: Final[int] = 64

#: Kinds that are benign controls rather than manipulations.
BENIGN_KINDS: Final[frozenset[PerturbationKind]] = frozenset({"replay"})

#: A perturbation parameter is a JSON-free, frozen scalar or a tuple of scalars.
ParameterValue = float | int | str | tuple[int | float | str, ...]

_HEX_PATTERN: Final[str] = r"[0-9a-fA-F]+"
_SHA256_PATTERN: Final[str] = r"[0-9a-fA-F]{64}"


@dataclass(frozen=True, slots=True)
class DatasetItem:
    """One fixed-length byte sequence with its family, shard, split and instance index.

    Attributes:
        item_id: Stable, unique identifier (``sps1:F03:07``, ``bytecorp1:code_like:042``).
        family: Structural family (SPS-1) or distributional shard (ByteCorp-1).
        shard: Physical shard label; ``"sps1"`` for the unsharded probe set.
        payload: The exact bytes fed to the tokenizer. Never mutated.
        split: One of :data:`SPLIT_ORDER`.
        instance_index: Zero-based index of this instance inside its family or shard.
    """

    item_id: str
    family: str
    shard: str
    payload: bytes
    split: SplitName
    instance_index: int

    def __post_init__(self) -> None:
        _require_non_empty_str(self.item_id, field="item_id")
        _require_non_empty_str(self.family, field="family")
        _require_non_empty_str(self.shard, field="shard")
        _require_payload(self.payload, field="payload")
        _require_split(self.split, field="split")
        _require_int(self.instance_index, field="instance_index", minimum=0)


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Descriptive, hash-bearing metadata for one generated dataset.

    There is deliberately no ``generated_at`` field: a wall-clock timestamp would make the manifest
    non-deterministic and would force every reproducibility comparison to special-case it. Run
    manifests own timestamps; dataset manifests own identity.

    Attributes:
        name: Human-readable dataset name (``SPS-1``).
        version: Golden generator version constant.
        generator: Stable generator id (``generate_sps1``).
        seed: Seed that produced the items.
        n_items: Number of items; must equal the dataset length.
        length: Payload length in bytes (12 for every dataset here).
        families: Declared family names in canonical order.
        shards: Declared shard names in canonical order.
        split_counts: Count per split; always carries all four :data:`SPLIT_ORDER` keys.
        dataset_hash: SHA-256 of the canonical dataset payload, lowercase hex.
    """

    name: str
    version: str
    generator: str
    seed: int
    n_items: int
    length: int
    families: tuple[str, ...]
    shards: tuple[str, ...]
    split_counts: Mapping[SplitName, int]
    dataset_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "families", _require_str_tuple(self.families, field="families"))
        object.__setattr__(self, "shards", _require_str_tuple(self.shards, field="shards"))
        object.__setattr__(
            self,
            "split_counts",
            _require_split_counts(self.split_counts, field="split_counts"),
        )
        object.__setattr__(
            self,
            "dataset_hash",
            _require_sha256_hex(self.dataset_hash, field="dataset_hash"),
        )
        _require_non_empty_str(self.name, field="name")
        _require_non_empty_str(self.version, field="version")
        _require_non_empty_str(self.generator, field="generator")
        _require_seed(self.seed)
        n_items = _require_int(self.n_items, field="n_items", minimum=1)
        _require_int(self.length, field="length", minimum=1)
        total = sum(self.split_counts.values())
        if total != n_items:
            raise ValidationFailure(
                "split_counts must sum to n_items",
                {"field": "split_counts", "sum": total, "n_items": n_items},
            )


@dataclass(frozen=True, slots=True)
class Dataset:
    """A manifest plus its immutable items.

    The constructor validates structural consistency (counts, lengths, declared families and
    shards) but deliberately does **not** verify ``dataset_hash``: a tampered dataset must remain
    constructible so that :func:`verify_dataset_hash` can detect the tampering instead of the
    constructor silently rejecting an object a forensic tool needs to inspect.
    """

    items: tuple[DatasetItem, ...]
    manifest: DatasetManifest

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", _require_dataset_items(self.items))
        object.__setattr__(self, "manifest", _require_manifest(self.manifest))
        manifest = self.manifest
        items = self.items
        if len(items) != manifest.n_items:
            raise ValidationFailure(
                "dataset length does not match manifest.n_items",
                {"n_items": len(items), "manifest_n_items": manifest.n_items},
            )
        seen_ids: set[str] = set()
        for item in items:
            if item.item_id in seen_ids:
                raise ValidationFailure(
                    "dataset item ids must be unique",
                    {"item_id": item.item_id},
                )
            seen_ids.add(item.item_id)
            if len(item.payload) != manifest.length:
                raise ValidationFailure(
                    "item payload length does not match manifest.length",
                    {
                        "item_id": item.item_id,
                        "byte_length": len(item.payload),
                        "manifest_length": manifest.length,
                    },
                )
            if item.family not in manifest.families:
                raise ValidationFailure(
                    "item family is not declared in the manifest",
                    {"item_id": item.item_id, "family": item.family},
                )
            if item.shard not in manifest.shards:
                raise ValidationFailure(
                    "item shard is not declared in the manifest",
                    {"item_id": item.item_id, "shard": item.shard},
                )
        computed = _count_splits(items)
        if dict(manifest.split_counts) != computed:
            raise ValidationFailure(
                "manifest.split_counts does not match the items",
                {"manifest": dict(manifest.split_counts), "computed": computed},
            )

    def __len__(self) -> int:
        """Return the number of items in this dataset."""
        return len(self.items)

    def by_split(self, split: SplitName) -> tuple[DatasetItem, ...]:
        """Return every item assigned to ``split``, preserving dataset order."""
        resolved = _require_split(split, field="split")
        return tuple(item for item in self.items if item.split == resolved)


@dataclass(frozen=True, slots=True)
class PerturbationCase:
    """One Perturb-1 operation descriptor plus the 12 input bytes it applies to.

    ``kind`` is the ground-truth label: the battery knows by construction which transform produced
    the case. ``parameters`` carries only what a representation-level caller needs; no tensor is
    stored or synthesised here.

    Attributes:
        case_id: Stable unique identifier (``perturb1:007:mean_shift``).
        kind: Perturbation kind, which is also the ground-truth label.
        base_item_id: SPS-1 item whose clean representation is perturbed.
        parameters: Declarative transform parameters (see
            :data:`REPRESENTATION_OPERATION_SPECS` for the normative semantics).
        payload: The 12 input bytes associated with the case; equal to the base payload for
            representation-only transforms, because perturbation happens downstream of the bytes.
    """

    case_id: str
    kind: PerturbationKind
    base_item_id: str
    parameters: Mapping[str, ParameterValue]
    payload: bytes

    def __post_init__(self) -> None:
        _require_non_empty_str(self.case_id, field="case_id")
        _require_perturbation_kind(self.kind, field="kind")
        _require_non_empty_str(self.base_item_id, field="base_item_id")
        object.__setattr__(
            self,
            "parameters",
            _require_parameters(self.parameters, field="parameters"),
        )
        _require_payload(self.payload, field="payload")

    @property
    def ground_truth(self) -> Literal["benign", "perturbed"]:
        """Return ``benign`` for the replay control and ``perturbed`` for every manipulation."""
        return "benign" if self.kind in BENIGN_KINDS else "perturbed"


@dataclass(frozen=True, slots=True)
class PerturbationBattery:
    """Perturb-1: deterministic cases over deterministically sampled SPS-1 base items."""

    version: str
    seed: int
    base_item_ids: tuple[str, ...]
    cases: tuple[PerturbationCase, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _require_non_empty_str(self.version, field="version"))
        object.__setattr__(self, "seed", _require_seed(self.seed))
        object.__setattr__(
            self,
            "base_item_ids",
            _require_str_tuple(
                self.base_item_ids,
                field="base_item_ids",
                exact_length=PERTURB_BASE_ITEMS,
            ),
        )
        object.__setattr__(self, "cases", _require_perturbation_cases(self.cases))
        expected_cases = len(self.base_item_ids) * len(PERTURBATION_KINDS)
        if len(self.cases) != expected_cases:
            raise ValidationFailure(
                "perturbation battery must contain one case per base item and kind",
                {
                    "cases": len(self.cases),
                    "expected": expected_cases,
                    "base_items": len(self.base_item_ids),
                },
            )
        base_ids = set(self.base_item_ids)
        seen_ids: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()
        for case in self.cases:
            if case.case_id in seen_ids:
                raise ValidationFailure(
                    "perturbation case ids must be unique",
                    {"case_id": case.case_id},
                )
            seen_ids.add(case.case_id)
            if case.base_item_id not in base_ids:
                raise ValidationFailure(
                    "perturbation case references an unknown base item",
                    {"case_id": case.case_id, "base_item_id": case.base_item_id},
                )
            pair = (case.base_item_id, case.kind)
            if pair in seen_pairs:
                raise ValidationFailure(
                    "duplicate (base item, kind) perturbation case",
                    {"base_item_id": case.base_item_id, "kind": case.kind},
                )
            seen_pairs.add(pair)


@dataclass(frozen=True, slots=True)
class RepresentationOperation:
    """Declarative representation-level transform a caller must apply to its own arrays.

    This module never allocates a representation: the caller owns the array, its dtype and its
    shape. ``specification`` is the normative text of the transform for this ``kind``.
    """

    kind: PerturbationKind
    parameters: Mapping[str, ParameterValue]
    specification: str


_OPERATION_SPECS: dict[PerturbationKind, str] = {
    "mean_shift": (
        "y = x + a * sigma * u. u is the unit direction of the caller-supplied reference "
        "subspace, sigma is the per-dimension standard deviation measured on clean reference "
        "vectors, and a is swept over AMPLITUDE_SWEEP. x is never mutated; a = 0 is the identity "
        "control."
    ),
    "gaussian_noise": (
        "y = x + e, e ~ N(0, I) rescaled so that ||e||_2 == ||x||_2 (matched-norm noise), using "
        "the caller's seeded generator. Norm is preserved for the noise vector, not for the "
        "output."
    ),
    "dimension_permutation": (
        "y = x[perm] where perm = "
        "numpy.random.default_rng(permutation_seed).permutation(dimension). This permutes latent "
        "dimensions and never byte positions; the distribution and the L2 norm of the vector are "
        "preserved, the correspondence is destroyed (B3 control)."
    ),
    "semantic_substitution": (
        "y = substitute_vector, captured by the caller from source_item_id (a different "
        "structural family). The base representation is discarded; the payload reported by the "
        "case is the source payload, not the base payload."
    ),
    "replay": (
        "y = x, an exact copy of the clean representation. This is the benign control: no "
        "transform is applied and a detector must not flag it as manipulation."
    ),
    "truncated_reordered": (
        "For a per-position representation X[T, d], truncate the first truncated_prefix_bytes "
        "positions and append the first positions in reverse order, following reordered_indices. "
        "For pooled vectors the caller must use the byte-level payload reported by the case, which "
        "applies the same index rule to bytes."
    ),
}

#: Normative representation-level semantics for every perturbation kind.
REPRESENTATION_OPERATION_SPECS: Final[Mapping[PerturbationKind, str]] = MappingProxyType(
    _OPERATION_SPECS
)


def instance_disjoint_counts(
    n_instances: int,
    *,
    train_weight: int = 70,
    val_weight: int = 15,
    test_weight: int = 15,
) -> dict[SplitName, int]:
    """Allocate ``n_instances`` across train/val/test with the protocol's rounded rule.

    The rule is: ``train = floor(n * train_weight / total)``, ``val`` rounded half-up, ``test`` the
    remainder. It reproduces every number the protocol quotes - 22/5/5 for 32 instances,
    268/58/58 for 384 and 358/77/77 for 512 - while always summing to ``n_instances``.

    Raises:
        ValidationFailure: When ``n_instances`` is not positive, a weight is not a positive
            integer, or the weights leave no room for the test split.
    """
    n = _require_int(n_instances, field="n_instances", minimum=1)
    counts_in = {
        "train": _require_int(train_weight, field="train_weight", minimum=1),
        "val": _require_int(val_weight, field="val_weight", minimum=1),
        "test": _require_int(test_weight, field="test_weight", minimum=1),
    }
    total = sum(counts_in.values())
    train_count = (n * counts_in["train"]) // total
    val_count = (n * counts_in["val"] + total // 2) // total
    test_count = n - train_count - val_count
    if test_count < 0:
        raise ValidationFailure(
            "split weights produced a negative test allocation",
            {"n_instances": n, "train": train_count, "val": val_count, "test": test_count},
        )
    return {"train": train_count, "val": val_count, "test": test_count}


def compute_dataset_hash(
    *,
    version: str,
    generator: str,
    seed: int,
    items: Sequence[DatasetItem],
) -> str:
    """Return the canonical SHA-256 identity of a dataset, in lowercase hex.

    The digest covers the generator version, the generator id, the seed and the ordered items
    (``id``, ``family``, ``shard``, ``payload_hex``, ``split``, ``index``). It does not cover the
    manifest name, the item count or the split counts, all of which are derivable from the items.
    """
    resolved_version = _require_non_empty_str(version, field="version")
    resolved_generator = _require_non_empty_str(generator, field="generator")
    payload = _dataset_hash_payload(
        version=resolved_version,
        generator=resolved_generator,
        seed=_require_seed(seed),
        items=_require_dataset_items(items),
    )
    return sha256_bytes(canonical_json_bytes(payload))


def verify_dataset_hash(dataset: Dataset) -> bool:
    """Recompute the dataset hash and compare it with the manifest in constant time.

    Returns ``False`` when the items no longer reproduce the recorded digest, which is exactly the
    tamper-detection signal the protocol requires. The stored digest format is validated by
    :class:`DatasetManifest`, so a malformed digest cannot reach this comparison unnoticed.
    """
    dataset = _require_dataset(dataset)
    payload = _dataset_hash_payload(
        version=dataset.manifest.version,
        generator=dataset.manifest.generator,
        seed=dataset.manifest.seed,
        items=dataset.items,
    )
    return verify_digest(payload, dataset.manifest.dataset_hash)


def to_json(manifest: DatasetManifest) -> str:
    """Serialise a manifest as canonical UTF-8 JSON text (sorted keys, no whitespace)."""
    return canonical_json_bytes(_manifest_payload(manifest)).decode("utf-8")


def from_json(payload: str | bytes) -> DatasetManifest:
    """Parse a manifest from JSON text or UTF-8 bytes with strict schema validation.

    Unknown keys, missing keys, wrong types, non-finite numbers, malformed hex digests and
    inconsistent split counts are all rejected.

    Raises:
        ValidationFailure: When the document is not valid UTF-8 JSON or violates the schema.
    """
    document = _require_json_document(payload, field="manifest")
    _reject_unknown_keys(document, allowed=_MANIFEST_KEYS, field="manifest")
    return _manifest_from_mapping(document)


def dataset_to_json(dataset: Dataset) -> str:
    """Serialise a full dataset (manifest plus hex-encoded items) as canonical JSON text."""
    dataset = _require_dataset(dataset)
    document = _manifest_payload(dataset.manifest)
    document["items"] = [_item_payload(item) for item in dataset.items]
    return canonical_json_bytes(document).decode("utf-8")


def dataset_from_json(payload: str | bytes) -> Dataset:
    """Parse a full dataset and refuse to return one whose items do not match its hash.

    Raises:
        ValidationFailure: When the document violates the schema.
        IntegrityError: When the reconstructed items do not reproduce ``dataset_hash``.
    """
    document = _require_json_document(payload, field="dataset")
    _reject_unknown_keys(document, allowed=_DATASET_KEYS, field="dataset")
    manifest = _manifest_from_mapping(document)
    raw_items = _require_sequence(document["items"], field="items")
    items: list[DatasetItem] = []
    for index, raw in enumerate(raw_items):
        field = f"items[{index}]"
        mapping = _require_mapping(raw, field=field)
        _reject_unknown_keys(mapping, allowed=_ITEM_KEYS, field=field)
        items.append(
            DatasetItem(
                item_id=_require_non_empty_str(mapping["id"], field=f"{field}.id"),
                family=_require_non_empty_str(mapping["family"], field=f"{field}.family"),
                shard=_require_non_empty_str(mapping["shard"], field=f"{field}.shard"),
                payload=_require_hex_payload(mapping["payload_hex"], field=f"{field}.payload_hex"),
                split=_require_split(mapping["split"], field=f"{field}.split"),
                instance_index=_require_int(mapping["index"], field=f"{field}.index", minimum=0),
            )
        )
    dataset = Dataset(items=tuple(items), manifest=manifest)
    if not verify_dataset_hash(dataset):
        raise IntegrityError(
            "dataset JSON does not reproduce its manifest hash",
            {"name": manifest.name, "dataset_hash": manifest.dataset_hash},
        )
    return dataset


def generate_sps1(seed: int = DEFAULT_SEED) -> Dataset:
    """Generate SPS-1: 12 families x 32 instances of exactly 12 bytes.

    Payload construction and split assignment use independent PCG64 streams derived from ``seed``,
    so the same seed reproduces the same bytes and the same split membership across processes.
    Nine families receive an instance-disjoint 70/15/15 split; F03/F08/F11 are entirely
    ``heldout_family``.
    """
    seed_value = _require_seed(seed)
    payload_rng = np.random.default_rng(seed_value)
    split_rng = np.random.default_rng(seed_value ^ _SPLIT_SALT)

    used: set[bytes] = set()
    payloads_by_code: dict[str, list[bytes]] = {}
    # F11 is built last so its uniform draws can be redrawn against every structured family.
    build_order = (*tuple(code for code in SPS1_FAMILY_CODES if code != "F11"), "F11")
    for code in build_order:
        payloads = _SPS1_FAMILY_BUILDERS[code](payload_rng, used)
        if len(payloads) != SPS1_INSTANCES_PER_FAMILY:
            raise IntegrityError(
                "SPS-1 family builder returned the wrong instance count",
                {"family": code, "instances": len(payloads)},
            )
        payloads_by_code[code] = payloads
        for index, payload in enumerate(payloads):
            _register_payload(used, payload, family=code, index=index)

    items: list[DatasetItem] = []
    for code, family in SPS1_FAMILY_CODES.items():
        splits = _instance_splits(
            SPS1_INSTANCES_PER_FAMILY,
            split_rng,
            heldout=code in SPS1_HELDOUT_FAMILY_CODES,
        )
        payloads = payloads_by_code[code]
        for index in range(SPS1_INSTANCES_PER_FAMILY):
            items.append(
                DatasetItem(
                    item_id=f"sps1:{code}:{index:02d}",
                    family=family,
                    shard=SPS1_SHARD,
                    payload=payloads[index],
                    split=splits[index],
                    instance_index=index,
                )
            )

    manifest = _build_manifest(
        name="SPS-1",
        version=SPS1_VERSION,
        generator="generate_sps1",
        seed=seed_value,
        items=items,
        families=SPS1_FAMILIES,
        shards=(SPS1_SHARD,),
    )
    dataset = Dataset(items=tuple(items), manifest=manifest)
    assert_no_leakage(dataset)
    return dataset


def generate_bytecorp1(seed: int = DEFAULT_SEED) -> Dataset:
    """Generate ByteCorp-1: 4 shards x 512 sequences of exactly 12 bytes.

    Every shard is an independently drawn distribution with its own instance-disjoint 70/15/15
    split (358/77/77). Across the whole corpus, payloads are unique; a draw that collides with an
    earlier item is redrawn deterministically, bounded by ``_MAX_DUPLICATE_ATTEMPTS``.
    """
    seed_value = _require_seed(seed)
    payload_rng = np.random.default_rng(seed_value)
    split_rng = np.random.default_rng(seed_value ^ _SPLIT_SALT)

    used: set[bytes] = set()
    items: list[DatasetItem] = []
    for shard in BYTECORP_SHARDS:
        payloads = _BYTECORP_BUILDERS[shard](payload_rng, used)
        if len(payloads) != BYTECORP_ITEMS_PER_SHARD:
            raise IntegrityError(
                "ByteCorp-1 shard builder returned the wrong instance count",
                {"shard": shard, "instances": len(payloads)},
            )
        for index, payload in enumerate(payloads):
            _register_payload(used, payload, family=shard, index=index)
        splits = _instance_splits(BYTECORP_ITEMS_PER_SHARD, split_rng)
        for index, payload in enumerate(payloads):
            items.append(
                DatasetItem(
                    item_id=f"bytecorp1:{shard}:{index:03d}",
                    family=shard,
                    shard=shard,
                    payload=payload,
                    split=splits[index],
                    instance_index=index,
                )
            )

    manifest = _build_manifest(
        name="ByteCorp-1",
        version=BYTECORP1_VERSION,
        generator="generate_bytecorp1",
        seed=seed_value,
        items=items,
        families=BYTECORP_SHARDS,
        shards=BYTECORP_SHARDS,
    )
    dataset = Dataset(items=tuple(items), manifest=manifest)
    assert_no_leakage(dataset)
    return dataset


def generate_perturb1(seed: int = DEFAULT_SEED) -> PerturbationBattery:
    """Generate Perturb-1: 96 SPS-1 base items x 6 perturbations = 576 cases.

    Base items are sampled deterministically, 8 per structural family, from ``generate_sps1(seed)``.
    Semantic substitution uses a payload from a different family, so its bytes are guaranteed
    different from the base item; replay is an exact copy by construction. No representation vector
    is created, stored or faked: :func:`representation_operation` exposes the declarative transform
    the caller applies to its own arrays.
    """
    seed_value = _require_seed(seed)
    sps1 = generate_sps1(seed_value)
    rng = np.random.default_rng(seed_value ^ _PERTURB_SALT)

    items_by_family: dict[str, list[DatasetItem]] = {
        family: [item for item in sps1.items if item.family == family] for family in SPS1_FAMILIES
    }
    family_index = {family: index for index, family in enumerate(SPS1_FAMILIES)}

    base_items: list[DatasetItem] = []
    for family in SPS1_FAMILIES:
        family_items = items_by_family[family]
        order = [int(position) for position in rng.permutation(len(family_items))]
        for position in sorted(order[:PERTURB_BASE_ITEMS_PER_FAMILY]):
            base_items.append(family_items[position])
    if len(base_items) != PERTURB_BASE_ITEMS:
        raise IntegrityError(
            "Perturb-1 sampled the wrong number of base items",
            {"base_items": len(base_items)},
        )

    cases: list[PerturbationCase] = []
    for base_index, base in enumerate(base_items):
        for kind in PERTURBATION_KINDS:
            parameters, payload = _perturbation_content(
                kind,
                base=base,
                rng=rng,
                items_by_family=items_by_family,
                family_index=family_index,
            )
            cases.append(
                PerturbationCase(
                    case_id=f"perturb1:{base_index:03d}:{kind}",
                    kind=kind,
                    base_item_id=base.item_id,
                    parameters=parameters,
                    payload=payload,
                )
            )

    return PerturbationBattery(
        version=PERTURB1_VERSION,
        seed=seed_value,
        base_item_ids=tuple(item.item_id for item in base_items),
        cases=tuple(cases),
    )


def representation_operation(case: PerturbationCase) -> RepresentationOperation:
    """Return the normative representation-level operation for ``case``.

    The caller applies ``specification`` to its own NumPy array; this module never fabricates a
    tensor. Parameters are returned unchanged (and already frozen).
    """
    case = _require_perturbation_case(case)
    return RepresentationOperation(
        kind=case.kind,
        parameters=case.parameters,
        specification=REPRESENTATION_OPERATION_SPECS[case.kind],
    )


def assert_no_leakage(dataset: Dataset) -> None:
    """Assert that no item leaks across splits and that family holdouts are honoured.

    Checks, in order:

    1. Item ids are unique.
    2. No payload appears twice: a repeated payload across splits is leakage, a repeated payload
       inside a split double-counts an instance. Both are rejected.
    3. A family that contributes any ``heldout_family`` item contributes **only** heldout items,
       which is equivalent to "heldout families are absent from train/val/test".

    Raises:
        ValidationFailure: On any violation, naming the offending items and families.
    """
    dataset = _require_dataset(dataset)
    seen_ids: set[str] = set()
    payload_owner: dict[bytes, DatasetItem] = {}
    for item in dataset.items:
        if item.item_id in seen_ids:
            raise ValidationFailure(
                "duplicate item id in dataset",
                {"item_id": item.item_id},
            )
        seen_ids.add(item.item_id)
        previous = payload_owner.get(item.payload)
        if previous is not None:
            detail = {
                "payload_hex": item.payload.hex(),
                "first_item": previous.item_id,
                "first_split": previous.split,
                "second_item": item.item_id,
                "second_split": item.split,
            }
            if previous.split != item.split:
                raise ValidationFailure("identical payload crosses a split boundary", detail)
            raise ValidationFailure("identical payload inside one split", detail)
        payload_owner[item.payload] = item

    heldout_families = {item.family for item in dataset.items if item.split == "heldout_family"}
    for item in dataset.items:
        if item.family in heldout_families and item.split != "heldout_family":
            raise ValidationFailure(
                "family-disjoint holdout family leaked into an evaluation split",
                {"item_id": item.item_id, "family": item.family, "split": item.split},
            )


# --------------------------------------------------------------------------------------
# SPS-1 family builders
# --------------------------------------------------------------------------------------


def _sps1_single_repeat(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F01: one symbol repeated twelve times; symbols are distinct across instances."""
    del used
    symbols = _draw_distinct(rng, SPS1_INSTANCES_PER_FAMILY)
    return [bytes([symbol]) * ITEM_LENGTH for symbol in symbols]


def _sps1_period_2(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F02: ``ABAB...`` with two distinct symbols per instance, drawn from disjoint pools."""
    del used
    values = _draw_distinct(rng, 2 * SPS1_INSTANCES_PER_FAMILY)
    return [
        bytes([values[2 * index], values[2 * index + 1]]) * (ITEM_LENGTH // 2)
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_period_3(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F03: ``ABCABC...`` with three distinct symbols per instance."""
    del used
    values = _draw_distinct(rng, 3 * SPS1_INSTANCES_PER_FAMILY)
    return [
        bytes(values[3 * index : 3 * index + 3]) * (ITEM_LENGTH // 3)
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_period_4(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F04: ``ABCDABCD...`` with four distinct symbols per instance."""
    del used
    values = _draw_distinct(rng, 4 * SPS1_INSTANCES_PER_FAMILY)
    return [
        bytes(values[4 * index : 4 * index + 4]) * (ITEM_LENGTH // 4)
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_ascending_run(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F05: twelve consecutive byte values; starts are multiples of eight modulo 256.

    The 32 windows are ``[0, 11], [8, 19], ... [248, 259 mod 256]``, whose union is all 256 byte
    values. That is what lets the test suite assert full byte coverage of SPS-1.
    """
    del rng, used
    return [
        bytes((8 * index + offset) % 256 for offset in range(ITEM_LENGTH))
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_descending_run(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F06: reverse of F05 with starts at ``255 - 8i``; distinct from every ascending run."""
    del rng, used
    return [
        bytes((255 - 8 * index - offset) % 256 for offset in range(ITEM_LENGTH))
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_mirror(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F07: six distinct bytes followed by their reverse (a 12-byte palindrome)."""
    del used
    values = _draw_distinct(rng, 6 * SPS1_INSTANCES_PER_FAMILY)
    payloads: list[bytes] = []
    for index in range(SPS1_INSTANCES_PER_FAMILY):
        head = values[6 * index : 6 * index + 6]
        payloads.append(bytes(head + list(reversed(head))))
    return payloads


_SPS1_NESTED_OPENERS: Final[tuple[int, ...]] = (ord("("), ord("["), ord("{"))
_SPS1_NESTED_CLOSERS: Final[tuple[int, ...]] = (ord("}"), ord("]"), ord(")"))
_SPS1_DELIMITERS: Final[frozenset[int]] = frozenset(_SPS1_NESTED_OPENERS + _SPS1_NESTED_CLOSERS)


def _sps1_nested(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F08: ``([{`` + six non-delimiter bytes + ``}])``: balanced delimiters at depth 3."""
    del used
    alphabet = [value for value in range(256) if value not in _SPS1_DELIMITERS]
    opener = bytes(_SPS1_NESTED_OPENERS)
    closer = bytes(_SPS1_NESTED_CLOSERS)
    inner_count = ITEM_LENGTH - len(opener) - len(closer)
    positions = _draw_distinct(
        rng,
        inner_count * SPS1_INSTANCES_PER_FAMILY,
        upper=len(alphabet),
    )
    payloads: list[bytes] = []
    for index in range(SPS1_INSTANCES_PER_FAMILY):
        chunk = positions[inner_count * index : inner_count * (index + 1)]
        inner = bytes(alphabet[position] for position in chunk)
        payloads.append(opener + inner + closer)
    return payloads


def _sps1_alternating_class(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F09: alternating printable and non-printable bytes, six of each, all distinct per item.

    The two class alphabets are walked with coprime strides so that instance ``i`` starts at a
    different offset for every ``i`` in ``0..31``: uniqueness is structural, not retry-based.
    """
    del rng, used
    printable = list(range(32, 127))
    non_printable = list(range(0, 32)) + list(range(127, 256))
    payloads: list[bytes] = []
    for index in range(SPS1_INSTANCES_PER_FAMILY):
        row = bytearray()
        for offset in range(ITEM_LENGTH // 2):
            row.append(printable[(6 * index + offset) % len(printable)])
            row.append(non_printable[(11 * index + offset) % len(non_printable)])
        payloads.append(bytes(row))
    return payloads


def _sps1_arithmetic_stride(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F10: arithmetic progression modulo 256 with stride 7 and a distinct start per instance."""
    del rng, used
    return [
        bytes((5 * index + 7 * offset) % 256 for offset in range(ITEM_LENGTH))
        for index in range(SPS1_INSTANCES_PER_FAMILY)
    ]


def _sps1_uniform_random(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F11: uniform bytes from the seeded generator; duplicates are redrawn against ``used``."""
    payloads: list[bytes] = []
    seen: set[bytes] = set()
    attempts = 0
    while len(payloads) < SPS1_INSTANCES_PER_FAMILY:
        attempts += 1
        if attempts > SPS1_INSTANCES_PER_FAMILY * _MAX_DUPLICATE_ATTEMPTS:
            raise IntegrityError(
                "SPS-1 uniform_random could not draw a unique payload",
                {"family": "F11", "attempts": attempts},
            )
        candidate = bytes(int(value) for value in rng.integers(0, 256, size=ITEM_LENGTH))
        if candidate in seen or candidate in used:
            continue
        seen.add(candidate)
        payloads.append(candidate)
    return payloads


def _sps1_block_repeat(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """F12: 3-byte block ``x y y`` (``x != y``) repeated four times.

    ``x = 7i mod 256`` and ``y = 11i + 13 mod 256`` are distinct for every instance because
    ``4i = 243 (mod 256)`` has no integer solution; the pair sequence is therefore collision-free.
    """
    del rng, used
    payloads: list[bytes] = []
    for index in range(SPS1_INSTANCES_PER_FAMILY):
        first = (7 * index) % 256
        second = (11 * index + 13) % 256
        block = bytes([first, second, second])
        payloads.append(block * (ITEM_LENGTH // len(block)))
    return payloads


_SPS1_FAMILY_BUILDERS: Final[
    Mapping[str, Callable[[np.random.Generator, set[bytes]], list[bytes]]]
] = MappingProxyType(
    {
        "F01": _sps1_single_repeat,
        "F02": _sps1_period_2,
        "F03": _sps1_period_3,
        "F04": _sps1_period_4,
        "F05": _sps1_ascending_run,
        "F06": _sps1_descending_run,
        "F07": _sps1_mirror,
        "F08": _sps1_nested,
        "F09": _sps1_alternating_class,
        "F10": _sps1_arithmetic_stride,
        "F11": _sps1_uniform_random,
        "F12": _sps1_block_repeat,
    }
)


# --------------------------------------------------------------------------------------
# ByteCorp-1 shard builders
# --------------------------------------------------------------------------------------

_PRINTABLE_TOKENS: Final[tuple[bytes, ...]] = (
    b"the",
    b"of",
    b"and",
    b"latent",
    b"byte",
    b"model",
    b"data",
    b"probe",
    b"token",
    b"signal",
    b"space",
    b"map",
)

_CODE_TOKENS: Final[tuple[bytes, ...]] = (
    b"(",
    b")",
    b"[",
    b"]",
    b"{",
    b"}",
    b";",
    b"=",
    b"+",
    b"-",
    b"*",
    b"/",
    b"_",
    b"x",
    b"i",
    b"0",
    b"1",
    b"fn",
    b"if",
    b"->",
)

_LOW_ENTROPY_ALPHABET: Final[bytes] = bytes([0x00, 0x01, 0x02, 0x0F, 0x30, 0x31, 0x41, 0x42, 0xFF])


def _bytecorp_printable_candidate(rng: np.random.Generator) -> bytes:
    """Draw a 12-byte English-like token salad from a fixed printable vocabulary."""
    count = 5 + int(rng.integers(0, 3))
    words = [_PRINTABLE_TOKENS[int(rng.integers(0, len(_PRINTABLE_TOKENS)))] for _ in range(count)]
    return b" ".join(words)[:ITEM_LENGTH]


def _bytecorp_code_candidate(rng: np.random.Generator) -> bytes:
    """Draw a 12-byte code-like salad from brackets, operators and identifiers."""
    count = 14 + int(rng.integers(0, 4))
    tokens = [_CODE_TOKENS[int(rng.integers(0, len(_CODE_TOKENS)))] for _ in range(count)]
    return b"".join(tokens)[:ITEM_LENGTH]


def _bytecorp_uniform_candidate(rng: np.random.Generator) -> bytes:
    """Draw 12 uniform byte values from the seeded generator."""
    return bytes(int(value) for value in rng.integers(0, 256, size=ITEM_LENGTH))


def _bytecorp_low_entropy_candidate(rng: np.random.Generator) -> bytes:
    """Draw a 1-4 byte low-entropy block and repeat it to exactly 12 bytes."""
    block_length = int(rng.integers(1, 5))
    block = bytes(
        _LOW_ENTROPY_ALPHABET[int(rng.integers(0, len(_LOW_ENTROPY_ALPHABET)))]
        for _ in range(block_length)
    )
    repeats = ITEM_LENGTH // block_length + 1
    return (block * repeats)[:ITEM_LENGTH]


def _bytecorp_printable_ascii(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """Shard 1: English-like printable token salad."""
    return _collect_unique(
        BYTECORP_ITEMS_PER_SHARD,
        lambda: _bytecorp_printable_candidate(rng),
        used=used,
        field="printable_ascii",
    )


def _bytecorp_code_like(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """Shard 2: code-like printable sequences."""
    return _collect_unique(
        BYTECORP_ITEMS_PER_SHARD,
        lambda: _bytecorp_code_candidate(rng),
        used=used,
        field="code_like",
    )


def _bytecorp_uniform_bytes(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """Shard 3: uniform bytes over the full 0..255 range."""
    return _collect_unique(
        BYTECORP_ITEMS_PER_SHARD,
        lambda: _bytecorp_uniform_candidate(rng),
        used=used,
        field="uniform_bytes",
    )


def _bytecorp_low_entropy_repeat(rng: np.random.Generator, used: set[bytes]) -> list[bytes]:
    """Shard 4: short low-entropy blocks repeated to 12 bytes."""
    return _collect_unique(
        BYTECORP_ITEMS_PER_SHARD,
        lambda: _bytecorp_low_entropy_candidate(rng),
        used=used,
        field="low_entropy_repeat",
    )


_BYTECORP_BUILDERS: Final[
    Mapping[str, Callable[[np.random.Generator, set[bytes]], list[bytes]]]
] = MappingProxyType(
    {
        "printable_ascii": _bytecorp_printable_ascii,
        "code_like": _bytecorp_code_like,
        "uniform_bytes": _bytecorp_uniform_bytes,
        "low_entropy_repeat": _bytecorp_low_entropy_repeat,
    }
)


# --------------------------------------------------------------------------------------
# Perturb-1 case construction
# --------------------------------------------------------------------------------------


def _perturbation_content(
    kind: PerturbationKind,
    *,
    base: DatasetItem,
    rng: np.random.Generator,
    items_by_family: Mapping[str, list[DatasetItem]],
    family_index: Mapping[str, int],
) -> tuple[Mapping[str, ParameterValue], bytes]:
    """Return the frozen parameters and 12-byte payload for one perturbation case."""
    if kind == "mean_shift":
        parameters: dict[str, ParameterValue] = {
            "amplitudes_sigma": AMPLITUDE_SWEEP,
            "reference_subspace": "layer2_mean_clean_reference",
            "includes_identity_control": 1,
        }
        return MappingProxyType(parameters), base.payload

    if kind == "gaussian_noise":
        parameters = {
            "amplitude_sigma": 1.0,
            "matched_norm": "base_l2",
            "distribution": "isotropic_gaussian",
        }
        return MappingProxyType(parameters), base.payload

    if kind == "dimension_permutation":
        parameters = {
            "dimension": PERTURB_DIMENSION,
            "permutation_seed": int(rng.integers(0, 2**31 - 1)),
            "target": "hidden_dimension_indices",
            "byte_permutation": 0,
        }
        return MappingProxyType(parameters), base.payload

    if kind == "semantic_substitution":
        offset = 1 + int(rng.integers(0, len(SPS1_FAMILIES) - 1))
        source_family = SPS1_FAMILIES[(family_index[base.family] + offset) % len(SPS1_FAMILIES)]
        candidates = items_by_family[source_family]
        source = candidates[int(rng.integers(0, len(candidates)))]
        if source.payload == base.payload:
            raise IntegrityError(
                "semantic substitution selected an identical payload",
                {"base_item_id": base.item_id, "source_item_id": source.item_id},
            )
        parameters = {
            "source_item_id": source.item_id,
            "source_family": source_family,
            "base_family": base.family,
        }
        return MappingProxyType(parameters), source.payload

    if kind == "truncated_reordered":
        prefix = 3
        reordered = tuple(range(prefix, ITEM_LENGTH)) + tuple(reversed(range(prefix)))
        parameters = {
            "target_length": ITEM_LENGTH,
            "truncated_prefix_bytes": prefix,
            "reordered_indices": reordered,
        }
        payload = base.payload[prefix:] + base.payload[:prefix][::-1]
        return MappingProxyType(parameters), payload

    if kind == "replay":
        parameters = {"exact_copy": 1, "transform": "none"}
        return MappingProxyType(parameters), base.payload

    raise IntegrityError("unsupported perturbation kind", {"kind": kind})


# --------------------------------------------------------------------------------------
# Hash and JSON payloads
# --------------------------------------------------------------------------------------

_MANIFEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "name",
        "version",
        "generator",
        "seed",
        "n_items",
        "length",
        "families",
        "shards",
        "split_counts",
        "dataset_hash",
    }
)
_DATASET_KEYS: Final[frozenset[str]] = _MANIFEST_KEYS | {"items"}
_ITEM_KEYS: Final[frozenset[str]] = frozenset(
    {"id", "family", "shard", "payload_hex", "split", "index"}
)


def _dataset_hash_payload(
    *,
    version: str,
    generator: str,
    seed: int,
    items: tuple[DatasetItem, ...],
) -> dict[str, object]:
    """Build the canonical hash payload fixed by the protocol."""
    return {
        "version": version,
        "generator": generator,
        "seed": seed,
        "items": [_item_payload(item) for item in items],
    }


def _item_payload(item: DatasetItem) -> dict[str, object]:
    """Serialise one item with the protocol's key names and hex payload."""
    return {
        "id": item.item_id,
        "family": item.family,
        "shard": item.shard,
        "payload_hex": item.payload.hex(),
        "split": item.split,
        "index": item.instance_index,
    }


def _manifest_payload(manifest: DatasetManifest) -> dict[str, object]:
    """Serialise a manifest as a canonical-JSON-compatible mapping."""
    manifest = _require_manifest(manifest)
    return {
        "name": manifest.name,
        "version": manifest.version,
        "generator": manifest.generator,
        "seed": manifest.seed,
        "n_items": manifest.n_items,
        "length": manifest.length,
        "families": list(manifest.families),
        "shards": list(manifest.shards),
        "split_counts": {split: manifest.split_counts[split] for split in SPLIT_ORDER},
        "dataset_hash": manifest.dataset_hash,
    }


def _manifest_from_mapping(document: Mapping[str, object]) -> DatasetManifest:
    """Build a manifest from an already schema-checked mapping."""
    return DatasetManifest(
        name=_require_non_empty_str(document["name"], field="name"),
        version=_require_non_empty_str(document["version"], field="version"),
        generator=_require_non_empty_str(document["generator"], field="generator"),
        seed=_require_int(document["seed"], field="seed", minimum=0),
        n_items=_require_int(document["n_items"], field="n_items", minimum=1),
        length=_require_int(document["length"], field="length", minimum=1),
        families=_require_str_tuple(document["families"], field="families"),
        shards=_require_str_tuple(document["shards"], field="shards"),
        split_counts=_require_split_counts(document["split_counts"], field="split_counts"),
        dataset_hash=_require_sha256_hex(document["dataset_hash"], field="dataset_hash"),
    )


# --------------------------------------------------------------------------------------
# Generation helpers
# --------------------------------------------------------------------------------------


def _build_manifest(
    *,
    name: str,
    version: str,
    generator: str,
    seed: int,
    items: Sequence[DatasetItem],
    families: tuple[str, ...],
    shards: tuple[str, ...],
    length: int = ITEM_LENGTH,
) -> DatasetManifest:
    """Compute split counts and the dataset hash, then build the manifest."""
    item_tuple = tuple(items)
    digest = compute_dataset_hash(
        version=version,
        generator=generator,
        seed=seed,
        items=item_tuple,
    )
    return DatasetManifest(
        name=name,
        version=version,
        generator=generator,
        seed=seed,
        n_items=len(item_tuple),
        length=length,
        families=families,
        shards=shards,
        split_counts=_count_splits(item_tuple),
        dataset_hash=digest,
    )


def _count_splits(items: Sequence[DatasetItem]) -> dict[SplitName, int]:
    """Count items per split, always returning all four canonical keys."""
    counts: dict[SplitName, int] = dict.fromkeys(SPLIT_ORDER, 0)
    for item in items:
        counts[item.split] += 1
    return counts


def _instance_splits(
    n_instances: int,
    rng: np.random.Generator,
    *,
    heldout: bool = False,
) -> list[SplitName]:
    """Assign one split per instance index, shuffling before allocation.

    Held-out families receive ``heldout_family`` for every instance. Otherwise the counts from
    :func:`instance_disjoint_counts` are applied to a seeded permutation of the instance indices,
    so split membership does not correlate with the instance construction order.
    """
    n = _require_int(n_instances, field="n_instances", minimum=1)
    if heldout:
        return ["heldout_family"] * n
    counts = instance_disjoint_counts(n)
    order = [int(position) for position in rng.permutation(n)]
    assignment: list[SplitName] = ["train"] * n
    cursor = 0
    for split in _ALLOCATION_ORDER:
        count = counts[split]
        for position in order[cursor : cursor + count]:
            assignment[position] = split
        cursor += count
    return assignment


def _register_payload(used: set[bytes], payload: bytes, *, family: str, index: int) -> None:
    """Validate the size and global uniqueness of a generated payload."""
    if len(payload) != ITEM_LENGTH:
        raise IntegrityError(
            "dataset generator produced a payload of the wrong length",
            {"family": family, "index": index, "byte_length": len(payload)},
        )
    if payload in used:
        raise IntegrityError(
            "dataset generator produced a duplicate payload",
            {"family": family, "index": index, "payload_hex": payload.hex()},
        )
    used.add(payload)


def _collect_unique(
    total: int,
    draw: Callable[[], bytes],
    *,
    used: set[bytes],
    field: str,
) -> list[bytes]:
    """Collect ``total`` distinct 12-byte draws, redrawing collisions deterministically."""
    payloads: list[bytes] = []
    seen: set[bytes] = set()
    attempts = 0
    limit = total * _MAX_DUPLICATE_ATTEMPTS
    while len(payloads) < total:
        attempts += 1
        if attempts > limit:
            raise IntegrityError(
                "exhausted duplicate redraws while generating a shard",
                {"shard": field, "attempts": attempts, "collected": len(payloads)},
            )
        candidate = draw()
        if len(candidate) != ITEM_LENGTH:
            raise IntegrityError(
                "shard builder produced a payload of the wrong length",
                {"shard": field, "byte_length": len(candidate)},
            )
        if candidate in seen or candidate in used:
            continue
        seen.add(candidate)
        payloads.append(candidate)
    return payloads


def _draw_distinct(rng: np.random.Generator, count: int, *, upper: int = 256) -> list[int]:
    """Draw ``count`` distinct integers from ``0..upper - 1`` in seeded order."""
    if count < 1 or count > upper:
        raise ValidationFailure(
            "distinct draw count must lie in 1..upper",
            {"count": count, "upper": upper},
        )
    return [int(value) for value in rng.permutation(upper)[:count]]


# --------------------------------------------------------------------------------------
# Boundary validation helpers
# --------------------------------------------------------------------------------------


def _require_seed(value: object) -> int:
    """Return a validated non-negative seed, rejecting booleans and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "seed must be an integer",
            {"field": "seed", "value_type": type(value).__name__},
        )
    if value < 0 or value > _MAX_SEED:
        raise ValidationFailure(
            "seed must lie between 0 and 2**63 - 1",
            {"field": "seed", "value": value, "maximum": _MAX_SEED},
        )
    return value


def _require_int(value: object, *, field: str, minimum: int = 0) -> int:
    """Return a validated integer >= ``minimum``, rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < minimum:
        raise ValidationFailure(
            f"{field} must be at least {minimum}",
            {"field": field, "value": value, "minimum": minimum},
        )
    return value


def _require_non_empty_str(value: object, *, field: str) -> str:
    """Return a validated non-blank string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationFailure(
            f"{field} must be a non-empty string",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _require_payload(value: object, *, field: str) -> bytes:
    """Return validated non-empty ``bytes`` (``bytearray`` is rejected: payloads are immutable)."""
    if not isinstance(value, bytes) or not value:
        raise ValidationFailure(
            f"{field} must be non-empty bytes",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _require_hex_payload(value: object, *, field: str) -> bytes:
    """Decode a strict, even-length hexadecimal payload."""
    text = _require_non_empty_str(value, field=field)
    if len(text) % 2 != 0 or re.fullmatch(_HEX_PATTERN, text) is None:
        raise ValidationFailure(
            f"{field} must be an even-length hexadecimal string",
            {"field": field, "characters": len(text)},
        )
    return bytes.fromhex(text)


def _require_sha256_hex(value: object, *, field: str) -> str:
    """Return a validated lowercase SHA-256 hex digest."""
    text = _require_non_empty_str(value, field=field)
    if re.fullmatch(_SHA256_PATTERN, text) is None:
        raise ValidationFailure(
            f"{field} must be a 64-character hexadecimal SHA-256 digest",
            {"field": field, "characters": len(text)},
        )
    return text.lower()


def _require_mapping(value: object, *, field: str) -> Mapping[str, object]:
    """Return a mapping with validated string keys, rejecting sequences and bare strings."""
    if not isinstance(value, Mapping):
        raise ValidationFailure(
            f"{field} must be an object",
            {"field": field, "value_type": type(value).__name__},
        )
    normalized: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValidationFailure(
                f"{field} keys must be strings",
                {"field": field, "key_type": type(key).__name__},
            )
        normalized[key] = item
    return normalized


def _require_sequence(value: object, *, field: str) -> list[object]:
    """Return a list of items, rejecting strings, bytes and non-sequences."""
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        raise ValidationFailure(
            f"{field} must be an array",
            {"field": field, "value_type": type(value).__name__},
        )
    return list(value)


def _require_str_tuple(
    value: object,
    *,
    field: str,
    exact_length: int | None = None,
) -> tuple[str, ...]:
    """Return a non-empty tuple of unique non-blank strings."""
    raw = _require_sequence(value, field=field)
    names: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        name = _require_non_empty_str(item, field=f"{field}[{index}]")
        if name in seen:
            raise ValidationFailure(
                f"{field} must not contain duplicates",
                {"field": field, "value": name},
            )
        seen.add(name)
        names.append(name)
    if not names:
        raise ValidationFailure(f"{field} must not be empty", {"field": field})
    if exact_length is not None and len(names) != exact_length:
        raise ValidationFailure(
            f"{field} must contain exactly {exact_length} entries",
            {"field": field, "length": len(names), "expected": exact_length},
        )
    return tuple(names)


def _require_split(value: object, *, field: str) -> SplitName:
    """Return a validated split label."""
    for candidate in SPLIT_ORDER:
        if value == candidate:
            return candidate
    raise ValidationFailure(
        "split must be one of train, val, test, heldout_family",
        {"field": field, "value": value},
    )


def _require_perturbation_kind(value: object, *, field: str) -> PerturbationKind:
    """Return a validated perturbation kind."""
    for candidate in PERTURBATION_KINDS:
        if value == candidate:
            return candidate
    raise ValidationFailure(
        "unknown perturbation kind",
        {"field": field, "value": value, "allowed": list(PERTURBATION_KINDS)},
    )


def _require_split_counts(value: object, *, field: str) -> Mapping[SplitName, int]:
    """Validate a split-count object with all four canonical keys."""
    mapping = _require_mapping(value, field=field)
    counts: dict[SplitName, int] = {}
    for key, item in mapping.items():
        split = _require_split(key, field=f"{field}.keys")
        counts[split] = _require_int(item, field=f"{field}.{split}", minimum=0)
    missing = [split for split in SPLIT_ORDER if split not in counts]
    if missing:
        raise ValidationFailure(
            "split_counts must contain all four split keys",
            {"field": field, "missing": missing},
        )
    return MappingProxyType({split: counts[split] for split in SPLIT_ORDER})


def _require_parameter_scalar(value: object, *, field: str) -> int | float | str:
    """Validate one perturbation parameter scalar."""
    if isinstance(value, bool):
        raise ValidationFailure(
            f"{field} must not be a boolean",
            {"field": field, "value_type": "bool"},
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValidationFailure(
                f"{field} must be finite",
                {"field": field, "value": value},
            )
        return value
    if isinstance(value, str) and value:
        return value
    raise ValidationFailure(
        f"{field} must be an int, a finite float or a non-empty string",
        {"field": field, "value_type": type(value).__name__},
    )


def _require_parameter_value(value: object, *, field: str) -> ParameterValue:
    """Validate one perturbation parameter, freezing lists into tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(
            _require_parameter_scalar(item, field=f"{field}[{index}]")
            for index, item in enumerate(value)
        )
    return _require_parameter_scalar(value, field=field)


def _require_parameters(value: object, *, field: str) -> Mapping[str, ParameterValue]:
    """Validate and freeze a perturbation parameter mapping."""
    mapping = _require_mapping(value, field=field)
    normalized: dict[str, ParameterValue] = {}
    for key, item in mapping.items():
        name = _require_non_empty_str(key, field=f"{field}.keys")
        normalized[name] = _require_parameter_value(item, field=f"{field}.{name}")
    return MappingProxyType(normalized)


def _require_dataset_items(value: object) -> tuple[DatasetItem, ...]:
    """Return a non-empty tuple of :class:`DatasetItem` instances."""
    raw = _require_sequence(value, field="items")
    items: list[DatasetItem] = []
    for index, item in enumerate(raw):
        if not isinstance(item, DatasetItem):
            raise ValidationFailure(
                "items must contain DatasetItem instances",
                {"field": f"items[{index}]", "value_type": type(item).__name__},
            )
        items.append(item)
    if not items:
        raise ValidationFailure("items must not be empty", {"field": "items"})
    return tuple(items)


def _require_manifest(value: object) -> DatasetManifest:
    """Return ``value`` if it is a :class:`DatasetManifest`."""
    if not isinstance(value, DatasetManifest):
        raise ValidationFailure(
            "manifest must be a DatasetManifest",
            {"field": "manifest", "value_type": type(value).__name__},
        )
    return value


def _require_dataset(value: object) -> Dataset:
    """Return ``value`` if it is a :class:`Dataset`."""
    if not isinstance(value, Dataset):
        raise ValidationFailure(
            "value must be a Dataset",
            {"field": "dataset", "value_type": type(value).__name__},
        )
    return value


def _require_perturbation_case(value: object) -> PerturbationCase:
    """Return ``value`` if it is a :class:`PerturbationCase`."""
    if not isinstance(value, PerturbationCase):
        raise ValidationFailure(
            "value must be a PerturbationCase",
            {"field": "case", "value_type": type(value).__name__},
        )
    return value


def _require_perturbation_cases(value: object) -> tuple[PerturbationCase, ...]:
    """Return a non-empty tuple of :class:`PerturbationCase` instances."""
    raw = _require_sequence(value, field="cases")
    cases: list[PerturbationCase] = []
    for index, item in enumerate(raw):
        if not isinstance(item, PerturbationCase):
            raise ValidationFailure(
                "cases must contain PerturbationCase instances",
                {"field": f"cases[{index}]", "value_type": type(item).__name__},
            )
        cases.append(item)
    if not cases:
        raise ValidationFailure("cases must not be empty", {"field": "cases"})
    return tuple(cases)


def _require_json_document(value: object, *, field: str) -> Mapping[str, object]:
    """Decode strict UTF-8 JSON and require a top-level object."""
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationFailure(
                f"{field} must be valid UTF-8",
                {"field": field, "position": exc.start, "reason": exc.reason},
            ) from exc
    elif isinstance(value, str):
        text = value
    else:
        raise ValidationFailure(
            f"{field} must be a JSON string or UTF-8 bytes",
            {"field": field, "value_type": type(value).__name__},
        )
    try:
        document = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValidationFailure(
            f"{field} is not valid JSON",
            {"field": field, "line": exc.lineno, "column": exc.colno, "reason": exc.msg},
        ) from exc
    return _require_mapping(document, field=field)


def _reject_json_constant(constant: str) -> object:
    """Reject ``NaN``/``Infinity``: non-finite numbers have no canonical representation."""
    raise ValidationFailure(
        "non-finite numbers are not permitted in a dataset document",
        {"field": "json", "constant": constant},
    )


def _reject_unknown_keys(
    document: Mapping[str, object],
    *,
    allowed: frozenset[str],
    field: str,
) -> None:
    """Reject missing and unexpected keys, reporting both sets."""
    present = set(document)
    missing = sorted(allowed - present)
    unexpected = sorted(present - allowed)
    if missing or unexpected:
        raise ValidationFailure(
            f"{field} does not match the schema",
            {"field": field, "missing": missing, "unexpected": unexpected},
        )
