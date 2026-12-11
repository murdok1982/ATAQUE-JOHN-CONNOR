"""Pairwise compatibility verdicts between two registered models (REQ-10, threat ``T-05``).

The question this module answers is deliberately narrow: *given the two fingerprints the registry
already measured, can these models exchange a latent representation, can their weights be swapped,
and exactly why not?* It reads nothing from disk and downloads nothing; the inputs are domain
records, the output is a pure decision with explicit reasons.

Truth table
-----------
Evaluated top to bottom; the first matching row wins.

| weights | hidden | family + arch | experts/layers/vocab | verdict | representation | swappable |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| equal | any | any | any | `IDENTICAL` | yes | **yes** |
| differs | **differs** | any | any | `INCOMPATIBLE` | no | no |
| differs | equal | **same** | all equal | `SAME_FAMILY_COMPATIBLE` | yes | no |
| differs | equal | **same** | any differs | `REPRESENTATION_ONLY` | yes | no |
| differs | equal | **different** | any | `REPRESENTATION_ONLY` | yes | no |

Column meanings: ``weights`` is the ``weights_digest`` comparison, ``hidden`` the ``hidden_size``
comparison, ``family + arch`` the pair ``(family, architecture)``, and ``experts/layers/vocab`` the
three shape axes (``num_experts``, ``num_layers``, ``vocab_size``). ``representation`` is
``compatible_for_representation`` and ``swappable`` is ``weight_swappable``.

Orthogonal rule: `PROVENANCE_UNVERIFIED` is appended whenever either model's `provenance_status` is
not `DECLARED`/`VERIFIED`. It is a report-level caveat (the subject checkpoints are `EXPERIMENTAL`);
it never changes the verdict and never blocks representation compatibility.

Why hidden size is fatal but expert count is not
------------------------------------------------
A latent vector of width 64 cannot be decoded by a model expecting width 128 - there is no mapping
to learn, the spaces do not even have the same cardinality, and an adapter would have to invent
information. One extra expert changes capacity and parameter count but leaves the residual stream
width intact, so a representation can still be exchanged (with an adapter to align it); the weights
themselves cannot be swapped because the expert tensors differ in count.

`dtype` is not an axis in v1: captures are normalised to `float32` before they are described in an
envelope, so a `float16` checkpoint does not change whether representations are comparable.

What this module does **not** claim
-----------------------------------
A `REPRESENTATION_ONLY` verdict says the shapes admit a mapping; it says nothing about whether the
mapping is meaningful. That is an empirical question answered by the held-out alignment metrics of
`RESEARCH_PROTOCOL.md`, with baselines, never by a schema check.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from john_connor.models.entities import ArchitectureSpec, ModelRecord, ProvenanceStatus

__all__ = [
    "DIMENSION_KEYS",
    "CompatibilityReason",
    "CompatibilityReport",
    "CompatibilityVerdict",
    "assess_compatibility",
]

#: The dimension keys every report carries, in a stable order (API/UI contract).
DIMENSION_KEYS: Final[tuple[str, ...]] = (
    "src_hidden_size",
    "dst_hidden_size",
    "src_num_layers",
    "dst_num_layers",
    "src_vocab_size",
    "dst_vocab_size",
    "src_num_experts",
    "dst_num_experts",
)

#: Provenance tiers that count as backed by evidence. Anything below these adds
#: ``PROVENANCE_UNVERIFIED`` to the report; the caveat is mandatory but never blocking.
_VERIFIED_TIERS: Final[frozenset[ProvenanceStatus]] = frozenset(
    {ProvenanceStatus.DECLARED, ProvenanceStatus.VERIFIED}
)


class CompatibilityVerdict(StrEnum):
    """How far a pair of models can be used together."""

    #: Byte-identical weights: the pair is the same subject registered twice.
    IDENTICAL = "IDENTICAL"
    #: Same family, architecture and residual width with matching expert/layer/vocab counts, but
    #: different weights: representations are directly comparable, weights are not swappable.
    SAME_FAMILY_COMPATIBLE = "SAME_FAMILY_COMPATIBLE"
    #: Residual width matches but the geometry differs (expert count, depth, vocabulary or
    #: architecture): an adapter/mapping is required before representations can be compared.
    REPRESENTATION_ONLY = "REPRESENTATION_ONLY"
    #: The residual widths differ, so no representation mapping exists.
    INCOMPATIBLE = "INCOMPATIBLE"


class CompatibilityReason(StrEnum):
    """The exact, machine-readable reasons behind a verdict."""

    SAME_WEIGHTS = "SAME_WEIGHTS"
    SAME_FAMILY = "SAME_FAMILY"
    SAME_ARCHITECTURE = "SAME_ARCHITECTURE"
    EXPERT_COUNT_DIFFERS = "EXPERT_COUNT_DIFFERS"
    HIDDEN_SIZE_DIFFERS = "HIDDEN_SIZE_DIFFERS"
    VOCAB_SIZE_DIFFERS = "VOCAB_SIZE_DIFFERS"
    LAYER_COUNT_DIFFERS = "LAYER_COUNT_DIFFERS"
    CROSS_ARCHITECTURE = "CROSS_ARCHITECTURE"
    ADAPTER_REQUIRED = "ADAPTER_REQUIRED"
    PROVENANCE_UNVERIFIED = "PROVENANCE_UNVERIFIED"


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Immutable compatibility decision for one ordered model pair.

    Attributes:
        verdict: The verdict (see :class:`CompatibilityVerdict`).
        reasons: Reasons in canonical :class:`CompatibilityReason` order; never empty.
        dimensions: The eight measured dimensions of the pair (``DIMENSION_KEYS``);
            ``*_num_experts`` is ``None`` for a dense model.
        compatible_for_representation: Whether a latent representation of the source model can be
            consumed by the destination model at all (directly or through an adapter).
        weight_swappable: Whether the destination can load the source's weights unmodified.
    """

    verdict: CompatibilityVerdict
    reasons: tuple[CompatibilityReason, ...]
    dimensions: Mapping[str, int | None]
    compatible_for_representation: bool
    weight_swappable: bool


def assess_compatibility(src: ModelRecord, dst: ModelRecord) -> CompatibilityReport:
    """Return the compatibility verdict for ``src -> dst`` with explicit reasons.

    The verdict is symmetric for the dimensions involved; the pair is ordered only because callers
    reason about a source and a destination. Identical weight digests are checked first: they are
    the strongest possible evidence and they outrank every architectural comparison.

    Args:
        src: The source model record.
        dst: The destination model record.

    Returns:
        A frozen :class:`CompatibilityReport`.
    """
    dimensions = _dimensions(src, dst)
    reasons: set[CompatibilityReason] = set()
    if src.fingerprint.weights_digest == dst.fingerprint.weights_digest:
        reasons.add(CompatibilityReason.SAME_WEIGHTS)
        return _build_report(
            CompatibilityVerdict.IDENTICAL,
            reasons,
            dimensions,
            src=src,
            dst=dst,
            compatible_for_representation=True,
            weight_swappable=True,
        )

    src_arch = src.architecture
    dst_arch = dst.architecture

    if src_arch.hidden_size != dst_arch.hidden_size:
        reasons.add(CompatibilityReason.HIDDEN_SIZE_DIFFERS)
        reasons.add(CompatibilityReason.ADAPTER_REQUIRED)
        return _build_report(
            CompatibilityVerdict.INCOMPATIBLE,
            reasons,
            dimensions,
            src=src,
            dst=dst,
            compatible_for_representation=False,
            weight_swappable=False,
        )

    same_family = src_arch.family == dst_arch.family
    same_architecture = src_arch.architecture == dst_arch.architecture

    if same_family and same_architecture:
        reasons.add(CompatibilityReason.SAME_FAMILY)
        reasons.add(CompatibilityReason.SAME_ARCHITECTURE)
        shape_differs = _add_shape_differences(src_arch, dst_arch, reasons)
        verdict = (
            CompatibilityVerdict.REPRESENTATION_ONLY
            if shape_differs
            else CompatibilityVerdict.SAME_FAMILY_COMPATIBLE
        )
        return _build_report(
            verdict,
            reasons,
            dimensions,
            src=src,
            dst=dst,
            compatible_for_representation=True,
            weight_swappable=False,
        )

    reasons.add(CompatibilityReason.CROSS_ARCHITECTURE)
    reasons.add(CompatibilityReason.ADAPTER_REQUIRED)
    _add_shape_differences(src_arch, dst_arch, reasons)
    return _build_report(
        CompatibilityVerdict.REPRESENTATION_ONLY,
        reasons,
        dimensions,
        src=src,
        dst=dst,
        compatible_for_representation=True,
        weight_swappable=False,
    )


def _add_shape_differences(
    src_arch: ArchitectureSpec,
    dst_arch: ArchitectureSpec,
    reasons: set[CompatibilityReason],
) -> bool:
    """Add one reason per differing shape axis and report whether any differed."""
    differs = False
    if src_arch.num_experts != dst_arch.num_experts:
        reasons.add(CompatibilityReason.EXPERT_COUNT_DIFFERS)
        differs = True
    if src_arch.num_layers != dst_arch.num_layers:
        reasons.add(CompatibilityReason.LAYER_COUNT_DIFFERS)
        differs = True
    if src_arch.vocab_size != dst_arch.vocab_size:
        reasons.add(CompatibilityReason.VOCAB_SIZE_DIFFERS)
        differs = True
    return differs


def _dimensions(src: ModelRecord, dst: ModelRecord) -> Mapping[str, int | None]:
    """Return the eight measured dimensions of the pair, as an immutable mapping."""
    return MappingProxyType(
        {
            "src_hidden_size": src.architecture.hidden_size,
            "dst_hidden_size": dst.architecture.hidden_size,
            "src_num_layers": src.architecture.num_layers,
            "dst_num_layers": dst.architecture.num_layers,
            "src_vocab_size": src.architecture.vocab_size,
            "dst_vocab_size": dst.architecture.vocab_size,
            "src_num_experts": src.architecture.num_experts,
            "dst_num_experts": dst.architecture.num_experts,
        }
    )


def _build_report(
    verdict: CompatibilityVerdict,
    reasons: set[CompatibilityReason],
    dimensions: Mapping[str, int | None],
    *,
    src: ModelRecord,
    dst: ModelRecord,
    compatible_for_representation: bool,
    weight_swappable: bool,
) -> CompatibilityReport:
    """Assemble the report, adding the provenance caveat and canonical reason order."""
    if src.provenance_status not in _VERIFIED_TIERS or dst.provenance_status not in _VERIFIED_TIERS:
        reasons.add(CompatibilityReason.PROVENANCE_UNVERIFIED)
    canonical = tuple(reason for reason in CompatibilityReason if reason in reasons)
    return CompatibilityReport(
        verdict=verdict,
        reasons=canonical,
        dimensions=dimensions,
        compatible_for_representation=compatible_for_representation,
        weight_swappable=weight_swappable,
    )
