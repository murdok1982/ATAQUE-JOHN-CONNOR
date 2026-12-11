"""Unit tests for the dataset generators (JC-050, RESEARCH_PROTOCOL section 6 D1-D3).

These tests pin the four properties the protocol needs before any benchmark may run:

1. **Exact shape** - 12 families x 32 = 384 SPS-1 sequences, 4 shards x 512 = 2048 ByteCorp-1
   sequences, 96 x 6 = 576 Perturb-1 cases, every sequence exactly 12 bytes.
2. **Determinism** - two generations of the same seed are byte-identical and hash-identical, and
   one changed item changes the hash.
3. **Split integrity** - instance-disjoint 70/15/15 counts, no payload shared across splits, and
   the F03/F08/F11 family holdout absent from train/val/test.
4. **Boundaries** - invalid seeds, schemas, payload types and tampered JSON are rejected with
   :class:`ValidationFailure` / :class:`IntegrityError`, never silently accepted.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from typing import Any, cast

import pytest

from john_connor.benchmarks.datasets import (
    AMPLITUDE_SWEEP,
    BENIGN_KINDS,
    BYTECORP1_VERSION,
    BYTECORP_ITEMS_PER_SHARD,
    BYTECORP_SHARDS,
    ITEM_LENGTH,
    PERTURB1_VERSION,
    PERTURB_BASE_ITEMS,
    PERTURB_DIMENSION,
    PERTURBATION_KINDS,
    REPRESENTATION_OPERATION_SPECS,
    SPLIT_ORDER,
    SPS1_FAMILIES,
    SPS1_FAMILY_CODES,
    SPS1_HELDOUT_FAMILIES,
    SPS1_HELDOUT_FAMILY_CODES,
    SPS1_INSTANCES_PER_FAMILY,
    SPS1_VERSION,
    Dataset,
    DatasetItem,
    DatasetManifest,
    PerturbationBattery,
    assert_no_leakage,
    compute_dataset_hash,
    dataset_from_json,
    dataset_to_json,
    from_json,
    generate_bytecorp1,
    generate_perturb1,
    generate_sps1,
    instance_disjoint_counts,
    representation_operation,
    to_json,
    verify_dataset_hash,
)
from john_connor.core.errors import IntegrityError, ValidationFailure

pytestmark = pytest.mark.unit

SEED = 20261211
_SHA256 = re.compile(r"[0-9a-f]{64}")


@pytest.fixture(scope="module")
def sps1() -> Dataset:
    return generate_sps1()


@pytest.fixture(scope="module")
def bytecorp() -> Dataset:
    return generate_bytecorp1()


@pytest.fixture(scope="module")
def perturb() -> PerturbationBattery:
    return generate_perturb1()


def _novel_payload(base: bytes, existing: set[bytes]) -> bytes:
    """Return a 12-byte payload that differs from ``base`` and is absent from ``existing``."""
    for value in range(256):
        candidate = bytes([value]) + base[1:]
        if candidate not in existing:
            return candidate
    raise AssertionError("cannot build a novel 12-byte payload")


# --------------------------------------------------------------------------------------
# D1 - SPS-1 shape, construction and splits
# --------------------------------------------------------------------------------------


def test_sps1_exact_shape(sps1: Dataset) -> None:
    assert len(sps1) == 384
    assert len(sps1.items) == 12 * SPS1_INSTANCES_PER_FAMILY
    assert sps1.manifest.name == "SPS-1"
    assert sps1.manifest.version == SPS1_VERSION == "1"
    assert sps1.manifest.generator == "generate_sps1"
    assert sps1.manifest.seed == SEED
    assert sps1.manifest.n_items == 384
    assert sps1.manifest.length == ITEM_LENGTH == 12
    assert sps1.manifest.families == SPS1_FAMILIES
    assert len(sps1.manifest.families) == 12
    assert sps1.manifest.shards == ("sps1",)
    assert all(len(item.payload) == 12 for item in sps1.items)
    assert all(item.shard == "sps1" for item in sps1.items)
    assert all(item.split in SPLIT_ORDER for item in sps1.items)
    assert Counter(item.family for item in sps1.items) == Counter(
        dict.fromkeys(SPS1_FAMILIES, SPS1_INSTANCES_PER_FAMILY)
    )
    assert set(SPS1_FAMILY_CODES) == {f"F{index:02d}" for index in range(1, 13)}
    assert tuple(SPS1_FAMILY_CODES.values()) == SPS1_FAMILIES


def test_sps1_family_constructions(sps1: Dataset) -> None:
    by_family: dict[str, list[bytes]] = {}
    for item in sps1.items:
        by_family.setdefault(item.family, []).append(item.payload)

    for payload in by_family["single_repeat"]:
        assert len(set(payload)) == 1
    for payload in by_family["period_2"]:
        assert payload[:2] * 6 == payload
        assert payload[0] != payload[1]
    for payload in by_family["period_3"]:
        assert payload[:3] * 4 == payload
        assert len(set(payload[:3])) == 3
    for payload in by_family["period_4"]:
        assert payload[:4] * 3 == payload
        assert len(set(payload[:4])) == 4
    for payload in by_family["ascending_run"]:
        assert all((payload[index + 1] - payload[index]) % 256 == 1 for index in range(11))
    for payload in by_family["descending_run"]:
        assert all((payload[index + 1] - payload[index]) % 256 == 255 for index in range(11))
    for payload in by_family["mirror"]:
        assert payload[:6] == payload[6:][::-1]
    for payload in by_family["nested"]:
        assert payload[:3] == b"([{"
        assert payload[9:] == b"}])"
        assert not set(payload[3:9]) & {40, 91, 123, 41, 93, 125}
    for payload in by_family["alternating_class"]:
        assert all(32 <= payload[position] <= 126 for position in range(0, 12, 2))
        assert all(
            payload[position] < 32 or payload[position] > 126 for position in range(1, 12, 2)
        )
    for payload in by_family["arithmetic_stride"]:
        assert all((payload[index + 1] - payload[index]) % 256 == 7 for index in range(11))
    for payload in by_family["block_repeat"]:
        assert payload[:3] == payload[3:6] == payload[6:9] == payload[9:12]
        assert payload[0] != payload[1]
    assert len(set(by_family["uniform_random"])) == SPS1_INSTANCES_PER_FAMILY


def test_sps1_split_counts_and_instance_allocation(sps1: Dataset) -> None:
    assert dict(sps1.manifest.split_counts) == {
        "train": 198,
        "val": 45,
        "test": 45,
        "heldout_family": 96,
    }
    assert Counter(item.split for item in sps1.items) == {
        "train": 198,
        "val": 45,
        "test": 45,
        "heldout_family": 96,
    }
    per_family_splits = Counter((item.family, item.split) for item in sps1.items)
    for family in SPS1_FAMILIES:
        if family in SPS1_HELDOUT_FAMILIES:
            assert per_family_splits[(family, "heldout_family")] == 32
            assert per_family_splits[(family, "train")] == 0
            assert per_family_splits[(family, "val")] == 0
            assert per_family_splits[(family, "test")] == 0
        else:
            assert per_family_splits[(family, "train")] == 22
            assert per_family_splits[(family, "val")] == 5
            assert per_family_splits[(family, "test")] == 5


def test_sps1_family_disjoint_holdout(sps1: Dataset) -> None:
    assert SPS1_HELDOUT_FAMILY_CODES == ("F03", "F08", "F11")
    assert set(SPS1_HELDOUT_FAMILIES) == {"period_3", "nested", "uniform_random"}
    evaluation = [item for item in sps1.items if item.split != "heldout_family"]
    heldout = [item for item in sps1.items if item.split == "heldout_family"]
    assert len(heldout) == 96
    assert {item.family for item in heldout} == SPS1_HELDOUT_FAMILIES
    assert not {item.family for item in evaluation} & SPS1_HELDOUT_FAMILIES
    assert sps1.by_split("heldout_family") == tuple(heldout)
    assert len(sps1.by_split("train")) == 198


def test_sps1_uses_every_byte_value(sps1: Dataset) -> None:
    used = set().union(*(set(item.payload) for item in sps1.items))
    assert used == set(range(256))


def test_sps1_ids_and_payloads_are_unique_and_leak_free(sps1: Dataset) -> None:
    item_ids = [item.item_id for item in sps1.items]
    payloads = [item.payload for item in sps1.items]
    assert len(set(item_ids)) == len(item_ids) == 384
    assert len(set(payloads)) == len(payloads) == 384
    assert item_ids[0] == "sps1:F01:00"
    assert item_ids[-1] == "sps1:F12:31"
    assert_no_leakage(sps1)


def test_sps1_is_deterministic(sps1: Dataset) -> None:
    second = generate_sps1()
    assert second == sps1
    assert second.manifest == sps1.manifest
    assert second.manifest.dataset_hash == sps1.manifest.dataset_hash
    assert dataset_to_json(second) == dataset_to_json(sps1)
    assert verify_dataset_hash(sps1)
    assert _SHA256.fullmatch(sps1.manifest.dataset_hash)


def test_sps1_hash_changes_when_one_item_changes(sps1: Dataset) -> None:
    original = sps1.items[0]
    existing = {item.payload for item in sps1.items}
    tampered_items = (replace(original, payload=_novel_payload(original.payload, existing)),)
    tampered_items += sps1.items[1:]
    tampered = replace(sps1, items=tampered_items)

    assert not verify_dataset_hash(tampered)
    original_hash = compute_dataset_hash(
        version=sps1.manifest.version,
        generator=sps1.manifest.generator,
        seed=sps1.manifest.seed,
        items=sps1.items,
    )
    tampered_hash = compute_dataset_hash(
        version=tampered.manifest.version,
        generator=tampered.manifest.generator,
        seed=tampered.manifest.seed,
        items=tampered.items,
    )
    assert original_hash == sps1.manifest.dataset_hash
    assert tampered_hash != original_hash


def test_sps1_different_seed_changes_hash() -> None:
    first = generate_sps1(SEED)
    second = generate_sps1(SEED + 1)
    assert first.manifest.dataset_hash != second.manifest.dataset_hash
    assert verify_dataset_hash(second)


def test_leakage_detection_rejects_cross_split_payload(sps1: Dataset) -> None:
    train_item = next(item for item in sps1.items if item.split == "train")
    test_item = next(item for item in sps1.items if item.split == "test")
    tampered_items = tuple(
        replace(item, payload=test_item.payload) if item.item_id == train_item.item_id else item
        for item in sps1.items
    )
    tampered = replace(sps1, items=tampered_items)
    with pytest.raises(ValidationFailure, match="crosses a split boundary"):
        assert_no_leakage(tampered)


def test_leakage_detection_rejects_duplicate_inside_a_split(sps1: Dataset) -> None:
    train_items = [item for item in sps1.items if item.split == "train"]
    first, second = train_items[0], train_items[1]
    tampered_items = tuple(
        replace(item, payload=first.payload) if item.item_id == second.item_id else item
        for item in sps1.items
    )
    tampered = replace(sps1, items=tampered_items)
    with pytest.raises(ValidationFailure, match="inside one split"):
        assert_no_leakage(tampered)


# --------------------------------------------------------------------------------------
# Split allocation helper
# --------------------------------------------------------------------------------------


def test_instance_disjoint_counts_reproduces_protocol_numbers() -> None:
    assert instance_disjoint_counts(32) == {"train": 22, "val": 5, "test": 5}
    assert instance_disjoint_counts(384) == {"train": 268, "val": 58, "test": 58}
    assert instance_disjoint_counts(512) == {"train": 358, "val": 77, "test": 77}
    for n in (1, 2, 5, 31, 32, 383, 384, 2048):
        counts = instance_disjoint_counts(n)
        assert sum(counts.values()) == n
        assert counts["test"] >= 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_instances": 0}, "n_instances"),
        ({"n_instances": True}, "n_instances"),
        ({"n_instances": 32, "train_weight": 0}, "train_weight"),
        ({"n_instances": 32, "track": 1}, "unexpected"),
    ],
)
def test_instance_disjoint_counts_rejects_bad_input(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises((ValidationFailure, TypeError), match=message):
        instance_disjoint_counts(**kwargs)


# --------------------------------------------------------------------------------------
# D2 - ByteCorp-1
# --------------------------------------------------------------------------------------


def test_bytecorp_exact_shape_and_shards(bytecorp: Dataset) -> None:
    assert len(bytecorp) == 2048
    assert bytecorp.manifest.name == "ByteCorp-1"
    assert bytecorp.manifest.version == BYTECORP1_VERSION == "1"
    assert bytecorp.manifest.generator == "generate_bytecorp1"
    assert bytecorp.manifest.n_items == 2048
    assert bytecorp.manifest.length == ITEM_LENGTH
    assert bytecorp.manifest.families == BYTECORP_SHARDS
    assert bytecorp.manifest.shards == BYTECORP_SHARDS
    assert len(BYTECORP_SHARDS) == 4
    assert Counter(item.shard for item in bytecorp.items) == Counter(
        dict.fromkeys(BYTECORP_SHARDS, BYTECORP_ITEMS_PER_SHARD)
    )
    assert all(item.family == item.shard for item in bytecorp.items)
    assert all(len(item.payload) == ITEM_LENGTH for item in bytecorp.items)
    assert all(item.instance_index in range(BYTECORP_ITEMS_PER_SHARD) for item in bytecorp.items)


def test_bytecorp_split_counts_per_shard(bytecorp: Dataset) -> None:
    assert dict(bytecorp.manifest.split_counts) == {
        "train": 1432,
        "val": 308,
        "test": 308,
        "heldout_family": 0,
    }
    for shard in BYTECORP_SHARDS:
        counts = Counter(item.split for item in bytecorp.items if item.shard == shard)
        assert counts == {"train": 358, "val": 77, "test": 77}


def test_bytecorp_payloads_are_unique_and_leak_free(bytecorp: Dataset) -> None:
    payloads = [item.payload for item in bytecorp.items]
    item_ids = [item.item_id for item in bytecorp.items]
    assert len(set(payloads)) == len(payloads) == 2048
    assert len(set(item_ids)) == len(item_ids) == 2048
    assert item_ids[0] == "bytecorp1:printable_ascii:000"
    assert item_ids[-1] == "bytecorp1:low_entropy_repeat:511"
    assert_no_leakage(bytecorp)
    assert verify_dataset_hash(bytecorp)


def test_bytecorp_is_deterministic(bytecorp: Dataset) -> None:
    second = generate_bytecorp1(SEED)
    assert second == bytecorp
    assert second.manifest.dataset_hash == bytecorp.manifest.dataset_hash


# --------------------------------------------------------------------------------------
# D3 - Perturb-1
# --------------------------------------------------------------------------------------


def test_perturb_exact_shape_and_ground_truth(perturb: PerturbationBattery) -> None:
    assert perturb.version == PERTURB1_VERSION == "1"
    assert perturb.seed == SEED
    assert len(perturb.base_item_ids) == PERTURB_BASE_ITEMS == 96
    assert len(set(perturb.base_item_ids)) == 96
    assert len(perturb.cases) == 96 * len(PERTURBATION_KINDS) == 576
    assert len({case.case_id for case in perturb.cases}) == 576
    assert Counter(case.kind for case in perturb.cases) == dict.fromkeys(PERTURBATION_KINDS, 96)
    assert all(len(case.payload) == ITEM_LENGTH for case in perturb.cases)
    assert all(case.base_item_id in set(perturb.base_item_ids) for case in perturb.cases)
    assert all(case.ground_truth == "benign" for case in perturb.cases if case.kind in BENIGN_KINDS)
    assert all(
        case.ground_truth == "perturbed" for case in perturb.cases if case.kind not in BENIGN_KINDS
    )
    per_base = Counter(case.base_item_id for case in perturb.cases)
    assert set(per_base.values()) == {len(PERTURBATION_KINDS)}
    assert perturb.cases[0].case_id == "perturb1:000:mean_shift"
    assert perturb.cases[-1].case_id == "perturb1:095:truncated_reordered"


def test_perturb_samples_eight_base_items_per_family(
    sps1: Dataset, perturb: PerturbationBattery
) -> None:
    by_id = {item.item_id: item for item in sps1.items}
    families = Counter(by_id[item_id].family for item_id in perturb.base_item_ids)
    assert families == dict.fromkeys(SPS1_FAMILIES, 8)
    assert len(perturb.base_item_ids) == 96


def test_perturb_payloads_and_parameters(sps1: Dataset, perturb: PerturbationBattery) -> None:
    by_id = {item.item_id: item for item in sps1.items}
    for case in perturb.cases:
        base = by_id[case.base_item_id]
        if case.kind in {"replay", "mean_shift", "gaussian_noise", "dimension_permutation"}:
            assert case.payload == base.payload
        elif case.kind == "semantic_substitution":
            assert case.payload != base.payload
            assert case.parameters["source_family"] != case.parameters["base_family"]
            source = by_id[cast(str, case.parameters["source_item_id"])]
            assert case.payload == source.payload
            assert source.family == case.parameters["source_family"]
        else:
            expected = base.payload[3:] + base.payload[:3][::-1]
            assert case.payload == expected
            assert case.parameters["target_length"] == ITEM_LENGTH
            assert case.parameters["truncated_prefix_bytes"] == 3
            assert case.parameters["reordered_indices"] == (
                *range(3, 12),
                2,
                1,
                0,
            )


def test_perturb_kind_specific_parameters(perturb: PerturbationBattery) -> None:
    for case in perturb.cases:
        if case.kind == "mean_shift":
            assert case.parameters["amplitudes_sigma"] == AMPLITUDE_SWEEP
        elif case.kind == "gaussian_noise":
            assert case.parameters["matched_norm"] == "base_l2"
            assert case.parameters["distribution"] == "isotropic_gaussian"
        elif case.kind == "dimension_permutation":
            assert case.parameters["dimension"] == PERTURB_DIMENSION == 64
            assert case.parameters["target"] == "hidden_dimension_indices"
            assert case.parameters["byte_permutation"] == 0
            assert isinstance(case.parameters["permutation_seed"], int)
        elif case.kind == "replay":
            assert case.parameters["exact_copy"] == 1


def test_perturb_is_deterministic(perturb: PerturbationBattery) -> None:
    second = generate_perturb1(SEED)
    assert second == perturb
    assert second.cases == perturb.cases


@pytest.mark.parametrize("kind", PERTURBATION_KINDS)
def test_representation_operation_specs(kind: str, perturb: PerturbationBattery) -> None:
    case = next(case for case in perturb.cases if case.kind == kind)
    operation = representation_operation(case)
    assert operation.kind == kind
    assert operation.specification == REPRESENTATION_OPERATION_SPECS[cast(Any, kind)]
    assert operation.specification
    assert dict(operation.parameters) == dict(case.parameters)


def test_representation_operation_rejects_non_case() -> None:
    with pytest.raises(ValidationFailure, match="PerturbationCase"):
        representation_operation(cast(Any, "mean_shift"))


# --------------------------------------------------------------------------------------
# Hash and JSON round trips
# --------------------------------------------------------------------------------------


def test_manifest_json_round_trip(sps1: Dataset) -> None:
    text = to_json(sps1.manifest)
    assert text == to_json(sps1.manifest)
    restored = from_json(text)
    assert restored == sps1.manifest
    assert restored.dataset_hash == sps1.manifest.dataset_hash
    assert from_json(text.encode("utf-8")) == sps1.manifest
    assert json.loads(text)["dataset_hash"] == sps1.manifest.dataset_hash


def test_dataset_json_round_trip(bytecorp: Dataset) -> None:
    text = dataset_to_json(bytecorp)
    restored = dataset_from_json(text)
    assert restored == bytecorp
    assert verify_dataset_hash(restored)
    assert restored.manifest.dataset_hash == bytecorp.manifest.dataset_hash
    assert dataset_to_json(restored) == text


def test_dataset_json_tamper_is_rejected(bytecorp: Dataset) -> None:
    document = json.loads(dataset_to_json(bytecorp))
    existing = {item.payload for item in bytecorp.items}
    original = bytes.fromhex(document["items"][0]["payload_hex"])
    document["items"][0]["payload_hex"] = _novel_payload(original, existing).hex()
    with pytest.raises(IntegrityError, match="manifest hash"):
        dataset_from_json(json.dumps(document))


def test_dataset_manifest_cannot_be_mutated(sps1: Dataset) -> None:
    with pytest.raises(Exception, match="cannot assign to field"):
        sps1.manifest.name = "other"  # type: ignore[misc]
    with pytest.raises(Exception, match="cannot assign to field"):
        sps1.items[0].split = "test"  # type: ignore[misc]


# --------------------------------------------------------------------------------------
# Boundary validation
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad_seed", [True, -1, 2**63, "20261211", 2026.0, None])
def test_generators_reject_invalid_seeds(bad_seed: object) -> None:
    for generator in (generate_sps1, generate_bytecorp1, generate_perturb1):
        with pytest.raises(ValidationFailure, match="seed"):
            generator(cast(Any, bad_seed))


def test_from_json_rejects_malformed_documents(sps1: Dataset) -> None:
    valid = json.loads(to_json(sps1.manifest))

    def document_with(**updates: object) -> str:
        merged = dict(valid)
        merged.update(updates)
        return json.dumps(merged)

    missing_name = dict(valid)
    del missing_name["name"]
    missing_shards = dict(valid)
    del missing_shards["shards"]
    bad_hash = dict(valid)
    bad_hash["dataset_hash"] = "zz" * 32
    bad_counts = dict(valid)
    bad_counts["split_counts"] = {"train": 384}

    bad_documents = [
        "{not json",
        "[]",
        document_with(extra_field=1),
        json.dumps(missing_name),
        json.dumps(missing_shards),
        document_with(n_items=384.0),
        document_with(seed=-1),
        document_with(length=0),
        document_with(dataset_hash="a" * 63),
        json.dumps(bad_hash),
        json.dumps(bad_counts),
        document_with(name=7),
        '{"name":"x","seed":NaN}',
    ]
    for bad_document in bad_documents:
        with pytest.raises(ValidationFailure):
            from_json(bad_document)

    with pytest.raises(ValidationFailure, match="UTF-8"):
        from_json(b"\xff\xfe")
    with pytest.raises(ValidationFailure, match="JSON string"):
        from_json(cast(Any, 42))


def test_dataset_from_json_rejects_item_schema_errors(sps1: Dataset) -> None:
    document = json.loads(dataset_to_json(sps1))
    first = dict(document["items"][0])
    first["extra"] = "nope"
    document["items"][0] = first
    with pytest.raises(ValidationFailure, match="schema"):
        dataset_from_json(json.dumps(document))

    document = json.loads(dataset_to_json(sps1))
    document["items"][0]["payload_hex"] = "xyz"
    with pytest.raises(ValidationFailure, match="hexadecimal"):
        dataset_from_json(json.dumps(document))

    document = json.loads(dataset_to_json(sps1))
    document["items"][0]["split"] = "eval"
    with pytest.raises(ValidationFailure, match="split"):
        dataset_from_json(json.dumps(document))


def test_dataset_item_boundary_validation() -> None:
    good = DatasetItem(
        item_id="x:1",
        family="f",
        shard="s",
        payload=b"0123456789ab",
        split="train",
        instance_index=0,
    )
    assert good.payload == b"0123456789ab"

    with pytest.raises(ValidationFailure, match="instance_index"):
        DatasetItem(
            item_id="x:2",
            family="f",
            shard="s",
            payload=b"0123456789ab",
            split="train",
            instance_index=-1,
        )
    with pytest.raises(ValidationFailure, match="split"):
        DatasetItem(
            item_id="x:3",
            family="f",
            shard="s",
            payload=b"0123456789ab",
            split=cast(Any, "eval"),
            instance_index=0,
        )
    with pytest.raises(ValidationFailure, match="payload"):
        DatasetItem(
            item_id="x:4",
            family="f",
            shard="s",
            payload=cast(Any, bytearray(b"0123456789ab")),
            split="train",
            instance_index=0,
        )
    with pytest.raises(ValidationFailure, match="item_id"):
        DatasetItem(
            item_id="",
            family="f",
            shard="s",
            payload=b"0123456789ab",
            split="train",
            instance_index=0,
        )


def test_manifest_rejects_inconsistent_counts(sps1: Dataset) -> None:
    with pytest.raises(ValidationFailure, match="sum"):
        replace(sps1.manifest, split_counts={"train": 1, "val": 0, "test": 0, "heldout_family": 0})
    with pytest.raises(ValidationFailure, match="duplicates"):
        replace(sps1.manifest, families=("single_repeat", "single_repeat"))


def test_dataset_manifest_requires_all_splits(sps1: Dataset) -> None:
    partial = {"train": 198, "val": 45, "test": 45}
    with pytest.raises(ValidationFailure, match="four split keys"):
        replace(sps1.manifest, split_counts=partial)


def test_dataset_rejects_wrong_length_items(sps1: Dataset) -> None:
    shortened = (replace(sps1.items[0], payload=b"short"), *sps1.items[1:])
    with pytest.raises(ValidationFailure, match="payload length"):
        replace(sps1, items=shortened)


def test_dataset_requires_unique_item_ids(sps1: Dataset) -> None:
    duplicated = (sps1.items[0], replace(sps1.items[1], item_id=sps1.items[0].item_id))
    duplicated += sps1.items[2:]
    with pytest.raises(ValidationFailure, match="unique"):
        replace(sps1, items=duplicated)


def test_dataset_manifest_rejects_bad_dataset_hash(sps1: Dataset) -> None:
    with pytest.raises(ValidationFailure, match="SHA-256"):
        replace(sps1.manifest, dataset_hash="not-a-digest")


def test_verify_dataset_hash_rejects_wrong_manifest_hash(sps1: Dataset) -> None:
    tampered = replace(sps1, manifest=replace(sps1.manifest, dataset_hash="0" * 64))
    assert not verify_dataset_hash(tampered)


# --------------------------------------------------------------------------------------
# Package surface
# --------------------------------------------------------------------------------------


def test_benchmarks_package_reexports_datasets() -> None:
    from john_connor import benchmarks

    assert benchmarks.generate_sps1 is generate_sps1
    assert benchmarks.generate_bytecorp1 is generate_bytecorp1
    assert benchmarks.generate_perturb1 is generate_perturb1
    assert benchmarks.Dataset is Dataset
    assert benchmarks.DatasetItem is DatasetItem
    assert benchmarks.DatasetManifest is DatasetManifest
    assert "generate_sps1" in benchmarks.__all__
