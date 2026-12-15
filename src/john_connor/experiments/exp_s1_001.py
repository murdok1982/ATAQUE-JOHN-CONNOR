"""EXP-S1-001 — byte-level latent transfer ``moe_v7`` → ``moe_v8`` (JC-092..094).

The experiment is executed end to end on CPU:

1. ensure both local checkpoints are registered (ingesting read-only from the configured model
   root when the registry is empty);
2. generate the deterministic SPS-1 dataset and verify its hash/leakage invariants;
3. capture layer-2 hidden states for both models in batches with the reversible extractor;
4. centre both spaces with **train-only** statistics;
5. fit all five adapter families on the train rows and evaluate them on the instance-disjoint test
   split and the family-disjoint holdout;
6. compute B1 (random-init), B3 (dimension permutation) and B4 (identity) controls;
7. run the decoder benchmark (H3, baselines B2-B6, bootstrap CIs);
8. run the calibrated Perturb-1 defense evaluation (H5/H6);
9. persist the pre-registered manifest, report, metrics JSON and SVG figures.

Scientific honesty: every output is ``EXPERIMENTAL``; the report carries all eight mandated
limitations. The experiment never modifies an earlier report directory and never fabricates a
subject: a missing local checkpoint is a typed failure, not a synthetic substitute.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt

from john_connor import __version__
from john_connor.adapters.affine import AffineAdapter
from john_connor.adapters.identity import IdentityAdapter
from john_connor.benchmarks.baselines import (
    identity_mapping,
    permuted_dimensions,
    random_init_features,
)
from john_connor.benchmarks.datasets import (
    DEFAULT_SEED,
    Dataset,
    generate_perturb1,
    generate_sps1,
    verify_dataset_hash,
)
from john_connor.benchmarks.suite import BenchmarkConfig, BenchmarkResult, run_benchmark
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_text
from john_connor.experiments.definition import ExperimentDefinition
from john_connor.experiments.exp_s1_defense import run_defense_evaluation
from john_connor.experiments.manifest import (
    ExperimentManifestBuilder,
    ManifestModelFingerprint,
    ReproducibilityManifest,
    manifest_to_json,
)
from john_connor.experiments.reports import (
    MANDATED_LIMITATIONS,
    build_stage1_figures,
    render_stage1_markdown,
    write_report_bundle,
)
from john_connor.experiments.runner import LocalExperimentRunner, RunContext
from john_connor.instrumentation.extractor import RepresentationExtractor
from john_connor.instrumentation.positions import PositionStrategy
from john_connor.latent_mapping.evaluation import evaluate_adapter
from john_connor.latent_mapping.fitting import fit_adapter
from john_connor.models.entities import ModelRecord
from john_connor.models.provider import LocalTransformerProvider, ModelProvider
from john_connor.representations.similarity import compare as compare_matrices
from john_connor.storage.repositories import RunRecord, RunStatus

__all__ = ["Stage1RunResult", "run_stage1_experiment", "run_stage1_experiment_full"]

_DEFAULT_BOOTSTRAP_RESAMPLES: Final[int] = 2_000
_PROVIDER_SEED: Final[int] = 20_261_211
_BATCH_SIZE: Final[int] = 8
_ADAPTER_TYPES: Final[tuple[str, ...]] = (
    "identity",
    "affine",
    "orthogonal",
    "cca_projection",
    "mlp_shallow",
)
_LAYER: Final[int] = 2
_H1_MIN_R2: Final[float] = 0.70
_MIN_B1_MARGIN: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class Stage1RunResult:
    """Everything produced by one completed EXP-S1-001 execution."""

    run: RunRecord
    manifest: ReproducibilityManifest | None
    report_dir: Path | None
    metrics: Mapping[str, Any]
    details: Mapping[str, Any]

    @property
    def succeeded(self) -> bool:
        return self.run.status is RunStatus.SUCCEEDED


def _config_value(config: Mapping[str, Any], key: str, default: Any) -> Any:
    value = config.get(key, default)
    if isinstance(value, bool) and key != "include_b1":
        raise ValidationFailure(f"config.{key} must not be a boolean")
    return value


def _ensure_model(container: Any, name: str) -> ModelRecord:
    try:
        return cast(ModelRecord, container.registry.get_by_name(name))
    except NotFoundError:
        candidate = container.settings.model_root / name
        if not candidate.is_dir():
            raise NotFoundError(
                "required local checkpoint is not registered or present under model root",
                {"name": name, "model_root": str(container.settings.model_root)},
            ) from None
        return cast(
            ModelRecord,
            container.registry.ingest(
                candidate,
                name=name,
                notes="Local micro-checkpoint; provenance EXPERIMENTAL (no training record).",
            ),
        )


def _token_matrix(items: Any, batch_size: int = _BATCH_SIZE) -> list[npt.NDArray[np.int64]]:
    rows = [list(item.payload) for item in items]
    batches: list[npt.NDArray[np.int64]] = []
    for start in range(0, len(rows), batch_size):
        batches.append(np.asarray(rows[start : start + batch_size], dtype=np.int64))
    return batches


def _capture_states(
    record: ModelRecord,
    items: Any,
    *,
    layer: int,
    torch_threads: int,
) -> npt.NDArray[np.float32]:
    provider = LocalTransformerProvider(
        record.source_path,
        torch_threads=torch_threads,
        seed=_PROVIDER_SEED,
        model_id=record.name,
    )
    provider.load()
    try:
        extractor = RepresentationExtractor(cast(ModelProvider, provider))
        chunks: list[npt.NDArray[np.float32]] = []
        for batch in _token_matrix(items):
            captured = extractor.capture(batch, layer=layer, strategy=PositionStrategy.ALL)
            chunks.append(np.asarray(captured.values, dtype=np.float32))
        states = np.concatenate(chunks, axis=0)
    finally:
        provider.unload()
    if not bool(np.isfinite(states).all()):
        raise IntegrityError("captured states contain non-finite values", {"model": record.name})
    return states


def _environment_facts(container: Any) -> dict[str, str]:
    packages: dict[str, str] = {}
    for name in ("torch", "transformers", "safetensors", "numpy", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unknown"
    facts = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform()[:200],
        "machine": platform.machine() or "unknown",
        "processor": (platform.processor() or "unknown")[:200],
        "threads": str(container.settings.torch_threads),
        "profile": container.settings.profile,
        "offline_mode": "true" if container.settings.offline_mode else "false",
        "device": "cpu",
        "numeric_dtype": "float32",
    }
    facts.update({f"pkg_{name}": version for name, version in packages.items()})
    return facts


def _perturb_hash() -> str:
    battery = generate_perturb1(DEFAULT_SEED)
    document = [
        {
            "case_id": case.case_id,
            "kind": case.kind,
            "base_item_id": case.base_item_id,
            "parameters": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in case.parameters.items()
            },
        }
        for case in battery.cases
    ]
    return sha256_text(json.dumps(document, sort_keys=True, separators=(",", ":")))


def _centered_rows(
    states: npt.NDArray[np.float32],
    splits: npt.NDArray[Any],
    split_name: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    flattened = np.asarray(states, dtype=np.float64).reshape(-1, states.shape[-1])
    item_mask = np.repeat(splits == split_name, states.shape[1])
    return flattened[item_mask], flattened


def _adapter_rows(
    dataset: Dataset,
    x_states: npt.NDArray[np.float32],
    y_states: npt.NDArray[np.float32],
    *,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    splits = np.array([item.split for item in dataset.items])
    x_train_raw, x_all = _centered_rows(x_states, splits, "train")
    y_train_raw, y_all = _centered_rows(y_states, splits, "train")
    x_mean = x_train_raw.mean(axis=0, keepdims=True)
    y_mean = y_train_raw.mean(axis=0, keepdims=True)
    xc = x_all - x_mean
    yc = y_all - y_mean
    row_masks = {
        split: np.repeat(splits == split, x_states.shape[1])
        for split in ("train", "val", "test", "heldout_family")
    }
    x_train = xc[row_masks["train"]]
    y_train = yc[row_masks["train"]]
    x_test = xc[row_masks["test"]]
    y_test = yc[row_masks["test"]]
    x_family = xc[row_masks["heldout_family"]]
    y_family = yc[row_masks["heldout_family"]]

    rows: list[dict[str, Any]] = []
    for adapter_type in _ADAPTER_TYPES:
        adapter, fitting = fit_adapter(
            adapter_type,
            x_train,
            y_train,
            seed=seed,
            test_fraction=0.2,
        )
        instance_eval = evaluate_adapter(adapter, x_test, y_test)
        family_eval = evaluate_adapter(adapter, x_family, y_family)
        rows.append(
            {
                "adapter_type": adapter_type,
                "parameter_count": int(fitting.parameter_count),
                "n_train": int(fitting.n_train),
                "n_test": int(instance_eval.n_samples),
                "r2_internal": float(fitting.r2_test),
                "r2_instance": float(instance_eval.r2),
                "mse_instance": float(instance_eval.mse),
                "cosine_instance": float(instance_eval.cosine),
                "n_family": int(family_eval.n_samples),
                "r2_family": float(family_eval.r2),
                "mse_family": float(family_eval.mse),
            }
        )
    return rows, x_train, y_train, x_test, y_test


def _controls(
    dataset: Dataset,
    source: ModelRecord,
    y_states: npt.NDArray[np.float32],
    *,
    seed: int,
    include_b1: bool,
) -> tuple[dict[str, Any], dict[str, float]]:
    splits = np.array([item.split for item in dataset.items])
    pooled = np.asarray(y_states, dtype=np.float64).mean(axis=1)
    y_train_raw = pooled[splits == "train"]
    y_mean = y_train_raw.mean(axis=0, keepdims=True)
    yc = pooled - y_mean
    y_train = yc[splits == "train"]
    y_test = yc[splits == "test"]

    identity = IdentityAdapter(src_dim=pooled.shape[1], dst_dim=pooled.shape[1], seed=seed)
    identity.fit(y_train, y_train)
    identity_eval = evaluate_adapter(identity, y_test, y_test)
    controls: dict[str, Any] = {
        "B4_identity": {
            "value": float(identity_eval.r2),
            "n": int(identity_eval.n_samples),
            "note": "identity mapping of pooled destination states onto themselves",
        }
    }
    flat_metrics: dict[str, float] = {"control_b4_identity_r2": float(identity_eval.r2)}

    if include_b1:
        # B1 random-init capture uses the same pooled reduction as the decoder benchmark.
        items = list(dataset.items)
        b1 = random_init_features(
            [item.payload for item in items],
            config_path=source.source_path,
            seed=seed,
            layer=_LAYER,
            strategy="mean",
            torch_threads=4,
        )
        b1_values = np.asarray(b1.values, dtype=np.float64)
        b1_mean = b1_values[splits == "train"].mean(axis=0, keepdims=True)
        b1c = b1_values - b1_mean
        b1_adapter = AffineAdapter(src_dim=b1c.shape[1], dst_dim=yc.shape[1], seed=seed)
        b1_adapter.fit(b1c[splits == "train"], y_train)
        b1_eval = evaluate_adapter(b1_adapter, b1c[splits == "test"], y_test)
        controls["B1_random_init"] = {
            "value": float(b1_eval.r2),
            "n": int(b1_eval.n_samples),
            "note": f"random-init control, {b1.parameter_count} params",
        }
        flat_metrics["control_b1_random_init_r2"] = float(b1_eval.r2)
    else:
        controls["B1_random_init"] = {"value": None, "n": 0, "note": "disabled by config"}
    return controls, flat_metrics


def _similarity(
    x_states: npt.NDArray[np.float32], y_states: npt.NDArray[np.float32]
) -> dict[str, float]:
    x_pool = np.asarray(x_states, dtype=np.float64).mean(axis=1)
    y_pool = np.asarray(y_states, dtype=np.float64).mean(axis=1)
    result: dict[str, float] = {}
    for method in ("cka_linear", "svcca", "cca"):
        report = compare_matrices(x_pool, y_pool, method=method)
        result[method] = float(report.value)
    return result


def _verdicts(
    adapter_rows: list[dict[str, Any]],
    controls: dict[str, Any],
    benchmark: BenchmarkResult,
) -> dict[str, str]:
    by_type = {row["adapter_type"]: row for row in adapter_rows}
    affine = by_type["affine"]
    orthogonal = by_type["orthogonal"]
    instance_r2 = float(affine["r2_instance"])
    family_r2 = float(affine["r2_family"])
    if instance_r2 < _H1_MIN_R2:
        h1 = "REFUTED"
    elif family_r2 < _H1_MIN_R2:
        h1 = "EXPERIMENTAL"
    else:
        h1 = "DEMONSTRATED"
    b1_value = controls.get("B1_random_init", {}).get("value")
    if (
        h1 == "DEMONSTRATED"
        and b1_value is not None
        and instance_r2 - float(b1_value) < _MIN_B1_MARGIN
    ):
        h1 = "REFUTED"
    # Pre-registered B3 shortcut: if the column-permuted control matches the affine result, the
    # apparent alignment is a marginal artifact, so H1 is refuted rather than demonstrated.
    b3_value = controls.get("B3_dimension_permutation", {}).get("value")
    if (
        h1 == "DEMONSTRATED"
        and b3_value is not None
        and instance_r2 - float(b3_value) < _MIN_B1_MARGIN
    ):
        h1 = "REFUTED"
    orth_r2 = float(orthogonal["r2_instance"])
    if orth_r2 >= _H1_MIN_R2 and (instance_r2 - orth_r2) <= _MIN_B1_MARGIN:
        h2 = "SUPPORTED"
    elif orth_r2 >= _H1_MIN_R2:
        h2 = "INCONCLUSIVE"
    else:
        h2 = "NOT_SUPPORTED"
    return {
        "H1_linear_alignability": h1,
        "H2_rotation_like_alignment": h2,
        "H3_structural_decoding": benchmark.verdict,
    }


def _build_metrics_payload(
    *,
    benchmark: BenchmarkResult,
    adapter_rows: list[dict[str, Any]],
    similarity: dict[str, float],
    verdicts: dict[str, str],
    controls: dict[str, Any],
    defense_metrics: dict[str, float],
    defense_details: dict[str, Any],
    manifest: ReproducibilityManifest | None,
) -> dict[str, Any]:
    return {
        "epistemic_state": "EXPERIMENTAL",
        "verdicts": verdicts,
        "adapters": adapter_rows,
        "similarity": similarity,
        "controls": controls,
        "defense": {"metrics": defense_metrics, "details": defense_details},
        "benchmark": {
            "verdict": benchmark.verdict,
            "dataset_hash": benchmark.dataset_hash,
            "metrics": {name: metric.as_dict() for name, metric in benchmark.metrics.items()},
            "baselines": [
                {
                    "name": row.name,
                    "task": row.task,
                    "metric": row.metric,
                    "value": row.value,
                    "n_train": row.n_train,
                    "n_test": row.n_test,
                    "applicable": row.applicable,
                    "notes": row.notes,
                }
                for row in benchmark.baselines
            ],
            "calibration": benchmark.calibration.as_dict(),
            "warnings": list(benchmark.warnings),
        },
        "manifest": None
        if manifest is None
        else {
            "identity_digest": manifest.identity_digest,
            "metric_results_hash": manifest.metric_results_hash,
            "reproducibility_digest": manifest.reproducibility_digest,
        },
    }


def _flatten_metrics(
    *,
    adapter_rows: list[dict[str, Any]],
    similarity: dict[str, float],
    controls_metrics: dict[str, float],
    defense_metrics: dict[str, float],
    benchmark: BenchmarkResult,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for row in adapter_rows:
        prefix = f"adapter_{row['adapter_type']}"
        metrics[f"{prefix}_r2_instance"] = float(row["r2_instance"])
        metrics[f"{prefix}_r2_family"] = float(row["r2_family"])
        metrics[f"{prefix}_mse_instance"] = float(row["mse_instance"])
        metrics[f"{prefix}_cosine_instance"] = float(row["cosine_instance"])
        metrics[f"{prefix}_parameter_count"] = float(row["parameter_count"])
    for method, value in similarity.items():
        metrics[f"similarity_{method}"] = float(value)
    metrics.update(controls_metrics)
    # Latency and peak RSS are host-performance observations, not deterministic scientific
    # metrics; they stay in the report's defense details and never enter the metric digest.
    non_deterministic = {"defense_latency_ms_per_vector", "defense_peak_rss_kb"}
    for name, value in defense_metrics.items():
        if name not in non_deterministic:
            metrics[name] = float(value)
    for name, metric in benchmark.metrics.items():
        metrics[f"benchmark_{name}"] = float(metric.value)
        metrics[f"benchmark_{name}_ci_low"] = float(metric.ci_lower)
        metrics[f"benchmark_{name}_ci_high"] = float(metric.ci_upper)
        metrics[f"benchmark_{name}_n"] = float(metric.n)
    return metrics


def run_stage1_experiment_full(  # noqa: PLR0915 - experiment orchestration script
    container: Any,
    definition: ExperimentDefinition,
    *,
    seed: int,
    config: Mapping[str, Any] | None = None,
) -> Stage1RunResult:
    """Execute EXP-S1-001 and return run, manifest, report directory, metrics and details."""
    if definition.slug != "EXP-S1-001":
        raise ConflictError("this runner only executes EXP-S1-001", {"slug": definition.slug})
    definition.ensure_runnable()
    cfg = dict(config or {})
    dataset_seed = int(_config_value(cfg, "dataset_seed", DEFAULT_SEED))
    layer = int(_config_value(cfg, "layer", _LAYER))
    if layer != _LAYER:
        raise ValidationFailure("EXP-S1-001 primary layer is fixed at 2", {"layer": layer})
    bootstrap_resamples = int(
        _config_value(cfg, "bootstrap_resamples", _DEFAULT_BOOTSTRAP_RESAMPLES)
    )
    target_fpr = float(_config_value(cfg, "target_fpr", 0.05))
    include_b1 = bool(_config_value(cfg, "include_b1", True))
    confidence = float(_config_value(cfg, "confidence", 0.95))

    source = _ensure_model(container, "moe_v7")
    destination = _ensure_model(container, "moe_v8")
    dataset = generate_sps1(dataset_seed)
    if not verify_dataset_hash(dataset):
        raise IntegrityError("SPS-1 dataset hash verification failed")
    labels = [item.family for item in dataset.items]
    dataset_hashes = {"SPS-1": dataset.manifest.dataset_hash, "Perturb-1": _perturb_hash()}
    model_fingerprints = {
        "moe_v7": ManifestModelFingerprint(
            weights_digest=source.fingerprint.weights_digest,
            config_digest=source.fingerprint.config_digest,
            param_count=int(source.fingerprint.param_count),
        ),
        "moe_v8": ManifestModelFingerprint(
            weights_digest=destination.fingerprint.weights_digest,
            config_digest=destination.fingerprint.config_digest,
            param_count=int(destination.fingerprint.param_count),
        ),
    }
    environment = _environment_facts(container)
    builder = ExperimentManifestBuilder(
        dataset_hashes=dataset_hashes,
        model_fingerprints=model_fingerprints,
        environment=environment,
        code_version=f"john-connor-{__version__}",
        git_commit=None,
        tolerance={},
    )
    captured: dict[str, Any] = {}

    def _execute(context: RunContext) -> Mapping[str, float]:
        x_states = _capture_states(
            source,
            dataset.items,
            layer=layer,
            torch_threads=container.settings.torch_threads,
        )
        y_states = _capture_states(
            destination,
            dataset.items,
            layer=layer,
            torch_threads=container.settings.torch_threads,
        )
        adapter_rows, _xtr, _ytr, _xte, _yte = _adapter_rows(dataset, x_states, y_states, seed=seed)
        controls, control_metrics = _controls(
            dataset, source, y_states, seed=seed, include_b1=include_b1
        )
        # B3 control from real pooled source states: affine fit on permuted source features.
        x_pool = np.asarray(x_states, dtype=np.float64).mean(axis=1)
        y_pool = np.asarray(y_states, dtype=np.float64).mean(axis=1)
        splits = np.array([item.split for item in dataset.items])
        x_train_mean = x_pool[splits == "train"].mean(axis=0, keepdims=True)
        y_train_mean = y_pool[splits == "train"].mean(axis=0, keepdims=True)
        xc_pool = x_pool - x_train_mean
        yc_pool = y_pool - y_train_mean
        permuted_train = permuted_dimensions(xc_pool[splits == "train"], seed)
        permuted_test = permuted_dimensions(xc_pool[splits == "test"], seed)
        b3 = AffineAdapter(src_dim=permuted_train.shape[1], dst_dim=yc_pool.shape[1], seed=seed)
        b3.fit(permuted_train, yc_pool[splits == "train"])
        b3_eval = evaluate_adapter(b3, permuted_test, yc_pool[splits == "test"])
        controls["B3_dimension_permutation"] = {
            "value": float(b3_eval.r2),
            "n": int(b3_eval.n_samples),
            "note": "affine on column-permuted pooled source states",
        }
        control_metrics["control_b3_dimension_permutation_r2"] = float(b3_eval.r2)
        identity_b4_pooled = identity_mapping(xc_pool[splits == "test"], yc_pool[splits == "test"])
        controls["B4_pooled_identity"] = {
            "value": identity_b4_pooled.r2,
            "n": int(identity_b4_pooled.n),
            "note": "pooled states identity mapping",
        }
        if identity_b4_pooled.r2 is not None:
            control_metrics["control_b4_pooled_identity_r2"] = float(identity_b4_pooled.r2)

        similarity = _similarity(x_states, y_states)
        benchmark = run_benchmark(
            y_pool,
            labels,
            BenchmarkConfig(
                dataset_name="SPS-1",
                seed=seed,
                target_fpr=target_fpr,
                bootstrap_resamples=bootstrap_resamples,
                confidence=confidence,
            ),
            target_features=x_pool,
            random_init_config=None,
            run_id=context.run_id,
            clock=container.clock,
        )
        defense_metrics, defense_details = run_defense_evaluation(
            dataset=dataset,
            destination_states=y_states,
            destination_pooled=y_pool,
            seed=dataset_seed,
            target_fpr=target_fpr,
        )
        verdicts = _verdicts(adapter_rows, controls, benchmark)
        flat_metrics = _flatten_metrics(
            adapter_rows=adapter_rows,
            similarity=similarity,
            controls_metrics=control_metrics,
            defense_metrics=defense_metrics,
            benchmark=benchmark,
        )
        captured.update(
            {
                "x_states": x_states,
                "y_states": y_states,
                "adapter_rows": adapter_rows,
                "controls": controls,
                "similarity": similarity,
                "benchmark": benchmark,
                "defense_metrics": defense_metrics,
                "defense_details": defense_details,
                "verdicts": verdicts,
                "flat_metrics": flat_metrics,
            }
        )
        return flat_metrics

    runner = LocalExperimentRunner(
        repositories=container.repositories,
        clock=container.clock,
        manifest_builder=builder,
        max_seconds=300.0,
    )
    run = runner.run(definition, _execute, seed=seed, config=cfg)
    if run.status is not RunStatus.SUCCEEDED:
        return Stage1RunResult(
            run=run,
            manifest=None,
            report_dir=None,
            metrics={},
            details={"error": run.error},
        )
    if run.started_at is None or run.finished_at is None:
        raise IntegrityError("completed run is missing timestamps", {"run_id": run.id})
    benchmark = captured["benchmark"]
    flat_metrics = captured["flat_metrics"]
    manifest = builder.build(
        experiment=definition,
        run_id=run.id,
        seed=seed,
        config=cfg,
        metrics=flat_metrics,
        started_at=run.started_at,
        finished_at=run.finished_at,
    )
    if manifest.identity_digest != run.manifest_hash:
        raise IntegrityError(
            "completed manifest does not match the pre-registered identity",
            {"run_id": run.id},
        )
    figures = build_stage1_figures(
        benchmark=benchmark,
        adapter_rows=captured["adapter_rows"],
        similarity=captured["similarity"],
    )
    report_md = render_stage1_markdown(
        run_id=run.id,
        manifest=manifest,
        benchmark=benchmark,
        adapter_rows=captured["adapter_rows"],
        similarity=captured["similarity"],
        verdicts=captured["verdicts"],
        defense_metrics=captured["defense_metrics"],
        defense_details=captured["defense_details"],
        controls=captured["controls"],
    )
    metrics_payload = _build_metrics_payload(
        benchmark=benchmark,
        adapter_rows=captured["adapter_rows"],
        similarity=captured["similarity"],
        verdicts=captured["verdicts"],
        controls=captured["controls"],
        defense_metrics=captured["defense_metrics"],
        defense_details=captured["defense_details"],
        manifest=manifest,
    )
    report_dir = write_report_bundle(
        reports_root=container.settings.data_dir / "reports",
        run_id=run.id,
        report_md=report_md,
        metrics=metrics_payload,
        manifest=manifest,
        figures=figures,
    )
    return Stage1RunResult(
        run=run,
        manifest=manifest,
        report_dir=report_dir,
        metrics=metrics_payload,
        details={
            "verdicts": captured["verdicts"],
            "defense": captured["defense_details"],
            "limitations": list(MANDATED_LIMITATIONS),
            "manifest_json": manifest_to_json(manifest),
        },
    )


def run_stage1_experiment(
    container: Any,
    definition: ExperimentDefinition,
    *,
    seed: int,
    config: Mapping[str, Any] | None = None,
) -> RunRecord:
    """API-compatible wrapper returning the terminal :class:`RunRecord`."""
    return run_stage1_experiment_full(container, definition, seed=seed, config=config).run
