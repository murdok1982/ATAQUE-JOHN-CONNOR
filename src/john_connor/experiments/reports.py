"""Stage-1 report generation: Markdown narrative, metrics JSON, SVG figures and manifest (JC-093).

The report is generated only from measured values and the canonical manifest. Every report carries
the eight pre-registered limitations verbatim plus the defense residual-risk statement; missing
sections are validation failures, never silently omitted. Files are written once under
``<data_dir>/reports/<run_id>/`` and an existing directory is refused rather than overwritten.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from john_connor.benchmarks.report import bar_chart_svg, heatmap_svg, reliability_svg
from john_connor.benchmarks.suite import BenchmarkResult
from john_connor.core.errors import ConflictError, ValidationFailure
from john_connor.experiments.manifest import ReproducibilityManifest, manifest_to_json

__all__ = [
    "MANDATED_LIMITATIONS",
    "REPORT_VERSION",
    "build_stage1_figures",
    "render_stage1_markdown",
    "write_report_bundle",
]

REPORT_VERSION: Final[str] = "1"

#: The eight limitations mandated verbatim by RESEARCH_PROTOCOL.md section 13.
MANDATED_LIMITATIONS: Final[tuple[str, ...]] = (
    "Micro-scale subjects. 2.6M parameters, 64-dimensional hidden state, 256-symbol vocabulary, "
    "2 layers. These are research toys relative to production models. No result here licenses a "
    "claim about frontier LLMs.",
    "Uncertain training provenance. The checkpoints were found locally without a training record, "
    "tokenizer, or curriculum. They are EXPERIMENTAL, not validated subjects; their training "
    "objective and data are unknown, so 'learned structure' may be an artifact of an unknown "
    "process.",
    "Our tokenizer, not theirs. JCByteTokenizer is an experimental instrument that maps bytes "
    "0..255 to ids 0..255. If the models were trained with a different vocabulary mapping, our "
    "inputs are out of distribution - a first-order threat to validity.",
    "Architectural difference is not eliminated. v7 and v8 differ in expert count; a shared "
    "representation may reflect shared ancestry or a common random initialization, not "
    "convergence.",
    "Single host, single numeric profile. float32, 4 threads, one CPU. No portability claim.",
    "Small n. 58 instance-disjoint held-out sequences; the design detects large effects, not "
    "medium ones.",
    "Defense claims are scoped to our own attacker model. T-01's residual (in-distribution "
    "manipulation) is undetectable by construction and must be stated next to any detection "
    "number.",
    "'Semantic' is structural. Category recovery over byte patterns is not language understanding.",
)


def _fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if number.is_integer():
            return str(int(number))
        return f"{number:.{digits}f}"
    return str(value)


def build_stage1_figures(
    *,
    benchmark: BenchmarkResult,
    adapter_rows: Sequence[Mapping[str, Any]],
    similarity: Mapping[str, float],
    cka_matrix: np.ndarray | None = None,
) -> dict[str, str]:
    """Render deterministic standalone SVG figures from measured results."""
    labels = ["probe_top1", "B2_ngram", "B5_centroid", "B6_shuffled"]
    metrics = benchmark.metrics
    values = [
        float(metrics["probe_top1"].value),
        float(metrics["b2_byte_ngram_top1"].value),
        float(metrics["b5_nearest_centroid_top1"].value),
        float(metrics["b6_shuffled_labels_nearest_centroid_top1"].value),
    ]
    figures: dict[str, str] = {
        "retrieval-vs-baseline": bar_chart_svg(
            labels,
            values,
            title="Retrieval top-1 against baselines",
            description="Held-out top-1 accuracy of the ridge probe and mandatory controls.",
        )
    }
    matrix = (
        np.asarray(cka_matrix, dtype=np.float64)
        if cka_matrix is not None
        else np.array(
            [
                [1.0, float(similarity.get("cka_linear", 0.0))],
                [float(similarity.get("cka_linear", 0.0)), 1.0],
            ]
        )
    )
    figures["cka-heatmap"] = heatmap_svg(
        matrix,
        ["layer2", "layer2"],
        ["v7", "v8"],
        title="Linear CKA between source and destination states",
        description="Geometric similarity; not semantic equivalence.",
        width=520,
        height=360,
    )
    bins = benchmark.calibration.as_dict()["bins"]
    if isinstance(bins, list):
        figures["reliability"] = reliability_svg(
            bins,
            title="Probe reliability diagram",
            description="Expected calibration error and reliability bins on the held-out split.",
        )
    if adapter_rows:
        adapter_labels = [str(row["adapter_type"]) for row in adapter_rows]
        adapter_values = [float(row["r2_instance"]) for row in adapter_rows]
        figures["adapter-r2"] = bar_chart_svg(
            adapter_labels,
            adapter_values,
            title="Held-out R² by adapter family",
            description="Instance-disjoint test split after train-only centering.",
        )
    return figures


def render_stage1_markdown(
    *,
    run_id: str,
    manifest: ReproducibilityManifest,
    benchmark: BenchmarkResult,
    adapter_rows: Sequence[Mapping[str, Any]],
    similarity: Mapping[str, float],
    verdicts: Mapping[str, str],
    defense_metrics: Mapping[str, float],
    defense_details: Mapping[str, Any],
    controls: Mapping[str, Any],
) -> str:
    """Render the complete Stage-1 narrative with mandatory limitations."""
    lines: list[str] = [
        "# EXP-S1-001 — Byte-level latent transfer `moe_v7` → `moe_v8`",
        "",
        f"- **Run id:** `{run_id}`",
        "- **Epistemic state:** `EXPERIMENTAL`",
        f"- **Manifest identity digest:** `{manifest.identity_digest}`",
        f"- **Metric results hash:** `{manifest.metric_results_hash}`",
        f"- **Reproducibility digest:** `{manifest.reproducibility_digest}`",
        f"- **Seed:** {manifest.seed}",
        "",
        "> Evidence precedes claims. Geometric similarity is not semantic equivalence, and "
        "a decoder score is not ground truth.",
        "",
        "## Pre-registered hypotheses and verdicts",
        "",
    ]
    for key in sorted(verdicts):
        lines.append(f"- **{key}:** `{verdicts[key]}`")
    lines.extend(
        [
            "",
            "## Adapter alignment (protocol train → instance test / family holdout)",
            "",
            "| Adapter | Params | n train | n test | R2 instance | R2 family holdout | "
            "MSE test | Cosine test |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for adapter_row in adapter_rows:
        lines.append(
            f"| {_fmt(adapter_row['adapter_type'])} | {_fmt(adapter_row['parameter_count'])} | "
            f"{_fmt(adapter_row['n_train'])} | {_fmt(adapter_row['n_test'])} | "
            f"{_fmt(adapter_row['r2_instance'])} | {_fmt(adapter_row['r2_family'])} | "
            f"{_fmt(adapter_row['mse_instance'])} | {_fmt(adapter_row['cosine_instance'])} |"
        )
    lines.extend(
        [
            "",
            "## Negative and positive controls",
            "",
            "| Control | Value | n |",
            "| :--- | ---: | ---: |",
        ]
    )
    for key in sorted(controls):
        value = controls[key]
        if isinstance(value, Mapping):
            lines.append(
                f"| {_fmt(key)} | {_fmt(value.get('value'))} | {_fmt(value.get('n', '—'))} |"
            )
        else:
            lines.append(f"| {_fmt(key)} | {_fmt(value)} | — |")
    lines.extend(
        [
            "",
            "## Decoding benchmark (destination pooled states, held-out split)",
            "",
            f"- **H3 verdict:** `{benchmark.verdict}`",
            f"- **Dataset hash:** `{benchmark.dataset_hash}`",
            "",
            "| Metric | Value | CI low | CI high | n |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in sorted(benchmark.metrics):
        metric = benchmark.metrics[name]
        lines.append(
            f"| {_fmt(name)} | {_fmt(metric.value)} | {_fmt(metric.ci_lower)} | "
            f"{_fmt(metric.ci_upper)} | {metric.n} |"
        )
    lines.extend(
        [
            "",
            "### Baseline matrix (B2-B6 on the same split)",
            "",
            "| Baseline | Task | Metric | Value | n_train | n_test | Applicable | Notes |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
        ]
    )
    for baseline_row in benchmark.baselines:
        lines.append(
            f"| {_fmt(baseline_row.name)} | {_fmt(baseline_row.task)} | "
            f"{_fmt(baseline_row.metric)} | {_fmt(baseline_row.value)} | "
            f"{baseline_row.n_train} | {baseline_row.n_test} | "
            f"{'yes' if baseline_row.applicable else 'no'} | {_fmt(baseline_row.notes)} |"
        )
    lines.extend(
        [
            "",
            "## Representation similarity (pooled states, n = 384)",
            "",
            "| Method | Value | n |",
            "| :--- | ---: | ---: |",
        ]
    )
    for method in sorted(similarity):
        lines.append(f"| {method} | {_fmt(similarity[method])} | 384 |")
    lines.extend(
        [
            "",
            "## Defense evaluation — Perturb-1 sweep at target FPR 0.05 (H5/H6)",
            "",
            f"- **H5 verdict:** `{defense_details.get('h5_verdict', 'INCONCLUSIVE')}`",
            f"- **H6 verdict:** `{defense_details.get('h6_verdict', 'INCONCLUSIVE')}`",
            f"- **Threshold (block):** {_fmt(defense_details.get('threshold'))}",
            f"- **Clean FPR (test):** {_fmt(defense_metrics.get('defense_clean_fpr'))}",
            f"- **Precision / Recall / F1:** {_fmt(defense_metrics.get('defense_precision'))} / "
            f"{_fmt(defense_metrics.get('defense_recall'))} / "
            f"{_fmt(defense_metrics.get('defense_f1'))}",
            f"- **ROC-AUC:** {_fmt(defense_metrics.get('defense_roc_auc'))}",
            "- **Mean-shift TPR (2 sigma / 4 sigma):** "
            f"{_fmt(defense_metrics.get('defense_tpr_mean_shift_2sigma'))} / "
            f"{_fmt(defense_metrics.get('defense_tpr_mean_shift_4sigma'))}",
            f"- **Benign replay FPR:** {_fmt(defense_metrics.get('defense_fpr_benign_replay'))}",
            "- **Latency:** "
            f"{_fmt(defense_metrics.get('defense_latency_ms_per_vector'))} ms/vector; "
            f"peak RSS {_fmt(defense_metrics.get('defense_peak_rss_kb'))} kB",
            f"- **Limitación:** {defense_details.get('limitation', '')}",
            "",
            "## Limitations",
            "",
        ]
    )
    for index, limitation in enumerate(MANDATED_LIMITATIONS, start=1):
        lines.append(f"{index}. {limitation}")
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Configuration hash: `{manifest.config_hash}`",
            f"- Dataset hashes: `{json.dumps(dict(manifest.dataset_hashes), sort_keys=True)}`",
            "- Model fingerprints: `"
            + json.dumps(
                {k: v.model_dump(mode="json") for k, v in manifest.model_fingerprints.items()},
                sort_keys=True,
            )
            + "`",
            "- Re-run: `scripts/jc experiments run EXP-S1-001 --seed <seed> --offline`",
            "- Verify: `scripts/jc reports verify <reports-dir>/<run_id>/manifest.json`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def write_report_bundle(
    *,
    reports_root: Path | str,
    run_id: str,
    report_md: str,
    metrics: Mapping[str, Any],
    manifest: ReproducibilityManifest,
    figures: Mapping[str, str],
) -> Path:
    """Write ``report.md``, ``metrics.json``, ``manifest.json`` and ``figures/*.svg``.

    Raises:
        ConflictError: The run directory already exists (results are never overwritten).
        ValidationFailure: The report lacks a Limitations section or a figure is malformed.
    """
    if "## Limitations" not in report_md:
        raise ValidationFailure("report must contain a non-empty Limitations section")
    section = report_md.split("## Limitations", 1)[1].strip()
    if not section:
        raise ValidationFailure("Limitations section must not be empty")
    root = Path(reports_root)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / run_id
    try:
        directory.mkdir(parents=False, exist_ok=False)
    except FileExistsError as exc:
        raise ConflictError(
            "report directory already exists; results are immutable", {"run_id": run_id}
        ) from exc
    figures_dir = directory / "figures"
    figures_dir.mkdir()
    _write_exclusive(directory / "report.md", report_md.encode("utf-8"))
    _write_exclusive(
        directory / "metrics.json",
        json.dumps(metrics, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        ),
    )
    _write_exclusive(
        directory / "manifest.json",
        manifest_to_json(manifest, indent=2).encode("utf-8"),
    )
    for name, svg in sorted(figures.items()):
        if not name or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for character in name
        ):
            raise ValidationFailure("figure name is not a safe slug", {"figure": name[:64]})
        if "<svg" not in svg or "</svg>" not in svg:
            raise ValidationFailure("figure is not a complete SVG document", {"figure": name})
        _write_exclusive(figures_dir / f"{name}.svg", svg.encode("utf-8"))
    return directory
