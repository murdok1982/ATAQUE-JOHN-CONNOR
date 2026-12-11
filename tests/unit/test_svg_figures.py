"""Unit tests for the hand-built SVG figures and Markdown report (JC-054).

The contract is not "looks nice" but "is a valid, inert, accessible, deterministic document":
``xml.etree`` must parse every figure, no ``<script>`` or external ``href`` may exist, labels
must be escaped, and two calls with the same arguments must produce the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta

import pytest

from john_connor.benchmarks.baselines import B2_NAME, BaselineResult
from john_connor.benchmarks.report import (
    FigureDocument,
    bar_chart_svg,
    benchmark_markdown,
    figure_manifest,
    heatmap_svg,
    reliability_svg,
)
from john_connor.benchmarks.suite import (
    AdapterResult,
    BenchmarkResult,
    MetricValue,
)
from john_connor.core.errors import ValidationFailure
from john_connor.decoding.calibration import ece, reliability_data

pytestmark = [pytest.mark.unit]

NS = "{http://www.w3.org/2000/svg}"


def _parse(svg: str) -> ET.Element:
    """Parse an SVG document and return its root element."""
    root = ET.fromstring(svg)
    assert root.tag == f"{NS}svg"
    assert root.attrib["role"] == "img"
    assert root.attrib["aria-labelledby"] == "figure-title figure-description"
    return root


def _texts(root: ET.Element) -> list[str]:
    """Return every text node's content."""
    return [element.text or "" for element in root.iter(f"{NS}text")]


def _assert_inert(svg: str) -> None:
    """Assert that a document contains no active content and no external reference."""
    assert "<script" not in svg.lower()
    assert "href" not in svg.lower()
    assert "onclick" not in svg.lower()
    assert "https://" not in svg
    # The only http reference is the SVG namespace declaration, never a fetched resource.
    assert svg.count("http://") == 1
    assert "http://www.w3.org/2000/svg" in svg


def test_bar_chart_is_valid_inert_and_escaped() -> None:
    """A hostile label stays text and the document remains parseable and offline."""
    labels = ["alpha", "<script>alert(1)</script>", "gamma & delta"]
    values = [0.25, -0.5, 0.0]
    svg = bar_chart_svg(labels, values, title="Retrieval vs baselines")

    _assert_inert(svg)
    root = _parse(svg)
    title = root.find(f"{NS}title")
    assert title is not None
    assert title.text == "Retrieval vs baselines"
    assert "<script>alert(1)</script>" not in svg
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in svg
    assert "gamma &amp; delta" in svg
    # The parser turns the escaped entity back into the literal label.
    assert "<script>alert(1)</script>" in _texts(root)
    assert "n=3" in _texts(root)


def test_bar_chart_is_deterministic() -> None:
    """The same arguments produce byte-identical SVG."""
    first = bar_chart_svg(["a", "b"], [1.0, 2.0], title="Same")
    second = bar_chart_svg(["a", "b"], [1.0, 2.0], title="Same")
    assert first == second


def test_heatmap_renders_cells_and_is_inert() -> None:
    """A matrix becomes one rect per cell with escaped row/column labels."""
    matrix = [[1.0, 0.0], [0.5, 0.25]]
    svg = heatmap_svg(
        matrix,
        ["row <one>", "row two"],
        ["col & one", "col two"],
        title="CKA matrix",
    )

    _assert_inert(svg)
    root = _parse(svg)
    rects = list(root.iter(f"{NS}rect"))
    assert len(rects) >= 4
    assert "row &lt;one&gt;" in svg
    assert "col &amp; one" in svg
    assert "row <one>" in _texts(root)


def test_heatmap_is_deterministic_and_rejects_label_mismatch() -> None:
    """Ordering is stable and a malformed label vector is rejected."""
    matrix = [[0.1, 0.2], [0.3, 0.4]]
    first = heatmap_svg(matrix, ["r1", "r2"], ["c1", "c2"], title="M")
    second = heatmap_svg(matrix, ["r1", "r2"], ["c1", "c2"], title="M")
    assert first == second

    with pytest.raises(ValidationFailure):
        heatmap_svg(matrix, ["r1"], ["c1", "c2"], title="M")


def test_reliability_svg_uses_reliability_data() -> None:
    """The calibration module's bins render directly, without a second computation path."""
    bins = reliability_data([0.9, 0.8, 0.2, 0.1], [1, 0, 0, 0], 10)
    svg = reliability_svg(bins, title="Reliability")

    _assert_inert(svg)
    root = _parse(svg)
    circles = list(root.iter(f"{NS}circle"))
    assert circles
    assert "empirical accuracy" in _texts(root)
    assert "mean predicted confidence" in _texts(root)
    assert "n=" in svg


def test_reliability_rejects_too_few_bins() -> None:
    """A one-bin diagram carries no information and is rejected."""
    with pytest.raises(ValidationFailure):
        reliability_svg(
            [
                {
                    "index": 0,
                    "lower": 0.0,
                    "upper": 1.0,
                    "midpoint": 0.5,
                    "count": 2,
                    "mean_confidence": 0.5,
                    "accuracy": 0.5,
                    "gap": 0.0,
                }
            ],
            title="Bad",
        )


def test_figure_manifest_is_sorted_and_hashed() -> None:
    """The manifest sorts by name, hashes exact bytes and is JSON-serialisable."""
    svg_a = bar_chart_svg(["a"], [1.0], title="A")
    svg_b = bar_chart_svg(["b"], [2.0], title="B")
    figures = [
        FigureDocument(name="zeta", title="B", svg=svg_b, width=720, height=360),
        FigureDocument(name="alpha", title="A", svg=svg_a, width=720, height=360),
    ]

    manifest = figure_manifest(figures)
    assert manifest["manifest_version"] == "1"
    assert manifest["figure_count"] == 2
    entries = manifest["figures"]
    assert isinstance(entries, list)
    assert [entry["name"] for entry in entries] == ["alpha", "zeta"]
    alpha = entries[0]
    assert alpha["sha256"] == hashlib.sha256(svg_a.encode("utf-8")).hexdigest()
    assert alpha["byte_length"] == len(svg_a.encode("utf-8"))
    assert json.loads(json.dumps(manifest)) == manifest

    with pytest.raises(ValidationFailure):
        figure_manifest(
            [
                FigureDocument(name="same", title="A", svg=svg_a, width=720, height=360),
                FigureDocument(name="same", title="B", svg=svg_b, width=720, height=360),
            ]
        )


def _result() -> BenchmarkResult:
    """Build a compact, fully validated benchmark result for the report test."""
    started = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    metrics = {
        "probe_top1": MetricValue(0.91, 0.85, 0.96, 120),
        "probe_top5": MetricValue(0.99, 0.97, 1.0, 120),
        "probe_mrr": MetricValue(0.94, 0.90, 0.98, 120),
        "probe_ece": MetricValue(0.08, 0.04, 0.12, 120),
        "transfer_accuracy_delta": MetricValue(0.22, 0.12, 0.32, 120),
    }
    baselines = (
        BaselineResult(
            name=B2_NAME,
            task="classification",
            metric="accuracy",
            value=0.69,
            n_train=280,
            n_test=120,
            seed=7,
            applicable=True,
            notes="surface baseline | with a pipe",
        ),
    )
    adapters = (
        AdapterResult(
            adapter_type="identity",
            applicable=True,
            parameter_count=0,
            n_test=120,
            r2_test=1.0,
            mse_test=0.0,
            cosine_test=1.0,
            baseline_identity_r2=1.0,
            baseline_delta=0.0,
            notes="B4 identity adapter control",
        ),
    )
    return BenchmarkResult(
        run_id="0123456789abcdef0123456789abcdef",
        dataset_hash="a" * 64,
        metrics=metrics,
        baselines=baselines,
        adapter_results=adapters,
        calibration=ece([0.9, 0.8, 0.2, 0.1], [1, 0, 0, 0], 10),
        verdict="SUPPORTED",
        warnings=("H3_DELTA_BELOW_PREREGISTERED_0.10: synthetic",),
        started_at=started,
        finished_at=started + timedelta(seconds=2),
    )


def test_benchmark_markdown_contains_tables_cis_n_and_limitations() -> None:
    """The report is complete and the caller's limitations are reproduced verbatim."""
    result = _result()
    markdown = benchmark_markdown(
        result,
        ["Micro-model scale: 2.6M parameters, 64-dimensional hidden state."],
    )

    assert "# Benchmark report" in markdown
    assert "## Metrics" in markdown
    assert "| probe_top1 | 0.9100 | [0.8500, 0.9600] | 120 |" in markdown
    assert "## Baselines" in markdown
    assert B2_NAME in markdown
    assert "surface baseline \\| with a pipe" in markdown
    assert "## Calibration" in markdown
    assert "## Adapter controls" in markdown
    assert "## Warnings" in markdown
    assert "## Limitations" in markdown
    assert "Micro-model scale: 2.6M parameters, 64-dimensional hidden state." in markdown
    assert "0.9100" in markdown


def test_benchmark_markdown_requires_explicit_limitations() -> None:
    """An empty limitations section is rejected; the function never invents a caveat."""
    with pytest.raises(ValidationFailure):
        benchmark_markdown(_result(), [])
