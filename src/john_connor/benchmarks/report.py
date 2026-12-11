"""Benchmark reporting without a plotting library: standalone SVG and Markdown.

The offline constraint is absolute: ``matplotlib``, ``plotly`` and ``umap-learn`` are excluded from
this project, so every figure is assembled here as a standalone SVG document with plain string
templating. The functions are pure: the same arguments produce byte-identical SVG, and nothing is
read from disk, the network or the clock.

Security properties of every figure
-----------------------------------
* **Escaped text.** A label is untrusted data (a family name can come from a caller, a future
  dataset or a decoded payload). Every text node passes through :func:`_escape_text`, so ``<``,
  ``>`` and ``&`` become character references and injected markup cannot create an element.
* **No active content.** Figures contain no ``<script>``, no event-handler attributes, no
  ``href``/``xlink:href`` and no external stylesheet, font or image. ``xml.etree`` can parse them
  and a browser needs no network to render them.
* **Accessible role.** Each document has ``role="img"`` and a ``<title>``/``<desc>`` pair referenced
  by ``aria-labelledby``, so a screen reader announces what the figure shows.
* **Deterministic order.** Input order is preserved for bars and heatmap cells; the figure manifest
  sorts by figure name, so two runs over the same data write the same bytes.

Epistemic note: a chart is a rendering of a metric whose ``n`` and CI live in the Markdown table.
A figure never replaces the table and never upgrades an ``EXPERIMENTAL`` observation into a claim.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from john_connor.benchmarks.suite import BenchmarkResult
from john_connor.core.errors import ValidationFailure
from john_connor.representations.algebra import as_float_matrix

__all__ = [
    "FigureDocument",
    "bar_chart_svg",
    "benchmark_markdown",
    "figure_manifest",
    "heatmap_svg",
    "reliability_svg",
]

#: Design-system tokens reused verbatim from ``ARCHITECTURE.md`` section 5.
_COLOR_BG: str = "#0A0E12"
_COLOR_SURFACE: str = "#11161C"
_COLOR_ELEVATED: str = "#161D25"
_COLOR_BORDER: str = "#22303C"
_COLOR_TEXT: str = "#E6EDF3"
_COLOR_MUTED: str = "#8B9BAD"
_COLOR_ACCENT: str = "#22D3EE"
_COLOR_GRID: str = "#2E3F4E"
_COLOR_SUCCESS: str = "#34D399"
_COLOR_DANGER: str = "#F43F5E"

_FONT_SANS: str = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
_FONT_MONO: str = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

_SVG_NAMESPACE: str = "http://www.w3.org/2000/svg"

#: Bound on how many bars a single chart may render; beyond this a table is the honest view.
_MAX_BARS: int = 512

#: Bound on a heatmap side; the CKA matrices in Stage 1 are 64 x 64.
_MAX_HEATMAP_SIDE: int = 512

#: Minimum bins a reliability diagram must contain to carry information.
_MIN_RELIABILITY_BINS: int = 2

#: Canvas bounds keep a figure useful without allowing a hostile allocation.
_MIN_CANVAS: int = 120
_MAX_CANVAS: int = 4096

#: Text bounds mirror the wire schema and the report's evidence limits.
_MAX_TITLE_LENGTH: int = 512
_MAX_LABEL_LENGTH: int = 256
_MAX_LIMITATION_LENGTH: int = 2048

#: Length of a ``#RRGGBB`` colour string.
_HEX_COLOR_LENGTH: int = 7

#: Protocol rounding: metrics to four decimals, raw values stay full precision in JSON.
_DECIMALS: int = 4


@dataclass(frozen=True, slots=True)
class FigureDocument:
    """One rendered figure and the metadata needed to build a manifest.

    Attributes:
        name: Stable file stem (``retrieval-vs-baseline``), unique inside a manifest.
        title: Human title, also written into the SVG ``<title>``.
        svg: Complete standalone SVG document.
        width: Declared pixel width.
        height: Declared pixel height.
    """

    name: str
    title: str
    svg: str
    width: int
    height: int

    def __post_init__(self) -> None:
        for field in ("name", "title"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValidationFailure(
                    f"{field} must be a non-empty string",
                    {"field": field, "value_type": type(value).__name__},
                )
        if not isinstance(self.svg, str) or "<svg" not in self.svg or "</svg>" not in self.svg:
            raise ValidationFailure(
                "svg must be a complete standalone SVG document",
                {"field": "svg", "value_type": type(self.svg).__name__},
            )
        for field in ("width", "height"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValidationFailure(
                    f"{field} must be a positive integer",
                    {"field": field, "value": value},
                )


# --------------------------------------------------------------------------------------
# SVG primitives
# --------------------------------------------------------------------------------------


def bar_chart_svg(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    description: str = "",
    width: int = 720,
    height: int = 360,
) -> str:
    """Render a standalone vertical bar chart.

    Args:
        labels: One label per bar. Text is escaped, never interpreted as markup.
        values: Finite numeric values, one per label. Negative values are drawn below the zero
            line, which is what a delta chart needs.
        title: Accessible and visible figure title.
        description: Optional accessible description; when empty a neutral description is used.
        width: Document width in pixels.
        height: Document height in pixels.

    Returns:
        A complete SVG document as a string.

    Raises:
        ValidationFailure: Empty or mismatched inputs, too many bars, non-finite values or an
            invalid canvas size.
    """
    _require_canvas(width, height)
    title_text = _require_title(title)
    labels_text = _require_labels(labels)
    numbers = _require_values(values)
    if len(labels_text) != len(numbers):
        raise ValidationFailure(
            "labels and values must have the same length",
            {"field": "labels/values", "labels": len(labels_text), "values": len(numbers)},
        )
    if len(numbers) > _MAX_BARS:
        raise ValidationFailure(
            f"a bar chart is limited to {_MAX_BARS} bars",
            {"field": "values", "count": len(numbers), "max": _MAX_BARS},
        )

    margin_left = 64.0
    margin_right = 24.0
    margin_top = 48.0
    margin_bottom = 76.0
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    low = min(0.0, *numbers)
    high = max(0.0, *numbers)
    if high - low <= 0.0:
        low, high = -1.0, 1.0
    span = high - low
    low -= span * 0.08
    high += span * 0.08
    span = high - low

    def y_of(value: float) -> float:
        return margin_top + plot_height * (high - value) / span

    slot = plot_width / len(numbers)
    bar_width = max(2.0, slot * 0.62)
    zero_y = y_of(0.0)

    parts: list[str] = [
        _svg_open(width, height, title_text, description or f"Bar chart with {len(numbers)} bars."),
    ]
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_COLOR_BG}"/>')
    parts.append(
        f'<rect x="{_fmt(margin_left)}" y="{_fmt(margin_top)}" '
        f'width="{_fmt(plot_width)}" height="{_fmt(plot_height)}" '
        f'fill="{_COLOR_SURFACE}" stroke="{_COLOR_BORDER}" stroke-width="1"/>'
    )
    for tick in range(5):
        value = low + span * tick / 4.0
        y = y_of(value)
        parts.append(
            f'<line x1="{_fmt(margin_left)}" y1="{_fmt(y)}" '
            f'x2="{_fmt(margin_left + plot_width)}" y2="{_fmt(y)}" '
            f'stroke="{_COLOR_GRID}" stroke-width="1" stroke-dasharray="2 4"/>'
        )
        parts.append(
            f'<text x="{_fmt(margin_left - 10)}" y="{_fmt(y + 4)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="11" fill="{_COLOR_MUTED}">'
            f"{_escape_text(_format_number(value))}</text>"
        )
    parts.append(
        f'<line x1="{_fmt(margin_left)}" y1="{_fmt(zero_y)}" '
        f'x2="{_fmt(margin_left + plot_width)}" y2="{_fmt(zero_y)}" '
        f'stroke="{_COLOR_TEXT}" stroke-width="1.2"/>'
    )

    for index, (label, value) in enumerate(zip(labels_text, numbers, strict=True)):
        center = margin_left + slot * (index + 0.5)
        x = center - bar_width / 2.0
        top = min(zero_y, y_of(value))
        bar_height = abs(y_of(value) - zero_y)
        fill = _COLOR_ACCENT if value >= 0.0 else _COLOR_DANGER
        parts.append(
            f'<rect x="{_fmt(x)}" y="{_fmt(top)}" width="{_fmt(bar_width)}" '
            f'height="{_fmt(max(bar_height, 0.5))}" fill="{fill}" rx="2"/>'
        )
        label_y = top - 6.0 if value >= 0.0 else top + bar_height + 14.0
        parts.append(
            f'<text x="{_fmt(center)}" y="{_fmt(label_y)}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="11" fill="{_COLOR_TEXT}">'
            f"{_escape_text(_format_number(value))}</text>"
        )
        label_x = center
        label_y_axis = margin_top + plot_height + 18.0
        parts.append(
            f'<text x="{_fmt(label_x)}" y="{_fmt(label_y_axis)}" text-anchor="end" '
            f'transform="rotate(-35 {_fmt(label_x)} {_fmt(label_y_axis)})" '
            f'font-family="{_FONT_SANS}" font-size="11" fill="{_COLOR_MUTED}">'
            f"{_escape_text(label)}</text>"
        )

    parts.append(
        f'<text x="{_fmt(width - margin_right)}" y="{_fmt(height - 12)}" text-anchor="end" '
        f'font-family="{_FONT_SANS}" font-size="10" fill="{_COLOR_MUTED}">'
        f"n={len(numbers)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def heatmap_svg(
    matrix: npt.ArrayLike,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    title: str,
    description: str = "",
    width: int = 720,
    height: int = 560,
) -> str:
    """Render a standalone matrix heatmap (for example a linear-CKA matrix).

    Args:
        matrix: Finite two-dimensional matrix ``[n_rows, n_cols]``.
        row_labels: One label per row.
        col_labels: One label per column.
        title: Accessible and visible figure title.
        description: Optional accessible description.
        width: Document width in pixels.
        height: Document height in pixels.

    Returns:
        A complete SVG document as a string.

    Raises:
        ValidationFailure: Malformed matrix or label counts, too large a side, or invalid canvas.
    """
    _require_canvas(width, height)
    title_text = _require_title(title)
    data = as_float_matrix(matrix, name="matrix")
    rows, columns = (int(data.shape[0]), int(data.shape[1]))
    if rows > _MAX_HEATMAP_SIDE or columns > _MAX_HEATMAP_SIDE:
        raise ValidationFailure(
            f"a heatmap side is limited to {_MAX_HEATMAP_SIDE} cells",
            {"field": "matrix", "shape": [rows, columns], "max_side": _MAX_HEATMAP_SIDE},
        )
    row_text = _require_labels(row_labels)
    col_text = _require_labels(col_labels)
    if len(row_text) != rows or len(col_text) != columns:
        raise ValidationFailure(
            "row/column labels must match the matrix shape",
            {
                "field": "row_labels/col_labels",
                "rows": rows,
                "columns": columns,
                "row_labels": len(row_text),
                "col_labels": len(col_text),
            },
        )

    margin_left = 132.0
    margin_top = 84.0
    margin_right = 24.0
    margin_bottom = 24.0
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    cell_w = plot_width / columns
    cell_h = plot_height / rows
    low = float(data.min())
    high = float(data.max())
    span = high - low
    if span <= 0.0:
        span = 1.0

    parts: list[str] = [
        _svg_open(
            width,
            height,
            title_text,
            description or f"Heatmap with {rows} rows and {columns} columns.",
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_COLOR_BG}"/>',
    ]
    for row in range(rows):
        for column in range(columns):
            ratio = (float(data[row, column]) - low) / span
            fill = _mix(_COLOR_SURFACE, _COLOR_ACCENT, ratio)
            x = margin_left + column * cell_w
            y = margin_top + row * cell_h
            parts.append(
                f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(cell_w)}" '
                f'height="{_fmt(cell_h)}" fill="{fill}" stroke="{_COLOR_BG}" stroke-width="0.5"/>'
            )
            cell_text = _escape_text(_format_number(float(data[row, column])))
            parts.append(
                f'<text x="{_fmt(x + cell_w / 2)}" y="{_fmt(y + cell_h / 2 + 3)}" '
                f'text-anchor="middle" font-family="{_FONT_MONO}" '
                f'font-size="{_fmt(_heatmap_font_size(cell_w, cell_h))}" '
                f'fill="{_COLOR_TEXT}">{cell_text}</text>'
            )
    for row, label in enumerate(row_text):
        y = margin_top + (row + 0.5) * cell_h + 4.0
        parts.append(
            f'<text x="{_fmt(margin_left - 8)}" y="{_fmt(y)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="{_COLOR_MUTED}">'
            f"{_escape_text(label)}</text>"
        )
    for column, label in enumerate(col_text):
        x = margin_left + (column + 0.5) * cell_w
        y = margin_top - 10.0
        parts.append(
            f'<text x="{_fmt(x)}" y="{_fmt(y)}" text-anchor="start" '
            f'transform="rotate(-55 {_fmt(x)} {_fmt(y)})" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="{_COLOR_MUTED}">'
            f"{_escape_text(label)}</text>"
        )
    parts.append(
        f'<text x="{_fmt(margin_left)}" y="{_fmt(height - 8)}" '
        f'font-family="{_FONT_SANS}" font-size="10" fill="{_COLOR_MUTED}">'
        f"range [{_format_number(low)}, {_format_number(high)}] · n={rows}x{columns}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def reliability_svg(
    bins: Sequence[Mapping[str, float | int]],
    *,
    title: str,
    description: str = "",
    width: int = 560,
    height: int = 480,
) -> str:
    """Render a reliability diagram from ``calibration.reliability_data`` output.

    The x axis is mean predicted confidence, the y axis is empirical accuracy; the diagonal is
    perfect calibration. Empty bins are retained by the data model but are not drawn as points,
    because an empty bin has no observation to plot (``count = 0``).

    Args:
        bins: At least two mappings with ``index``, ``lower``, ``upper``, ``midpoint``,
            ``count``, ``mean_confidence``, ``accuracy`` and ``gap``.
        title: Accessible and visible figure title.
        description: Optional accessible description.
        width: Document width in pixels.
        height: Document height in pixels.

    Returns:
        A complete SVG document as a string.

    Raises:
        ValidationFailure: Too few bins, malformed fields or an invalid canvas.
    """
    _require_canvas(width, height)
    title_text = _require_title(title)
    records = _validate_reliability_bins(bins)
    margin_left = 64.0
    margin_right = 24.0
    margin_top = 48.0
    margin_bottom = 64.0
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    def x_of(value: float) -> float:
        return margin_left + value * plot_width

    def y_of(value: float) -> float:
        return margin_top + (1.0 - value) * plot_height

    parts: list[str] = [
        _svg_open(
            width,
            height,
            title_text,
            description or "Reliability diagram over equal-width confidence bins.",
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_COLOR_BG}"/>',
        f'<rect x="{_fmt(margin_left)}" y="{_fmt(margin_top)}" '
        f'width="{_fmt(plot_width)}" height="{_fmt(plot_height)}" '
        f'fill="{_COLOR_SURFACE}" stroke="{_COLOR_BORDER}" stroke-width="1"/>',
    ]
    for tick in range(5):
        ratio = tick / 4.0
        x = x_of(ratio)
        y = y_of(ratio)
        parts.append(
            f'<line x1="{_fmt(x)}" y1="{_fmt(margin_top)}" x2="{_fmt(x)}" '
            f'y2="{_fmt(margin_top + plot_height)}" stroke="{_COLOR_GRID}" '
            f'stroke-width="1" stroke-dasharray="2 4"/>'
        )
        parts.append(
            f'<line x1="{_fmt(margin_left)}" y1="{_fmt(y)}" '
            f'x2="{_fmt(margin_left + plot_width)}" y2="{_fmt(y)}" '
            f'stroke="{_COLOR_GRID}" stroke-width="1" stroke-dasharray="2 4"/>'
        )
        parts.append(
            f'<text x="{_fmt(x)}" y="{_fmt(margin_top + plot_height + 16)}" '
            f'text-anchor="middle" font-family="{_FONT_MONO}" font-size="10" '
            f'fill="{_COLOR_MUTED}">{_format_number(ratio)}</text>'
        )
        parts.append(
            f'<text x="{_fmt(margin_left - 8)}" y="{_fmt(y + 3)}" text-anchor="end" '
            f'font-family="{_FONT_MONO}" font-size="10" fill="{_COLOR_MUTED}">'
            f"{_format_number(ratio)}</text>"
        )
    parts.append(
        f'<line x1="{_fmt(x_of(0.0))}" y1="{_fmt(y_of(0.0))}" '
        f'x2="{_fmt(x_of(1.0))}" y2="{_fmt(y_of(1.0))}" '
        f'stroke="{_COLOR_MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    visible = [record for record in records if record["count"] > 0]
    if visible:
        points = " ".join(
            f"{_fmt(x_of(record['mean_confidence']))},{_fmt(y_of(record['accuracy']))}"
            for record in visible
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{_COLOR_ACCENT}" stroke-width="2"/>'
        )
    for record in visible:
        x = x_of(record["mean_confidence"])
        y = y_of(record["accuracy"])
        parts.append(
            f'<circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="4" fill="{_COLOR_SUCCESS}" '
            f'stroke="{_COLOR_BG}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_fmt(x + 8)}" y="{_fmt(y - 6)}" font-family="{_FONT_MONO}" '
            f'font-size="9" fill="{_COLOR_TEXT}">n={record["count"]}</text>'
        )
    parts.append(
        f'<text x="{_fmt(margin_left + plot_width / 2)}" y="{_fmt(height - 18)}" '
        f'text-anchor="middle" font-family="{_FONT_SANS}" font-size="11" '
        f'fill="{_COLOR_MUTED}">mean predicted confidence</text>'
    )
    parts.append(
        f'<text x="{_fmt(18)}" y="{_fmt(margin_top + plot_height / 2)}" text-anchor="middle" '
        f'transform="rotate(-90 {_fmt(18)} {_fmt(margin_top + plot_height / 2)})" '
        f'font-family="{_FONT_SANS}" font-size="11" fill="{_COLOR_MUTED}">empirical accuracy</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# Manifest and Markdown
# --------------------------------------------------------------------------------------


def figure_manifest(figures: Sequence[FigureDocument]) -> dict[str, object]:
    """Return a deterministic JSON-ready manifest for a set of figures.

    Figures are sorted by ``name``; a duplicate name is rejected because a manifest keyed by name
    would otherwise be ambiguous. Each entry carries the SHA-256 of the exact SVG bytes and its
    UTF-8 byte length, so a report bundle can be verified offline.

    Raises:
        ValidationFailure: A figure is not a :class:`FigureDocument` or names are duplicated.
    """
    resolved: list[FigureDocument] = []
    for index, figure in enumerate(figures):
        if not isinstance(figure, FigureDocument):
            raise ValidationFailure(
                "every figure must be a FigureDocument",
                {"field": f"figures[{index}]", "value_type": type(figure).__name__},
            )
        resolved.append(figure)
    names = [figure.name for figure in resolved]
    if len(set(names)) != len(names):
        raise ValidationFailure(
            "figure names must be unique",
            {"field": "figures", "names": sorted(names)},
        )
    entries: list[dict[str, object]] = []
    for figure in sorted(resolved, key=lambda item: item.name):
        payload = figure.svg.encode("utf-8")
        entries.append(
            {
                "name": figure.name,
                "title": figure.title,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "byte_length": len(payload),
                "width": int(figure.width),
                "height": int(figure.height),
            }
        )
    return {
        "manifest_version": "1",
        "figure_count": len(entries),
        "figures": entries,
    }


def benchmark_markdown(result: BenchmarkResult, limitations: Sequence[str]) -> str:
    """Render a deterministic Markdown report for one benchmark result.

    Args:
        result: Completed benchmark result.
        limitations: Required, caller-supplied limitation paragraphs. This function never invents
            a caveat: a run without an explicit limitations section is rejected.

    Returns:
        Markdown text with the metric table, baseline matrix, calibration bins, adapter rows,
        warnings and the mandatory limitations section.

    Raises:
        ValidationFailure: ``result`` is not a :class:`BenchmarkResult` or ``limitations`` is empty.
    """
    if not isinstance(result, BenchmarkResult):
        raise ValidationFailure(
            "result must be a BenchmarkResult",
            {"argument": "result", "value_type": type(result).__name__},
        )
    limitation_text = _require_limitations(limitations)
    lines: list[str] = [
        f"# Benchmark report — `{result.run_id}`",
        "",
        f"- **Dataset hash:** `{result.dataset_hash}`",
        f"- **Verdict (H3):** `{result.verdict}`",
        f"- **Started (UTC):** {result.started_at.isoformat()}",
        f"- **Finished (UTC):** {result.finished_at.isoformat()}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Confidence interval | n |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name in sorted(result.metrics):
        metric = result.metrics[name]
        lines.append(
            f"| {_cell(name)} | {_format_number(metric.value)} | "
            f"[{_format_number(metric.ci_lower)}, {_format_number(metric.ci_upper)}] | "
            f"{metric.n} |"
        )
    lines.extend(
        [
            "",
            "## Baselines",
            "",
            "| Baseline | Task | Metric | Value | n_train | n_test | Applicable | Notes |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
        ]
    )
    for row in result.baselines:
        value = "—" if row.value is None else _format_number(row.value)
        lines.append(
            f"| {_cell(row.name)} | {_cell(row.task)} | {_cell(row.metric)} | {value} | "
            f"{row.n_train} | {row.n_test} | {'yes' if row.applicable else 'no'} | "
            f"{_cell(row.notes or '—')} |"
        )
    lines.extend(
        [
            "",
            "## Calibration",
            "",
            f"- **ECE:** {_format_number(result.calibration.ece)} "
            f"(bins={result.calibration.n_bins}, n={result.calibration.total})",
            "",
            "| Bin | Range | Count | Mean confidence | Accuracy | Gap |",
            "| ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for calibration_bin in result.calibration.bins:
        lines.append(
            f"| {calibration_bin.index} | "
            f"[{_format_number(calibration_bin.lower)}, {_format_number(calibration_bin.upper)}] | "
            f"{calibration_bin.count} | {_format_number(calibration_bin.mean_confidence)} | "
            f"{_format_number(calibration_bin.accuracy)} | {_format_number(calibration_bin.gap)} |"
        )
    lines.extend(
        [
            "",
            "## Adapter controls",
            "",
            "| Adapter | Applicable | Parameters | n_test | R² test | MSE test | "
            "Cosine test | Notes |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    if not result.adapter_results:
        lines.append("| — | no | 0 | 0 | — | — | — | no adapter control was applicable |")
    for adapter in result.adapter_results:
        lines.append(
            f"| {_cell(adapter.adapter_type)} | {'yes' if adapter.applicable else 'no'} | "
            f"{adapter.parameter_count} | {adapter.n_test} | "
            f"{_optional_number(adapter.r2_test)} | {_optional_number(adapter.mse_test)} | "
            f"{_optional_number(adapter.cosine_test)} | {_cell(adapter.notes or '—')} |"
        )
    lines.extend(["", "## Warnings", ""])
    if result.warnings:
        lines.extend(f"- `{_cell(warning)}`" for warning in result.warnings)
    else:
        lines.append("- none")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"{index + 1}. {limitation}" for index, limitation in enumerate(limitation_text))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------


def _svg_open(width: int, height: int, title: str, description: str) -> str:
    """Return the XML declaration plus the opening ``<svg>``, ``<title>`` and ``<desc>``."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="{_SVG_NAMESPACE}" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="figure-title figure-description">\n'
        f'<title id="figure-title">{_escape_text(title)}</title>\n'
        f'<desc id="figure-description">{_escape_text(description)}</desc>'
    )


def _require_canvas(width: int, height: int) -> None:
    """Validate a canvas size."""
    for field, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationFailure(
                f"{field} must be an integer",
                {"field": field, "value_type": type(value).__name__},
            )
        if not _MIN_CANVAS <= value <= _MAX_CANVAS:
            raise ValidationFailure(
                f"{field} must lie in [{_MIN_CANVAS}, {_MAX_CANVAS}]",
                {"field": field, "value": value},
            )


def _require_title(title: str) -> str:
    """Validate a figure title."""
    if not isinstance(title, str) or not title.strip():
        raise ValidationFailure(
            "title must be a non-empty string",
            {"field": "title", "value_type": type(title).__name__},
        )
    if len(title) > _MAX_TITLE_LENGTH:
        raise ValidationFailure(
            f"title must be at most {_MAX_TITLE_LENGTH} characters",
            {"field": "title", "length": len(title)},
        )
    return title


def _require_labels(labels: Sequence[str]) -> tuple[str, ...]:
    """Validate a label sequence."""
    if isinstance(labels, (str, bytes)):
        raise ValidationFailure(
            "labels must be a sequence of strings",
            {"field": "labels", "value_type": type(labels).__name__},
        )
    resolved = tuple(labels)
    if not resolved:
        raise ValidationFailure("labels must not be empty", {"field": "labels"})
    for index, label in enumerate(resolved):
        if not isinstance(label, str) or not label.strip():
            raise ValidationFailure(
                "every label must be a non-empty string",
                {"field": f"labels[{index}]", "value_type": type(label).__name__},
            )
        if len(label) > _MAX_LABEL_LENGTH:
            raise ValidationFailure(
                f"labels must be at most {_MAX_LABEL_LENGTH} characters",
                {"field": f"labels[{index}]", "length": len(label)},
            )
    return resolved


def _require_values(values: Sequence[float]) -> tuple[float, ...]:
    """Validate a numeric value sequence."""
    if isinstance(values, (str, bytes)):
        raise ValidationFailure(
            "values must be a numeric sequence",
            {"field": "values", "value_type": type(values).__name__},
        )
    resolved: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool):
            raise ValidationFailure(
                "values must be real numbers, not booleans",
                {"field": f"values[{index}]", "value_type": "bool"},
            )
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "values must be real numbers",
                {"field": f"values[{index}]", "value_type": type(value).__name__},
            ) from exc
        if not np.isfinite(number):
            raise ValidationFailure(
                "values must be finite",
                {"field": f"values[{index}]", "value": number},
            )
        resolved.append(number)
    if not resolved:
        raise ValidationFailure("values must not be empty", {"field": "values"})
    return tuple(resolved)


def _validate_reliability_bins(bins: object) -> list[dict[str, float | int]]:
    """Return validated reliability-bin mappings sorted by bin index."""
    if isinstance(bins, (str, bytes)):
        raise ValidationFailure(
            "bins must be a sequence of mappings",
            {"field": "bins", "value_type": type(bins).__name__},
        )
    if not isinstance(bins, Sequence):
        raise ValidationFailure(
            "bins must be a sequence of mappings",
            {"field": "bins", "value_type": type(bins).__name__},
        )
    records: list[dict[str, float | int]] = []
    required = (
        "index",
        "lower",
        "upper",
        "midpoint",
        "count",
        "mean_confidence",
        "accuracy",
        "gap",
    )
    for index, raw in enumerate(bins):
        if not isinstance(raw, Mapping):
            raise ValidationFailure(
                "every bin must be a mapping",
                {"field": f"bins[{index}]", "value_type": type(raw).__name__},
            )
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValidationFailure(
                "reliability bins are missing required keys",
                {"field": f"bins[{index}]", "missing": missing},
            )
        record: dict[str, float | int] = {
            "index": _int(raw["index"], field=f"bins[{index}].index", minimum=0),
            "count": _int(raw["count"], field=f"bins[{index}].count", minimum=0),
        }
        for key in ("lower", "upper", "midpoint", "mean_confidence", "accuracy"):
            record[key] = _bounded(raw[key], field=f"bins[{index}].{key}")
        record["gap"] = _bounded_signed(raw["gap"], field=f"bins[{index}].gap")
        records.append(record)
    if len(records) < _MIN_RELIABILITY_BINS:
        raise ValidationFailure(
            f"a reliability diagram requires at least {_MIN_RELIABILITY_BINS} bins",
            {"field": "bins", "count": len(records)},
        )
    records.sort(key=lambda item: int(item["index"]))
    return records


def _require_limitations(limitations: Sequence[str]) -> tuple[str, ...]:
    """Validate the mandatory limitations section."""
    if isinstance(limitations, (str, bytes)):
        raise ValidationFailure(
            "limitations must be a sequence of paragraphs, not a single string",
            {"field": "limitations", "value_type": type(limitations).__name__},
        )
    resolved = tuple(limitations)
    if not resolved:
        raise ValidationFailure(
            "a benchmark report requires at least one explicit limitation",
            {"field": "limitations", "count": 0},
        )
    for index, text in enumerate(resolved):
        if not isinstance(text, str) or not text.strip():
            raise ValidationFailure(
                "every limitation must be a non-empty string",
                {"field": f"limitations[{index}]", "value_type": type(text).__name__},
            )
        if len(text) > _MAX_LIMITATION_LENGTH:
            raise ValidationFailure(
                f"limitations must be at most {_MAX_LIMITATION_LENGTH} characters",
                {"field": f"limitations[{index}]", "length": len(text)},
            )
    return resolved


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------


def _escape_text(value: str) -> str:
    """Escape a text node; quotes are escaped too so the same helper is attribute-safe."""
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _cell(value: str) -> str:
    """Escape a Markdown table cell."""
    return " ".join(value.replace("|", r"\|").split())


def _format_number(value: float) -> str:
    """Format a metric to the protocol's four decimals, without a trailing negative zero."""
    rounded = round(float(value), _DECIMALS)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{_DECIMALS}f}"


def _optional_number(value: float | None) -> str:
    """Format an optional metric."""
    return "—" if value is None else _format_number(value)


def _fmt(value: float) -> str:
    """Format an SVG coordinate deterministically."""
    return f"{float(value):.3f}"


def _heatmap_font_size(cell_w: float, cell_h: float) -> float:
    """Return a small readable font size for a heatmap cell."""
    return max(5.0, min(11.0, min(cell_w, cell_h) * 0.28))


def _mix(start: str, end: str, ratio: float) -> str:
    """Linearly mix two ``#RRGGBB`` colours and return a ``#RRGGBB`` string."""
    clamped = max(0.0, min(1.0, float(ratio)))
    start_rgb = _hex_to_rgb(start)
    end_rgb = _hex_to_rgb(end)
    mixed = tuple(
        round(start_rgb[channel] + (end_rgb[channel] - start_rgb[channel]) * clamped)
        for channel in range(3)
    )
    return "#" + "".join(f"{component:02x}" for component in mixed)


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Parse a ``#RRGGBB`` colour."""
    if len(value) != _HEX_COLOR_LENGTH or not value.startswith("#"):
        raise ValidationFailure(
            "colour must use #RRGGBB form",
            {"field": "colour", "value": value},
        )
    return (int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16))


def _int(value: object, *, field: str, minimum: int) -> int:
    """Return a bounded integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < minimum:
        raise ValidationFailure(
            f"{field} must be >= {minimum}",
            {"field": field, "value": value},
        )
    return value


def _bounded_signed(value: object, *, field: str) -> float:
    """Return a finite float in ``[-1, 1]`` (the signed calibration gap)."""
    number = _finite_number(value, field=field)
    if not -1.0 <= number <= 1.0:
        raise ValidationFailure(
            f"{field} must be a finite value in [-1, 1]",
            {"field": field, "value": number},
        )
    return number


def _bounded(value: object, *, field: str) -> float:
    """Return a finite float in ``[0, 1]`` for reliability fields."""
    number = _finite_number(value, field=field)
    if not 0.0 <= number <= 1.0:
        raise ValidationFailure(
            f"{field} must be a finite value in [0, 1]",
            {"field": field, "value": number},
        )
    return number


def _finite_number(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float or raise :class:`ValidationFailure`."""
    if isinstance(value, bool):
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "value_type": "bool"},
        )
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "value_type": type(value).__name__},
        ) from exc
    if not np.isfinite(number):
        raise ValidationFailure(
            f"{field} must be finite",
            {"field": field, "value": number},
        )
    return number
