"""Escaped rendering of decoded/payload-derived text (T-10, UI-08)."""

from __future__ import annotations

from pathlib import Path

import pytest

from john_connor.benchmarks.report import bar_chart_svg
from john_connor.core.rendering import escape_untrusted_text

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "src" / "john_connor" / "dashboard_static"

pytestmark = pytest.mark.security

PAYLOAD = '<img src=x onerror="alert(1)"><script>alert(2)</script>'


@pytest.mark.security
def test_decoded_text_escaped() -> None:
    escaped = escape_untrusted_text(PAYLOAD)
    assert "<img" not in escaped
    assert "<script" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&quot;" in escaped


@pytest.mark.security
def test_svg_label_is_escaped() -> None:
    svg = bar_chart_svg([PAYLOAD, "safe"], [1.0, 2.0], title="Decoded text")
    assert "<script>" not in svg
    assert "<img" not in svg
    assert "&lt;script&gt;" in svg


@pytest.mark.security
def test_dashboard_uses_text_content_never_inner_html() -> None:
    """If the buildless dashboard exists, payload-derived rendering must use textContent."""
    if not DASHBOARD.exists():
        pytest.skip("dashboard not built yet (JC-082..084)")
    for path in sorted(DASHBOARD.rglob("*.js")):
        source = path.read_text(encoding="utf-8")
        assert ".innerHTML" not in source
        assert "insertAdjacentHTML" not in source
        assert "document.write" not in source
        assert "eval(" not in source
