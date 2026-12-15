"""Buildless dashboard contract tests (JC-082..084, UI-01..UI-07).

The suite inspects the source assets served by FastAPI and the real HTTP responses. It proves the
structural contracts that can be checked without a browser engine: all routes and assets load, the
mandatory loading/empty/error states exist with real CTAs and retry controls, responsive and
keyboard CSS rules are present, and no external URL/CDN is referenced. Live browser aesthetics are
verified separately by the ui-artisan review recorded in ITERATION_LOG.md.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from tests.integration.api import api_harness

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "john_connor" / "dashboard_static"
ROUTES = (
    "/",
    "/models",
    "/inspector",
    "/observatory",
    "/latent",
    "/alignment",
    "/protocol",
    "/defense",
    "/experiments",
    "/forensics",
    "/reports",
    "/health",
)


def _read(relative: str) -> str:
    return (STATIC / relative).read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {
        str(path.relative_to(STATIC)): path.read_text(encoding="utf-8")
        for path in sorted(STATIC.rglob("*"))
        if path.is_file() and path.suffix in {".html", ".js", ".css"}
    }


def test_foundation_assets_and_routes_present(tmp_path: Path, synthetic_checkpoint: Path) -> None:
    """JC-082 foundation: shell, modules, design tokens and every view route are served."""
    for required in (
        "index.html",
        "app.js",
        "router.js",
        "api.js",
        "charts.js",
        "views.js",
        "styles/tokens.css",
        "styles/base.css",
        "styles/layout.css",
        "styles/components.css",
        "components/dom.js",
        "components/badge.js",
        "components/state.js",
        "components/table.js",
        "components/json-viewer.js",
    ):
        assert (STATIC / required).is_file(), required
    index = _read("index.html")
    assert '<script type="module" src="/app.js"></script>' in index
    for stylesheet in ("tokens.css", "base.css", "layout.css", "components.css"):
        assert f"/styles/{stylesheet}" in index
    assert (
        index.index("tokens.css")
        < index.index("base.css")
        < index.index("layout.css")
        < index.index("components.css")
    )
    views = _read("views.js")
    for route in ROUTES:
        assert f'"{route}":' in views, route
        assert f'href="#{route}"' in index, route
    assert "lineSeries" in _read("charts.js")
    assert "barSeries" in _read("charts.js")
    assert "scatterCanvas" in _read("charts.js")

    with api_harness(tmp_path, synthetic_checkpoint) as api:
        root = api.client.get("/")
        assert root.status_code == 200
        assert "ATAQUE JOHN CONNOR" in root.text
        assert "default-src 'self'" in root.headers["content-security-policy"]
        for asset in (
            "/app.js",
            "/views.js",
            "/router.js",
            "/api.js",
            "/charts.js",
            "/styles/tokens.css",
            "/components/state.js",
        ):
            response = api.client.get(asset)
            assert response.status_code == 200, asset


def test_loading_states_present() -> None:
    """UI-01: structural skeleton components and loading calls exist for async views."""
    state = _read("components/state.js")
    assert "skeletonTable" in state
    assert "skeletonCards" in state
    assert "skeleton-row" in state
    views = _read("views.js")
    assert "skeletonTable" in views
    assert "skeletonCards" in views
    assert "loading:" in views


def test_empty_states_have_cta() -> None:
    """UI-02: every empty state explains why and offers a real CTA."""
    state = _read("components/state.js")
    assert "actionLabel" in state
    assert "onAction" in state
    assert "btn btn-primary" in state
    views = _read("views.js")
    assert views.count("emptyState({") >= 10
    assert views.count("onAction:") >= 10
    assert "Sin datos" in state


def test_error_states_recoverable() -> None:
    """UI-03: errors expose the machine code and an idempotent Retry control."""
    state = _read("components/state.js")
    assert "error.code" in state
    assert "Retry" in state
    assert "onRetry" in state
    views = _read("views.js")
    assert "errorBanner(error, () => { void execute(); })" in views
    api_js = _read("api.js")
    assert "ApiError" in api_js
    assert "requestId" in api_js
    assert "retries: 2" in api_js
    assert 'method === "GET"' in api_js


def test_responsive_no_horizontal_scroll() -> None:
    """UI-04: 375/768/1440 layouts, collapsed tables and scrollable canvas wrappers."""
    base = _read("styles/base.css")
    layout = _read("styles/layout.css")
    components = _read("styles/components.css")
    assert "overflow-x: hidden" in base
    assert "@media (max-width: 860px)" in layout
    assert "@media (max-width: 768px)" in layout
    assert "@media (max-width: 420px)" in layout
    assert "table.responsive" in layout
    assert "content: attr(data-label)" in layout
    assert "minmax(0, 1fr)" in layout
    assert ".chart-canvas-wrap" in components
    assert "overflow-x: auto" in components
    assert "data-label" in _read("components/table.js")


def test_keyboard_navigation() -> None:
    """UI-06: skip link, focus-visible ring, semantic landmarks and aria-live regions."""
    base = _read("styles/base.css")
    index = _read("index.html")
    assert ":focus-visible" in base
    assert "outline: var(--focus-ring)" in base
    assert "--focus-ring: 2px solid var(--accent-primary)" in _read("styles/tokens.css")
    assert "skip-link" in index
    assert "Saltar al contenido" in index
    assert "<main" in index
    assert "<nav" in index
    assert "<aside" in index
    assert 'aria-live="polite"' in index
    assert "prefers-reduced-motion" in base
    assert "aria-expanded" in index
    assert 'tabindex="-1"' in index


def test_no_external_requests() -> None:
    """UI-07: zero external URLs/CDNs, no external fetch targets and no analytics."""
    for name, source in _all_sources().items():
        lowered = source.lower()
        assert "http://" not in lowered.replace("http://www.w3.org/2000/svg", ""), name
        assert "https://" not in lowered, name
        assert "//cdn" not in lowered, name
        assert "@import" not in lowered, name
        assert "google-analytics" not in lowered, name
        assert "fonts.googleapis" not in lowered, name
    api_js = _read("api.js")
    assert 'API_BASE = "/api/v1"' in api_js
    assert re.search(r"fetch\(`\$\{API_BASE\}", api_js)
