"""Design-system token contract: WCAG AA contrast and strict scales (UI-05, REQ-47/50)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "john_connor" / "dashboard_static"
TOKENS_CSS = STATIC / "styles" / "tokens.css"

pytestmark = pytest.mark.unit

VARIABLE_RE = re.compile(r"(--[a-z0-9-]+)\s*:\s*([^;]+);")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _tokens() -> dict[str, str]:
    text = TOKENS_CSS.read_text(encoding="utf-8")
    return {name: value.strip() for name, value in VARIABLE_RE.findall(text)}


def _luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(foreground: str, background: str) -> float:
    high, low = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_token_contrast_ratios() -> None:
    """Every text/background token pair meets WCAG AA (>= 4.5:1)."""
    tokens = _tokens()
    required = (
        "bg-canvas",
        "bg-surface",
        "bg-elevated",
        "border-subtle",
        "border-strong",
        "text-primary",
        "text-secondary",
        "text-muted",
        "accent-primary",
        "accent-foreground",
        "status-success",
        "status-warning",
        "status-danger",
    )
    for name in required:
        assert HEX_RE.fullmatch(tokens[f"--{name}"]), name
    pairs = [
        ("text-primary", "bg-canvas"),
        ("text-primary", "bg-surface"),
        ("text-secondary", "bg-surface"),
        ("text-muted", "bg-surface"),
        ("text-muted", "bg-elevated"),
        ("accent-primary", "bg-canvas"),
        ("accent-foreground", "accent-primary"),
        ("status-success", "bg-canvas"),
        ("status-warning", "bg-canvas"),
        ("status-danger", "bg-canvas"),
        ("status-danger", "bg-surface"),
    ]
    for foreground, background in pairs:
        ratio = contrast_ratio(tokens[f"--{foreground}"], tokens[f"--{background}"])
        assert ratio >= 4.5, f"{foreground} on {background} = {ratio:.2f}"


def test_scale_tokens_are_complete() -> None:
    tokens = _tokens()
    for step, pixels in (
        ("1", 4),
        ("2", 8),
        ("3", 12),
        ("4", 16),
        ("6", 24),
        ("8", 32),
        ("12", 48),
        ("16", 64),
    ):
        assert tokens[f"--space-{step}"] == f"{pixels}px"
    assert tokens["--radius-sm"] == "6px"
    assert tokens["--radius-md"] == "10px"
    assert tokens["--radius-lg"] == "14px"
    assert "system-ui" in tokens["--font-sans"]
    assert "ui-monospace" in tokens["--font-mono"]
    assert "@import" not in TOKENS_CSS.read_text(encoding="utf-8")
    assert "http" not in TOKENS_CSS.read_text(encoding="utf-8")
