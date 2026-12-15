"""Documentation contract (JC-008).

The README is part of the product: it must describe the real offline workflow, reference only
existing local assets, and never leak secrets. `.env.example` must contain configuration
placeholders, never credentials.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(r"(?i)(password|secret|token)\s*=\s*[^\s#]{12,}"),
)


@pytest.mark.unit
def test_readme_describes_the_offline_workflow() -> None:
    assert "bootstrap" in README.lower()
    assert "offline" in README.lower()
    assert "scripts/bootstrap.sh" in README or "scripts/bootstrap_offline.sh" in README
    assert "make verify" in README


@pytest.mark.unit
def test_readme_contains_no_network_install_instructions() -> None:
    forbidden = (
        "pip install",
        "npm install",
        "yarn add",
        "pnpm add",
        "docker run",
        "curl https://",
        "curl -sSL",
        "huggingface-cli download",
    )
    lowered = README.lower()
    for token in forbidden:
        assert token.lower() not in lowered, f"README instructs a forbidden operation: {token}"


@pytest.mark.unit
def test_readme_local_assets_exist() -> None:
    references = set(re.findall(r'src="([^"]+)"', README))
    references.update(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README))
    local = {
        ref for ref in references if not ref.startswith(("http://", "https://", "#", "mailto:"))
    }
    assert local, "README does not reference any local asset"
    missing = [ref for ref in sorted(local) if not (ROOT / ref).is_file()]
    assert not missing, f"README references missing assets: {missing}"


@pytest.mark.unit
def test_env_example_is_secret_free_and_local_only() -> None:
    for pattern in SECRET_PATTERNS:
        assert not pattern.search(ENV_EXAMPLE), (
            f".env.example contains secret-like material: {pattern.pattern}"
        )
    assert "JC_MODEL_ROOT=" in ENV_EXAMPLE
    assert "127.0.0.1" in ENV_EXAMPLE, "API must bind to loopback by default"
    assert "JC_OFFLINE_MODE=true" in ENV_EXAMPLE


@pytest.mark.unit
def test_readme_states_real_epistemic_status_without_overclaiming() -> None:
    lowered = README.lower()
    assert "el-002" in lowered
    assert "experimental" in lowered
    assert "refuted" in lowered or "refutad" in lowered
    for overclaim in (
        "hemos demostrado",
        "descubrimiento confirmado",
        "lenguaje universal demostrado",
        "production-ready frontier",
    ):
        assert overclaim not in lowered
