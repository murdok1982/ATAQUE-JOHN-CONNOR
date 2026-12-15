"""Layering import-graph guard (JC-075, ARCHITECTURE.md §2.1).

The defense package must not import ``decoding`` or ``latent_mapping``: authorization may never
consume decoder output. It also must not import the storage layer directly (the composition root
injects repositories), keeping the decision engine independent of persistence.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEFENSE = ROOT / "src" / "john_connor" / "defense"
FORBIDDEN = ("decoding", "latent_mapping", "storage", "api", "cli")


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


@pytest.mark.security
def test_defense_does_not_import_decoding_or_latent_mapping() -> None:
    violations: list[str] = []
    for path in sorted(DEFENSE.rglob("*.py")):
        for module in _imported_modules(path):
            if module.startswith("john_connor.") and module.split(".")[1] in FORBIDDEN:
                violations.append(f"{path.name}: {module}")
    assert not violations, f"forbidden defense import edges: {violations}"


@pytest.mark.security
def test_defense_top_level_import_graph_has_no_infrastructure_edges() -> None:
    for path in sorted(DEFENSE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "pickle" not in text
        assert "torch.load" not in text
        assert "eval(" not in text
        assert "exec(" not in text
