"""Unsafe-deserialization ban (security).

The platform never deserializes executable artifacts. This test enforces the rule statically over
the entire package: no pickle, dill, joblib, marshal, or torch.load calls, and no dynamic import of
code from an artifact path. It is independent of whether a module currently uses tensors.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "john_connor"

BANNED_MODULES = {"pickle", "dill", "joblib", "marshal", "shelve"}
BANNED_CALLS = {
    ("torch", "load"),
    ("numpy", "load"),
    ("joblib", "load"),
    ("pickle", "load"),
    ("pickle", "loads"),
    ("marshal", "loads"),
    ("dill", "loads"),
}


def _iter_nodes() -> list[tuple[Path, ast.AST]]:
    nodes: list[tuple[Path, ast.AST]] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        nodes.extend((path, node) for node in ast.walk(tree))
    return nodes


@pytest.mark.security
def test_no_banned_deserialization_imports() -> None:
    violations: list[str] = []
    for path, node in _iter_nodes():
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_MODULES:
                    violations.append(f"{path.relative_to(ROOT)}: import {alias.name}")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in BANNED_MODULES
        ):
            violations.append(f"{path.relative_to(ROOT)}: from {node.module} import ...")
    assert not violations, f"banned deserialization imports: {violations}"


@pytest.mark.security
def test_no_banned_deserialization_calls() -> None:
    violations: list[str] = []
    for path, node in _iter_nodes():
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and (func.value.id, func.attr) in BANNED_CALLS
        ):
            violations.append(f"{path.relative_to(ROOT)}: {func.value.id}.{func.attr}()")
    assert not violations, f"banned deserialization calls: {violations}"


@pytest.mark.security
def test_no_dynamic_import_of_artifacts() -> None:
    violations: list[str] = []
    for path, node in _iter_nodes():
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name in {"exec", "eval", "compile"}:
            violations.append(f"{path.relative_to(ROOT)}: {name}()")
        if name == "__import__" and node.args:
            argument = node.args[0]
            if not (isinstance(argument, ast.Constant) and isinstance(argument.value, str)):
                violations.append(f"{path.relative_to(ROOT)}: __import__ with non-literal argument")
    assert not violations, f"dynamic code execution: {violations}"


@pytest.mark.security
def test_bin_artifact_rejected_and_no_pickle_import(tmp_path: Path) -> None:
    """AC-09: a .bin/.pt artifact is rejected by the safe loader before any import of pickle."""
    import sys

    from john_connor.models.fingerprint import UnsafeArtifactError
    from john_connor.models.loader import SafeModelLoader

    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00")
    before = "pickle" in sys.modules
    with pytest.raises(UnsafeArtifactError):
        SafeModelLoader().inspect(artifact)
    # The static AST suite above proves the source never imports pickle; here we also confirm the
    # rejected artifact did not cause the running interpreter to import it.
    assert "pickle" not in sys.modules or before
