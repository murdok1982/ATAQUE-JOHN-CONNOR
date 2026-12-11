"""End-to-end CLI workflows over a temporary data root and model root (JC-017).

Every test drives the real composition root through :func:`john_connor.cli.main.run`: settings come
from ``JC_*`` environment variables (the same path the console entry point uses), the database is
the shipped migration, and the checkpoint is the deterministic synthetic Qwen2MoE fixture copied
into a writable model root. Nothing reaches the network and nothing touches the developer's real
data directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from safetensors.numpy import load_file, save_file

from john_connor.cli.main import run

pytestmark = pytest.mark.integration

KEY_ID_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Workspace:
    """Isolated data root, model root and checkpoint for one CLI workflow."""

    data_dir: Path
    model_root: Path
    checkpoint: Path


@pytest.fixture
def workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_checkpoint: Path,
) -> Workspace:
    """Create isolated roots and point the ``JC_*`` environment at them."""
    data_dir = tmp_path / "data"
    model_root = tmp_path / "models"
    model_root.mkdir()
    checkpoint = model_root / "tiny-moe"
    shutil.copytree(synthetic_checkpoint, checkpoint)
    monkeypatch.setenv("JC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("JC_MODEL_ROOT", str(model_root))
    for name in ("JC_KEY_DIR", "JC_DATABASE_URL", "JC_ARTIFACT_DIR"):
        monkeypatch.delenv(name, raising=False)
    return Workspace(data_dir=data_dir, model_root=model_root, checkpoint=checkpoint)


def _run_cli(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, dict[str, Any] | None, str]:
    """Run one CLI invocation and return ``(exit_code, stdout_json, stderr)``."""
    code = run(argv)
    captured = capsys.readouterr()
    payload = json.loads(captured.out) if captured.out.strip() else None
    return code, payload, captured.err


def _clone_checkpoint(source: Path, destination: Path) -> Path:
    """Copy a checkpoint and perturb one tensor so its weights digest differs."""
    shutil.copytree(source, destination)
    weights = destination / "model.safetensors"
    tensors = load_file(str(weights))
    key = "model.norm.weight"
    tensors[key] = (tensors[key] + 0.5).astype(tensors[key].dtype)
    save_file(tensors, str(weights))
    return destination


# --------------------------------------------------------------------------------------------------
# Database workflow
# --------------------------------------------------------------------------------------------------


def test_db_migrate_then_status_reports_schema_version(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, migrated, err = _run_cli(["db", "migrate", "--json"], capsys)
    assert code == 0, err
    assert migrated is not None
    assert migrated["applied"] == 1
    assert migrated["current"] == 1
    assert migrated["latest"] == 1
    assert migrated["pending"] == []
    assert migrated["up_to_date"] is True
    assert migrated["applied_versions"] == [1]
    assert (workspace.data_dir / "jc.db").is_file()

    code, status, err = _run_cli(["--json", "db", "status"], capsys)
    assert code == 0, err
    assert status is not None
    assert status["current"] == 1
    assert status["latest"] == 1
    assert status["pending"] == []
    assert status["up_to_date"] is True
    assert status["applied"][0]["version"] == 1


def test_db_status_before_migrating_does_not_apply_anything(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, status, err = _run_cli(["db", "status", "--json"], capsys)

    assert code == 0, err
    assert status is not None
    assert status["current"] == 0
    assert status["pending"] == [1]
    assert status["up_to_date"] is False
    assert status["applied"] == []


# --------------------------------------------------------------------------------------------------
# Model registry workflow
# --------------------------------------------------------------------------------------------------


def test_models_ingest_is_idempotent(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, first, err = _run_cli(
        ["models", "ingest", str(workspace.checkpoint), "--name", "tiny-moe", "--json"],
        capsys,
    )
    assert code == 0, err
    assert first is not None
    assert first["name"] == "tiny-moe"
    assert first["id"]
    assert first["param_count"] == 280
    assert first["tensor_count"] == 5
    assert first["provenance_status"] == "EXPERIMENTAL"
    assert first["architecture"] == "Qwen2MoeForCausalLM"

    code, second, err = _run_cli(
        ["models", "ingest", str(workspace.checkpoint), "--name", "tiny-moe", "--json"],
        capsys,
    )
    assert code == 0, err
    assert second is not None
    assert second["id"] == first["id"]

    code, page, err = _run_cli(["models", "list", "--json"], capsys)
    assert code == 0, err
    assert page is not None
    assert page["meta"] == {"total": 1, "limit": 50, "offset": 0}
    assert len(page["data"]) == 1


def test_models_list_paginates(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    second_checkpoint = _clone_checkpoint(workspace.checkpoint, workspace.model_root / "tiny-two")
    for path, name in ((workspace.checkpoint, "model-a"), (second_checkpoint, "model-b")):
        code, payload, err = _run_cli(
            ["models", "ingest", str(path), "--name", name, "--json"],
            capsys,
        )
        assert code == 0, err
        assert payload is not None
        assert payload["name"] == name

    code, first_page, err = _run_cli(
        ["models", "list", "--limit", "1", "--offset", "0", "--json"],
        capsys,
    )
    assert code == 0, err
    assert first_page is not None
    assert first_page["meta"] == {"total": 2, "limit": 1, "offset": 0}
    assert len(first_page["data"]) == 1

    code, second_page, err = _run_cli(
        ["models", "list", "--limit", "1", "--offset", "1", "--json"],
        capsys,
    )
    assert code == 0, err
    assert second_page is not None
    assert second_page["meta"] == {"total": 2, "limit": 1, "offset": 1}
    names = {
        first_page["data"][0]["name"],
        second_page["data"][0]["name"],
    }
    assert names == {"model-a", "model-b"}

    code, empty_page, err = _run_cli(
        ["models", "list", "--limit", "1", "--offset", "5", "--json"],
        capsys,
    )
    assert code == 0, err
    assert empty_page is not None
    assert empty_page["data"] == []


def test_models_show_by_id_and_by_name(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, ingested, err = _run_cli(
        ["models", "ingest", str(workspace.checkpoint), "--name", "tiny-moe", "--json"],
        capsys,
    )
    assert code == 0, err
    assert ingested is not None
    model_id = ingested["id"]

    code, by_id, err = _run_cli(["models", "show", str(model_id), "--json"], capsys)
    assert code == 0, err
    assert by_id is not None
    assert by_id["id"] == model_id

    code, by_name, err = _run_cli(["models", "show", "tiny-moe", "--json"], capsys)
    assert code == 0, err
    assert by_name is not None
    assert by_name["id"] == model_id


def test_unknown_model_exits_with_not_found(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, payload, err = _run_cli(["models", "show", "ghost-model", "--json"], capsys)

    assert code == 3
    assert payload is None
    error = json.loads(err)["error"]
    assert error["code"] == "jc.resource.not_found"


# --------------------------------------------------------------------------------------------------
# Key workflow
# --------------------------------------------------------------------------------------------------


def test_keys_init_and_list_keep_a_stable_fingerprint(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, created, err = _run_cli(["keys", "init", "researcher", "--json"], capsys)
    assert code == 0, err
    assert created is not None
    assert created["name"] == "researcher"
    assert KEY_ID_RE.fullmatch(str(created["key_id"]))
    private_path = Path(str(created["private_pem_path"]))
    public_path = Path(str(created["public_pem_path"]))
    assert private_path.is_file()
    assert public_path.is_file()
    assert private_path.is_relative_to(workspace.data_dir)
    assert "PRIVATE KEY" not in json.dumps(created)

    if os.name == "posix":
        assert stat.S_IMODE(private_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(public_path.stat().st_mode) == 0o644
        assert stat.S_IMODE((workspace.data_dir / "keys").stat().st_mode) == 0o700

    code, duplicate, stderr = _run_cli(["keys", "init", "researcher", "--json"], capsys)
    assert code == 4
    assert duplicate is None
    assert json.loads(stderr)["error"]["code"] == "jc.resource.conflict"

    code, listed, err = _run_cli(["keys", "list", "--json"], capsys)
    assert code == 0, err
    assert listed is not None
    assert listed["count"] == 1
    keys = listed["keys"]
    assert isinstance(keys, list)
    assert keys[0]["key_id"] == created["key_id"]

    code, listed_again, err = _run_cli(["keys", "list", "--json"], capsys)
    assert code == 0, err
    assert listed_again is not None
    assert listed_again["keys"][0]["key_id"] == created["key_id"]
    assert "PRIVATE KEY" not in json.dumps(listed_again)


def test_keys_reject_path_traversal(
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, payload, err = _run_cli(["keys", "init", "../escape", "--json"], capsys)

    assert code == 1
    assert payload is None
    error = json.loads(err)["error"]
    assert error["code"] == "jc.validation.failed"
    assert not (workspace.data_dir / "keys").exists()
    assert not (workspace.data_dir.parent / "escape.key.pem").exists()
