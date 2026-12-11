"""Contract tests for the test-harness fixtures (JC-006).

They prove the harness itself: sandboxed data roots, WAL SQLite, deterministic synthetic
checkpoints, Ed25519 material and socket denial. A broken harness silently invalidates every
downstream test, so it is tested first.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open


@pytest.mark.unit
def test_temp_data_root_is_isolated_and_complete(temp_data_root: Path) -> None:
    assert temp_data_root.is_dir()
    for name in ("keys", "artifacts", "experiments", "reports", "audit"):
        assert (temp_data_root / name).is_dir()


@pytest.mark.unit
def test_sqlite_fixture_uses_wal_and_foreign_keys(sqlite_db) -> None:
    mode = sqlite_db.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    assert sqlite_db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    sqlite_db.execute("INSERT INTO probe (value) VALUES ('ok')")
    sqlite_db.commit()
    assert sqlite_db.execute("SELECT value FROM probe").fetchone()[0] == "ok"


@pytest.mark.unit
def test_synthetic_checkpoint_is_deterministic_and_bounded(synthetic_checkpoint: Path) -> None:
    config = json.loads((synthetic_checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "qwen2_moe"
    assert config["hidden_size"] == 8
    assert config["num_hidden_layers"] == 2
    assert config["vocab_size"] == 16

    weights = synthetic_checkpoint / "model.safetensors"
    assert weights.is_file()
    first = hashlib.sha256(weights.read_bytes()).hexdigest()

    with safe_open(weights, framework="numpy") as handle:
        keys = list(handle.keys())
        embedding = handle.get_tensor("model.embed_tokens.weight")
    assert embedding.shape == (16, 8)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()
    assert len(keys) == 5

    # The generator must be reproducible from the declared seed.
    rng = np.random.default_rng(20261211)
    expected = rng.standard_normal((16, 8), dtype=np.float32)
    assert np.array_equal(embedding, expected)
    assert first == hashlib.sha256(weights.read_bytes()).hexdigest()


@pytest.mark.unit
def test_ed25519_fixture_signs_and_rejects_tampering(ed25519_keys) -> None:
    message = b"jclp-envelope-canonical-bytes"
    signature = ed25519_keys.sign(message)
    assert len(signature) == 64
    assert ed25519_keys.verify(signature, message)
    assert not ed25519_keys.verify(signature, message + b"x")
    assert not ed25519_keys.verify(b"\x00" * 64, message)


@pytest.mark.unit
def test_socket_denial_harness_blocks_network(deny_network) -> None:
    import socket

    with pytest.raises(RuntimeError, match="offline test harness"):
        socket.socket()
    with pytest.raises(RuntimeError, match="offline test harness"):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(RuntimeError, match="offline test harness"):
        socket.getaddrinfo("example.com", 443)
