"""Shared test fixtures for ATAQUE JOHN CONNOR.

All fixtures are local and deterministic: no network, no downloads, no dependency on the
researcher's external model directory. The synthetic checkpoint is a *registry fixture* with the
declared Qwen2MoE shape (2 layers, hidden 8, vocab 16); it is not a trained model and must never be
used as scientific evidence.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from safetensors.numpy import save_file

FIXED_SEED = 20261211


@dataclass(frozen=True)
class KeyPair:
    """Ephemeral Ed25519 key pair material for signature tests."""

    private_bytes: bytes
    public_bytes: bytes

    def sign(self, message: bytes) -> bytes:
        private_key = Ed25519PrivateKey.from_private_bytes(self.private_bytes)
        return private_key.sign(message)

    def verify(self, signature: bytes, message: bytes) -> bool:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        public_key = Ed25519PublicKey.from_public_bytes(self.public_bytes)
        try:
            public_key.verify(signature, message)
        except InvalidSignature:
            return False
        return True


@pytest.fixture
def temp_data_root(tmp_path: Path) -> Path:
    """Isolated data root with the directories the runtime expects."""
    for name in ("keys", "artifacts", "experiments", "reports", "audit"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def sqlite_db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """File-backed SQLite connection in WAL mode (in-memory WAL is a no-op)."""
    connection = sqlite3.connect(tmp_path / "test.sqlite3")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("CREATE TABLE probe (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
    connection.commit()
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture(scope="session")
def ed25519_keys() -> KeyPair:
    private_key = Ed25519PrivateKey.generate()
    return KeyPair(
        private_bytes=private_key.private_bytes_raw(),
        public_bytes=private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
    )


@pytest.fixture
def synthetic_checkpoint(tmp_path: Path) -> Path:
    """Deterministic safetensors micro-checkpoint shaped like a 2-layer Qwen2MoE."""
    directory = tmp_path / "synthetic_moe"
    directory.mkdir()
    (directory / "config.json").write_text(
        """{
  "architectures": ["Qwen2MoeForCausalLM"],
  "model_type": "qwen2_moe",
  "hidden_size": 8,
  "intermediate_size": 16,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "num_experts": 2,
  "num_experts_per_tok": 1,
  "vocab_size": 16,
  "tie_word_embeddings": false,
  "torch_dtype": "float32"
}
""",
        encoding="utf-8",
    )
    rng = np.random.default_rng(FIXED_SEED)
    tensors = {
        "model.embed_tokens.weight": rng.standard_normal((16, 8), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((8, 8), dtype=np.float32),
        "model.layers.0.mlp.gate.weight": rng.standard_normal((2, 8), dtype=np.float32),
        "model.layers.1.self_attn.q_proj.weight": rng.standard_normal((8, 8), dtype=np.float32),
        "model.norm.weight": rng.standard_normal((8,), dtype=np.float32),
    }
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


@pytest.fixture
def deny_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-deny socket construction and DNS resolution; monkeypatch restores it on teardown."""
    import socket

    def blocked(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("network access denied by the offline test harness")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket, "gethostbyname", blocked)


@pytest.fixture(scope="session", autouse=True)
def _enforce_offline_when_requested() -> Iterator[None]:
    """Set JC_OFFLINE_TESTS=1 in CI to deny sockets for the whole session."""
    if os.environ.get("JC_OFFLINE_TESTS") != "1":
        yield
        return

    import socket

    original = {
        "socket": socket.socket,
        "create_connection": socket.create_connection,
        "getaddrinfo": socket.getaddrinfo,
        "gethostbyname": socket.gethostbyname,
    }

    def blocked(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("network access denied by JC_OFFLINE_TESTS=1")

    socket.socket = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket.getaddrinfo = blocked  # type: ignore[assignment]
    socket.gethostbyname = blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = original["socket"]  # type: ignore[assignment]
        socket.create_connection = original["create_connection"]  # type: ignore[assignment]
        socket.getaddrinfo = original["getaddrinfo"]  # type: ignore[assignment]
        socket.gethostbyname = original["gethostbyname"]  # type: ignore[assignment]


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the explicit opt-in flag for slow model-loading tests (TASKS verification)."""
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run slow tests that load local checkpoints",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``slow``-marked tests unless the caller passes ``--runslow``."""
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow test; pass --runslow to execute")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
