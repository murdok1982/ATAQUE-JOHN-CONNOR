"""Offline flows: startup, ingest, capture, protocol, defense, export and verify (JC-100).

Every socket primitive is replaced by a counter that raises; the test asserts zero attempts across
the real API stack and core domain components. This complements the OS-level isolation notes in
the operator documentation: a socket monkeypatch proves the code path makes no calls, not that an
arbitrary hostile binary is sandboxed.
"""

from __future__ import annotations

import hashlib
import socket
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from tests.integration.api import api_harness, role_headers

from john_connor.core.clock import FixedClock
from john_connor.defense.verifier import IntegrityVerifier
from john_connor.instrumentation.extractor import RepresentationExtractor
from john_connor.instrumentation.tokenizer import JCByteTokenizer
from john_connor.protocol.envelope import AuthorizationScope, JCLPEnvelope, TensorSchema
from john_connor.protocol.nonce import NonceCache, new_nonce
from john_connor.protocol.signing import InMemoryKeyRegistry, sign_envelope
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.offline

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def network_guard(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def _deny(kind: str):
        def blocked(*_args: object, **_kwargs: object) -> None:
            attempts.append(kind)
            raise RuntimeError(f"outbound network attempt denied: {kind}")

        return blocked

    _original_socket = socket.socket

    class _GuardedSocket(_original_socket):  # type: ignore[misc, valid-type]
        def __init__(self, family: int = -1, type: int = -1, proto: int = -1, fileno=None):  # type: ignore[no-untyped-def]  # noqa: A002
            if family in (socket.AF_INET, socket.AF_INET6):
                attempts.append("socket.inet")
                raise RuntimeError("outbound network attempt denied: inet socket")
            super().__init__(family, type, proto, fileno)

    monkeypatch.setattr(socket, "socket", _GuardedSocket)
    monkeypatch.setattr(socket, "create_connection", _deny("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", _deny("socket.getaddrinfo"))
    monkeypatch.setattr(socket, "gethostbyname", _deny("socket.gethostbyname"))
    return attempts


def test_core_flows_use_zero_sockets(
    tmp_path: Path, network_guard: list[str], synthetic_checkpoint: Path
) -> None:
    # --- capture path on an in-memory deterministic provider (no model download) ---
    class _Provider:
        model_id = "fixture"
        num_layers = 2
        hidden_size = 4
        vocab_size = 256

        def forward(self, input_ids):  # type: ignore[no-untyped-def]
            from john_connor.models.provider import ForwardResult

            batch, seq = input_ids.shape
            hidden = np.ones((batch, seq, 4), dtype=np.float32)
            return ForwardResult(
                hidden_states=(hidden.copy(), hidden.copy(), hidden.copy()),
                logits=np.zeros((batch, seq, 256), dtype=np.float32),
                sequence_length=int(seq),
            )

    ids = np.asarray([JCByteTokenizer().encode("offline")], dtype=np.int64)
    captured = RepresentationExtractor(_Provider()).capture(ids, layer=2, strategy="mean")  # type: ignore[arg-type]
    assert captured.shape == (1, 4)
    assert np.isfinite(captured.values).all()

    # --- protocol verification path (real Ed25519, real DB, in-memory nonce cache) ---
    database = Database(tmp_path / "proto.db")
    MigrationRunner(database).migrate()
    try:
        clock = FixedClock(NOW)
        repositories = Repositories(database, clock=clock)
        private = hashlib.sha256(b"offline-protocol-key").digest()
        public = Ed25519PrivateKey.from_private_bytes(private).public_key().public_bytes_raw()
        keys = InMemoryKeyRegistry()
        keys.register("sender_model", public)
        payload = b"offline-protocol-payload"
        envelope = JCLPEnvelope(
            protocol_version=1,
            message_id=uuid.uuid4(),
            sender_identity="sender_model",
            recipient_identity="recipient_model",
            sender_model_id=uuid.UUID("00000000-0000-7000-8000-000000000001"),
            recipient_model_id=uuid.UUID("00000000-0000-7000-8000-000000000002"),
            representation_type="hidden_state",
            tensor_schema=TensorSchema(dtype="float32", shape=(4, 8), encoding="raw_le"),
            semantic_task="offline-check",
            timestamp=NOW,
            expires_at=NOW + timedelta(seconds=300),
            nonce=new_nonce(),
            payload_hash=hashlib.sha256(payload).hexdigest(),
            authorization_scope=AuthorizationScope(
                capabilities=("latent.deliver",), max_uses=1, issued_by="sender_model"
            ),
        )
        signed = sign_envelope(envelope, private)
        verifier = IntegrityVerifier(
            repositories=repositories,
            keys=keys,
            nonce_cache=NonceCache(),
            clock=clock,
        )
        result = verifier.verify(signed, payload)
        assert result.allowed
    finally:
        database.dispose()

    # --- API startup, ingest, defense, forensics, dashboard load ---
    operator = role_headers("operator")
    auditor = role_headers("auditor")
    with api_harness(tmp_path / "api", synthetic_checkpoint) as api:
        assert api.client.get("/api/v1/health").status_code == 200
        assert api.client.get("/api/v1/system").status_code == 200
        ingested = api.ingest(name="offline_model")
        assert ingested.status_code == 201, ingested.text
        assert api.client.get("/api/v1/models").status_code == 200
        assert api.client.get("/").status_code == 200
        assert api.client.get("/app.js").status_code == 200
        policy = api.client.post(
            "/api/v1/defense/policies",
            json={
                "name": "offline-allow",
                "priority": 10,
                "effect": "allow",
                "match": {},
                "version": 1,
                "enabled": True,
            },
            headers=operator,
        )
        assert policy.status_code == 201, policy.text
        evaluated = api.client.post(
            "/api/v1/defense/policies/evaluate",
            json={
                "request": {
                    "actor_role": "operator",
                    "subject_id": "offline_model",
                    "subject_kind": "sender",
                    "action": "latent.deliver",
                    "evaluated_at": NOW.isoformat(),
                }
            },
            headers=operator,
        )
        assert evaluated.status_code == 200
        assert evaluated.json()["effect"] == "ALLOW"
        exported = api.client.post("/api/v1/forensics/export", json={}, headers=operator)
        assert exported.status_code == 202, exported.text
        bundle_id = exported.json()["bundle_id"]
        verified = api.client.post(
            "/api/v1/forensics/verify", json={"bundle_id": bundle_id}, headers=auditor
        )
        assert verified.status_code == 200
        assert verified.json()["valid"] is True
    assert network_guard == [], f"unexpected outbound network attempts: {network_guard}"
