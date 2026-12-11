"""Declarative SQL text for the eleven-table schema (``ARCHITECTURE.md §3``).

This module owns *only* SQL strings: no connections, no execution, no ``IF NOT EXISTS``. The
migration runner is the single place that decides idempotency, so the DDL here is the exact
statement that migration ``m0001_initial`` applies once and the schema contract tests assert.

Conventions that are part of the contract:

* identifiers are ``TEXT(36)`` UUIDv7 strings; content hashes and digests are ``TEXT(64)``;
  SQLite treats the declared length as advisory affinity, and the repository layer is responsible
  for the identifier *shape* (see ``ARCHITECTURE.md §3`` preamble);
* timestamps are UTC ISO-8601 ``TEXT`` with microseconds, which makes lexicographic comparison the
  same as chronological comparison (used by the ``expires_at > issued_at`` check);
* a boolean is an ``INTEGER`` with ``CHECK (column IN (0, 1))`` - the only one is
  ``policies.enabled``;
* every enumerated column carries a ``CHECK`` listing exactly the documented values, so an
  unknown state can never reach the domain layer;
* foreign keys are declared with the documented ``ON DELETE`` action and enforced at runtime by
  ``PRAGMA foreign_keys=ON``;
* ``audit_chain`` and ``security_events`` are append-only by trigger, and ``artifacts`` is
  write-once for its identity fields (``hash``, ``path``, ``size_bytes``).
"""

from __future__ import annotations

from typing import Final

_TABLE_EXPERIMENTS: Final[str] = """\
CREATE TABLE experiments (
    id TEXT(36) NOT NULL PRIMARY KEY,
    slug TEXT(64) NOT NULL,
    title TEXT(200) NOT NULL,
    stage INTEGER NOT NULL CHECK (stage IN (1, 2, 3)),
    hypothesis_refs TEXT(128) NOT NULL,
    design_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('DRAFT', 'LOCKED', 'ARCHIVED')),
    created_at TEXT NOT NULL,
    CONSTRAINT experiments_slug_key UNIQUE (slug)
)
"""

_TABLE_RUNS: Final[str] = """\
CREATE TABLE runs (
    id TEXT(36) NOT NULL PRIMARY KEY,
    experiment_id TEXT(36) NOT NULL,
    seed INTEGER NOT NULL CHECK (seed >= 0),
    config_json TEXT NOT NULL,
    env_json TEXT NOT NULL,
    manifest_hash TEXT(64) NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED')),
    error TEXT(4096),
    started_at TEXT,
    finished_at TEXT,
    CONSTRAINT runs_experiment_fk FOREIGN KEY (experiment_id) REFERENCES experiments (id)
        ON DELETE RESTRICT,
    CONSTRAINT runs_experiment_seed_manifest_key UNIQUE (experiment_id, seed, manifest_hash)
)
"""

_TABLE_ARTIFACTS: Final[str] = """\
CREATE TABLE artifacts (
    hash TEXT(64) NOT NULL PRIMARY KEY,
    kind TEXT NOT NULL
        CHECK (kind IN ('weights', 'tensor', 'adapter', 'manifest', 'report',
            'figure', 'bundle', 'public_key', 'dataset')),
    media_type TEXT(64) NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0 AND size_bytes <= 536870912),
    path TEXT(512) NOT NULL,
    producer_run_id TEXT(36),
    created_at TEXT NOT NULL,
    CONSTRAINT artifacts_path_key UNIQUE (path),
    CONSTRAINT artifacts_producer_run_fk FOREIGN KEY (producer_run_id) REFERENCES runs (id)
        ON DELETE SET NULL
)
"""

_TABLE_MODELS: Final[str] = """\
CREATE TABLE models (
    id TEXT(36) NOT NULL PRIMARY KEY,
    name TEXT(64) NOT NULL,
    family TEXT(64) NOT NULL,
    architecture TEXT(64) NOT NULL,
    source_path TEXT(1024) NOT NULL,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('local_dir', 'local_file')),
    config_digest TEXT(64) NOT NULL,
    weights_digest TEXT(64) NOT NULL,
    param_count INTEGER NOT NULL CHECK (param_count > 0),
    tensor_count INTEGER NOT NULL CHECK (tensor_count > 0),
    hidden_size INTEGER NOT NULL,
    num_layers INTEGER NOT NULL,
    vocab_size INTEGER NOT NULL,
    dtype TEXT NOT NULL CHECK (dtype IN ('float32', 'float16', 'bfloat16')),
    provenance_status TEXT NOT NULL
        CHECK (provenance_status IN ('UNKNOWN', 'EXPERIMENTAL', 'DECLARED', 'VERIFIED')),
    provenance_manifest_id TEXT(36),
    notes TEXT(2048),
    created_at TEXT NOT NULL,
    CONSTRAINT models_name_key UNIQUE (name),
    CONSTRAINT models_provenance_manifest_fk FOREIGN KEY (provenance_manifest_id)
        REFERENCES artifacts (hash)
)
"""

_TABLE_REPRESENTATIONS: Final[str] = """\
CREATE TABLE representations (
    id TEXT(36) NOT NULL PRIMARY KEY,
    model_id TEXT(36) NOT NULL,
    run_id TEXT(36),
    layer_index INTEGER NOT NULL CHECK (layer_index BETWEEN 0 AND 64),
    position_strategy TEXT NOT NULL
        CHECK (position_strategy IN ('last', 'mean', 'all', 'slice')),
    shape TEXT(32) NOT NULL,
    dtype TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    artifact_hash TEXT(64) NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT representations_model_fk FOREIGN KEY (model_id) REFERENCES models (id)
        ON DELETE RESTRICT,
    CONSTRAINT representations_run_fk FOREIGN KEY (run_id) REFERENCES runs (id)
        ON DELETE SET NULL,
    CONSTRAINT representations_artifact_fk FOREIGN KEY (artifact_hash) REFERENCES artifacts (hash)
)
"""

_TABLE_POLICIES: Final[str] = """\
CREATE TABLE policies (
    id TEXT(36) NOT NULL PRIMARY KEY,
    name TEXT(64) NOT NULL,
    version INTEGER NOT NULL CHECK (version > 0),
    priority INTEGER NOT NULL,
    effect TEXT NOT NULL CHECK (effect IN ('allow', 'deny')),
    match_json TEXT NOT NULL,
    conditions_json TEXT NOT NULL,
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    created_at TEXT NOT NULL,
    CONSTRAINT policies_name_version_key UNIQUE (name, version)
)
"""

_TABLE_TRUST_POLICIES: Final[str] = """\
CREATE TABLE trust_policies (
    id TEXT(36) NOT NULL PRIMARY KEY,
    subject_id TEXT(64) NOT NULL,
    subject_kind TEXT NOT NULL CHECK (subject_kind IN ('sender', 'model', 'adapter')),
    trust_score REAL NOT NULL CHECK (trust_score BETWEEN 0 AND 1),
    status TEXT NOT NULL CHECK (status IN ('trusted', 'probation', 'quarantined')),
    reason TEXT(256) NOT NULL,
    version INTEGER NOT NULL CHECK (version > 0),
    updated_at TEXT NOT NULL,
    CONSTRAINT trust_policies_subject_key UNIQUE (subject_id, subject_kind)
)
"""

_TABLE_ADAPTERS: Final[str] = """\
CREATE TABLE adapters (
    id TEXT(36) NOT NULL PRIMARY KEY,
    name TEXT(64) NOT NULL,
    adapter_type TEXT NOT NULL
        CHECK (adapter_type IN ('identity', 'affine', 'orthogonal', 'cca_projection',
            'mlp_shallow')),
    src_model_id TEXT(36) NOT NULL,
    dst_model_id TEXT(36) NOT NULL,
    src_dim INTEGER NOT NULL CHECK (src_dim > 0),
    dst_dim INTEGER NOT NULL CHECK (dst_dim > 0),
    parameter_count INTEGER NOT NULL CHECK (parameter_count BETWEEN 0 AND 200000),
    artifact_hash TEXT(64) NOT NULL,
    manifest_hash TEXT(64) NOT NULL,
    train_run_id TEXT(36),
    r2_score REAL,
    baseline_delta REAL,
    status TEXT NOT NULL
        CHECK (status IN ('DRAFT', 'FITTED', 'NO_GAIN', 'ACTIVE', 'RETIRED')),
    created_at TEXT NOT NULL,
    CONSTRAINT adapters_name_key UNIQUE (name),
    CONSTRAINT adapters_src_model_fk FOREIGN KEY (src_model_id) REFERENCES models (id),
    CONSTRAINT adapters_dst_model_fk FOREIGN KEY (dst_model_id) REFERENCES models (id),
    CONSTRAINT adapters_artifact_fk FOREIGN KEY (artifact_hash) REFERENCES artifacts (hash),
    CONSTRAINT adapters_train_run_fk FOREIGN KEY (train_run_id) REFERENCES runs (id)
)
"""

_TABLE_JCLP_MESSAGES: Final[str] = """\
CREATE TABLE jclp_messages (
    id TEXT(36) NOT NULL PRIMARY KEY,
    message_id TEXT(36) NOT NULL,
    protocol_version INTEGER NOT NULL CHECK (protocol_version = 1),
    sender_id TEXT(64) NOT NULL,
    recipient_id TEXT(64) NOT NULL,
    sender_model_id TEXT(36) NOT NULL,
    recipient_model_id TEXT(36) NOT NULL,
    adapter_id TEXT(36),
    payload_hash TEXT(64) NOT NULL,
    payload_shape TEXT(32) NOT NULL,
    payload_dtype TEXT NOT NULL,
    latent_stats_json TEXT NOT NULL,
    nonce TEXT(32) NOT NULL,
    issued_at TEXT NOT NULL,
    expires_at TEXT NOT NULL CHECK (expires_at > issued_at),
    signed_digest TEXT(64) NOT NULL,
    signature TEXT(128) NOT NULL,
    signer_key_id TEXT(64) NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('QUEUED', 'IN_FLIGHT', 'DELIVERED', 'REJECTED', 'EXPIRED')),
    rejection_code TEXT(48),
    created_at TEXT NOT NULL,
    CONSTRAINT jclp_messages_message_id_key UNIQUE (message_id),
    CONSTRAINT jclp_messages_nonce_key UNIQUE (nonce),
    CONSTRAINT jclp_messages_sender_model_fk FOREIGN KEY (sender_model_id)
        REFERENCES models (id),
    CONSTRAINT jclp_messages_recipient_model_fk FOREIGN KEY (recipient_model_id)
        REFERENCES models (id),
    CONSTRAINT jclp_messages_adapter_fk FOREIGN KEY (adapter_id) REFERENCES adapters (id),
    CONSTRAINT jclp_messages_payload_fk FOREIGN KEY (payload_hash) REFERENCES artifacts (hash)
)
"""

_TABLE_SECURITY_EVENTS: Final[str] = """\
CREATE TABLE security_events (
    id TEXT(36) NOT NULL PRIMARY KEY,
    occurred_at TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    category TEXT(48) NOT NULL,
    source TEXT NOT NULL
        CHECK (source IN ('api', 'pipeline', 'loader', 'forensics', 'policy', 'trust')),
    message_id TEXT(36),
    policy_id TEXT(36),
    model_id TEXT(36),
    actor_role TEXT NOT NULL,
    request_id TEXT(36) NOT NULL,
    detail_json TEXT NOT NULL,
    prev_hash TEXT(64) NOT NULL,
    entry_hash TEXT(64) NOT NULL,
    CONSTRAINT security_events_entry_hash_key UNIQUE (entry_hash),
    CONSTRAINT security_events_message_fk FOREIGN KEY (message_id) REFERENCES jclp_messages (id)
        ON DELETE SET NULL,
    CONSTRAINT security_events_policy_fk FOREIGN KEY (policy_id) REFERENCES policies (id)
        ON DELETE SET NULL,
    CONSTRAINT security_events_model_fk FOREIGN KEY (model_id) REFERENCES models (id)
        ON DELETE SET NULL
)
"""

_TABLE_AUDIT_CHAIN: Final[str] = """\
CREATE TABLE audit_chain (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    occurred_at TEXT NOT NULL,
    actor TEXT(64) NOT NULL,
    action TEXT(48) NOT NULL,
    subject TEXT(128) NOT NULL,
    payload_hash TEXT(64) NOT NULL,
    prev_entry_hash TEXT(64) NOT NULL,
    entry_hash TEXT(64) NOT NULL,
    signature TEXT(128),
    CONSTRAINT audit_chain_entry_hash_key UNIQUE (entry_hash)
)
"""

# Creation order satisfies every foreign-key target before the referencing table is created
# (``models`` references ``artifacts``, which references ``runs``, which references
# ``experiments``; ``jclp_messages`` references ``adapters`` and is referenced by
# ``security_events``; ``policies`` is referenced by ``security_events``).
TABLE_DDL: Final[tuple[str, ...]] = (
    _TABLE_EXPERIMENTS,
    _TABLE_RUNS,
    _TABLE_ARTIFACTS,
    _TABLE_MODELS,
    _TABLE_REPRESENTATIONS,
    _TABLE_POLICIES,
    _TABLE_TRUST_POLICIES,
    _TABLE_ADAPTERS,
    _TABLE_JCLP_MESSAGES,
    _TABLE_SECURITY_EVENTS,
    _TABLE_AUDIT_CHAIN,
)

# ``UNIQUE`` columns become indexes through their table constraints; the statements below are
# exactly the non-unique access paths enumerated in ``ARCHITECTURE.md §3``.
INDEX_DDL: Final[tuple[str, ...]] = (
    "CREATE INDEX idx_experiments_stage_status ON experiments (stage, status)",
    "CREATE INDEX idx_runs_experiment_status ON runs (experiment_id, status)",
    "CREATE INDEX idx_artifacts_kind ON artifacts (kind)",
    "CREATE INDEX idx_artifacts_producer_run ON artifacts (producer_run_id)",
    "CREATE INDEX idx_models_weights_digest ON models (weights_digest)",
    "CREATE INDEX idx_models_provenance_status ON models (provenance_status)",
    "CREATE INDEX idx_representations_model_layer ON representations (model_id, layer_index)",
    "CREATE INDEX idx_representations_run ON representations (run_id)",
    "CREATE INDEX idx_representations_artifact ON representations (artifact_hash)",
    "CREATE INDEX idx_policies_enabled_priority ON policies (enabled, priority)",
    "CREATE INDEX idx_trust_policies_status ON trust_policies (status)",
    "CREATE INDEX idx_adapters_models ON adapters (src_model_id, dst_model_id)",
    "CREATE INDEX idx_adapters_status ON adapters (status)",
    "CREATE INDEX idx_jclp_messages_recipient_created ON jclp_messages (recipient_id, created_at)",
    "CREATE INDEX idx_jclp_messages_status ON jclp_messages (status)",
    "CREATE INDEX idx_jclp_messages_models ON jclp_messages (sender_model_id, recipient_model_id)",
    "CREATE INDEX idx_security_events_severity_time ON security_events (severity, occurred_at)",
    "CREATE INDEX idx_security_events_category_time ON security_events (category, occurred_at)",
    "CREATE INDEX idx_security_events_message ON security_events (message_id)",
    "CREATE INDEX idx_audit_chain_occurred ON audit_chain (occurred_at)",
    "CREATE INDEX idx_audit_chain_action_subject ON audit_chain (action, subject)",
)

# Append-only and write-once enforcement lives in the database, not in the repository layer: a
# compromised or buggy writer cannot rewrite evidence. ``RAISE(ABORT)`` aborts the statement and
# rolls back the enclosing transaction, surfacing as ``sqlite3.IntegrityError``.
#
# ``security_events`` is append-only for the same reason as ``audit_chain``: both are evidence.
# Its rows are hash-chained (``prev_hash`` -> ``entry_hash``), so a mutable row would silently
# break chain verification, and the forensics export must be able to prove that no event was
# retroactively altered or deleted.
TRIGGER_DDL: Final[tuple[str, ...]] = (
    "CREATE TRIGGER audit_chain_no_update BEFORE UPDATE ON audit_chain\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'audit_chain is append-only');\n"
    "END",
    "CREATE TRIGGER audit_chain_no_delete BEFORE DELETE ON audit_chain\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'audit_chain is append-only');\n"
    "END",
    "CREATE TRIGGER security_events_no_update BEFORE UPDATE ON security_events\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'security_events is append-only');\n"
    "END",
    "CREATE TRIGGER security_events_no_delete BEFORE DELETE ON security_events\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'security_events is append-only');\n"
    "END",
    "CREATE TRIGGER artifacts_write_once BEFORE UPDATE OF hash, path, size_bytes ON artifacts\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'artifacts are write-once');\n"
    "END",
    "CREATE TRIGGER jclp_messages_integrity_immutable BEFORE UPDATE OF nonce, signature, "
    "signed_digest, payload_hash ON jclp_messages\n"
    "BEGIN\n"
    "    SELECT RAISE(ABORT, 'message integrity fields are immutable');\n"
    "END",
)

# Explicit, so the contract test can compare the live schema against a literal expectation instead
# of re-deriving it from the DDL it is meant to check.
TABLE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "adapters",
        "artifacts",
        "audit_chain",
        "experiments",
        "jclp_messages",
        "models",
        "policies",
        "representations",
        "runs",
        "security_events",
        "trust_policies",
    }
)
