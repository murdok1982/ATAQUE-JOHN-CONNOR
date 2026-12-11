# PROJECT SPECIFICATION (SINGLE SOURCE OF TRUTH)

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Status:** `IN_PROGRESS`
- **Target Stack:** Python 3.12.16 + uv 0.13.9 (offline) + PyTorch 2.15.0 (CPU-only) + Transformers 4.57.6 + NumPy 2.5.5 + SciPy 1.18.1 + FastAPI + Pydantic v2 + SQLAlchemy + SQLite (WAL) + buildless ES2022 dashboard served by FastAPI
- **Last Updated By:** `@architect`
- **Contract Freeze:** MILESTONE 0 exit (see `.factory/TASKS.md`)

---

## 0. VISION & EPISTEMIC STANCE

ATAQUE JOHN CONNOR is a **100% local, offline, reproducible scientific research platform** that studies
whether semantic content can be transferred between independently trained language models through their
internal representations (a "latent channel"), and an **independent defensive engine** that governs whether
such a channel may be used at all.

The project answers a research question and a defensive question in the same codebase:

- **Research Lab:** instrument models, capture hidden states, measure representational similarity, learn
  cross-model mappings, and decode semantic content from latent vectors with quantified baselines.
- **Defense Engine:** treat every incoming representation as untrusted data. Verify provenance, integrity,
  freshness and identity; score manipulation; decide authorization from an external policy; and record
  tamper-evident evidence.

**Non-negotiable epistemic stance:** a latent message is data, not a credential. Geometric similarity is not
semantic equivalence. Dimensional compatibility is not correctness. A decoder's confidence is not ground
truth. Every claim in this repository must carry an epistemic state (`HYPOTHESIS`, `PROPOSED`,
`EXPERIMENTAL`, `DEMONSTRATED`, `REPLICATED`, `REFUTED`) as defined in
`.factory/RESEARCH_PROTOCOL.md` section 3.

### 0.1 Verified environment (baseline facts, not claims to be re-derived)

| Fact | Verified Value | Source of Truth |
| :--- | :--- | :--- |
| OS / arch | Kali GNU/Linux Rolling 2026.4, x86_64 | `/etc/os-release`, `uname -m` |
| CPU | Intel Core i5-8250U, 4 cores / 8 threads @ 1.60 GHz | `lscpu` |
| GPU | None usable (Intel UHD 620 iGPU only, no CUDA) | Environment audit |
| RAM / swap | 15 GiB / 12 GiB | `free -g` |
| Free project volume | 387 GiB of 466 GiB | `df -h` |
| Python | 3.12.16 (managed by uv); system 3.14.10 is NOT used | `python3.12 --version` |
| uv | 0.13.9 | `uv --version` |
| uv cache | ~11 GiB, offline installs verified | `du -sh ~/.cache/uv` |
| Node.js | v22.14.0 present, but npm/pnpm/yarn/bun ABSENT | `node --version`, `npm` not found |
| Subject models | `moe_v2` .. `moe_v8` (read-only, outside repo) | `/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints` |
| moe_v7 | 2,623,296 params, 79 tensors, float32, hidden 64, 2 layers, 16/16 heads, vocab 256, experts 8 | safetensors header audit |
| moe_v8 | 2,672,576 params, 85 tensors, float32, hidden 64, 2 layers, 16/16 heads, vocab 256, experts 9 | safetensors header audit |
| Tokenizer files | ABSENT for every subject model | Directory audit |
| Project filesystem | **exFAT** (`/run/media/fsociety/Extension`): no POSIX symlinks, no hardlinks, case-insensitive | `stat -f`, `lsblk` |
| Environment location | venv MUST live off the exFAT volume (`$HOME/.venvs/john-connor`, override `JC_VENV`); `uv venv` inside the repo fails (symlink not permitted) | `ENVIRONMENT_AUDIT.md §1` |
| Dependency lock | `uv lock --offline` CANNOT resolve universally (cache lacks the original `sqlalchemy` wheel); `uv pip compile --offline --generate-hashes` -> `requirements.lock` / `requirements-dev.lock`, installed with `uv pip sync --offline --link-mode copy` | `ENVIRONMENT_AUDIT.md §1` |
| Attested weights digests | `moe_v7` `abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba`; `moe_v8` `c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2` | `sha256sum` (audit §4) |
| Rejected subjects | `moe_v2`, `moe_v3` ship only `model.pt` (pickle, no config) -> permanently rejected, never loadable | Directory audit |

**Consequence (filesystem, locked):** mutable transactional state (SQLite database, keys, audit) MUST live on a
POSIX filesystem because exFAT cannot express file modes, links, or the locking/shm semantics SQLite WAL relies
on. Only immutable, content-addressed blobs may live on the exFAT volume. See `ADR-002`/`ADR-005` amendments.

**Consequence (locked):** moe_v7 and moe_v8 are *not* weight-swappable - the expert count (8 vs 9) and
therefore router/expert tensor shapes differ. Only **representation-level** alignment is admissible. Any
future claim of "weight-level communication" is out of scope for this platform.

---

## 1. SCOPE & BOUNDARIES

### 1.1 In-Scope (Entregables Obligatorios)

Dual subsystem scope, both mandatory, both independently verifiable:

**A. Research Lab**
1. Model registry with cryptographic fingerprints and explicit provenance status for locally present
   subject artifacts (read-only ingestion, no downloads).
2. Instrumentation of model internals: deterministic capture of hidden-state tensors per layer with
   declared position strategy, dtype, shape and statistics.
3. Native representation-analysis math (PCA/SVD, CKA, SVCCA, CCA, Procrustes, k-means, bootstrap,
   permutation tests) implemented on NumPy/SciPy only.
4. Cross-model latent mapping via declarative, versioned, hashed adapters (identity, affine, orthogonal,
   CCA-projection, shallow MLP) with declared `in_dim`/`out_dim` and rejection of incompatible pairs.
5. Semantic decoding from latent vectors through calibrated probes, reported against six baselines.
6. Benchmark suite producing reproducible metrics with confidence intervals and negative controls.
7. JCLP (John Connor Latent Protocol) - a versioned, signed envelope for transporting a latent payload
   between two registered models inside the lab, with canonical serialization, nonce freshness and
   content-addressed payloads.

**B. Defense Engine**
8. Provenance verification: signed artifact manifests, fingerprint binding, and refusal of
   unknown-provenance artifacts.
9. Integrity verification: SHA-256 content addressing end-to-end, signature verification over canonical
   bytes, tamper detection at every hop.
10. Anomaly detection on latent payloads (distributional distance, subspace residual, spectral drift,
    entropy/shape guards) with an explicit false-positive budget.
11. Trust scoring per subject (sender, model, adapter) with decay, probation and quarantine states.
12. Deny-by-default policy engine: no matching allow rule means deny; decisions are external to the
    payload and always audited.
13. Forensics: append-only hash-chained audit log, normalized security events, and exportable evidence
    bundles with integrity manifests.

**C. Platform**
14. Offline FastAPI service with strict Pydantic v2 validation and no business logic in handlers.
15. Buildless ES2022 + CSS dashboard served as static files (no bundler, no `node_modules`), covering
    loading, empty and error states, responsive at 375/768/1440 px, WCAG AA.
16. Offline test suite (socket-denied), reproducibility manifests, and a CLI for every operator action.

### 1.2 Out-of-Scope (Exclusiones Explícitas)

- **No offensive capability.** No code that exfiltrates data from third-party models, bypasses another
  system's safety controls, weaponizes a latent channel against a system we do not own, or automates
  jailbreaking/prompt-injection against external services.
- **No third-party systems.** No calls to hosted model APIs, no scraping, no remote inference, no
  coordination with models outside the local registry installed by the researcher.
- **No universal-language claims.** The platform explicitly forbids the claim that latent channels form a
  universal inter-model language. Stage 1 only tests two same-family micro-checkpoints; cross-architecture
  and multimodal stages are gated and may conclude REFUTED.
- **No frontier-LLM generalization.** micro-models (64-dim hidden, vocab 256) cannot support evidentiary
  claims about production LLMs. Any such inference is a specification violation.
- **No GPU profile in v1.** CUDA paths, mixed precision and multi-GPU orchestration are deferred, not
  stubbed. The CPU-only profile is the only supported profile.
- **No web authentication / multi-tenancy.** Local single-user threat model: one OS user, loopback bind
  only. No JWT, OAuth, password DB, or RBAC-over-network (see section 2).
- **No model training.** The platform instruments and aligns existing checkpoints; it does not train or
  fine-tune subject models. Adapter fitting is bounded (closed-form or shallow, <= 200k parameters).
- **No pickle, no `.bin`, no arbitrary code execution** from artifacts - ever.
- **No plotting libraries.** No matplotlib/plotly/umap; figures are hand-built SVG.
- **No npm-based toolchain.** No bundler, transpiler, or package manager for the dashboard.

---

## 2. USER ROLES & ACCESS MATRIX

Local single-user deployment. There is **no remote authentication**; the OS user is the security principal.
Roles are logical capability profiles selected per request (`X-JC-Role` header) and are **not** a network
trust boundary - they exist to bound what the API surface can do and to make audit attribution explicit.
The server binds `127.0.0.1` only and refuses to start otherwise unless `JC_ALLOW_NON_LOOPBACK=1` is set
with an explicit warning event.

| Role | Description | Auth Required | Allowed Resources / Actions |
| :--- | :--- | :--- | :--- |
| `researcher` | Designs and runs experiments, inspects latents | No (loopback only) | Read models/representations, capture latents, fit adapters, run experiments/benchmarks, decode, read reports. Cannot change trust or policies. |
| `operator` | Runs pipelines and governs the defense engine | No (loopback only) | Everything `researcher` can do, plus: ingest models, enable/disable policies, set trust state, approve adapter activation, trigger forensics export. |
| `auditor` | Reviews evidence, never mutates scientific state | No (loopback only) | Read-only across all resources, including `audit_chain`, `security_events`, trust history and forensic bundles. Cannot write, run, or delete anything. |
| `system` | Internal scheduled/derived work (ingest, scoring, chaining) | Internal only | Writes only the tables it owns (`artifacts`, `security_events`, `audit_chain`, `trust_policies` score decay). Attributed in every audit entry. |

**Capability rules**

- Role resolution is server-side and default-deny: an absent or unknown role header resolves to
  `auditor` (read-only), never to `operator`.
- Destructive operations (`DELETE` on any resource, artifact pruning, policy deletion, trust reset) require
  role `operator` **and** an audit entry; there is no anonymous destructive path.
- The `auditor` role is structurally read-only: mutating handlers reject it with `403` before any domain
  call, so an auditor session cannot corrupt the evidence it is reviewing.
- Every mutation records `actor_role`, `actor_id`, `request_id` and the resulting `entry_hash`.

---

## 3. FUNCTIONAL REQUIREMENTS & ACCEPTANCE CRITERIA

> **Regla para `@qa-verifier`:** Ningún `AC-XX` puede marcarse `[x]` sin un test automatizado o comando de
> verificación ejecutado con éxito. Every acceptance criterion below maps to exactly one executable test
> node id under `tests/`. Markdown `- [ ]` reflects verification status only, never intent.

### 3.1 M1 - Platform Core, Configuration & Persistence

- **REQ-01:** The project installs and runs fully offline from the local uv cache; no test, import, or
  startup path performs a network call.
- **REQ-02:** Configuration is loaded from `config/jc.toml` overlaid by `JC_*` environment variables,
  validated by a strict Pydantic settings model with frozen fields; invalid values fail fast with the
  dotted field path.
- **REQ-03:** All library logging is structured JSON (one object per line) with `run_id`, `request_id`,
  `module` and `level`; secrets and tensor contents are never logged.
- **REQ-04:** SQLite persistence uses WAL, `foreign_keys=ON`, `busy_timeout`, and versioned forward-only
  migrations that are idempotent and transactional.
- **REQ-05:** The artifact store is content-addressed by SHA-256, write-once, path-traversal-proof, and
  detects bit corruption on read.

  - [ ] **AC-01:** **Dado** a clean checkout on the verified host, **cuando** the researcher runs
    `bash scripts/bootstrap.sh`, **entonces** a venv is created outside the exFAT volume, packages sync from
    `requirements-dev.lock` with `--offline --link-mode copy`, exit code is `0`, **zero** network sockets are
    opened during bootstrap *and* during startup plus the core flows (ingest, capture, protocol, defense,
    dashboard load), and the committed lockfiles are byte-identical afterwards.
    - *Verification Test:* `tests/acceptance/test_ac_platform.py::test_ac_01_offline_sync`
  - [ ] **AC-02:** **Dado** a config file with `storage.max_payload_bytes = -1`, **cuando** settings are
    loaded, **entonces** a `ConfigError` is raised naming exactly `storage.max_payload_bytes` and the
    process exits non-zero without creating a database.
    - *Verification Test:* `tests/unit/test_config.py::test_invalid_config_reports_dotted_field`
  - [ ] **AC-03:** **Dado** a request that fails inside the domain layer, **cuando** the error is logged,
    **entonces** the emitted JSON line contains `run_id`, `request_id`, `error_code` and **no** `traceback`,
    `secret`, or tensor payload keys.
    - *Verification Test:* `tests/unit/test_logging.py::test_error_log_is_redacted_and_correlated`
  - [ ] **AC-04:** **Dado** an empty database file, **cuando** migrations run twice consecutively,
    **entonces** all 11 tables exist, `PRAGMA journal_mode` is `wal`, and the second run is a no-op
    reporting `applied=0`.
    - *Verification Test:* `tests/integration/test_db_migrations.py::test_migrations_idempotent_and_wal`
  - [ ] **AC-05:** **Dado** a stored artifact whose bytes are flipped after write, **cuando** it is read
    back, **entonces** an `ArtifactIntegrityError` is raised, the stored record is NOT overwritten, and a
    `HIGH` security event with category `ARTIFACT_CORRUPTION` is emitted.
    - *Verification Test:* `tests/unit/test_artifact_store.py::test_corruption_detected_on_read`
  - [ ] **AC-06:** **Dado** an artifact reference of `../../etc/passwd` or an absolute path, **cuando**
    the store resolves it, **entonces** the request is rejected with `PathResolutionError` and no filesystem
    read outside the store root occurs.
    - *Verification Test:* `tests/security/test_path_traversal.py::test_artifact_reference_cannot_escape_root`

### 3.2 M2 - Model Registry & Provenance

- **REQ-06:** The registry ingests a local model directory read-only, parsing `config.json` and the
  safetensors header **without** allocating tensors, and records fingerprints:
  `weights_digest` (SHA-256 of the safetensors file), `config_digest` (SHA-256 of canonicalized
  `config.json`), `param_count`, `tensor_count`, `dtype`, `hidden_size`, `num_layers`, `vocab_size`.
- **REQ-07:** Every ingested model carries a provenance status; artifacts without a training record are
  `EXPERIMENTAL` and their unknown-provenance caveat is mandatory in every downstream report.
- **REQ-08:** Only safetensors artifacts are loadable. `.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt` and archive
  containers are rejected before any deserialization attempt.
- **REQ-09:** Model loading failures (missing config, shape mismatch, unsupported architecture, NaN/Inf
  weights) produce a typed `ModelLoadError` with a stable error code and no partial registry row.
- **REQ-10:** The registry supports compatibility queries between two registered models returning a
  structured verdict (`COMPATIBLE_REPRESENTATION`, `REQUIRES_ADAPTER`, `INCOMPATIBLE`) with the exact
  reasons (dimension, dtype, tokenizer, vocabulary, architecture).

  - [ ] **AC-07:** **Dado** the local `moe_v7` directory, **cuando** the researcher runs
    `jc models ingest moe_v7`, **entonces** a registry row is created with `param_count = 2623296`,
    `tensor_count = 79`, `hidden_size = 64`, `num_layers = 2`, `vocab_size = 256`,
    `provenance_status = EXPERIMENTAL`, and a 64-hex `weights_digest`.
    - *Verification Test:* `tests/integration/test_model_registry.py::test_ingest_moe_v7_fingerprint`
  - [ ] **AC-08:** **Dado** a directory whose `config.json` declares `hidden_size = 64` but whose tensor
    shapes disagree, **cuando** ingestion runs, **entonces** `ModelLoadError(code='SHAPE_CONTRACT_VIOLATION')`
    is raised, zero rows are committed, and the API returns `422`.
    - *Verification Test:* `tests/unit/test_safe_load.py::test_shape_mismatch_rejected_atomically`
  - [ ] **AC-09:** **Dado** the same model directory with `model.safetensors` replaced by `model.bin`,
    **cuando** ingestion runs, **entonces** it is rejected with `UnsafeArtifactError` **without** importing
    `pickle` or `torch.load`, verified by both the error code and a static import guard test.
    - *Verification Test:* `tests/security/test_pickle_ban.py::test_bin_artifact_rejected_and_no_pickle_import`

### 3.3 M3 - Instrumentation & Representation Capture

- **REQ-11:** Hidden-state capture is deterministic under `model.eval()`, `torch.no_grad()`, fixed thread
  count and fixed seed; identical request twice yields bit-identical tensors on the same host.
- **REQ-12:** Capture supports declared position strategies (`last`, `mean`, `all`, `slice:start:end`) and
  validates that the sequence length does not exceed the configured cap.
- **REQ-13:** Every captured representation is persisted as a content-addressed artifact with
  `layer_index`, `position_strategy`, `shape`, `dtype`, `stats` (mean, std, L2 norm, min, max, finite
  fraction) and links to `model_id` and `run_id`.
- **REQ-14:** Non-finite activations, empty sequences, and dimension drift versus the registry record are
  hard errors surfaced as `CaptureError` - never silently stored.

  - [ ] **AC-10:** **Dado** moe_v7 loaded on CPU, **cuando** the extractor captures layer 2 for the byte
    sequence `b"john connor"`, **entonces** it returns a tensor of shape `[1, 11, 64]`, dtype `float32`,
    all values finite, and `output_hidden_states` yields exactly 3 tensors of width 64.
    - *Verification Test:* `tests/unit/test_repr_capture.py::test_capture_contract_moe_v7_layer2`

### 3.4 M4 - Representation Analysis Kernel (Native NumPy/SciPy)

- **REQ-15:** PCA/SVD, CKA (linear and RBF), SVCCA, CCA, orthogonal Procrustes, k-means and bootstrap/
  permutation statistics are implemented natively with NumPy/SciPy and covered by analytic property tests.
- **REQ-16:** CKA satisfies identity (1.0 for identical inputs), symmetry, and boundedness in `[0, 1]`
  within `1e-9`; SVCCA respects a declared variance threshold; CCA returns canonical correlations in
  descending order.
- **REQ-17:** Procrustes returns an orthogonal matrix (`W.T @ W = I` within `1e-10`) that minimizes
  Frobenius norm, with a documented reflection-handling policy.
- **REQ-18:** k-means is seed-deterministic, uses k-means++ initialization implemented natively, and its
  inertia is monotonically non-increasing across iterations.
- **REQ-19:** Statistical tooling reports percentile bootstrap CIs (10,000 resamples by default) and
  permutation p-values, and never reports a p-value without the number of permutations and the test
  statistic.

  - [ ] **AC-11:** **Dado** a synthetic matrix with known rank-3 structure plus isotropic noise, **cuando**
    native PCA runs, **entonces** the top-3 explained-variance ratio and principal angles match the
    analytic SVD reference within `1e-8`, and reconstructed rank-3 MSE equals the analytic residual.
    - *Verification Test:* `tests/unit/test_math_pca.py::test_pca_matches_analytic_svd`
  - [ ] **AC-12:** **Dado** random matrices `X`, `Y` and `X` itself, **cuando** linear CKA is computed,
    **entonces** `cka(X, X) = 1.0 +/- 1e-9`, `cka(X, Y) = cka(Y, X)`, and every value lies in `[0, 1]`
    across 200 Hypothesis-generated shapes.
    - *Verification Test:* `tests/property/test_property_math.py::test_cka_metric_properties`
  - [ ] **AC-13:** **Dado** `Y = X @ Q` for a random orthogonal `Q`, **cuando** Procrustes aligns `X` to
    `Y`, **entonces** the recovered transform satisfies `||W.T @ W - I||_F < 1e-10` and reconstruction
    error is `< 1e-8`; with `Y = -X` the documented reflection policy is applied deterministically.
    - *Verification Test:* `tests/unit/test_math_procrustes.py::test_orthogonal_recovery_and_reflection_policy`
  - [ ] **AC-14:** **Dado** three well-separated synthetic clusters and `seed=7`, **cuando** native
    k-means runs twice with `k=3`, **entonces** both runs produce identical labels (up to canonical
    relabeling) and per-iteration inertia is non-increasing.
    - *Verification Test:* `tests/unit/test_math_kmeans.py::test_deterministic_and_monotone_inertia`
  - [ ] **AC-15:** **Dado** pure-noise data (no true effect), **cuando** a permutation test (`n=10,000`)
    and a bootstrap CI run at `alpha=0.05`, **entonces** the empirical rejection rate over 200 simulated
    nulls is `<= 0.075` (conservative upper bound) and every reported p-value includes `n_permutations`.
    - *Verification Test:* `tests/unit/test_math_stats.py::test_permutation_test_null_calibration`

### 3.5 M5 - Latent Mapping & Adapters

- **REQ-20:** Adapters are declarative artifacts (`adapter_type`, `src_model_id`, `dst_model_id`,
  `src_dim`, `dst_dim`, parameters, `train_run_id`, `r2_score`) stored as safetensors plus a signed
  manifest; they are loaded and applied without executing arbitrary code.
- **REQ-21:** Five adapter types are supported: `identity`, `affine`, `orthogonal`, `cca_projection`,
  `mlp_shallow`; fitting is bounded to <= 200,000 parameters and must run on CPU within the performance
  budget.
- **REQ-22:** Applying an adapter to a vector whose width differs from declared `src_dim`, or whose source
  model fingerprint differs from `src_model_id`'s current fingerprint, is rejected with
  `AdapterContractError`.
- **REQ-23:** Adapter quality is always reported alongside its baseline (`identity` and random-init
  control); an adapter that does not beat identity is marked `NO_GAIN` and cannot be activated.

  - [ ] **AC-16:** **Dado** synthetic `X` and a ground-truth known rotation+scale, **cuando** `affine` and
    `orthogonal` adapters are fit on a train split and evaluated on a held-out split, **entonces** held-out
    `R^2 >= 0.95`, and the fitted `affine` weights recover the ground-truth transform within `1e-6`.
    - *Verification Test:* `tests/unit/test_adapter_procrustes.py::test_affine_recovers_ground_truth_rotation`
  - [ ] **AC-17:** **Dado** a 64-wide source vector and an adapter declaring `src_dim = 128`, **cuando**
    the adapter is applied, **entonces** `AdapterContractError(code='DIM_MISMATCH')` is raised and no
    tensor is written to the artifact store.
    - *Verification Test:* `tests/unit/test_adapter_affine.py::test_dim_mismatch_rejected_before_write`
  - [ ] **AC-18:** **Dado** the fitted `mlp_shallow` adapter with 200,000-parameter budget exceeded,
    **cuando** training is requested, **entonces** it is rejected at construction (before any epoch) with
    `AdapterBudgetError` naming the computed parameter count.
    - *Verification Test:* `tests/unit/test_adapter_mlp.py::test_parameter_budget_enforced_pre_training`

### 3.6 M6 - Semantic Decoding & Benchmarks

- **REQ-24:** A semantic decoder maps a latent vector to ranked candidate symbols/classes with calibrated
  scores, and always exposes the rank list (not only top-1) plus a calibration summary.
- **REQ-25:** Every decoding result is reported against baselines B1-B6 from
  `.factory/RESEARCH_PROTOCOL.md` section 6, computed in the same run with the same splits.
- **REQ-26:** Calibration is measured with expected calibration error (10 equal-width bins) and reported
  with the reliability diagram data as SVG-ready coordinates (no plotting library).

  - [ ] **AC-19:** **Dado** the synthetic semantic probe set SPS-1, **cuando** the decoder evaluation runs
    on the held-out split, **entonces** it reports top-1, top-5, mean reciprocal rank, per-baseline deltas
    and ECE, with `n` per cell, and every number is accompanied by a bootstrap 95% CI.
    - *Verification Test:* `tests/integration/test_benchmark_suite.py::test_decoder_reports_all_baselines_with_ci`
  - [ ] **AC-20:** **Dado** shuffled labels as the null control, **cuando** the probe is trained and
    evaluated, **entonces** top-1 accuracy is statistically indistinguishable from chance (95% CI includes
    `1/num_classes`) and the run is recorded as a valid negative control, not discarded.
    - *Verification Test:* `tests/unit/test_decoder_probe.py::test_shuffled_label_control_near_chance`

### 3.7 M7 - JCLP Protocol (Transport, Envelope, Audit)

- **REQ-27:** JCLP messages use a versioned envelope with: `protocol_version`, `message_id` (UUIDv7),
  `sender_id`, `recipient_id`, `sender_model_id`, `recipient_model_id`, `adapter_id`, `payload_hash`,
  `payload_shape`, `payload_dtype`, `latent_stats`, `issued_at`, `expires_at`, `nonce`,
  `canonical_digest`, `signature`, `signer_key_id`.
- **REQ-28:** Canonical serialization (RFC 8785-style: sorted keys, UTF-8, no insignificant whitespace,
  no floats in identity-bearing fields) produces byte-identical output for semantically identical
  envelopes; the digest is SHA-256 over those bytes.
- **REQ-29:** Envelopes are signed with Ed25519 and verified against the registered public key of the
  declared signer; verification failure yields a `SignatureInvalid` rejection and a `HIGH` security event.
- **REQ-30:** Replay is rejected by a unique `nonce` cache plus a bounded `issued_at`/`expires_at` window
  (default +/- 300 s, max TTL 900 s).
- **REQ-31:** Unknown protocol versions, unknown adapter ids, expired envelopes and recipient-fingerprint
  mismatches are rejected with stable machine-readable codes before any tensor is loaded.

  - [ ] **AC-21:** **Dado** two envelopes differing only in JSON key insertion order or integer
    formatting, **cuando** canonicalized, **entonces** the SHA-256 digests are identical, and a float field
    in an identity-bearing position raises `CanonicalizationError`.
    - *Verification Test:* `tests/unit/test_canonical_json.py::test_key_order_invariance_and_float_ban`
  - [ ] **AC-22:** **Dado** a valid signed envelope with one byte of the payload changed, **cuando**
    verification runs, **entonces** `SignatureInvalid` is raised, `jclp_messages.status = REJECTED`, and a
    `HIGH`/`SIGNATURE_INVALID` security event is appended with the entry hash.
    - *Verification Test:* `tests/unit/test_jclp_envelope.py::test_tampered_payload_fails_signature`
  - [ ] **AC-23:** **Dado** an envelope already accepted once, **cuando** the identical envelope is
    replayed, **entonces** it is rejected with code `REPLAY_DETECTED` before payload load, and the nonce
    table contains exactly one row for that nonce.
    - *Verification Test:* `tests/unit/test_jclp_replay.py::test_nonce_replay_rejected_pre_load`
  - [ ] **AC-24:** **Dado** an envelope with `protocol_version = 2` while the runtime implements `1`,
    **cuando** it is received, **entonces** it is rejected with `UNSUPPORTED_PROTOCOL_VERSION`, HTTP `422`,
    and zero tensors are deserialized.
    - *Verification Test:* `tests/unit/test_jclp_envelope.py::test_unknown_version_rejected_pre_deserialization`
  - [ ] **AC-25:** **Dado** two registered models and a fitted adapter, **cuando** a full A -> B message is
    sent through the pipeline, **entonces** the delivered representation is persisted with matching
    `payload_hash`, a `jclp_messages` row reaches `DELIVERED`, and an `audit_chain` entry exists whose
    `prev_entry_hash` links to the previous head.
    - *Verification Test:* `tests/integration/test_protocol_pipeline.py::test_end_to_end_message_links_audit_chain`

### 3.8 M8 - Defense Engine

- **REQ-32:** The policy engine is deny-by-default: with no matching enabled `allow` rule, the decision is
  `DENY` with reason `NO_MATCHING_POLICY`. Rules have `priority`, `effect` and a declarative `match`
  predicate over (sender trust state, model provenance, adapter status, anomaly score, role, payload
  size, protocol version).
- **REQ-33:** Anomaly detection scores every incoming payload against the recipient model's established
  reference distribution and the sender's baseline, producing a bounded `[0, 1]` score plus the exact
  contributing features (no opaque single number).
- **REQ-34:** Thresholds are configured as `target_fpr`; the detector reports achieved TPR/FPR and never
  auto-tunes silently at request time.
- **REQ-35:** Trust state per subject follows `trusted -> probation -> quarantined` transitions with
  decay and explicit reasons; quarantined subjects are denied by the default policy set, and the audit
  log records every transition.
- **REQ-36:** The audit chain is append-only: updates and deletes are blocked by database triggers, each
  entry includes `prev_entry_hash` and `entry_hash`, and any mutation breaks detection.
- **REQ-37:** Forensics export produces a self-contained bundle (events, decisions, envelopes, hashes,
  manifest) that a verifier can validate offline with a single command.
- **REQ-38:** All defense decisions are externally derived: no envelope field, tensor statistic, or
  decoder output may increase its own authorization or trust.

  - [ ] **AC-26:** **Dado** an empty policy table, **cuando** any message is evaluated, **entonces** the
    decision is `DENY` with reason `NO_MATCHING_POLICY`, HTTP `403`, and a security event is logged;
    enabling a single `allow` rule with priority > 0 flips the decision to `ALLOW` without code changes.
    - *Verification Test:* `tests/unit/test_policy_engine.py::test_deny_by_default_and_rule_flip`
  - [ ] **AC-27:** **Dado** a clean payload and a payload with an injected mean shift of 4 sigma along a
    reference subspace, **cuando** the anomaly detector runs at `target_fpr = 0.05`, **entonces** the clean
    payload scores below threshold, the injected payload is flagged, and the feature attribution names the
    subspace residual as the dominant contributor.
    - *Verification Test:* `tests/unit/test_anomaly_detector.py::test_mean_shift_detected_with_attribution`
  - [ ] **AC-28:** **Dado** a valid envelope whose `payload_hash` is swapped for a different artifact,
    **cuando** integrity verification runs, **entonces** the message is rejected with
    `INTEGRITY_MISMATCH`, a `HIGH` event is recorded, and the artifact store remains unchanged (no
    overwrite of the original hash).
    - *Verification Test:* `tests/security/test_signature_forgery.py::test_payload_substitution_detected`
  - [ ] **AC-29:** **Dado** a payload declaring 2,000,000,001 elements or a shape product that overflows
    int64, **cuando** the loader validates the header, **entonces** it rejects with `TENSOR_DOS_GUARD`
    before allocating memory, and resident memory growth stays below 32 MiB for the request.
    - *Verification Test:* `tests/security/test_tensor_dos.py::test_oversized_declaration_rejected_pre_allocation`
  - [ ] **AC-30:** **Dado** a subject with three consecutive `HIGH` violations, **cuando** trust decay is
    applied, **entonces** the subject reaches `quarantined`, subsequent messages are denied by policy with
    reason `SUBJECT_QUARANTINED`, and each transition appears in `audit_chain` in causal order.
    - *Verification Test:* `tests/unit/test_trust_scoring.py::test_three_violations_quarantine_and_audit`
  - [ ] **AC-31:** **Dado** an intact audit chain, **cuando** an operator directly updates one historical
    row, **entonces** the write is refused by the trigger; if the DB is edited out-of-band, the verifier
    reports `CHAIN_BROKEN` naming the first invalid `seq`.
    - *Verification Test:* `tests/unit/test_audit_chain.py::test_append_only_and_tamper_detection`

### 3.9 M9 - API Surface

- **REQ-39:** The FastAPI surface exposes registry, compatibility, latent explorer, protocol monitor,
  defense, forensics, benchmarks, experiments, reports and config endpoints, all typed, all with Pydantic
  v2 request/response models, all documented by a generated OpenAPI 3.1 schema.
- **REQ-40:** Handlers contain no business logic: they validate, delegate to application services, and map
  typed domain errors to HTTP codes via a single exception handler.
- **REQ-41:** Every response carries security headers (`CSP` with no `unsafe-eval`, `X-Content-Type-Options:
  nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`), CORS is disabled by default (no
  wildcard), and the server refuses non-loopback binding unless explicitly overridden.
- **REQ-42:** Errors follow `{"error": {"code", "message", "request_id"}}` with no stack traces, file
  paths, or version leakage; rate limits return `429` with `Retry-After`.

  - [ ] **AC-32:** **Dado** the running app, **cuando** `/openapi.json` is fetched, **entonces** the schema
    parses as OpenAPI 3.1, every documented operation has a non-empty `responses` section, and posting a
    body violating a schema constraint returns `422` with a field-level `detail` array.
    - *Verification Test:* `tests/integration/api/test_api_hardening.py::test_openapi_complete_and_validation_422`
  - [ ] **AC-33:** **Dado** any response from the API, **cuando** headers are inspected, **entonces**
    `Content-Security-Policy` contains `default-src 'self'` and not `unsafe-eval`, no
    `Access-Control-Allow-Origin: *` is present, and a burst exceeding the configured limit yields `429`
    with a numeric `Retry-After`.
    - *Verification Test:* `tests/security/test_headers_csp.py::test_headers_and_rate_limit_contract`
  - [ ] **AC-34:** **Dado** an unhandled internal exception raised by a stub service, **cuando** the
    client receives the response, **entonces** the body is exactly the error envelope with a `request_id`
    and none of `Traceback`, `/home/`, `python`, or the exception message is present.
    - *Verification Test:* `tests/integration/api/test_api_hardening.py::test_internal_error_leaks_nothing`

### 3.10 M10 - Experiments & Reproducibility

- **REQ-43:** An experiment is a declarative definition (slug, stage, hypotheses, datasets, models,
  adapters, seeds, metrics) plus one or more immutable runs; a run cannot be edited after start.
- **REQ-44:** Every run writes a reproducibility manifest containing: `manifest_version`, `run_id`,
  `git_commit` or `NO_GIT` + tree hash, Python version, lockfile hash, package versions, platform/CPU,
  thread count, seeds, dataset hashes, model and adapter fingerprints, config hash, commands, UTC
  timestamps, and `metric_results_hash`.
- **REQ-45:** Re-running the same manifest reproduces metrics within declared tolerance and yields the
  same `metric_results_hash` when the computation is deterministic (documented per metric).
- **REQ-46:** Stage-1 experiment `EXP-S1-001` runs end-to-end on CPU within budget and emits a report
  with baseline comparisons, CIs, negative controls and an explicit limitations section.

  - [ ] **AC-35:** **Dado** `EXP-S1-001` with `seed=0`, **cuando** it runs twice from the same manifest,
    **entonces** both manifests share `config_hash`, `dataset_hashes`, `model_fingerprints`, and the
    deterministic metrics match bit-for-bit while stochastic metrics match within declared tolerance; the
    report contains a non-empty `Limitations` section naming micro-model scale and uncertain provenance.
    - *Verification Test:* `tests/reproducibility/test_reproducibility_manifest.py::test_exp_s1_001_deterministic_manifest_and_limits`

### 3.11 M11 - Dashboard & Experience

These requirements are verified by the UI contract gate items `UI-01` .. `UI-08` in
`.factory/ACCEPTANCE_CRITERIA.md` section 4, not by an `AC-XX` (the AC set is frozen at 35 for Stage 1).

- **REQ-47:** The dashboard is buildless: ES2022 modules and hand-authored CSS only, served as static files
  by FastAPI. No bundler, no transpiler, no `node_modules`, and no external request at runtime (no CDN
  fonts, icons or analytics).
- **REQ-48:** Every data-driven view implements the three mandatory states - structural loading skeletons,
  an empty state with a real next-action CTA, and a recoverable error state exposing the machine
  `error.code` with an idempotent retry.
- **REQ-49:** Every route is functional without horizontal scroll at 375, 768 and 1440 px; data tables
  collapse into labeled record cards below 768 px; the latent explorer keeps axis labels readable while
  scrolling its canvas.
- **REQ-50:** Accessibility is contractual: WCAG AA contrast for all token pairs, full keyboard operation
  with a visible `:focus-visible` ring, `aria-live="polite"` for async regions, `prefers-reduced-motion`
  honored, and all decoded/payload-derived text rendered escaped (never as markup).

---

## 4. UI/UX & AESTHETIC CONTRACT (`@ui-artisan` Gate)

- **Visual Direction:** Instrument-grade scientific console. Graphite canvas, layered surfaces, hairline
  borders, one signal color reserved for live data. Zero decoration that does not encode information;
  density with breathing room; data tables are first-class citizens, not afterthoughts.
- **Design Tokens (CSS Variables, `dashboard/styles/tokens.css`):**
  - Background Primary / Surface / Elevated: `#0A0E12` / `#11161C` / `#161D25`
  - Border Subtle / Strong: `#22303C` / `#2E3F4E`
  - Text Primary / Secondary / Muted: `#E6EDF3` / `#B6C2CF` / `#8B9BAD`
  - Accent Primary / Foreground: `#22D3EE` / `#06202A`
  - Semantic (Success / Warning / Danger): `#34D399` / `#F59E0B` / `#F43F5E`
  - Typography (Display / Body / Mono): `system-ui` stack / `system-ui` stack / `"JetBrains Mono",
    ui-monospace, SFMono-Regular, Menlo, monospace`
  - Spacing scale: strict multiples of 4 px (`--space-1: 4px` .. `--space-16: 64px`)
  - Radii: `--radius-sm: 6px`, `--radius-md: 10px`, `--radius-lg: 14px`
- **Measured contrast (computed, enforced by test):** primary `#E6EDF3` on `#0A0E12` = 15.4:1; muted
  `#8B9BAD` on `#11161C` = 6.4:1; accent `#22D3EE` on `#0A0E12` = 10.3:1; danger `#F43F5E` = 5.1:1;
  warning `#F59E0B` = 8.6:1; success `#34D399` = 9.6:1 - all >= WCAG AA (4.5:1) for normal text.
- **Mandatory UI States (100% de vistas con datos):**
  - [ ] **Loading State:** Structural skeletons that mirror the final layout (header row, N body rows of
    the real column widths). No blank screens, no uncontextualized spinners.
  - [ ] **Empty State:** Icon + one-sentence explanation of *why* it is empty + primary CTA that performs
    the real next action (ingest model, run experiment, capture latent).
  - [ ] **Error State:** Recoverable banner/card with the machine `error.code`, a human sentence, and a
    `Retry` control that re-issues the same request idempotently.
- **Responsiveness & Accessibility:**
  - [ ] No horizontal scroll at `375px`, `768px`, `1440px`; tables collapse to labeled record cards below
    `768px`; the latent explorer renders a scrollable canvas with axis labels preserved.
  - [ ] Text contrast >= 4.5:1, visible `:focus-visible` ring (`2px` accent, `2px` offset) on every
    interactive element, full keyboard operation, `aria-live="polite"` for async status, and
    `prefers-reduced-motion` disables non-essential transitions.
- **Buildless constraint:** ES2022 modules and hand-authored CSS only. No bundler, no transpiler, no
  `node_modules`, no CDN fonts, no external requests at runtime (verified by `tests/e2e/test_dashboard_smoke.py`).

---

## 5. EDGE CASES & ERROR HANDLING MATRIX

| Scenario | Trigger | Expected System Behavior | HTTP Status |
| :--- | :--- | :--- | :--- |
| Malformed payload | Invalid JSON or wrong field types | Reject with field-level schema errors; no domain call | `422` |
| Unsafe artifact | `.bin` / `.pkl` / archive / pickle magic bytes | Reject before deserialization; `HIGH` event | `422` |
| Path traversal | `../` or absolute path in artifact/model ref | Reject at resolver; no FS access outside root | `400` |
| Oversized declaration | Tensor shape product > cap or int64 overflow | Reject from header, pre-allocation; memory bounded | `413` |
| Signature invalid | Tampered payload, wrong key, missing key | Reject, `HIGH` security event, audit entry | `403` |
| Replay | Duplicate nonce or expired window | Reject with `REPLAY_DETECTED` / `EXPIRED_ENVELOPE` | `409` |
| Unknown protocol version | `protocol_version` not implemented | Reject, no deserialization | `422` |
| Adapter mismatch | `src_dim` differs or fingerprint drift | Reject with `DIM_MISMATCH` / `FINGERPRINT_DRIFT` | `409` |
| Policy deny (default) | No matching allow rule | Deny, audit, no payload decoding | `403` |
| Quarantined subject | Trust state `quarantined` | Deny with `SUBJECT_QUARANTINED` | `403` |
| Missing model artifact | Registry row but file gone/unreadable | `503` with stable code; no partial state | `503` |
| Corrupt DB / busy | Lock timeout or integrity failure | Controlled error, `request_id`, no stack trace | `503` |
| Non-loopback bind | Server started without override | Refuse to start; explicit stderr reason | `N/A (startup)` |
| Rate limit exceeded | Burst above configured limit | `429` + numeric `Retry-After` | `429` |
| Read-only role mutation | `auditor` calls a mutating route | Reject before domain call | `403` |
| Non-finite activations | NaN/Inf in captured tensor | `CaptureError`, nothing persisted | `500` (typed) |
| Empty experiment | Run with zero datasets or zero seeds | Reject at definition validation | `422` |
| Disk full during write | Artifact write fails mid-stream | Temp file removed, no partial artifact, `507` | `507` |

---

## 6. NON-FUNCTIONAL REQUIREMENTS

### 6.1 Offline & Zero-Cloud (hard)

- **NFR-01:** Runtime performs zero outbound network calls. `tests/offline/` monkeypatches
  `socket.socket`, `socket.create_connection` and `urllib` to raise, then exercises startup, ingest,
  capture, protocol send/receive and dashboard load. Zero connections is asserted, not assumed.
- **NFR-02:** Dependency installation only via `bash scripts/bootstrap.sh`, which creates the venv outside the
  repository (`$JC_VENV`, default `$HOME/.venvs/john-connor`) and installs from `requirements.lock` /
  `requirements-dev.lock` with `uv pip sync --offline --link-mode copy`. The hash-pinned lockfiles are
  authoritative and committed. `uv lock` is not usable offline on this cache, and `uv pip install` from the
  network is prohibited in every script, test and doc snippet.
- **NFR-03:** No telemetry, analytics, crash reporting, phone-home, or external font/CDN reference in the
  dashboard. CSP enforces `default-src 'self'`.
- **NFR-04:** Models are never downloaded. Ingestion reads an existing local path declared in config; an
  absent path is a startup-visible error, not a fetch.

### 6.2 Reproducibility (hard)

- **NFR-05:** Every run is reproducible from its manifest alone on the same host class: seeds, thread
  count (`torch.set_num_threads`), deterministic algorithms where available, `PYTHONHASHSEED`, and package
  versions are all captured.
- **NFR-06:** Deterministic metrics (reconstruction MSE, fingerprints, decision codes, audit hashes) must
  match bit-for-bit across reruns; stochastic metrics declare tolerance in the experiment definition.
- **NFR-07:** Negative and null results are first-class: a refuted hypothesis is a delivered artifact, and
  deleting a run is prohibited (append-only `runs`, status transitions only).

### 6.3 Security (hard)

- **NFR-08:** Zero `CRITICAL` / `HIGH` open findings at any milestone gate; `bandit` and `pip-audit`
  clean; no `pickle`, no `eval`, no `exec`, no `subprocess` with interpolated input in library code.
- **NFR-09:** Coverage floors per `AGENTS.md` section 6: >= 85% global, >= 95% for
  `protocol/`, `defense/`, `provenance/`, `trust/`, `policy/`, `forensics/`.
- **NFR-10:** Every external input is validated by a Pydantic v2 model with explicit bounds on size,
  shape, dtype and string length before touching the domain layer.

### 6.4 Performance budgets (CPU-only, i5-8250U)

| Operation | Budget | Measurement |
| :--- | :--- | :--- |
| Process cold start (import + config + DB) | <= 3.0 s | `tests/performance/test_budgets.py::test_cold_start` |
| API p95 latency, read endpoints (local) | <= 120 ms | in-process ASGI benchmark, 200 iterations |
| Ingest + fingerprint one micro-model | <= 2.0 s | 10 MiB safetensors, header-only parse |
| Hidden-state capture, seq=64, layer 2 | <= 400 ms | warm process, `torch.no_grad()` |
| Adapter fit (affine, n=4096, d=64) | <= 1.5 s | closed-form least squares |
| Anomaly scoring per payload (n<=512 vectors) | <= 60 ms | vectorized NumPy |
| Full Stage-1 experiment `EXP-S1-001` | <= 15 min | all baselines, 5 seeds |
| Peak RSS, full Stage-1 run | <= 3.0 GiB | `resource.getrusage(RUSAGE_SELF).ru_maxrss` |

Budgets are regression-tested; exceeding a budget by > 20% fails the performance suite and opens a task.

### 6.5 Resource limits (enforced constants, config-overridable downward only)

| Limit | Value | Enforced At |
| :--- | :--- | :--- |
| HTTP request body | 8 MiB | middleware, pre-parse |
| JCLP envelope | 256 KiB | schema validator |
| Latent payload artifact | 4 MiB | artifact store pre-write |
| Elements per payload tensor | 2,000,000 | header validation pre-allocation |
| Tensor rank | 4 | header validation |
| Sequence length in capture | 512 | capture validator |
| Model artifact size per file | 512 MiB | ingest pre-read |
| Tensors per artifact | 4,096 | safetensors header |
| Concurrent experiment runs | 1 | scheduler (single-writer discipline) |
| Torch threads | `min(4, cpu_count)` default 4 | settings |

### 6.6 Usability & Operability

- **NFR-11:** Every operator action available in the UI has a CLI equivalent, and every CLI command has
  `--json` output suitable for scripting and evidence capture.
- **NFR-12:** No `print()` in library code; the CLI writes to stdout/stderr through the logging facade.
- **NFR-13:** A new researcher can go from clean checkout to a completed Stage-1 run using only
  `README.md` instructions, offline, without reading source code (verified by a documented walkthrough in
  MILESTONE 10).

---

## 7. PROGRESSIVE STAGE GATES

The research program advances in three stages. A stage may only begin when the previous stage's **exit
criteria** are all objectively satisfied and recorded. Advancing is not automatic, and a stage may
terminate in `REFUTED` - that is a valid, publishable outcome.

### Etapa 1 - Same-family transfer (ACTIVE, MILESTONE 6-10)

**Scope:** two independently trained checkpoints of the same architecture family and identical width
(`moe_v7` -> `moe_v8`), byte-level tokenizer, single layer studied (layer 2), CPU only.

**Exit criteria (all required):**
1. Both models ingested with fingerprints and `EXPERIMENTAL` provenance; provenance caveat present in the
   generated report.
2. `EXP-S1-001` completed with all baselines B1-B6 and negative controls; every metric has `n` and a 95%
   bootstrap CI.
3. At least one primary hypothesis (H1 or H3) reaches `DEMONSTRATED` or `REFUTED` with a pre-registered
   decision rule, recorded in `EXPERIMENT_LOG.md` with an immutable entry.
4. Reproducibility: rerun from the same manifest reproduces deterministic metrics bit-for-bit.
5. Defense side: the stage's message path passes the full threat catalog tests T-01..T-09
   (`SECURITY_MODEL.md` section 5) with 0 `CRITICAL`/`HIGH` open findings.
6. Explicit limitations section states: micro-model scale (2.6M params, 64-dim), vocab 256, no tokenizer
   files, unknown training provenance, single host, n reported - and that **no claim about frontier LLMs
   is supported**.
7. Stage-1 verdict recorded as one of `DEMONSTRATED`, `REFUTED`, `INCONCLUSIVE` with the statistic that
   justified it.

### Etapa 2 - Cross-architecture transfer (GATED, NOT STARTED)

**Scope:** models of differing architecture families and/or widths (for example a non-MoE checkpoint, or a
width other than 64), requiring non-isometric adapters and explicit dimension reduction.

**Entry criteria:**
1. Etapa 1 exit criteria met, with a documented mechanism (not just a score) explaining transfer.
2. A second architecture family is present locally and offline-loadable; if absent, the stage stays
   `BLOCKED` and no synthetic substitute is presented as a cross-architecture result.
3. Adapter contract extended and versioned (`adapter_schema_version = 2`) with backward-compatible loading.
4. Compatibility verdict logic covers architecture, tokenizer family, width and vocab mismatch with tests.

**Exit criteria:** cross-architecture retrieval beats the identity and mean-pooled baselines (B4, B5) with
non-overlapping 95% CIs, on a family-disjoint holdout, replicated across >= 3 seeds; or the stage is
recorded `REFUTED` with the failed statistic.

### Etapa 3 - Multimodal latent transfer (GATED, NOT STARTED)

**Scope:** latent channels carrying non-text modality (image/audio proxy encodings) between encoders.

**Entry criteria:**
1. Etapa 2 exit criteria met.
2. A multimodal encoder is locally available and offline-loadable (currently **absent**; stage remains
   `BLOCKED`).
3. The representation contract is extended with modality, sampling rate/patch geometry and units, and the
   defense engine's anomaly reference model is extended per modality (a text-tuned baseline is invalid).

**Exit criteria:** modality-preserving transfer demonstrated against modality-shuffled and
cross-modality-degraded controls, with the defense catalog extended by at least three modality-specific
threats, all tested; otherwise `REFUTED`.

**Gate enforcement:** `TASKS.md` MILESTONE 7 and MILESTONE 8 are dependency-gated (see their headers). A
stage gate is closed by an explicit `EXPERIMENT_LOG.md` entry, never by an implicit assumption.

---

## 8. TRACEABILITY & CHANGE CONTROL

- **REQ -> AC -> Task:** every `REQ-XX` maps to at least one `AC-XX`; requirements that are purely visual
  (REQ-47 .. REQ-50) map to a UI-gate item (`UI-XX`) instead, which is equally blocking at the Exit Gate.
  Every `AC-XX` maps to at least one `JC-XXX` task in `TASKS.md`; every task names its `Spec Ref` and a
  `Verification` command. The cross-reference table lives in `.factory/ACCEPTANCE_CRITERIA.md`.
- **Test path integrity:** an `AC` may only cite a test node that exists in the planned tree in
  `ARCHITECTURE.md` section 2.4. Renaming a test requires updating both files in the same commit.
- **Change control:** modifying scope, a stage gate, the threat model, or a security invariant requires an
  ADR in `DECISION_LOG.md` and, if structural, an entry in `ARCHITECTURE.md` section 7. Silent contract
  changes are a specification violation.
- **No retroactive weakening:** an AC may be sharpened at any time; weakening an AC after a failed run
  requires an ADR explaining why the original criterion was wrong (not merely inconvenient).
