# SYSTEM ARCHITECTURE & DESIGN SYSTEM BLUEPRINT

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Architecture Status:** `LOCKED` (v1, CPU-only profile) - changes require an ADR
- **Primary Runtime & Stack:** Python 3.12.16 + uv 0.13.9 offline + PyTorch 2.15.0 (CPU) + Transformers 4.57.6 + NumPy 2.5.5 + SciPy 1.18.1 + FastAPI + Pydantic v2 + SQLAlchemy 2 + SQLite (WAL) + buildless ES2022 dashboard
- **Last Updated By:** `@architect`

---

## 1. TECH STACK & PINNED DEPENDENCIES

All versions below are verified present in the local uv cache (~11 GiB) and were installed offline from that
cache during the environment audit (`ENVIRONMENT_AUDIT.md §3`). Installation is `uv pip sync --offline`
against hash-pinned `requirements*.lock` files; `uv lock` cannot resolve universally offline on this cache
(the original `sqlalchemy` wheel is absent, only extracted metadata is cached). Nothing in this table is
fetched at runtime.

| Layer | Technology / Package | Version | Purpose & Architectural Justification |
| :--- | :--- | :--- | :--- |
| **Language runtime** | CPython via `uv` | `3.12.16` | Matches verified wheels; system 3.14 is intentionally unused (wheel/ABI risk, untested torch) |
| **Env / resolver** | `uv` | `0.13.9` | Creates the venv off the exFAT volume and installs from cache via `uv pip sync --offline --link-mode copy`; the hash-pinned lockfiles are the reproducibility anchor |
| **Tensor engine** | `torch` | `2.15.0` | CPU execution of Qwen2-MoE checkpoints; the cu132 build runs CPU-only with no CUDA device present |
| **Model loading** | `transformers` | `5.25.0` | `Qwen2MoeForCausalLM` support verified against the local checkpoints |
| **Serialization** | `safetensors` | `0.8.0` | Only admissible weight format; header-only parsing for pre-allocation guards |
| **Numerics** | `numpy` | `2.5.5` | Linear algebra primitives for all native math |
| **Scientific math** | `scipy` | `1.18.1` | SVD, orthogonal Procrustes (`scipy.linalg.orth`), stats distributions; **no** scikit-learn |
| **API framework** | `fastapi` + `uvicorn` | `0.166.0` + `0.56.0` | Loopback-only ASGI, generated OpenAPI 3.1 |
| **Validation** | `pydantic` + `pydantic-settings` | `2.14.4` + `2.16.4` | Strict external input contracts; settings with dotted field errors |
| **Persistence** | `sqlalchemy` + `sqlite3` | `2.1.8` | Typed ORM, WAL, forward-only migrations, append-only triggers; DB lives on a POSIX filesystem (WAL needs working locking/shm) |
| **Crypto** | `cryptography` | `50.0.2` | Ed25519 sign/verify; SHA-256 via `hashlib`; no custom crypto |
| **Multipart** | `python-multipart` | `0.0.34` | Artifact upload path (bounded, streamed) |
| **HTTP client (tests/CLI)** | `httpx` | `0.29.0` | ASGI in-process client for tests; never used against a remote host |
| **Testing** | `pytest`, `hypothesis` | `9.2.0`, `6.170.40` | Unit/contract/integration/property/security/reproducibility/offline suites |
| **Quality** | `mypy` (strict), `ruff`, `bandit`, `pip-audit` | `2.4.1`, `0.17.6`, `1.9.4`, `2.10.1` | Static typing, lint, security scan, dependency CVEs |
| **Dashboard** | hand-written ES2022 + CSS (no package manager) | n/a | npm/pnpm/yarn/bun are absent; a bundler is architecturally impossible |
| **Visualization** | hand-built SVG / Canvas 2D | n/a | matplotlib/plotly/umap are unavailable offline and are permanently excluded |

**Explicitly forbidden dependencies (and why):** `scikit-learn` (unavailable offline; would hide the math
we must justify), `matplotlib` / `plotly` / `umap-learn` (unavailable; charts are SVG), `pickle`-based
loaders (RCE risk), any HTTP client at runtime (offline invariant), any npm toolchain (absent).

### 1.1 Hardware profile

| Profile | Status | Notes |
| :--- | :--- | :--- |
| `cpu` | **Mandatory, only supported** | Intel i5-8250U, 4 cores/8 threads, 15 GiB RAM; `torch.set_num_threads(4)` |
| `cuda` | Deferred, not implemented | No CUDA device; no stubbing of a non-existent capability |

### 1.2 Filesystem and location constraints (verified, binding)

The project directory lives on an **exFAT** volume (`/run/media/fsociety/Extension`, 387 GiB free). exFAT on
Linux provides no POSIX symlinks, no hardlinks, no file modes, and is case-insensitive. This is not a
preference; it is a measured property of the host (`ENVIRONMENT_AUDIT.md §1`) and it dictates where state may
live.

| Location | Default | Filesystem | Holds | Why here |
| :--- | :--- | :--- | :--- | :--- |
| `JC_VENV` | `$HOME/.venvs/john-connor` | POSIX (ext4) | The virtualenv | `uv venv` inside the repo fails: creating `.venv/bin/python` requires a symlink, which exFAT refuses |
| `JC_DATA_DIR` | `$HOME/.local/share/john-connor` | POSIX (ext4) | `jc.db` (SQLite WAL), `keys/`, `runs/`, `bundles/` | WAL needs working locking + shared memory; file modes (`0700`/`0600`) are meaningless on exFAT; audit evidence must be mode-protected |
| `JC_ARTIFACT_DIR` | `$JC_DATA_DIR/artifacts` | POSIX by default, may be pointed at the exFAT volume | Immutable content-addressed blobs | Blobs are write-once and verified by hash, so they are safe on exFAT; large captures can use the 387 GiB volume |
| `JC_MODEL_ROOT` | `/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints` | exFAT, **read-only** | Subject checkpoints (`moe_v4..moe_v8`) | Weights are never copied, committed or downloaded; the registry fingerprints them in place |
| Repository | project root | exFAT | Source, docs, `.factory/`, lockfiles, `assets/`, `documentation/`, `datasets/` manifests | Text/brand assets only; no permissions or links required |

**Consequences that are now architectural requirements, not advice:**

1. Nothing may create a symlink inside the repository. Path traversal defence therefore uses
   `realpath` containment, and symlink-escalation tests run on a POSIX temp dir (skipped with an explicit
   marker when the host cannot represent symlinks) - they are not silently dropped.
2. File-mode claims (`0600` keys, `0700` data dir) apply **only** on the POSIX data root. The threat model's
   key-storage control is therefore stated as "keys live off the exFAT volume", not "keys have mode 0600 in
   the repo".
3. Case-insensitivity means artifact filenames MUST be lowercase hex (SHA-256 digests are), and no two
   resources may differ only by case.
4. Atomicity: `os.replace` is used for artifact writes, with `fsync` on POSIX. On exFAT, rename atomicity is
   provided by the driver but crash durability is weaker; this is documented, and the authoritative
   transactional state (DB, audit chain) is not on exFAT.

---

## 2. DIRECTORY & MODULE TOPOLOGY

> **Regla para `@builder`:** Prohibido crear archivos fuera de esta estructura sin actualizar primero este
> árbol. Every module listed has exactly one responsibility; layering arrows point inward only
> (`interfaces -> application -> domain`, `infrastructure -> domain`).

### 2.1 Layer map

| Layer | Package(s) | Allowed dependencies | Responsibility |
| :--- | :--- | :--- | :--- |
| **domain** | `core/`, `models/` (entities only), `provenance/` (value objects) | stdlib, pydantic | Entities, value objects, invariants, typed errors. No I/O. |
| **research** | `instrumentation/`, `representations/`, `latent_mapping/`, `adapters/`, `decoding/`, `benchmarks/` | domain, numpy, scipy, torch (only in `instrumentation`) | Measurement and analysis. Pure functions over arrays where possible. |
| **protocol** | `protocol/` | domain, cryptography | Envelope, canonicalization, transport, nonce, signatures. |
| **defense** | `defense/`, `anomaly_detection/`, `trust/`, `policy/`, `forensics/` | domain, protocol (read-only), numpy | Verification, scoring, authorization, evidence. Never imports research. |
| **infrastructure** | `storage/`, `models/` (loaders), `config/` | domain, sqlalchemy, safetensors, torch | Persistence, artifact store, model loading, settings. |
| **application** | `experiments/`, services in each package | domain, research, protocol, defense, infrastructure | Orchestration, transactions, use cases. |
| **interfaces** | `api/`, `cli/` | application only | HTTP and CLI adapters. Zero business logic. |
| **experimentation** | `experiments/` | all above | Run definitions, manifests, report generation. |

**Hard rule:** `defense/` must never import `decoding/` or `latent_mapping/` for decision-making. A defense
decision may consume a *score*, never a *semantic interpretation*. This is what makes REQ-38 auditable: a
decoder cannot vote on its own authorization.

### 2.2 Source tree

```text
assets/                          # brand + media (SVG/PNG/PDF/MP4), no runtime dependency
├── brand/                       # hero, concept-map, defense-flow, epistemic-ladder, audio-waveform
└── media/                       # report/briefing artifacts produced by scripts/build_media_assets.py

datasets/                        # dataset manifests + generated probes (never third-party corpora)
documentation/                   # long-form human docs derived from .factory/ (never a substitute)
models/                          # registry manifests/notes only; weights stay read-only and external

src/john_connor/
├── __init__.py
├── bootstrap.py                  # explicit composition root (settings -> services), no globals
├── version.py                    # single source of version + manifest_version
├── config/
│   ├── __init__.py
│   ├── settings.py               # JCSettings (pydantic-settings, frozen)
│   ├── defaults.py               # locked constants: caps, budgets, windows
│   └── paths.py                  # repo/data/artifacts/key/DB path resolution
├── core/
│   ├── __init__.py
│   ├── errors.py                 # JCError hierarchy with stable error codes
│   ├── result.py                 # Ok/Err result type for expected failures
│   ├── ids.py                    # UUIDv7 generation, sortable ids
│   ├── clock.py                  # injectable UTC clock (testability)
│   ├── hashing.py                # sha256_file, sha256_bytes, canonical digests
│   └── logging.py                # structured JSON logging facade, redaction
├── models/
│   ├── __init__.py
│   ├── entities.py               # ModelRecord, ModelFingerprint, ArchitectureSpec
│   ├── provider.py               # ModelProvider protocol + LocalTransformerProvider
│   ├── loader.py                 # safetensors-only loader, header validation
│   ├── fingerprint.py            # weights/config digests, param/tensor counting
│   └── compatibility.py          # pairwise compatibility verdict logic
├── instrumentation/
│   ├── __init__.py
│   ├── hooks.py                  # deterministic forward config (eval/no_grad/threads/seed)
│   ├── extractor.py              # RepresentationExtractor implementation
│   ├── positions.py              # last | mean | all | slice:start:end
│   └── tokenizer.py              # JCByteTokenizer (experimental instrument, 256 symbols)
├── representations/
│   ├── __init__.py
│   ├── entity.py                 # Representation record + stats
│   ├── algebra.py                # centering, normalization, cosine, distances
│   ├── metrics.py                # CKA (linear/RBF), SVCCA, CCA, Procrustes, PCA, k-means facade
│   ├── stats.py                  # bootstrap CI, permutation test, ECE, rank correlation
│   └── similarity.py             # pairwise model comparison orchestration
├── latent_mapping/
│   ├── __init__.py
│   ├── fitting.py                # closed-form affine/orthogonal, CCA projection, MLP fit
│   ├── evaluation.py             # R2, reconstruction MSE, held-out split discipline
│   └── selection.py              # adapter choice + NO_GAIN verdict
├── adapters/
│   ├── __init__.py
│   ├── entity.py                 # AdapterRecord, AdapterManifest
│   ├── base.py                   # RepresentationAdapter protocol + registry
│   ├── identity.py               # parameter-free identity adapter + array validation boundary
│   ├── affine.py                 # closed-form affine (ridge least squares)
│   ├── orthogonal.py             # SVD Procrustes orthogonal adapter
│   ├── cca_projection.py         # dimension-reducing projection adapter
│   ├── mlp_shallow.py            # 1-hidden-layer, parameter-budgeted
│   ├── store.py                  # safetensors + signed manifest load/save
│   └── budget.py                 # parameter budget computation and enforcement
├── decoding/
│   ├── __init__.py
│   ├── base.py                   # SemanticDecoder protocol
│   ├── probe.py                  # linear/ridge probe over latent features
│   ├── ranking.py                # top-k ranking, MRR, candidates
│   └── calibration.py            # ECE, reliability bins
├── benchmarks/
│   ├── __init__.py
│   ├── suite.py                  # experiment -> metrics orchestration
│   ├── datasets.py               # SPS-1, ByteCorp-1, Perturb-1 construction
│   ├── baselines.py              # B1..B6 implementations
│   └── report.py                 # metric tables, SVG figure data
├── protocol/
│   ├── __init__.py
│   ├── envelope.py               # JCLPEnvelope v1 model + validation
│   ├── canonical.py              # RFC 8785-style canonical JSON, float ban
│   ├── signing.py                # Ed25519 sign/verify, key registry
│   ├── nonce.py                  # nonce cache, TTL, uniqueness
│   ├── transport.py              # ProtocolTransport protocol + LocalTransport
│   └── codes.py                  # stable rejection/decision codes
├── defense/
│   ├── __init__.py
│   ├── verifier.py               # IntegrityVerifier implementation (hash+signature+version)
│   ├── decision.py               # Decision record, reason codes
│   └── pipeline.py               # inbound message evaluation orchestration
├── provenance/
│   ├── __init__.py
│   ├── keys.py                   # Ed25519 key material on the POSIX data root (0600), fingerprints
│   ├── manifest.py               # signed provenance manifest (model/adapter/dataset)
│   ├── verify.py                 # manifest verification, provenance status derivation
│   └── status.py                 # EXPERIMENTAL | DECLARED | VERIFIED | UNKNOWN
├── anomaly_detection/
│   ├── __init__.py
│   ├── base.py                   # AnomalyDetector protocol
│   ├── features.py               # norm, mean-shift, subspace residual, spectral drift, entropy
│   ├── reference.py              # per-model reference distribution builder
│   └── thresholds.py             # target_fpr -> threshold calibration (offline, precomputed)
├── trust/
│   ├── __init__.py
│   ├── scoring.py                # score update rules, decay, violations
│   └── states.py                 # trusted | probation | quarantined transitions
├── policy/
│   ├── __init__.py
│   ├── engine.py                 # PolicyEngine, deny-by-default evaluation
│   ├── rules.py                  # declarative rule model + match predicates
│   └── defaults.py               # baseline policy set (deny-all + explicit allows)
├── forensics/
│   ├── __init__.py
│   ├── audit.py                  # append-only hash chain append/verify
│   ├── events.py                 # security event normalization
│   └── export.py                 # evidence bundle writer + offline verifier
├── experiments/
│   ├── __init__.py
│   ├── definition.py             # ExperimentDefinition, run config, tolerance
│   ├── runner.py                 # ExperimentRunner protocol + local executor
│   ├── manifest.py               # reproducibility manifest builder
│   └── reports.py                # markdown/JSON/SVG report assembly
├── storage/
│   ├── __init__.py
│   ├── db.py                     # engine, session factory, PRAGMAs
│   ├── tables.py                 # SQLAlchemy Core/ORM table definitions
│   ├── migrations/
│   │   ├── __init__.py
│   │   ├── runner.py             # forward-only, transactional, idempotent
│   │   └── m0001_initial.py      # 11 tables + indexes + append-only triggers
│   ├── repositories.py           # typed repositories per aggregate
│   └── artifacts.py              # content-addressed write-once store
├── api/
│   ├── __init__.py
│   ├── app.py                     # app factory, lifespan, middleware wiring
│   ├── deps.py                    # DI providers (settings, services, role)
│   ├── errors.py                  # JCError -> HTTP mapping, single handler
│   ├── security.py                # headers, CSP, rate limit, loopback guard
│   ├── schemas/                   # Pydantic request/response models per resource
│   └── routes/
│       ├── health.py  config.py  registry.py  compatibility.py  latent.py
│       ├── adapters.py  protocol.py  decoding.py  defense.py  forensics.py
│       └── benchmarks.py  experiments.py  reports.py
├── cli/
│   ├── __init__.py
│   ├── main.py                    # typer-free argparse app, --json everywhere
│   └── commands/                  # models, latent, adapters, protocol, defense, exp, keys, db
└── dashboard_static/              # buildless assets mounted at / (see section 5)
    ├── index.html
    ├── app.js
    ├── router.js
    ├── api.js
    ├── charts.js                  # hand-built SVG primitives
    ├── components/
    │   ├── skeleton.js  empty.js  error-banner.js  table.js  badge.js  latency-graph.js
    └── styles/
        ├── tokens.css  base.css  layout.css  components.css
```

```text
scripts/
├── bootstrap.sh                  # venv off-FS + uv pip sync --offline --link-mode copy
├── py                            # exec "${JC_VENV:-$HOME/.venvs/john-connor}/bin/python" "$@"  (uv run is unusable offline)
├── jc                            # exec scripts/py -m john_connor.cli "$@"
├── verify.sh                     # single verification gate: ruff (+format), mypy, bandit, pytest
└── verify_env.py                 # environment manifest + package-set assertion

tests/
├── conftest.py                   # fixtures: temp data dir, in-memory DB, app client, tiny models
├── fixtures/
│   ├── tiny_models/              # synthetic safetensors generated in-test (never committed binaries)
│   ├── corpora/                  # SPS-1 / ByteCorp-1 generators' golden seeds
│   └── keys/                     # ephemeral Ed25519 test keys generated at session start
├── factory/                      # state-contract validation: AC/task/test-path cross-references
├── unit/                         # pure logic, math, errors, crypto primitives
├── contract/                     # one contract test per abstract interface (section 2.3)
├── integration/                  # DB, repositories, pipelines, registry
│   └── api/                      # FastAPI in-process endpoint tests
├── security/                     # pickle ban, traversal, forgery, DoS, deny-by-default, headers
├── property/                     # Hypothesis invariants for math and protocol
├── offline/                      # socket-denied suite; asserts zero outbound connections
├── reproducibility/              # manifest determinism, rerun equality
├── performance/                  # budget regression tests (section 6.4 of SPEC)
├── regression/                   # one test per fixed defect (permanent)
├── e2e/                          # Stage-1 experiment, dashboard smoke, full defense scenario
└── acceptance/                   # AC-01..AC-35 node ids, thin wrappers over real suites
```

### 2.3 Abstract interfaces (contract tests mandatory)

Every interface below has a contract test in `tests/contract/` asserting the invariants named. Implementations
are injected at the application boundary; nothing constructs a concrete implementation internally.

**`ModelProvider`** - `src/john_connor/models/provider.py`

```python
class ModelProvider(Protocol):
    def describe(self) -> ArchitectureSpec: ...                              # no allocation
    def fingerprint(self) -> ModelFingerprint: ...                           # weights+config digests
    def load(self) -> LoadedModel: ...                                      # safetensors only, header-validated
    def forward_hidden_states(self, input_ids: Tensor) -> HiddenStates: ...  # [layers+1, batch, seq, hidden]
    def unload(self) -> None: ...                                           # releases memory deterministically
```

Contract invariants (`tests/contract/test_model_provider_contract.py`): `describe()` never allocates tensor
storage; `fingerprint()` is stable across calls and processes; `forward_hidden_states` returns exactly
`num_layers + 1` tensors of width `hidden_size`; calling before `load()` raises `ModelNotLoaded`; `unload()`
is idempotent.

**`RepresentationExtractor`** - `src/john_connor/instrumentation/extractor.py`

```python
class RepresentationExtractor(Protocol):
    def capture(self, model: ModelProvider, tokens: Sequence[int],
                layer: int, positions: PositionStrategy) -> Representation: ...
    def capture_batch(self, model: ModelProvider, batch: Sequence[Sequence[int]],
                      layer: int, positions: PositionStrategy) -> list[Representation]: ...
```

Invariants: deterministic (identical inputs -> identical bytes); rejects non-finite values; rejects
`len(tokens) > max_seq_len`; `layer` must satisfy `0 <= layer <= num_layers`; a failed capture persists nothing.

**`RepresentationAdapter`** - `src/john_connor/adapters/base.py`

```python
class RepresentationAdapter(Protocol):
    adapter_id: str
    adapter_type: AdapterType
    src_dim: int
    dst_dim: int
    def apply(self, vectors: NDArray[np.float32]) -> NDArray[np.float32]: ...
    def manifest(self) -> AdapterManifest: ...     # signed, hashed, versioned
    def parameter_count(self) -> int: ...
```

Invariants: `apply` validates `vectors.shape[-1] == src_dim` and returns `dst_dim`; never mutates input;
`parameter_count() <= 200_000`; `manifest()` digests match the persisted artifact; unvalidated adapters are
unconstructible.

**`SemanticDecoder`** - `src/john_connor/decoding/base.py`

```python
class SemanticDecoder(Protocol):
    def decode(self, vector: NDArray[np.float32], top_k: int = 5) -> DecodedCandidates: ...
    def calibrate(self, vectors: NDArray[np.float32], labels: Sequence[int]) -> CalibrationReport: ...
```

Invariants: returns a ranked list of length `min(top_k, num_classes)` with strictly descending scores;
`decode` on a wrongly-sized vector raises `DimensionMismatch`; `calibrate` returns exactly 10 bins summing
to 1.0 (within `1e-9`); no decoder may expose a semantic label without its score.

**`ProtocolTransport`** - `src/john_connor/protocol/transport.py`

```python
class ProtocolTransport(Protocol):
    def send(self, envelope: JCLPEnvelope, payload: PayloadRef) -> DeliveryReceipt: ...
    def receive(self, raw: bytes) -> InboundMessage: ...      # verify before exposing payload
    def status(self, message_id: str) -> MessageStatus: ...
```

Invariants: `receive` never returns a payload whose digest and signature have not been verified; a
malformed envelope raises `EnvelopeInvalid` with a stable code and never partially populates state; `send`
is idempotent per `(message_id, nonce)`.

**`IntegrityVerifier`** - `src/john_connor/defense/verifier.py`

```python
class IntegrityVerifier(Protocol):
    def verify_structure(self, raw: bytes) -> JCLPEnvelope: ...        # schema + version, pre-tensor
    def verify_freshness(self, envelope: JCLPEnvelope) -> None: ...    # window + nonce, pre-tensor
    def verify_integrity(self, envelope: JCLPEnvelope, payload: PayloadRef) -> None: ...  # digest
    def verify_signature(self, envelope: JCLPEnvelope, public_key: PublicKey) -> None: ...
```

Invariants: strict ordering (structure -> freshness -> integrity -> signature) is observable in emitted
event order; no method loads a tensor except `verify_integrity` reading a digest stream; each failure yields
exactly one security event with a unique code.

**`AnomalyDetector`** - `src/john_connor/anomaly_detection/base.py`

```python
class AnomalyDetector(Protocol):
    def fit_reference(self, vectors: NDArray[np.float32]) -> ReferenceModel: ...
    def score(self, vectors: NDArray[np.float32], reference: ReferenceModel) -> AnomalyScore: ...
```

Invariants: score in `[0, 1]`; features dict is non-empty and sums to the reported score contribution;
`fit_reference` is deterministic for a fixed seed; scoring never mutates the reference model; input with
non-finite values is rejected, not scored.

**`PolicyEngine`** - `src/john_connor/policy/engine.py`

```python
class PolicyEngine(Protocol):
    def evaluate(self, request: PolicyRequest, rules: Sequence[PolicyRule]) -> PolicyDecision: ...
    def explain(self, decision_id: str) -> PolicyExplanation: ...
```

Invariants: empty rule set -> `DENY/NO_MATCHING_POLICY`; highest `priority` wins, ties broken by `DENY`;
disabled rules are inert; decision is a pure function of `(request, rules)` - no clock, no I/O, no randomness;
`explain` reproduces the exact matched rule id.

**`ExperimentRunner`** - `src/john_connor/experiments/runner.py`

```python
class ExperimentRunner(Protocol):
    def validate(self, definition: ExperimentDefinition) -> ValidationReport: ...
    def start(self, definition: ExperimentDefinition, seed: int) -> RunHandle: ...
    def execute(self, handle: RunHandle) -> RunResult: ...       # writes manifest before metrics
    def cancel(self, handle: RunHandle) -> None: ...
```

Invariants: manifest is persisted *before* any metric is computed; a started run can never be mutated
(status transitions only); `execute` failure records the exception type and leaves a resumable artifact set;
one active run at a time (single-writer discipline).

### 2.4 Data flow - JCLP wire format, message end to end

**Outbound (sender side, model A -> model B)**

```text
1. tokens          JCByteTokenizer.encode(bytes) -> Sequence[int], len <= 512
2. capture         ModelProvider(A).forward_hidden_states -> HiddenStates [3, 1, seq, 64]
3. extract         RepresentationExtractor.capture(layer=2, positions=mean) -> [seq, 64] float32
4. adapt           RepresentationAdapter(A->B).apply -> [seq, 64] float32 (dst_dim validated)
5. persist         ArtifactStore.write(tensor_bytes) -> sha256 payload_hash (write-once)
6. envelope        JCLPEnvelope.v1(message_id=uuid7, sender_id, recipient_id,
                                  sender_model_id, recipient_model_id, adapter_id,
                                  payload_hash, shape, dtype, latent_stats,
                                  issued_at, expires_at, nonce=os.urandom(16))
7. canonicalize    canonical_json(envelope) -> bytes  (sorted keys, no floats in identity fields)
8. digest+sign     canonical_digest = sha256(canonical_bytes); signature = Ed25519.sign(digest)
9. persist message jclp_messages row status=QUEUED
10. transport      ProtocolTransport.send -> DeliveryReceipt; status=IN_FLIGHT
```

**Inbound (receiver side, ordered and fail-closed)**

```text
11. ingest        middleware: body <= 8 MiB, JSON parse, tenant-free role resolution
12. structure     IntegrityVerifier.verify_structure -> schema + protocol_version (no tensor)
13. recipient     envelope.recipient_model_id must equal this runtime's registered model; fingerprint match
14. freshness     verify_freshness -> issued_at/expires_at window, nonce uniqueness (pre-tensor)
15. artifact      resolve payload_hash in ArtifactStore; reject missing/unreadable (pre-tensor)
16. integrity     stream digest of payload == envelope.payload_hash
17. signature     Ed25519 verify over canonical_digest with signer's registered public key
18. policy        PolicyEngine.evaluate(PolicyRequest{trust_state, provenance, adapter_status,
                    anomaly=null, role, size, version}, rules)   # DENY unless an allow rule matches
19. anomaly       AnomalyDetector.score(payload vectors, reference[B])
20. re-evaluate   PolicyEngine.evaluate(..., anomaly=score)   # anomaly may only narrow, never widen
21. trust         TrustService.apply(decision) -> state transition + reason code
22. decode        SemanticDecoder.decode(adapted_vectors) -> ranked candidates (research path, post-allow)
23. audit         Forensics.audit.append(decision, envelope, hashes) -> entry_hash, prev_entry_hash
24. respond       202 Accepted {message_id, decision, reason, request_id} or 403/409/422 by code
```

**Invariants enforced by ordering:** no tensor is deserialized before steps 12-17 pass. No policy decision
may consume decoder output. Step 20 can only *narrow* the step-18 result: if step 18 denied, step 20 never
runs. Every rejection path appends exactly one `security_events` row and one `audit_chain` entry.

### 2.5 Concurrency and transaction model

- One SQLite writer. `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`,
  `foreign_keys=ON`. SQLAlchemy session per request via DI; explicit transaction boundaries in services.
- Artifact writes are temp-file + atomic `os.replace`; a crash leaves no partial artifact (only orphans that
  a maintenance command can report, never auto-delete).
- The experiment runner is a single-slot scheduler: at most one active run. This is a deliberate
  architectural simplification that makes manifests trustworthy (no interleaved global state).
- Model loading is process-global and reference-counted; a model is unloaded only when refcount hits zero,
  so a capture cannot race an unload.

---

## 3. DATA LAYER & SCHEMA CONTRACTS

SQLite, 11 tables, forward-only migrations (`m0001_initial`). All ids are UUIDv7 stored as `TEXT(36)`
except content hashes (64 hex chars). All timestamps are UTC ISO-8601 `TEXT` with microseconds. No boolean
is stored as an integer literal without a `CHECK` constraint. Foreign keys are declared and enforced.

### Entity: models

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | UUIDv7; not user-supplied |
| `name` | TEXT(64) | NOT NULL, UNIQUE | Registry handle (`moe_v7`) |
| `family` | TEXT(64) | NOT NULL | `qwen2_moe` |
| `architecture` | TEXT(64) | NOT NULL | `Qwen2MoeForCausalLM` |
| `source_path` | TEXT(1024) | NOT NULL | Read-only local path, normalized; never rewritten |
| `source_kind` | TEXT | NOT NULL, CHECK IN ('local_dir','local_file') | No remote kind exists |
| `config_digest` | TEXT(64) | NOT NULL | SHA-256 of canonicalized config.json |
| `weights_digest` | TEXT(64) | NOT NULL | SHA-256 of model.safetensors |
| `param_count` | INTEGER | NOT NULL, CHECK > 0 | 2623296 for moe_v7, verified |
| `tensor_count` | INTEGER | NOT NULL, CHECK > 0 | 79 for moe_v7 |
| `hidden_size` | INTEGER | NOT NULL | 64 |
| `num_layers` | INTEGER | NOT NULL | 2 |
| `vocab_size` | INTEGER | NOT NULL | 256 |
| `dtype` | TEXT | NOT NULL, CHECK IN ('float32','float16','bfloat16') | float32 for all current subjects |
| `provenance_status` | TEXT | NOT NULL, CHECK IN ('UNKNOWN','EXPERIMENTAL','DECLARED','VERIFIED') | Current subjects = `EXPERIMENTAL` |
| `provenance_manifest_id` | TEXT(36) | NULL, FK -> artifacts.hash | Signed manifest when one exists |
| `notes` | TEXT(2048) | NULL | Human caveat, copied into reports |
| `created_at` | TEXT | NOT NULL | Immutable after insert |

Indexes: `UNIQUE(name)`, `INDEX(weights_digest)`, `INDEX(provenance_status)`.

### Entity: representations

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | UUIDv7 |
| `model_id` | TEXT(36) | NOT NULL, FK -> models.id ON DELETE RESTRICT | Deleting a model with data is forbidden |
| `run_id` | TEXT(36) | NULL, FK -> runs.id ON DELETE SET NULL | Null for ad-hoc captures |
| `layer_index` | INTEGER | NOT NULL, CHECK BETWEEN 0 AND 64 | Validated against `num_layers` in service |
| `position_strategy` | TEXT | NOT NULL, CHECK IN ('last','mean','all','slice') | Mirrors the extractor enum |
| `shape` | TEXT(32) | NOT NULL | JSON array, e.g. `[11,64]` |
| `dtype` | TEXT | NOT NULL | float32 |
| `stats_json` | TEXT | NOT NULL | mean/std/norm/min/max/finite_fraction |
| `artifact_hash` | TEXT(64) | NOT NULL, FK -> artifacts.hash | Content-addressed payload |
| `created_at` | TEXT | NOT NULL | |

Indexes: `INDEX(model_id, layer_index)`, `INDEX(run_id)`, `INDEX(artifact_hash)`.

### Entity: experiments

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `slug` | TEXT(64) | NOT NULL, UNIQUE | `EXP-S1-001` |
| `title` | TEXT(200) | NOT NULL | |
| `stage` | INTEGER | NOT NULL, CHECK IN (1,2,3) | Progressive gate stage |
| `hypothesis_refs` | TEXT(128) | NOT NULL | e.g. `H1,H3` |
| `design_json` | TEXT | NOT NULL | Frozen design: datasets, models, seeds, metrics, tolerance |
| `status` | TEXT | NOT NULL, CHECK IN ('DRAFT','LOCKED','ARCHIVED') | `LOCKED` once a run starts |
| `created_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(slug)`, `INDEX(stage, status)`.

### Entity: runs

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `experiment_id` | TEXT(36) | NOT NULL, FK -> experiments.id ON DELETE RESTRICT | |
| `seed` | INTEGER | NOT NULL, CHECK >= 0 | Explicit, never derived from time |
| `config_json` | TEXT | NOT NULL | Frozen resolved config snapshot |
| `env_json` | TEXT | NOT NULL | Python, packages, platform, threads |
| `manifest_hash` | TEXT(64) | NOT NULL | SHA-256 of the reproducibility manifest |
| `status` | TEXT | NOT NULL, CHECK IN ('QUEUED','RUNNING','SUCCEEDED','FAILED','CANCELLED') | Append-only transitions |
| `error` | TEXT(4096) | NULL | Typed code + message; no stack trace in API |
| `started_at` | TEXT | NULL | |
| `finished_at` | TEXT | NULL | |

Indexes: `INDEX(experiment_id, status)`, `UNIQUE(experiment_id, seed, manifest_hash)`.

### Entity: artifacts

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `hash` | TEXT(64) | PRIMARY KEY | SHA-256 of content; identity, not an id |
| `kind` | TEXT(32) | NOT NULL, CHECK IN ('weights','tensor','adapter','manifest','report','figure','bundle','public_key','dataset') | |
| `media_type` | TEXT(64) | NOT NULL | `application/x-safetensors`, `application/json`, `image/svg+xml` |
| `size_bytes` | INTEGER | NOT NULL, CHECK > 0 AND <= 536870912 | 512 MiB cap mirrors ingest limit |
| `path` | TEXT(512) | NOT NULL, UNIQUE | Relative to store root; never absolute |
| `producer_run_id` | TEXT(36) | NULL, FK -> runs.id ON DELETE SET NULL | |
| `created_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(path)`, `INDEX(kind)`, `INDEX(producer_run_id)`. Write-once: a trigger rejects `UPDATE` of
`hash`/`path`/`size_bytes`.

### Entity: jclp_messages

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | Internal row id |
| `message_id` | TEXT(36) | NOT NULL, UNIQUE | Envelope id (UUIDv7) |
| `protocol_version` | INTEGER | NOT NULL, CHECK = 1 | v1 only; higher rejected pre-insert |
| `sender_id` | TEXT(64) | NOT NULL | Logical subject |
| `recipient_id` | TEXT(64) | NOT NULL | |
| `sender_model_id` | TEXT(36) | NOT NULL, FK -> models.id | |
| `recipient_model_id` | TEXT(36) | NOT NULL, FK -> models.id | |
| `adapter_id` | TEXT(36) | NULL, FK -> adapters.id | Null when identity |
| `payload_hash` | TEXT(64) | NOT NULL, FK -> artifacts.hash | |
| `payload_shape` | TEXT(32) | NOT NULL | |
| `payload_dtype` | TEXT | NOT NULL | |
| `latent_stats_json` | TEXT | NOT NULL | Declared by sender; never trusted for decisions alone |
| `nonce` | TEXT(32) | NOT NULL, UNIQUE | 128-bit hex; uniqueness is the replay defence |
| `issued_at` | TEXT | NOT NULL | |
| `expires_at` | TEXT | NOT NULL | CHECK `expires_at > issued_at` |
| `signed_digest` | TEXT(64) | NOT NULL | SHA-256 over canonical bytes |
| `signature` | TEXT(128) | NOT NULL | Ed25519, hex |
| `signer_key_id` | TEXT(64) | NOT NULL | Resolved against `artifacts(kind='public_key')` |
| `status` | TEXT | NOT NULL, CHECK IN ('QUEUED','IN_FLIGHT','DELIVERED','REJECTED','EXPIRED') | |
| `rejection_code` | TEXT(48) | NULL | Stable machine code |
| `created_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(message_id)`, `UNIQUE(nonce)`, `INDEX(recipient_id, created_at)`, `INDEX(status)`,
`INDEX(sender_model_id, recipient_model_id)`.

### Entity: security_events

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `occurred_at` | TEXT | NOT NULL | |
| `severity` | TEXT | NOT NULL, CHECK IN ('LOW','MEDIUM','HIGH','CRITICAL') | Mirrors audit severity |
| `category` | TEXT(48) | NOT NULL | `SIGNATURE_INVALID`, `REPLAY_DETECTED`, `TENSOR_DOS_GUARD`, `ARTIFACT_CORRUPTION`, `POLICY_DENY`, `TRUST_TRANSITION`, `PROVENANCE_REJECTED`, `RATE_LIMITED` |
| `source` | TEXT(24) | NOT NULL, CHECK IN ('api','pipeline','loader','forensics','policy','trust') | |
| `message_id` | TEXT(36) | NULL, FK -> jclp_messages.id ON DELETE SET NULL | |
| `policy_id` | TEXT(36) | NULL, FK -> policies.id ON DELETE SET NULL | |
| `model_id` | TEXT(36) | NULL, FK -> models.id ON DELETE SET NULL | |
| `actor_role` | TEXT | NOT NULL | researcher/operator/auditor/system |
| `request_id` | TEXT(36) | NOT NULL | Correlates with logs |
| `detail_json` | TEXT | NOT NULL | Bounded, redacted; never tensor contents |
| `prev_hash` | TEXT(64) | NOT NULL | Chain link 1 |
| `entry_hash` | TEXT(64) | NOT NULL | Chain link 2 = sha256(prev_hash || canonical(event)) |

Indexes: `INDEX(severity, occurred_at)`, `INDEX(category, occurred_at)`, `INDEX(message_id)`,
`UNIQUE(entry_hash)`.

### Entity: trust_policies

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `subject_id` | TEXT(64) | NOT NULL | sender id, model id, or adapter id |
| `subject_kind` | TEXT | NOT NULL, CHECK IN ('sender','model','adapter') | |
| `trust_score` | REAL | NOT NULL, CHECK BETWEEN 0 AND 1 | Default 0.5 for unknown subjects |
| `status` | TEXT | NOT NULL, CHECK IN ('trusted','probation','quarantined') | Default `probation` for unknown |
| `reason` | TEXT(256) | NOT NULL | Last transition reason code |
| `version` | INTEGER | NOT NULL, CHECK > 0 | Optimistic concurrency |
| `updated_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(subject_id, subject_kind)`, `INDEX(status)`. Public keys are stored as
`artifacts(kind='public_key')` and referenced by `subject_id`, avoiding a twelfth table.

### Entity: adapters

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `name` | TEXT(64) | NOT NULL, UNIQUE | `affine-v7-v8-s1` |
| `adapter_type` | TEXT | NOT NULL, CHECK IN ('identity','affine','orthogonal','cca_projection','mlp_shallow') | |
| `src_model_id` | TEXT(36) | NOT NULL, FK -> models.id | |
| `dst_model_id` | TEXT(36) | NOT NULL, FK -> models.id | |
| `src_dim` | INTEGER | NOT NULL, CHECK > 0 | |
| `dst_dim` | INTEGER | NOT NULL, CHECK > 0 | |
| `parameter_count` | INTEGER | NOT NULL, CHECK BETWEEN 0 AND 200000 | Budget is a schema constraint, not a convention |
| `artifact_hash` | TEXT(64) | NOT NULL, FK -> artifacts.hash | safetensors params |
| `manifest_hash` | TEXT(64) | NOT NULL | Signed manifest digest |
| `train_run_id` | TEXT(36) | NULL, FK -> runs.id | |
| `r2_score` | REAL | NULL | Held-out only |
| `baseline_delta` | REAL | NULL | vs identity baseline |
| `status` | TEXT | NOT NULL, CHECK IN ('DRAFT','FITTED','NO_GAIN','ACTIVE','RETIRED') | `ACTIVE` requires operator approval |
| `created_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(name)`, `INDEX(src_model_id, dst_model_id)`, `INDEX(status)`.

### Entity: policies

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | TEXT(36) | PRIMARY KEY | |
| `name` | TEXT(64) | NOT NULL | |
| `version` | INTEGER | NOT NULL, CHECK > 0 | |
| `priority` | INTEGER | NOT NULL | Higher wins; ties resolve to DENY |
| `effect` | TEXT | NOT NULL, CHECK IN ('allow','deny') | No implicit default |
| `match_json` | TEXT | NOT NULL | Declarative predicate over PolicyRequest fields |
| `conditions_json` | TEXT | NOT NULL | `{}` when unconditional |
| `enabled` | INTEGER | NOT NULL, CHECK IN (0,1) | Disabled rules are inert |
| `created_at` | TEXT | NOT NULL | |

Indexes: `UNIQUE(name, version)`, `INDEX(enabled, priority)`. Rule bodies are data, never executable code.

### Entity: audit_chain

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `seq` | INTEGER | PRIMARY KEY AUTOINCREMENT | Monotonic; gaps are detectable |
| `occurred_at` | TEXT | NOT NULL | |
| `actor` | TEXT(64) | NOT NULL | `role:subject` |
| `action` | TEXT(48) | NOT NULL | `MESSAGE_DECIDED`, `TRUST_TRANSITION`, `POLICY_CHANGED`, `MODEL_INGESTED`, `BUNDLE_EXPORTED` |
| `subject` | TEXT(128) | NOT NULL | Target entity id |
| `payload_hash` | TEXT(64) | NOT NULL | Hash of the audited payload/decision |
| `prev_entry_hash` | TEXT(64) | NOT NULL | Genesis = 64 zero chars |
| `entry_hash` | TEXT(64) | NOT NULL | `sha256(seq || occurred_at || actor || action || subject || payload_hash || prev_entry_hash)` |
| `signature` | TEXT(128) | NULL | Optional Ed25519 over `entry_hash` |

Append-only enforcement: `BEFORE UPDATE` and `BEFORE DELETE` triggers `RAISE(ABORT, 'audit_chain is append-only')`.
Indexes: `UNIQUE(entry_hash)`, `INDEX(occurred_at)`, `INDEX(action, subject)`.

---

## 4. API & SERVER CONTRACTS

Base path `/api/v1`. All responses JSON. All request bodies are Pydantic v2 models with `extra="forbid"`.
Error envelope: `{"error": {"code": string, "message": string, "request_id": string}}`.
Role column = minimum role required (see `SPEC.md` section 2). No endpoint is publicly reachable off-host.

| Method | Endpoint | Auth / Role | Input Schema (api/schemas) | Success Response | Error Codes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GET | `/health` | auditor | - | `200 {status, version, db, models_loaded}` | `503` |
| GET | `/config` | auditor | - | `200 {settings (redacted), limits, budgets}` | `500` |
| GET | `/models` | auditor | `PaginationQuery` | `200 {data[], meta}` | `422` |
| POST | `/models/ingest` | operator | `ModelIngestRequest{path, name?}` | `201 {model}` | `400,409,413,422` |
| GET | `/models/{model_id}` | auditor | `IdParam` | `200 {model}` | `404,422` |
| GET | `/models/{model_id}/fingerprint` | auditor | `IdParam` | `200 {weights_digest,config_digest,param_count,...}` | `404` |
| DELETE | `/models/{model_id}` | operator | `IdParam` | `204` | `403,404,409` |
| GET | `/compatibility` | auditor | `CompatibilityQuery{src,dst}` | `200 {verdict,reasons[],dimensions{}}` | `404,422` |
| POST | `/latent/capture` | researcher | `CaptureRequest{model_id,bytes_b64,layer,positions}` | `201 {representation}` | `404,413,422,500` |
| GET | `/latent/{representation_id}` | auditor | `IdParam` | `200 {representation, stats, preview[]}` | `404` |
| POST | `/latent/project` | researcher | `ProjectRequest{representation_id,adapter_id}` | `200 {projected_shape, stats, artifact_hash}` | `404,409,422` |
| GET | `/adapters` | auditor | `AdapterQuery` | `200 {data[]}` | `422` |
| POST | `/adapters/fit` | researcher | `AdapterFitRequest{src,dst,type,seed,split}` | `201 {adapter, r2, baseline_delta}` | `409,422` |
| POST | `/adapters/{id}/activate` | operator | `IdParam` | `200 {adapter}` | `403,404,409` |
| POST | `/protocol/messages` | operator | `EnvelopeSubmit{envelope,signature}` | `202 {message_id,decision,reason}` | `403,409,413,422` |
| GET | `/protocol/messages` | auditor | `MessageQuery{status,sender,limit}` | `200 {data[],meta}` | `422` |
| GET | `/protocol/messages/{message_id}` | auditor | `MessageIdParam` | `200 {message, events[]}` | `404` |
| POST | `/decoding/decode` | researcher | `DecodeRequest{representation_id,top_k}` | `200 {candidates[], calibration}` | `404,422` |
| GET | `/defense/events` | auditor | `EventQuery{severity,category,since}` | `200 {data[], meta}` | `422` |
| GET | `/defense/trust` | auditor | `TrustQuery` | `200 {data[]}` | `422` |
| PATCH | `/defense/trust/{subject_id}` | operator | `TrustUpdate{score?,status?,reason}` | `200 {trust}` | `403,404,409` |
| GET | `/defense/policies` | auditor | - | `200 {data[]}` | `-` |
| POST | `/defense/policies/evaluate` | operator | `PolicyDryRun{request}` | `200 {decision, matched_rule, explanation}` | `422` |
| POST | `/defense/policies` | operator | `PolicyCreate{name,priority,effect,match}` | `201 {policy}` | `409,422` |
| PATCH | `/defense/policies/{id}` | operator | `PolicyUpdate{enabled?,priority?}` | `200 {policy}` | `403,404,409` |
| POST | `/forensics/export` | operator | `ExportRequest{since,until,scope}` | `202 {bundle_id, manifest_hash}` | `422,507` |
| GET | `/forensics/bundles/{bundle_id}` | auditor | `IdParam` | `200 {bundle meta, artifacts[]}` | `404` |
| POST | `/forensics/verify` | auditor | `VerifyBundle{path}` | `200 {valid, first_invalid_seq?}` | `404,422` |
| POST | `/benchmarks/run` | researcher | `BenchmarkRequest{experiment,models,seeds}` | `202 {run_id}` | `409,422` |
| GET | `/benchmarks/results` | auditor | `ResultQuery{run_id,metric}` | `200 {metrics[], ci[], n}` | `404,422` |
| POST | `/experiments` | researcher | `ExperimentCreate{slug,stage,hypotheses,design}` | `201 {experiment}` | `409,422` |
| POST | `/experiments/{id}/runs` | researcher | `RunStart{seed}` | `202 {run_id,manifest_hash}` | `404,409,422` |
| GET | `/experiments/{id}` | auditor | `IdParam` | `200 {experiment, runs[]}` | `404` |
| GET | `/reports/{run_id}` | auditor | `IdParam` | `200 {report_md, metrics, figures[]}` | `404` |
| GET | `/reports/{run_id}/manifest` | auditor | `IdParam` | `200 {manifest}` | `404` |

**Cross-cutting contract rules**
- Pagination: `limit` default 50, max 500; `meta {total, limit, offset}`; ordering is explicit per endpoint.
- Long-running work (`benchmarks/run`, `experiments/runs`, `forensics/export`, `adapters/fit`) returns `202`
  with an id and is observed via the corresponding `GET`; no blocking request exceeds 5 s.
- Rate limits: 120 req/min global; 20/min `POST /protocol/messages`; 5/min on fit/run/export. `429` carries
  `Retry-After` in whole seconds.
- Every mutating endpoint writes exactly one `audit_chain` entry before responding.

---

## 5. UI DESIGN SYSTEM (`@ui-artisan` CONTRACT)

- **Aesthetic Personality:** Instrument panel for a laboratory. Precision over decoration, density with
  breathing room, one signal color for live data, everything on the page earns its pixels. The console
  resembles telemetry software, not a SaaS marketing dashboard.
- **Color Tokens (`dashboard/styles/tokens.css`):**
  - `--bg-canvas: #0A0E12` | `--bg-surface: #11161C` | `--bg-elevated: #161D25`
  - `--border-subtle: #22303C` | `--border-strong: #2E3F4E`
  - `--text-primary: #E6EDF3` | `--text-secondary: #B6C2CF` | `--text-muted: #8B9BAD`
  - `--accent-primary: #22D3EE` | `--accent-foreground: #06202A`
  - `--status-success: #34D399` | `--status-warning: #F59E0B` | `--status-danger: #F43F5E`
  - Semantic aliases: `--decision-allow: var(--status-success)`, `--decision-deny: var(--status-danger)`,
    `--decision-review: var(--status-warning)`
- **Typography & Rhythm:**
  - Font Sans: `system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`
  - Font Mono: `"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace` (fallback-first: no webfont
    download is permitted, so the stack must look correct with system fonts only)
  - Type scale: 12/13/14/16/20/24/32 px, line-heights 1.4 body, 1.2 headings; numerals use
    `font-variant-numeric: tabular-nums` in every table and metric.
  - Strict 4 px spatial scale: `--space-1:4` `--space-2:8` `--space-3:12` `--space-4:16` `--space-6:24`
    `--space-8:32` `--space-12:48` `--space-16:64`.
  - Radii: `--radius-sm: 6px`, `--radius-md: 10px`, `--radius-lg: 14px`. Depth is conveyed by 1 px borders
    plus a single subtle shadow (`0 1px 0 0 rgba(255,255,255,0.03)`), never by large blurs.
- **Mandatory Component Standards:**
  - Every async table renders `<TableSkeleton rows=N cols=K>` matching real column widths, then
    `<EmptyState>` (why + CTA) or `<ErrorBanner code onRetry>` on failure.
  - Every metric shows its `n` and CI; a number without uncertainty is a design defect in this product.
  - Decision chips are textual (`ALLOW` / `DENY` / `REVIEW`) plus icon and color - never color alone
    (color-blind safety).
  - Forms validate inline per field, disable submit while pending with `aria-busy="true"`, and never clear
    user input on error.
- **Component inventory (hand-written, no framework):** `skeleton`, `empty`, `error-banner`, `table`,
  `badge`, `decision-chip`, `stat-tile`, `latency-graph`, `latent-scatter` (Canvas 2D), `reliability-plot`
  (SVG), `audit-timeline`, `policy-editor`, `json-viewer`, `toast`.
- **Charts without libraries:** `charts.js` exposes `lineSeries(svg, points, opts)`,
  `scatterCanvas(canvas, points, opts)`, `barSeries(svg, bars, opts)`. Axis ticks are computed with a
  "nice numbers" algorithm implemented in-module; no external chart code is vendored.

### 5.1 Buildless dashboard architecture

```text
assets/                          # brand + media (SVG/PNG/PDF/MP4), no runtime dependency
├── brand/                       # hero, concept-map, defense-flow, epistemic-ladder, audio-waveform
└── media/                       # report/briefing artifacts produced by scripts/build_media_assets.py

datasets/                        # dataset manifests + generated probes (never third-party corpora)
documentation/                   # long-form human docs derived from .factory/ (never a substitute)
models/                          # registry manifests/notes only; weights stay read-only and external

src/john_connor/dashboard_static/
├── index.html          # single shell, <script type="module" src="/app.js">, no CDN, no inline handlers
├── app.js              # boot: fetch /config, register routes, mount layout
├── router.js           # hash routing (#/models, #/latent, #/protocol, #/defense, #/experiments)
├── api.js              # fetch wrapper: JSON, request_id capture, error envelope -> typed errors
├── charts.js           # SVG + Canvas primitives
├── components/*.js     # web components (customElements.define), each with loading/empty/error
└── styles/*.css        # tokens -> base -> layout -> components (cascade order is contractual)
```

- **Served by FastAPI** via `StaticFiles` mounted at `/`, with `index.html` at `/`. No separate dev server,
  no build step, no `node_modules`. A changed file is a changed deployment.
- **ES2022 modules only** (`import`/`export` natively), `customElements`, `fetch`, `AbortController`.
  No JSX, no TypeScript, no transpile. Browser support target: any engine shipped after 2022.
- **State:** a 40-line observable store in `app.js`; no framework. Unidirectional: action -> service call ->
  store write -> render.
- **Resilience:** every fetch goes through `api.js` which enforces a 15 s timeout, surfaces `error.code`,
  and retries only idempotent GETs (max 2, exponential 300/900 ms) - never a POST.
- **No external requests at runtime** (no fonts, no icons from CDN, no analytics). Icons are inline SVG
  paths defined in `components/badge.js`. This is verified by the dashboard smoke test.
- **Accessibility:** semantic landmarks, `aria-live="polite"` for async regions, focus traps in dialogs,
  `prefers-reduced-motion` honored, `:focus-visible` ring `2px solid var(--accent-primary)` at `2px` offset.

---

## 6. SECURITY & INFRASTRUCTURE HARDENING

- **Authentication & Sessions:** none, by design - this is a local single-user instrument. The security
  boundary is the loopback interface plus the OS file permissions on `data/`. The server binds `127.0.0.1`;
  any other bind requires `JC_ALLOW_NON_LOOPBACK=1` and emits a `HIGH` startup warning event. There is no
  cookie, token, or session to steal.
- **Authorization (capability, deny-by-default):** role resolution is server-side; an unknown or absent role
  header resolves to `auditor` (read-only). Mutating routes declare `requires_role` and are rejected before
  the domain layer is entered. The `auditor` role can never write - the evidence reviewer cannot alter
  evidence.
- **HTTP Security Headers (middleware, all responses):**
  `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:;
  connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'`,
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`,
  `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`,
  `Cache-Control: no-store` on API responses.
- **CORS:** disabled by default. No wildcard is ever emitted; a same-origin dashboard needs no CORS.
- **Input hardening:** body cap 8 MiB enforced pre-parse; Pydantic `extra="forbid"`; explicit numeric
  bounds; base64 payloads decoded into a bounded buffer; tensor headers validated (rank, dtype, element
  count, cumulative bytes) before allocation.
- **Deserialization:** safetensors only, parsed with `safetensors.safe_open`/`load_file` under declared
  shapes. `torch.load`, `pickle.loads`, `marshal`, `eval`, `exec` are banned repo-wide and enforced by a
  static test in `tests/security/test_pickle_ban.py`.
- **Error Handling & Logging:** one exception handler maps `JCError` subclasses to HTTP codes and returns
  `{error:{code,message,request_id}}`. Internal detail (paths, versions, SQL, stack) is logged locally with
  `request_id` and never returned.
- **Secrets:** Ed25519 private keys live in `$JC_DATA_DIR/keys/` (`$HOME/.local/share/john-connor/keys` by
  default) - **off the exFAT volume**, because exFAT cannot express `0600`. On the POSIX data root the
  directory is `0700` and each key is `0600`; startup refuses to run with a key file that is group/world
  readable. Keys are git-ignored, never logged, and never returned by any endpoint. `.env` is git-ignored;
  `.env.example` holds placeholders only. Where the data root is relocated onto a non-POSIX filesystem, the
  application must fail closed rather than pretend the mode applies.
- **Filesystem:** artifact paths are relative, resolved against the store root, canonicalized with
  `realpath`, and rejected if the resolved path escapes the root. Symlink escalation is additionally tested on
  a POSIX temp directory (the exFAT project volume cannot represent symlinks, so the test is skipped there with
  an explicit marker, never silently removed). Model source paths are opened read-only.
- **Audit:** every decision, trust transition, policy change and export appends to `audit_chain`; the chain
  is append-only by trigger and independently verifiable from an exported bundle.

### 6.1 Resource limits (enforced in code and mirrored in `/config`)

| Limit | Value | Rationale |
| :--- | :--- | :--- |
| Request body | 8 MiB | Prevents memory blowups on an 8-thread CPU box |
| Envelope | 256 KiB | Metadata-only transport; payload is a reference |
| Payload tensor elements | 2,000,000 | Bounds worst-case float32 allocation to 8 MiB |
| Tensor rank | 4 | Real representations need <= 4 dims |
| Per-file model artifact | 512 MiB | Current subjects are ~10 MiB; cap leaves headroom, blocks abuse |
| Torch threads | 4 | Matches physical cores; avoids thrash on 8 threads |
| Peak RSS target | <= 3.0 GiB | Leaves room for the 15 GiB host and other work |
| Active experiment runs | 1 | Single-writer reproducibility |

---

## 7. ARCHITECTURAL DECISION RECORDS (ADR) & CIRCUIT BREAKER LOG

> `@architect` registra aquí cualquier cambio estructural motivado por un bloqueo de 3 fallos consecutivos
> en `TASKS.md`. The eleven-ADR set below is the locked v1 baseline; ADR-007 and ADR-008 live in
> `.factory/DECISION_LOG.md` and are referenced here for completeness.

- **ADR-001: CPU-only execution profile.**
  *Context:* the host has no CUDA device (Intel UHD 620 only), 4 physical cores, 15 GiB RAM. A GPU path
  cannot be tested, so it cannot be claimed. *Decision:* ship a single `cpu` profile; `torch.set_num_threads(4)`;
  all budgets measured on this host; no CUDA branches, no mixed precision, no device-selection API.
  *Consequences:* performance is bounded and honest; Stage-1 must use micro-models; a future GPU profile is a
  new ADR, not a config flag.

- **ADR-002: Python 3.12.16 + uv offline resolution.**
  *Context:* system Python is 3.14.10; wheels for torch 2.15.0 are verified for 3.12; the uv cache holds
  ~11 GiB of exactly the packages we need. *Decision:* pin `requires-python = ">=3.12,<3.13"`, install only
  with `bash scripts/bootstrap.sh`, which creates the venv at `$JC_VENV` (off the exFAT volume) and syncs from
  hash-pinned `requirements.lock` / `requirements-dev.lock` with `uv pip sync --offline --link-mode copy`.
  *Consequences:* builds are reproducible and network-free; a missing package is a hard failure, never a
  silent download; upgrading Python requires a verified offline cache for the new ABI.
  *Amendment (2026-12-11, verified by `ENVIRONMENT_AUDIT.md §1`):* `uv lock` cannot complete universal
  resolution offline - the cache holds extracted metadata for `sqlalchemy==2.1.8` but not the original wheel.
  `uv pip compile --offline --generate-hashes` succeeds, so the hash-pinned lockfiles, not `uv.lock`, are the
  reproducibility anchor; and `uv run` cannot be used by scripts. `scripts/py` and `scripts/jc` are the
  canonical entrypoints. This also removes an entire failure mode: `--link-mode copy` is mandatory because
  the exFAT volume cannot host hardlinks.

- **ADR-003: Native NumPy/SciPy math, no ML convenience libraries.**
  *Context:* scikit-learn, umap-learn, matplotlib and plotly are absent offline. *Decision:* implement PCA,
  CKA, SVCCA, CCA, Procrustes, k-means, bootstrap and permutation tests in `representations/` with explicit
  formulas and property tests; render figures as SVG/Canvas. *Consequences:* every statistic is auditable and
  testable against analytic references; more code to own; no opaque estimator defaults to hide behind. This
  directly supports the scientific-integrity rule that a metric must be explicable.

- **ADR-004: Buildless ES2022 dashboard served by FastAPI.**
  *Context:* Node 22 exists but no npm/pnpm/yarn/bun; a bundler-based frontend is impossible without
  network access. *Decision:* hand-written ES modules + CSS, `customElements` for components, hash routing,
  served by `StaticFiles`. *Consequences:* zero build step, zero supply chain, trivially auditable output;
  we forgo framework ergonomics and must be disciplined about component reuse; CSP can be strict
  (`script-src 'self'`, no inline handlers, no `unsafe-eval`).

- **ADR-005: SQLite with WAL, single writer, append-only audit.**
  *Context:* a single local researcher, one process, no concurrent multi-user load; evidence must be
  tamper-evident. *Decision:* SQLite in WAL mode, one writer, SQLAlchemy sessions per request, forward-only
  transactional migrations, and `audit_chain` protected by `BEFORE UPDATE`/`BEFORE DELETE` triggers with a
  hash chain. *Consequences:* no operational database to run; write throughput is irrelevant at this scale;
  tampering is detectable rather than preventable (an attacker with root can rewrite everything - documented
  as a residual risk), and exports allow offline verification.
  *Amendment (2026-12-11, verified):* the database MUST live on a POSIX filesystem (`$JC_DATA_DIR`, default
  `$HOME/.local/share/john-connor/jc.db`). SQLite WAL depends on shared-memory locking that exFAT does not
  provide reliably, and exFAT has no file modes. Immutable content-addressed blobs may stay on the 387 GiB
  exFAT volume; the mutable, transactional, evidence-bearing state may not.

- **ADR-006: Ed25519 + SHA-256 + canonical JSON as the integrity profile.**
  *Context:* messages must be attributable, tamper-evident and replay-resistant without a PKI or network.
  *Decision:* SHA-256 content addressing for all artifacts; RFC 8785-style canonical JSON (sorted keys,
  UTF-8, no floats in identity-bearing fields) as the signed byte string; Ed25519 per local subject with
  keys in `$JC_DATA_DIR/keys/` on the POSIX data root (`0700` dir / `0600` files - exFAT cannot express
  modes, so keys must never live on the project volume); 128-bit `os.urandom` nonces with a uniqueness
  constraint plus a `+/- 300 s` freshness window. *Consequences:* verification is offline, deterministic and
  cheap; float statistics must be quantized before signing (a deliberate constraint that removes a whole class
  of canonicalization bugs); key rotation is manual and audited; relocating the data root onto a non-POSIX
  filesystem must fail closed rather than silently drop the mode control.

**Circuit Breaker log**

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| - | - | - | - |
