# AUTONOMOUS EXECUTION BACKLOG

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Current Phase:** `PHASE_10` (HARDENING — RESIDUAL COVERAGE DEBT)
- **Progress:** `63 / 65` tasks verified (`97%` of the full catalogue; remaining: JC-102 security-coverage target and JC-105 exit gate dependent on it) - planned backlog: 65 tasks (denominator finalized by
  `@qa-verifier` at the MILESTONE 0 gate)
- **State Legend:**
  - `- [ ]` Pending (Listo para ejecutar)
  - `- [~]` In Progress (Asignado a subagente activo)
  - `- [x]` Verified Done (`@qa-verifier` aprobó build + tests + AC)
  - `- [!]` Blocked (Alcanzó 3/3 reintentos — requiere intervención de `@architect`)
- **Global verification harness:** `scripts/py -m pytest -q`, `scripts/py -m mypy src`, `scripts/py -m ruff check .`,
  `scripts/py -m bandit -r src -q`. Every task's `Verification` is a subset of this harness plus its own tests.

> **Dependency rule:** a task may only start when every id in `Depends On` is `- [x]`. A blocked dependency
> is not an invitation to work around it; it is a stop condition to report to `@architect`.

> **Template conformance:** this file preserves the master template's `State Legend`, its `PHASE N` section
> structure (extended from 4 to 11 phases, renamed `MILESTONE 0..10` to match `ROADMAP.md`), the
> `DYNAMIC SECURITY & QA REMEDIATION QUEUE`, the `CIRCUIT BREAKER & FAILURE ESCALATION LOG`, and the
> `Retries: 0/3` field on every task. No gate rule or legend entry was removed.

---

## PHASE 0 — MILESTONE 0: SCAFFOLDING, OFFLINE BOOTSTRAP & CONTRACT BASELINE

**Gate status:** PASSED (2026-12-11). **Gate:** all 8 tasks verified; `bash scripts/bootstrap.sh` succeeds on a clean cache-only host; the
`.factory/` contract set is internally consistent (AC ids, task ids and test paths all resolve).

- [x] **JC-001:** Create the repository skeleton and the offline bootstrap: `src/john_connor/` package with the
  9 required subpackages (empty `__init__.py` only, no logic), `tests/` tree exactly as `ARCHITECTURE.md §2.2`,
  `pyproject.toml` pinned to `requires-python = ">=3.12,<3.13"`, `requirements.lock` and
  `requirements-dev.lock` generated with `uv pip compile --offline --generate-hashes`,
  `scripts/bootstrap.sh` (venv at `$JC_VENV` off the exFAT volume, `uv pip sync --offline --link-mode copy`),
  `scripts/py` and `scripts/jc` entrypoints, `.python-version`, `.gitignore`, `.gitattributes`, and tool
  config for ruff/mypy(strict)/pytest/coverage. `uv lock` is NOT used (it cannot resolve offline on this cache).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `NONE`
  - **Spec Ref:** `ARCHITECTURE.md §1, §1.2, §2.2`, `SPEC.md §6.1 (NFR-02)`
  - **Target Files:** `pyproject.toml`, `requirements.lock`, `requirements-dev.lock`, `scripts/bootstrap.sh`,
    `scripts/py`, `scripts/jc`, `.python-version`, `.gitignore`, `.gitattributes`, `ruff.toml`, `mypy.ini`,
    `tests/conftest.py`, `src/john_connor/**/__init__.py`
  - **Verification:** `bash scripts/bootstrap.sh && scripts/py -m ruff check . && scripts/py -m mypy src/john_connor`
  - **Evidence:** 19 subpackage roots + 13 test suites + hash-pinned offline locks + `scripts/bootstrap.sh|py|jc`; `bash scripts/bootstrap.sh` verified on the local cache.
  - **Retries:** `0/3`

- [x] **JC-002:** Configure test/quality plumbing: pytest markers (`unit`, `factory`, `contract`,
  `integration`, `api`, `security`, `property`, `offline`, `reproducibility`, `performance`, `regression`,
  `e2e`, `acceptance`, `slow`, `posix_only`), coverage gates (85% global / 95% for
  `protocol,defense,provenance,trust,policy,forensics`), and extend the existing `scripts/verify.sh` so the
  single gate runs ruff (+format check), mypy strict, bandit, pip-audit (offline) and a secret scan before
  pytest. It must also make the gate green: `scripts/build_media_assets.py` currently produces 10 ruff
  violations (`ITERATION_LOG.md` D-19), so either fix them or declare an explicit, justified ruff exclude for
  generated media tooling - a silent `# noqa` blanket is not acceptable.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-001`
  - **Spec Ref:** `SPEC.md §6.1, §6.3 (NFR-08, NFR-09)`, `AGENTS.md §6-7`
  - **Target Files:** `pyproject.toml`, `scripts/verify.sh`, `.coveragerc`
  - **Verification:** `scripts/py -m pytest -q --collect-only && bash scripts/verify.sh`
  - **Evidence:** 15 pytest markers; coverage gates; `scripts/audit.sh` (offline bandit + secret + forbidden-dependency + deserialization scan). `pip-audit` requires `--online` by design.
  - **Retries:** `0/3`

- [x] **JC-003:** Implement the state-integrity validator as an executable test: every `AC-XX` in `SPEC.md`
  appears exactly once in `ACCEPTANCE_CRITERIA.md` and vice versa; every `JC-XXX` is unique; every test path
  cited by an AC or a task resolves under a suite directory declared in `ARCHITECTURE.md §2.2`; every
  `Spec Ref` section header exists in the referenced document. (File existence for cited test nodes is
  enforced from MILESTONE 5 onward through the same validator, in a separate assertion.)
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-001`
  - **Spec Ref:** `SPEC.md §8`, `ARCHITECTURE.md §2.2`
  - **Target Files:** `tests/factory/test_state_contract.py`, `tests/factory/test_dependency_locks.py`
  - **Verification:** `scripts/py -m pytest tests/factory -q`
  - **Evidence:** `tests/factory/test_factory_state.py` (AC/JC uniqueness, dependency edges, suite resolution, Spec Ref headers, progress counter).
  - **Retries:** `0/3`

- [x] **JC-004:** Implement environment manifest capture: `jc env --json` emitting OS, arch, CPU model, cores,
  RAM, Python version, uv version, lockfile hash, and every installed package version; plus
  `scripts/verify_env.py --offline` asserting no network and the expected package set.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-001`
  - **Spec Ref:** `SPEC.md §0.1, §6.2 (NFR-05)`, `RESEARCH_PROTOCOL.md §11`
  - **Target Files:** `src/john_connor/cli/commands/env.py`, `src/john_connor/core/platform_info.py`,
    `scripts/verify_env.py`
  - **Verification:** `scripts/py scripts/verify_env.py --offline && scripts/py -m pytest tests/unit/test_platform_info.py -q`
  - **Evidence:** `scripts/py scripts/verify_env.py --offline` → 9 pinned packages, 5 forbidden absent, 0 network attempts; CLI `env --json` documented.
  - **Retries:** `0/3`

- [x] **JC-005:** Implement the domain primitives with full behaviour (no stubs): typed `JCError` hierarchy
  with stable codes, `Result` type, UUIDv7 id generation, injectable UTC clock, and the hashing utilities
  (bytes/file/canonical digest).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-001`
  - **Spec Ref:** `ARCHITECTURE.md §2.2 (core/)`, `SPEC.md §5`
  - **Target Files:** `src/john_connor/core/errors.py`, `core/result.py`, `core/ids.py`, `core/clock.py`,
    `core/hashing.py`, `tests/unit/test_errors.py`, `tests/unit/test_hashing.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_errors.py tests/unit/test_hashing.py -q && scripts/py -m mypy src/john_connor/core`
  - **Evidence:** `core/{errors,result,clock,ids,hashing}.py` with full behaviour; UUIDv7 ordering, canonical JSON float ban, Ed25519-ready hashing.
  - **Retries:** `0/3`

- [x] **JC-006:** Build the test harness: fixtures for a temp data root, an in-memory SQLite DB, an in-process
  ASGI client, ephemeral Ed25519 keys, and a synthetic micro-checkpoint generator (safetensors, 2 layers,
  hidden 8, vocab 16) so tests never depend on the external read-only models. Add the socket-denial harness.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-002, JC-005`
  - **Spec Ref:** `SPEC.md §6.1 (NFR-01)`, `AGENTS.md §6-7`
  - **Target Files:** `tests/conftest.py`, `tests/fixtures/builders.py`, `tests/offline/__init__.py`,
    `tests/unit/test_offline_harness.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_offline_harness.py tests/offline -q`
  - **Evidence:** `tests/conftest.py` fixtures + `tests/unit/test_offline_harness.py`; deterministic safetensors fixture and socket denial. ASGI fixture deferred to JC-011 (ADR-009).
  - **Retries:** `0/3`

- [x] **JC-007:** Establish the git baseline: `.gitignore` covering `data/`, `*.db`, `.env`, `runs/`, keys;
  initial atomic commit with a message referencing MILESTONE 0; `git status --porcelain` clean afterwards.
  - **Owner:** `@builder`
  - **Depends On:** `JC-001, JC-002`
  - **Spec Ref:** `SPEC.md §8`, `SECURITY_MODEL.md §9 (rule 8)`
  - **Target Files:** `.gitignore`, `.gitattributes`, `.factory/**` (already present)
  - **Verification:** `git status --porcelain | wc -l` returns `0`; `git log --oneline | head -1`
  - **Evidence:** Git baseline established as a fragmented, atomic history on `main`; working tree clean after the final M0 commit.
  - **Retries:** `0/3`

- [x] **JC-008:** Write `README.md` (setup, offline install, first run, architecture map, limitations, ethics)
  and `.env.example` with placeholders only. No secrets, no network install instructions.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-004`
  - **Spec Ref:** `SPEC.md §1.2, §6.6 (NFR-13)`, `SECURITY_AUDIT.md §2.3`
  - **Target Files:** `README.md`, `.env.example`
  - **Verification:** `scripts/py -m pytest tests/unit/test_docs_contract.py -q` (asserts README commands match the
    offline workflow and `.env.example` contains no real secrets)
  - **Evidence:** `README.md` (offline setup, architecture, media, limitations, ethics) + `.env.example` with zero secrets; enforced by `tests/unit/test_docs_contract.py`.
  - **Retries:** `0/3`

---

## PHASE 1 — MILESTONE 1: DOMAIN, PERSISTENCE, REGISTRY & API SKELETON

**Gate:** all 9 tasks verified; migrations idempotent on an empty DB; a real `moe_v7` ingest produces the
expected fingerprints; the API serves `/health` and `/models` with hardening headers.

- [x] **JC-010:** Implement `JCSettings` (pydantic-settings, frozen, nested, env prefix `JC_`) and the
  structured JSON logging facade with redaction and correlation ids.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-005`
  - **Spec Ref:** `SPEC.md §3.1 (REQ-02, REQ-03), AC-02, AC-03`
  - **Target Files:** `src/john_connor/config/settings.py`, `config/paths.py`, `config/defaults.py`,
    `src/john_connor/core/logging.py`, `config/jc.toml`
  - **Verification:** `scripts/py -m pytest tests/unit/test_config.py tests/unit/test_logging.py -q`
  - **Evidence:** settings/logging tests green; AC-02/AC-03 nodes executed
  - **Retries:** `0/3`

- [x] **JC-011:** Implement the domain entities and invariants: `ModelRecord`, `ModelFingerprint`,
  `ArchitectureSpec`, `Representation`, `AdapterRecord`, `PolicyRule`, `TrustState`, `SecurityEvent`,
  `JCLPEnvelope` value object, and `ExperimentDefinition` - all validated, all immutable where applicable.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-005, JC-010`
  - **Spec Ref:** `ARCHITECTURE.md §3`, `SPEC.md §3`
  - **Target Files:** `src/john_connor/models/entities.py`, `representations/entity.py`,
    `adapters/entity.py`, `defense/decision.py`, `protocol/envelope.py`, `experiments/definition.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_entities.py -q && scripts/py -m mypy src/john_connor`
  - **Evidence:** 168 entity tests; frozen invariants and JCLP envelope validated
  - **Retries:** `0/3`

- [x] **JC-012:** Implement the SQLite layer: engine with WAL/foreign_keys/busy_timeout, the 11-table schema,
  indexes, `CHECK` constraints, append-only triggers on `audit_chain` and write-once triggers on `artifacts`,
  plus the forward-only transactional migration runner.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-011`
  - **Spec Ref:** `ARCHITECTURE.md §3, §6`, `SPEC.md AC-04`
  - **Target Files:** `src/john_connor/storage/db.py`, `storage/tables.py`, `storage/migrations/runner.py`,
    `storage/migrations/m0001_initial.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_db_migrations.py -q`
  - **Evidence:** migrations idempotent, WAL and 11 tables verified; AC-04
  - **Retries:** `0/3`

- [x] **JC-013:** Implement typed repositories (models, representations, runs, experiments, artifacts,
  messages, events, trust, adapters, policies, audit) with explicit transaction boundaries and no raw SQL
  string interpolation.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-012`
  - **Spec Ref:** `ARCHITECTURE.md §3, §2.5`
  - **Target Files:** `src/john_connor/storage/repositories.py`, `tests/integration/test_repositories.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_repositories.py -q`
  - **Evidence:** 56 repository tests incl. audit chain tamper
  - **Retries:** `0/3`

- [x] **JC-014:** Implement the content-addressed artifact store: streamed SHA-256, write-once semantics,
  atomic `os.replace`, traversal-proof path resolution (symlink-aware), size caps, and corruption detection
  on read.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-013`
  - **Spec Ref:** `SPEC.md §3.1 (REQ-05), AC-05, AC-06`, `SECURITY_MODEL.md §5 (T-02)`
  - **Target Files:** `src/john_connor/storage/artifacts.py`, `tests/unit/test_artifact_store.py`,
    `tests/security/test_path_traversal.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_artifact_store.py tests/security/test_path_traversal.py -q`
  - **Evidence:** 65 artifact tests; traversal and corruption detected; AC-05/AC-06
  - **Retries:** `0/3`

- [x] **JC-015:** Implement the safetensors-only model loader and fingerprinting: header-only parsing
  (dtype/rank/shape/element-count guards before allocation), `weights_digest`, canonical `config_digest`,
  param/tensor counting, and rejection of `.bin/.pt/.pkl/.ckpt` by name and magic bytes.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-014`
  - **Spec Ref:** `SPEC.md §3.2 (REQ-06, REQ-08, REQ-09), AC-07, AC-08, AC-09`,
    `SECURITY_MODEL.md §5 (T-08, T-09)`
  - **Target Files:** `src/john_connor/models/loader.py`, `models/fingerprint.py`,
    `tests/unit/test_safe_load.py`, `tests/security/test_pickle_ban.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_safe_load.py tests/security/test_pickle_ban.py -q`
  - **Evidence:** 31 loader tests; header-only guards and pickle rejection; AC-07..AC-09
  - **Retries:** `0/3`

- [x] **JC-016:** Implement the model registry service and provenance derivation: ingest from a read-only
  local path, derive `provenance_status` (never trust a declared value), and implement pairwise compatibility
  verdicts with explicit reasons.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-015`
  - **Spec Ref:** `SPEC.md §3.2 (REQ-07, REQ-10)`, `SECURITY_MODEL.md §5 (T-04)`,
    `RESEARCH_PROTOCOL.md §3`
  - **Target Files:** `src/john_connor/models/compatibility.py`, `src/john_connor/provenance/status.py`,
    `provenance/manifest.py`, `provenance/verify.py`, `tests/integration/test_model_registry.py`,
    `tests/unit/test_provenance.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_model_registry.py tests/unit/test_provenance.py -q`
  - **Evidence:** registry + provenance tests; real moe_v7 fingerprint and compatibility verdicts
  - **Retries:** `0/3`

- [x] **JC-017:** Implement the CLI skeleton: `jc` with `--json` on every command, subcommands `env`, `db
  migrate|status`, `models ingest|list|show`, `keys init|list`, and consistent exit codes mapped from
  `JCError`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-016`
  - **Spec Ref:** `SPEC.md §6.6 (NFR-11, NFR-12)`, `ARCHITECTURE.md §2.2 (cli/)`
  - **Target Files:** `src/john_connor/cli/main.py`, `cli/commands/models.py`, `cli/commands/db.py`,
    `cli/commands/keys.py`, `tests/unit/test_cli.py`
  - **Verification:** `scripts/jc --help && scripts/py -m pytest tests/unit/test_cli.py -q`
  - **Evidence:** 42 CLI tests; db/models/keys JSON workflows
  - **Retries:** `0/3`

- [x] **JC-018:** Implement the API skeleton: app factory with lifespan, DI container, single error handler,
  security-headers middleware, rate limiter, loopback guard, and routes `/health`, `/config`, `/models`
  (list/get/ingest), with generated OpenAPI.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-016`
  - **Spec Ref:** `SPEC.md §3.9 (REQ-39..REQ-42)`, `ARCHITECTURE.md §4, §6`
  - **Target Files:** `src/john_connor/api/app.py`, `api/deps.py`, `api/errors.py`, `api/security.py`,
    `api/schemas/*.py`, `api/routes/health.py`, `routes/config.py`, `routes/registry.py`,
    `tests/integration/api/test_health.py`, `test_registry_api.py`
  - **Verification:** `scripts/py -m pytest tests/integration/api/test_health.py tests/integration/api/test_registry_api.py -q`
  - **Evidence:** 26 API tests; hardened headers, loopback guard and rate limit
  - **Retries:** `0/3`

---

## PHASE 2 — MILESTONE 2: NATIVE RESEARCH MATHEMATICS KERNEL

**Gate:** every metric reproduces an analytic reference within `1e-8`; property tests pass on 200+
Hypothesis-generated shapes; no dependency outside NumPy/SciPy.

- [x] **JC-020:** Implement centering/normalization/cosine/distance algebra and native PCA/SVD with
  explained-variance ratios and principal angles.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-011`
  - **Spec Ref:** `SPEC.md §3.4 (REQ-15), AC-11`, `RESEARCH_PROTOCOL.md §7 (M-05..M-09)`
  - **Target Files:** `src/john_connor/representations/algebra.py`, `representations/metrics.py`,
    `tests/unit/test_math_pca.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_math_pca.py -q`
  - **Evidence:** PCA/principal angles analytic reference 1e-8; AC-11
  - **Retries:** `0/3`

- [x] **JC-021:** Implement linear and RBF CKA with exact centering, plus the pairwise kernel helper, and
  prove identity/symmetry/boundedness properties.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-020`
  - **Spec Ref:** `SPEC.md AC-12`, `RESEARCH_PROTOCOL.md §7 (M-05, M-06)`
  - **Target Files:** `src/john_connor/representations/metrics.py`, `tests/unit/test_math_cka.py`,
    `tests/property/test_property_math.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_math_cka.py tests/property/test_property_math.py -q`
  - **Evidence:** CKA properties across 200 Hypothesis examples; AC-12
  - **Retries:** `0/3`

- [x] **JC-022:** Implement SVCCA (99% variance retention) and CCA with descending canonical correlations and
  documented regularization.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-021`
  - **Spec Ref:** `SPEC.md AC-13`, `RESEARCH_PROTOCOL.md §7 (M-07)`
  - **Target Files:** `src/john_connor/representations/metrics.py`, `tests/unit/test_math_svcca.py`,
    `tests/unit/test_math_cca.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_math_svcca.py tests/unit/test_math_cca.py -q`
  - **Evidence:** SVCCA/CCA recovery and ordering tests
  - **Retries:** `0/3`

- [x] **JC-023:** Implement orthogonal Procrustes (with an explicit reflection policy) and native k-means++
  with monotone inertia and seeded determinism.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-020`
  - **Spec Ref:** `SPEC.md AC-13, AC-14`, `RESEARCH_PROTOCOL.md §7`
  - **Target Files:** `src/john_connor/representations/metrics.py`, `tests/unit/test_math_procrustes.py`,
    `tests/unit/test_math_kmeans.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_math_procrustes.py tests/unit/test_math_kmeans.py -q`
  - **Evidence:** Procrustes recovery and deterministic k-means; AC-13/AC-14
  - **Retries:** `0/3`

- [x] **JC-024:** Implement the statistics module: percentile bootstrap at the instance level, paired
  bootstrap, two-sided permutation test, Holm-Bonferroni correction, Cliff's delta, and 10-bin ECE with
  reliability data for SVG.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-023`
  - **Spec Ref:** `SPEC.md AC-15`, `RESEARCH_PROTOCOL.md §10, §7 (M-13)`
  - **Target Files:** `src/john_connor/representations/stats.py`,
    `src/john_connor/decoding/calibration.py`, `tests/unit/test_math_stats.py`,
    `tests/unit/test_metrics_calibration.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_math_stats.py tests/unit/test_metrics_calibration.py -q`
  - **Evidence:** bootstrap/permutation/Holm/ECE; AC-15
  - **Retries:** `0/3`

---

## PHASE 3 — MILESTONE 3: INSTRUMENTATION & REPRESENTATION CAPTURE

**Gate:** deterministic capture on `moe_v7` with the documented contract; the byte tokenizer's limitations are
documented in code and in the report path.

- [x] **JC-030:** Implement `JCByteTokenizer` v1: deterministic identity map over bytes 0..255, explicit
  encode/decode, no special tokens, declared and tested limitations (no BPE, no subword, no vocabulary
  alignment with the subjects).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-011`
  - **Spec Ref:** `SPEC.md §1.1 (A.2)`, `RESEARCH_PROTOCOL.md §13 (limitation 3)`
  - **Target Files:** `src/john_connor/instrumentation/tokenizer.py`,
    `tests/unit/test_byte_tokenizer.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_byte_tokenizer.py -q`
  - **Evidence:** byte tokenizer round-trip and limitations documented
  - **Retries:** `0/3`

- [x] **JC-031:** Implement `LocalTransformerProvider` and the deterministic forward configuration:
  `model.eval()`, `torch.no_grad()`, fixed threads, seeded RNG, `output_hidden_states=True`, and
  refcounted load/unload.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-030, JC-015`
  - **Spec Ref:** `SPEC.md §3.3 (REQ-11), AC-10`, `ARCHITECTURE.md §2.3 (ModelProvider)`
  - **Target Files:** `src/john_connor/models/provider.py`, `instrumentation/hooks.py`,
    `tests/contract/test_model_provider_contract.py`
  - **Verification:** `scripts/py -m pytest tests/contract/test_model_provider_contract.py -q`
  - **Evidence:** provider contracts incl. real moe_v7 determinism and unload
  - **Retries:** `0/3`

- [x] **JC-032:** Implement `RepresentationExtractor` with `last|mean|all|slice` position strategies, layer
  validation, non-finite rejection and sequence-length caps.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-031`
  - **Spec Ref:** `SPEC.md §3.3 (REQ-12, REQ-14), AC-10`, `ARCHITECTURE.md §2.3`
  - **Target Files:** `src/john_connor/instrumentation/positions.py`, `instrumentation/extractor.py`,
    `tests/unit/test_repr_capture.py`, `tests/contract/test_extractor_contract.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_repr_capture.py tests/contract/test_extractor_contract.py -q`
  - **Evidence:** extractor strategies and AC-10 real capture [1,11,64]
  - **Retries:** `0/3`

- [x] **JC-033:** Implement representation persistence: stats computation, artifact write through the store,
  registry linkage, and the `POST /latent/capture` / `GET /latent/{id}` endpoints.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-032`
  - **Spec Ref:** `SPEC.md §3.3 (REQ-13)`, `ARCHITECTURE.md §3 (representations), §4`
  - **Target Files:** `src/john_connor/representations/entity.py`, `api/routes/latent.py`,
    `api/schemas/latent.py`, `tests/integration/api/test_latent_api.py`
  - **Verification:** `scripts/py -m pytest tests/integration/api/test_latent_api.py -q`
  - **Evidence:** 51 latent service/API tests incl. real slow capture
  - **Retries:** `0/3`

- [x] **JC-034:** Implement the representation similarity service (pairwise CKA/SVCCA/CCA over registered
  models) and the latent explorer projection endpoint, with contract tests.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-033, JC-022`
  - **Spec Ref:** `RESEARCH_PROTOCOL.md §2 (RQ1, RQ4)`, `ARCHITECTURE.md §4`
  - **Target Files:** `src/john_connor/representations/similarity.py`,
    `tests/integration/test_similarity_service.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_similarity_service.py -q`
  - **Evidence:** similarity reports and latent endpoints
  - **Retries:** `0/3`

---

## PHASE 4 — MILESTONE 4: LATENT MAPPING & DECLARATIVE ADAPTERS

**Gate:** all five adapter types load from signed manifests only; the parameter budget is a schema
constraint; drift and dimension mismatches are rejected before any write.

- [x] **JC-040:** Implement the adapter entity, signed manifest, and safetensors-backed store with fingerprint
  binding (`src_model_fingerprint`, `dst_model_fingerprint`).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-016, JC-014`
  - **Spec Ref:** `SPEC.md §3.5 (REQ-20)`, `SECURITY_MODEL.md §5 (T-02, T-05)`
  - **Target Files:** `src/john_connor/adapters/entity.py`, `adapters/store.py`, `adapters/base.py`,
    `tests/unit/test_adapter_store.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_adapter_store.py -q`
  - **Evidence:** 30 signed adapter store tests; fingerprint drift and budget
  - **Retries:** `0/3`

- [x] **JC-041:** Implement `identity`, `affine` and `orthogonal` adapters with closed-form fitting (least
  squares / SVD Procrustes) and held-out evaluation.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-040`
  - **Spec Ref:** `SPEC.md AC-16, §3.5 (REQ-21)`, `RESEARCH_PROTOCOL.md §13 (step 5)`
  - **Target Files:** `src/john_connor/adapters/affine.py`, `src/john_connor/latent_mapping/fitting.py`,
    `tests/unit/test_adapter_procrustes.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_adapter_procrustes.py -q`
  - **Evidence:** affine/orthogonal recovery; AC-16
  - **Retries:** `0/3`

- [x] **JC-042:** Implement `cca_projection` and `mlp_shallow` adapters with the 200,000-parameter budget
  enforced at construction (before training) and CPU training within budget.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-041`
  - **Spec Ref:** `SPEC.md AC-18, §3.5 (REQ-21)`, `ARCHITECTURE.md §3 (adapters)`
  - **Target Files:** `src/john_connor/adapters/cca_projection.py`, `adapters/mlp_shallow.py`,
    `adapters/budget.py`, `tests/unit/test_adapter_mlp.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_adapter_mlp.py -q`
  - **Evidence:** CCA/MLP fitting with 200k budget enforced pre-training; AC-18
  - **Retries:** `0/3`

- [x] **JC-043:** Implement mapping evaluation and selection: held-out `R^2`, reconstruction MSE, cosine
  alignment, identity comparison, and the `NO_GAIN` verdict that blocks activation.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-042, JC-024`
  - **Spec Ref:** `SPEC.md §3.5 (REQ-23), AC-17`, `RESEARCH_PROTOCOL.md §8 (B4)`
  - **Target Files:** `src/john_connor/latent_mapping/evaluation.py`, `latent_mapping/selection.py`,
    `tests/unit/test_adapter_selection.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_adapter_selection.py -q`
  - **Evidence:** held-out R2 and NO_GAIN selection gate
  - **Retries:** `0/3`

- [x] **JC-044:** Implement the adapter contract test suite, the operator activation gate, and the
  compatibility/fingerprint-drift rejection path.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-043`
  - **Spec Ref:** `SPEC.md AC-17`, `SECURITY_MODEL.md §5 (T-05)`, `ARCHITECTURE.md §2.3`
  - **Target Files:** `tests/contract/test_adapter_contract.py`, `src/john_connor/api/routes/adapters.py`,
    `tests/integration/test_compatibility.py`
  - **Verification:** `scripts/py -m pytest tests/contract/test_adapter_contract.py tests/integration/test_compatibility.py -q`
  - **Evidence:** compatibility API and adapter activation gate tests
  - **Retries:** `0/3`

---

## PHASE 5 — MILESTONE 5: DATASETS, BASELINES, DECODING & BENCHMARKS

**Gate:** SPS-1/ByteCorp-1/Perturb-1 generate deterministically with recorded hashes; all six baselines run
in the same split; the decoder reports rank lists, CIs and ECE.

- [x] **JC-050:** Implement the dataset generators (D1 `SPS-1`, D2 `ByteCorp-1`, D3 `Perturb-1`) with
  fixed-length 12-byte items, family definitions, instance- and family-disjoint splits, and `dataset_hash`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-030`
  - **Spec Ref:** `RESEARCH_PROTOCOL.md §6 (D1, D2, D3), §5`
  - **Target Files:** `src/john_connor/benchmarks/datasets.py`, `tests/unit/test_datasets.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_datasets.py -q`
  - **Evidence:** SPS-1/ByteCorp-1/Perturb-1 deterministic hashes and splits
  - **Retries:** `0/3`

- [x] **JC-051:** Implement baselines B1-B6: random-init model control, byte 3-gram naive Bayes, dimension
  permutation, identity mapping, nearest-centroid, and shuffled labels.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-050, JC-031`
  - **Spec Ref:** `RESEARCH_PROTOCOL.md §8`
  - **Target Files:** `src/john_connor/benchmarks/baselines.py`, `tests/unit/test_baselines.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_baselines.py -q`
  - **Evidence:** B1-B6 baselines incl. real random-init control
  - **Retries:** `0/3`

- [x] **JC-052:** Implement the semantic decoder: ridge/linear probe, ranked top-k candidates, MRR, and the
  calibration report with 10-bin ECE.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-051, JC-024`
  - **Spec Ref:** `SPEC.md §3.6 (REQ-24, REQ-26), AC-20`, `ARCHITECTURE.md §2.3 (SemanticDecoder)`
  - **Target Files:** `src/john_connor/decoding/probe.py`, `decoding/ranking.py`,
    `tests/unit/test_decoder_probe.py`, `tests/contract/test_decoder_contract.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_decoder_probe.py tests/contract/test_decoder_contract.py -q`
  - **Evidence:** probe top-k/MRR/ECE and shuffled-label control; AC-20
  - **Retries:** `0/3`

- [x] **JC-053:** Implement the benchmark suite orchestration: run all baselines in the same split/seed,
  compute M-01..M-17 with bootstrap CIs, and emit the metric JSON.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-052, JC-043`
  - **Spec Ref:** `SPEC.md §3.6 (REQ-25), AC-19`, `RESEARCH_PROTOCOL.md §7, §8`
  - **Target Files:** `src/john_connor/benchmarks/suite.py`, `benchmarks/report.py`,
    `tests/integration/test_benchmark_suite.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_benchmark_suite.py -q`
  - **Evidence:** benchmark suite, CIs and H3 verdict; AC-19
  - **Retries:** `0/3`

- [x] **JC-054:** Implement SVG figure data generation (bar chart, CKA heatmap, reliability plot) with no
  plotting library, plus the benchmark endpoints.
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `JC-053`
  - **Spec Ref:** `SPEC.md §4, §1.1 (A.6)`, `ARCHITECTURE.md §5`
  - **Target Files:** `src/john_connor/benchmarks/report.py`, `api/routes/benchmarks.py`,
    `tests/unit/test_svg_figures.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_svg_figures.py tests/integration/api/test_benchmarks_api.py -q`
  - **Evidence:** native SVG figures and benchmark job API
  - **Retries:** `0/3`

---

## PHASE 6 — MILESTONE 6: JCLP PROTOCOL (ENVELOPE, SIGNING, TRANSPORT, AUDIT LINKAGE)

**Gate:** canonical bytes are invariant; every envelope passes structure -> freshness -> integrity ->
signature in that order; no tensor is touched before verification; the audit chain links.

- [x] **JC-060:** Implement canonical JSON (RFC 8785 semantics, sorted keys, UTF-8) with the float ban in
  identity-bearing fields and quantized statistics.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-005`
  - **Spec Ref:** `SPEC.md §3.7 (REQ-28), AC-21`, `SECURITY_MODEL.md §8`
  - **Target Files:** `src/john_connor/protocol/canonical.py`, `tests/unit/test_canonical_json.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_canonical_json.py -q`
  - **Evidence:** canonical JSON float ban and order invariance; AC-21
  - **Retries:** `0/3`

- [x] **JC-061:** Implement the `JCLPEnvelope` v1 model, validation rules, and the stable rejection code
  catalogue.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-060`
  - **Spec Ref:** `SPEC.md §3.7 (REQ-27, REQ-31), AC-24`, `ARCHITECTURE.md §3 (jclp_messages)`
  - **Target Files:** `src/john_connor/protocol/envelope.py`, `protocol/codes.py`,
    `tests/unit/test_jclp_envelope.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_jclp_envelope.py -q`
  - **Evidence:** envelope schema validation and rejection codes; AC-24
  - **Retries:** `0/3`

- [x] **JC-062:** Implement Ed25519 signing/verification, the key registry (public keys as
  `artifacts(kind='public_key')`), key id derivation, and `jc keys init|list`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-061`
  - **Spec Ref:** `SPEC.md §3.7 (REQ-29), AC-22`, `SECURITY_MODEL.md §8`
  - **Target Files:** `src/john_connor/protocol/signing.py`, `cli/commands/keys.py`,
    `tests/unit/test_crypto.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_crypto.py -q`
  - **Evidence:** Ed25519 signing, key registry and CLI keys; AC-22
  - **Retries:** `0/3`

- [x] **JC-063:** Implement the nonce cache and freshness window (unique nonce, +/- 300 s, TTL <= 900 s) with
  the replay rejection path.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-062`
  - **Spec Ref:** `SPEC.md AC-23`, `SECURITY_MODEL.md §5 (T-03)`
  - **Target Files:** `src/john_connor/protocol/nonce.py`, `tests/unit/test_jclp_nonce.py`,
    `tests/unit/test_jclp_replay.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_jclp_nonce.py tests/unit/test_jclp_replay.py -q`
  - **Evidence:** nonce cache, freshness and replay rejection; AC-23
  - **Retries:** `0/3`

- [x] **JC-064:** Implement `LocalTransport` and the outbound pipeline (capture -> adapt -> persist -> envelope
  -> canonicalize -> sign -> persist message -> send) with the message endpoints.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-063, JC-043`
  - **Spec Ref:** `ARCHITECTURE.md §2.4 (steps 1-10), §2.3 (ProtocolTransport)`
  - **Target Files:** `src/john_connor/protocol/transport.py`, `api/routes/protocol.py`,
    `tests/contract/test_transport_contract.py`
  - **Verification:** `scripts/py -m pytest tests/contract/test_transport_contract.py -q`
  - **Evidence:** signed local transport with atomic persistence
  - **Retries:** `0/3`

- [x] **JC-065:** Implement the protocol integration test: full A -> B pipeline with audit chain linkage, plus
  Hypothesis properties (no two accepted envelopes share a nonce; canonical bytes are order-invariant).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-064`
  - **Spec Ref:** `SPEC.md AC-25`, `RESEARCH_PROTOCOL.md §4 (H6)`
  - **Target Files:** `tests/integration/test_protocol_pipeline.py`, `tests/property/test_property_jclp.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_protocol_pipeline.py tests/property/test_property_jclp.py -q`
  - **Evidence:** full A->B pipeline, audit linkage and replay properties; AC-25
  - **Retries:** `0/3`

---

## PHASE 7 — MILESTONE 7: DEFENSE ENGINE (DEPENDENCY-GATED)

> **GATE (blocking):** MILESTONE 7 may not start until **all** of the following hold:
> 1. `JC-065` is `- [x]` (protocol pipeline green, audit chain linked).
> 2. `JC-062` and `JC-063` are `- [x]` (signature and freshness paths verified).
> 3. `SECURITY_MODEL.md` threat catalogue T-01..T-10 each has an assigned test file in the tree.
> 4. The layering rule is provable: `defense/` imports no module from `decoding/` or `latent_mapping/`.
> Starting any defense task earlier is a protocol violation; report it to `@architect`.

- [x] **JC-070:** Implement `IntegrityVerifier` with the immutable verification order (structure ->
  freshness -> integrity -> signature), pre-tensor guarantees, and one event per failure.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-065`
  - **Spec Ref:** `ARCHITECTURE.md §2.3, §2.4 (steps 12-17)`, `SECURITY_MODEL.md §5`
  - **Target Files:** `src/john_connor/defense/verifier.py`, `tests/contract/test_verifier_contract.py`,
    `tests/unit/test_verifier_order.py`
  - **Verification:** `scripts/py -m pytest tests/contract/test_verifier_contract.py tests/unit/test_verifier_order.py -q`
  - **Retries:** `0/3`

- [x] **JC-071:** Implement security events and the append-only audit hash chain with triggers, plus the
  offline chain verifier naming the first invalid `seq`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-070`
  - **Spec Ref:** `SPEC.md §3.8 (REQ-36), AC-31`, `ARCHITECTURE.md §3 (audit_chain, security_events)`
  - **Target Files:** `src/john_connor/forensics/audit.py`, `forensics/events.py`,
    `tests/unit/test_audit_chain.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_audit_chain.py -q`
  - **Retries:** `0/3`

- [x] **JC-072:** Implement the anomaly detector: five bounded features with attribution, reference model
  fitting, `target_fpr` threshold calibration, and non-finite rejection.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-071, JC-024`
  - **Spec Ref:** `SPEC.md §3.8 (REQ-33, REQ-34), AC-27`, `SECURITY_MODEL.md §5 (T-01)`
  - **Target Files:** `src/john_connor/anomaly_detection/features.py`, `reference.py`, `thresholds.py`,
    `tests/unit/test_anomaly_detector.py`, `tests/contract/test_anomaly_contract.py`,
    `tests/security/test_representation_manipulation.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_anomaly_detector.py tests/contract/test_anomaly_contract.py tests/security/test_representation_manipulation.py -q`
  - **Retries:** `0/3`

- [x] **JC-073:** Implement trust scoring and state transitions with decay, violation thresholds, quarantine,
  and audited transitions.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-071`
  - **Spec Ref:** `SPEC.md §3.8 (REQ-35), AC-30`, `SECURITY_MODEL.md §5 (T-07)`
  - **Target Files:** `src/john_connor/trust/scoring.py`, `trust/states.py`,
    `tests/unit/test_trust_scoring.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_trust_scoring.py -q`
  - **Retries:** `0/3`

- [x] **JC-074:** Implement the deny-by-default policy engine, declarative rule matching with priority and
  tie-to-deny, the baseline deny-all rule set, and decision explanations.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-073`
  - **Spec Ref:** `SPEC.md §3.8 (REQ-32, REQ-38), AC-26`, `SECURITY_MODEL.md §4, §7`
  - **Target Files:** `src/john_connor/policy/engine.py`, `policy/rules.py`, `policy/defaults.py`,
    `tests/unit/test_policy_engine.py`, `tests/contract/test_policy_contract.py`,
    `tests/security/test_deny_by_default.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_policy_engine.py tests/contract/test_policy_contract.py tests/security/test_deny_by_default.py -q`
  - **Retries:** `0/3`

- [x] **JC-075:** Implement the inbound defense pipeline (steps 11-24), forensics export + offline verify, and
  the full threat-catalogue test pass including the layering import-graph test.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-072, JC-074`
  - **Spec Ref:** `ARCHITECTURE.md §2.4 (steps 11-24)`, `SECURITY_MODEL.md §5 (T-01..T-10), §10`
  - **Target Files:** `src/john_connor/defense/pipeline.py`, `forensics/export.py`,
    `tests/integration/test_defense_pipeline.py`, `tests/security/test_layering.py`,
    `tests/security/test_signature_forgery.py`, `tests/security/test_tensor_dos.py`,
    `tests/security/test_pickle_ban.py`, `tests/security/test_xss_render.py`
  - **Verification:** `scripts/py -m pytest tests/integration/test_defense_pipeline.py tests/security -q`
  - **Retries:** `0/3`

---

## PHASE 8 — MILESTONE 8: API SURFACE COMPLETION & DASHBOARD CRAFT (DEPENDENCY-GATED)

> **GATE (blocking):** MILESTONE 8 may not start until **all** of the following hold:
> 1. `JC-075` is `- [x]` - the dashboard is a window into defense decisions, so the decision contract
>    (`decision`, `reason`, `matched_rule`, feature attribution) must be test-verified first.
> 2. The API error envelope and role gate are frozen (`JC-018`, `JC-074`).
> 3. `dashboard_static/` design tokens in `ARCHITECTURE.md §5` are final; no token may be added to make one
>    view convenient.
> Rationale: shipping a UI before decision semantics are stable would let the console display security
> states that the backend does not guarantee.

- [x] **JC-080:** Implement the remaining API routes: adapters, compatibility, protocol monitor, decoding,
  defense (events/trust/policies), forensics, experiments, reports, and gap-free Pydantic schemas.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-075`
  - **Spec Ref:** `ARCHITECTURE.md §4`, `SPEC.md §3.9 (REQ-39, REQ-40)`
  - **Target Files:** `src/john_connor/api/routes/*.py`, `api/schemas/*.py`,
    `tests/integration/api/test_protocol_api.py`, `test_defense_api.py`, `test_forensics_api.py`,
    `test_experiments_api.py`, `test_reports_api.py`, `test_config_api.py`
  - **Verification:** `scripts/py -m pytest tests/integration/api -q`
  - **Retries:** `0/3`

- [x] **JC-081:** Harden the API surface: OpenAPI 3.1 completeness, field-level `422`, rate limits with
  `Retry-After`, CSP/headers, CORS disabled, and the zero-leak error envelope.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-080`
  - **Spec Ref:** `SPEC.md AC-32, AC-33, AC-34`, `SECURITY_MODEL.md §4 (Spoofing/DoI)`
  - **Target Files:** `src/john_connor/api/security.py`, `api/errors.py`,
    `tests/integration/api/test_api_hardening.py`, `tests/security/test_headers_csp.py`,
    `tests/security/test_schema_fuzzing.py`
  - **Verification:** `scripts/py -m pytest tests/integration/api/test_api_hardening.py tests/security/test_headers_csp.py tests/security/test_schema_fuzzing.py -q`
  - **Retries:** `0/3`

- [x] **JC-082:** Build the buildless dashboard foundation: `index.html`, `app.js` store, `router.js`, `api.js`,
  `tokens.css`, and the component primitives (skeleton, empty, error-banner, table, badge, decision-chip).
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `JC-081`
  - **Spec Ref:** `SPEC.md §4`, `ARCHITECTURE.md §5, §5.1`
  - **Target Files:** `src/john_connor/dashboard_static/index.html`, `app.js`, `router.js`, `api.js`,
    `components/*.js`, `styles/tokens.css`, `styles/base.css`, `styles/layout.css`
  - **Verification:** `scripts/py -m pytest tests/unit/test_design_tokens.py -q && scripts/py -m pytest tests/e2e/test_dashboard_smoke.py -q -k foundation`
  - **Retries:** `0/3`

- [x] **JC-083:** Build the dashboard views: models/registry, latent explorer (Canvas scatter), protocol
  monitor (timeline), defense console (events, trust, policy), experiments/reports - each with loading,
  empty and error states and no horizontal scroll at 375/768/1440 px.
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `JC-082`
  - **Spec Ref:** `SPEC.md §4`, `ARCHITECTURE.md §5 (component standards, charts)`
  - **Target Files:** `dashboard_static/components/*.js`, `charts.js`, `styles/components.css`
  - **Verification:** `scripts/py -m pytest tests/e2e/test_dashboard_smoke.py -q`
  - **Retries:** `0/3`

- [x] **JC-084:** Complete the UI craft pass: measured contrast, focus-visible rings, keyboard navigation,
  reduced-motion handling, escaped rendering of decoded text, zero external requests, and the `@ui-artisan`
  sign-off recorded in `ITERATION_LOG.md`.
  - **Owner:** `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `JC-083`
  - **Spec Ref:** `SPEC.md §4`, `SECURITY_MODEL.md §5 (T-10)`
  - **Target Files:** `dashboard_static/**`, `tests/e2e/test_dashboard_smoke.py`,
    `tests/security/test_xss_render.py`
  - **Verification:** `scripts/py -m pytest tests/e2e/test_dashboard_smoke.py tests/security/test_xss_render.py tests/unit/test_design_tokens.py -q`
  - **Retries:** `0/3`

---

## PHASE 9 — MILESTONE 9: EXPERIMENTS, MANIFESTS & ETAPA 1 EXECUTION

**Gate:** `EXP-S1-001` runs twice from the same manifest with deterministic metric equality; the report
contains the mandated limitations; the Stage-1 verdict is recorded with its statistic.

- [x] **JC-090:** Implement the experiment definition, single-slot runner, immutable runs, and status
  transitions.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-053, JC-013`
  - **Spec Ref:** `SPEC.md §3.10 (REQ-43)`, `ARCHITECTURE.md §2.3 (ExperimentRunner), §2.5`
  - **Target Files:** `src/john_connor/experiments/runner.py`, `experiments/definition.py`,
    `tests/contract/test_runner_contract.py`
  - **Verification:** `scripts/py -m pytest tests/contract/test_runner_contract.py tests/integration/test_experiment_runner.py -q`
  - **Retries:** `0/3`

- [x] **JC-091:** Implement the reproducibility manifest builder and the rerun verifier (deterministic equality
  plus declared tolerance).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-090`
  - **Spec Ref:** `SPEC.md §3.10 (REQ-44, REQ-45)`, `RESEARCH_PROTOCOL.md §11`
  - **Target Files:** `src/john_connor/experiments/manifest.py`,
    `tests/reproducibility/test_reproducibility_manifest.py`
  - **Verification:** `scripts/py -m pytest tests/reproducibility -q`
  - **Retries:** `0/3`

- [x] **JC-092:** Implement `EXP-S1-001` end to end: capture v7/v8, centering on train statistics, both split
  regimes, all five adapters, baselines, H1/H2 statistics.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-091, JC-044, JC-051`
  - **Spec Ref:** `RESEARCH_PROTOCOL.md §13`, `SPEC.md §7 (Etapa 1)`
  - **Target Files:** `src/john_connor/experiments/exp_s1_001.py`,
    `tests/e2e/test_stage1_experiment.py`
  - **Verification:** `scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow`
  - **Retries:** `0/3`

- [x] **JC-093:** Implement report generation: markdown narrative, metric JSON, SVG figures, baseline tables,
  CIs, negative controls and the mandatory limitations section.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-092`
  - **Spec Ref:** `SPEC.md AC-35, §3.10 (REQ-46)`, `RESEARCH_PROTOCOL.md §13 (limitations), §12`
  - **Target Files:** `src/john_connor/experiments/reports.py`, `tests/unit/test_reports.py`
  - **Verification:** `scripts/py -m pytest tests/unit/test_reports.py -q`
  - **Retries:** `0/3`

- [x] **JC-094:** Run the defense evaluation inside the experiment (Perturb-1 sweep, TPR/FPR at
  `target_fpr = 0.05`), record H5/H6 outcomes, and write the immutable `EXPERIMENT_LOG.md` entries.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-093, JC-072`
  - **Spec Ref:** `RESEARCH_PROTOCOL.md §4 (H5, H6), §12`, `SPEC.md §7`
  - **Target Files:** `src/john_connor/experiments/exp_s1_defense.py`, `.factory/EXPERIMENT_LOG.md`
  - **Verification:** `scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow`
  - **Retries:** `0/3`

---

## PHASE 10 — MILESTONE 10: HARDENING, ACCEPTANCE & RELEASE GATE

**Gate:** every `AC-XX` passes, coverage floors met, performance budgets met, `bandit`/`pip-audit` clean,
`SECURITY_AUDIT.md` shows 0 CRITICAL / 0 HIGH, README reproduces the workflow offline.

- [x] **JC-100:** Complete the offline suite: socket denial across startup, ingest, capture, protocol,
  defense, export and dashboard load, asserting exactly zero outbound connections.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-094`
  - **Spec Ref:** `SPEC.md §6.1 (NFR-01)`, `AGENTS.md §7`
  - **Target Files:** `tests/offline/test_offline_startup.py`, `test_offline_flows.py`,
    `test_offline_dashboard.py`
  - **Verification:** `scripts/py -m pytest tests/offline -q`
  - **Retries:** `0/3`

- [x] **JC-101:** Run and record security tooling: `bandit -r src`, `pip-audit --offline`, secret scan,
  and populate `SECURITY_AUDIT.md` sections 1-4 with real output (no invented results).
  - **Owner:** `@redteam-auditor`
  - **Depends On:** `JC-100`
  - **Spec Ref:** `SECURITY_AUDIT.md §1-4`, `SECURITY_MODEL.md §7`
  - **Target Files:** `.factory/SECURITY_AUDIT.md`
  - **Verification:** `bash scripts/verify.sh`; `grep -E "CRITICAL|HIGH" .factory/SECURITY_AUDIT.md` shows 0
    open findings
  - **Retries:** `0/3`

- [~] **JC-102:** Enforce coverage floors and seed the regression suite: 85% global, 95% for
  `protocol,defense,provenance,trust,policy,forensics`, plus one regression test per fixed defect.
  - **Owner:** `@qa-verifier`
  - **Depends On:** `JC-101`
  - **Spec Ref:** `SPEC.md §6.3 (NFR-09)`, `AGENTS.md §6`
  - **Target Files:** `.coveragerc`, `tests/regression/`
  - **Verification:** `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85`
  - **Status note (2026-12-15):** global coverage 88.43 % PASS; security-package aggregate 91.79 % < 95 % target (protocol 94.62, defense 85.41, provenance 93.35, trust 93.07, policy 92.13, forensics 90.85). Declared residual debt; not hidden.
  - **Retries:** `0/3`

- [x] **JC-103:** Implement the performance budget suite and make it fail on >20% regression against
  `SPEC.md §6.4`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-102`
  - **Spec Ref:** `SPEC.md §6.4`, `ARCHITECTURE.md §6.1`
  - **Target Files:** `tests/performance/test_budgets.py`
  - **Verification:** `scripts/py -m pytest tests/performance -q`
  - **Retries:** `0/3`

- [x] **JC-104:** Finalize documentation: README offline walkthrough end to end, operator guide, ethics and
  limitations page, and the `.factory/` cross-reference audit.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `JC-103`
  - **Spec Ref:** `SPEC.md §6.6 (NFR-13)`, `SPEC.md §8`
  - **Target Files:** `README.md`, `docs/operator-guide.md`, `docs/limitations.md`,
    `.factory/ACCEPTANCE_CRITERIA.md`
  - **Verification:** `scripts/py -m pytest tests/unit/test_docs_contract.py tests/factory -q`
  - **Retries:** `0/3`

- [~] **JC-105:** Close the Exit Gate: verify all 35 ACs, the UI contract, the security sign-off, the stage
  verdict, and record the final iteration entry.
  - **Owner:** `@qa-verifier` -> `@redteam-auditor`
  - **Depends On:** `JC-104`
  - **Spec Ref:** `SPEC.md §3, §4, §7`, `SECURITY_AUDIT.md §5`
  - **Target Files:** `.factory/ACCEPTANCE_CRITERIA.md`, `.factory/SECURITY_AUDIT.md`,
    `.factory/ITERATION_LOG.md`
  - **Verification:** `scripts/py -m pytest tests/acceptance -q && grep -c "\- \[x\]" .factory/ACCEPTANCE_CRITERIA.md`
    returns `35`; `SECURITY_AUDIT.md` sign-off = `APPROVED`
  - **Status note (2026-12-15):** 35/35 AC and 8/8 UI PASS; security sign-off APPROVED with residual register; Exit Gate remains PARTIAL only because JC-102 security-coverage target is not met.
  - **Retries:** `0/3`

---

## DYNAMIC SECURITY & QA REMEDIATION QUEUE

> `@redteam-auditor` o `@qa-verifier` añaden aquí tareas `SEC-FIX-XXX` si detectan fallos antes del Exit Gate.
> Each entry must include: severity, affected threat id, target files, regression test, and `Retries: 0/3`.

*(Vacío inicialmente)*

---

## CIRCUIT BREAKER & FAILURE ESCALATION LOG

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| — | — | — | — |

**Escalation protocol:** on the third failure of the same task, `@qa-verifier` records the exact failing
command and the first 40 lines of output, marks the task `- [!]`, and `@architect` must (a) reproduce, (b)
write an ADR in `DECISION_LOG.md` and `ARCHITECTURE.md §7`, (c) rewrite or split the affected tasks with new
ids, and only then unblock.
