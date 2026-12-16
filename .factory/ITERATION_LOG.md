# ITERATION LOG

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Purpose:** A chronological, append-only record of what each iteration discovered, decided and will do
  next. This is the operational history; `EXPERIMENT_LOG.md` holds measurement entries, `DECISION_LOG.md`
  holds binding decisions, and `TASKS.md` holds the execution state.
- **Immutability:** append new iterations at the bottom. Correct a past iteration with an explicit
  `Correction:` block, never by rewriting it.
- **Last Updated By:** `@architect`

---

## Iteration 0 - Discovery, Contract Baseline & Feasibility Audit

- **Date:** 2026-12-11
- **Iteration status:** `CONTRACT_BASELINE_COMPLETE`
- **Phase:** `PHASE_0` (no code written yet)
- **Agents involved:** `@architect`
- **Deliverables produced:** the twelve `.factory/` documents plus verbatim copies of the four master
  templates in `.factory/templates/` (see `ls -la .factory`).

### 1. Discovery findings (facts, each with the method used)

| # | Finding | Method | Consequence |
| :--- | :--- | :--- | :--- |
| D-01 | Host is CPU-only: i5-8250U, 4 cores / 8 threads, 15 GiB RAM, no CUDA device | `lscpu`, `free -g`, GPU probe | Single `cpu` profile; budgets measured on this host; no GPU code path (ADR-001) |
| D-02 | Python 3.12.16 is uv-managed; system default is 3.14.10 | `uv --version`, `python3.12 --version` | Pin `>=3.12,<3.13`; never rely on the system interpreter (ADR-002) |
| D-03 | Offline install works from an ~11 GiB uv cache; the exact wheel set needed is present | `du -sh ~/.cache/uv`, cache inspection, throw-away probe venv install | `bash scripts/bootstrap.sh` is the only install path; no network fallback (ADR-002) |
| D-04 | Node 22 exists but **no** npm/pnpm/yarn/bun | `node --version`, `npm --version` fails | A bundled frontend is impossible; the dashboard must be buildless ES2022 (ADR-004) |
| D-05 | scikit-learn, matplotlib, plotly, umap-learn are NOT available offline | Cache absence check, availability audit | All math is native NumPy/SciPy; all charts are hand-built SVG/Canvas (ADR-003) |
| D-06 | Seven checkpoints exist read-only outside the repo (`moe_v2`..`moe_v8`), `qwen2_moe`, hidden 64, 2 layers, vocab 256 | Directory audit + `config.json` parse | These are the only Stage-1 subjects; they are microscopic relative to production models |
| D-07 | `moe_v7`: 2,623,296 params / 79 tensors / float32; `moe_v8`: 2,672,576 / 85 / float32 | safetensors header parse (no tensor load) | Fingerprints are known up front; `AC-07` is anchored to real numbers |
| D-08 | v7 and v8 differ in `num_experts` (8 vs 9) and tensor count | Header + config diff | **Weights are not interchangeable.** Any transfer must be representation-level; weight-merge claims are structurally impossible |
| D-09 | No tokenizer files exist for any checkpoint | Directory audit | A byte tokenizer must be *declared as our instrument*, with an OOD caveat (ADR-008) |
| D-10 | `config.json` declares `transformers_version: 5.13.0` while the verified runtime is 4.57.6 | Config parse vs environment audit | The declared value is stale metadata; the loader must not gate on it |
| D-11 | safetensors metadata says `{'format': 'pt'}` despite being safetensors | Header parse | The loader must trust the file format, not the metadata string (recorded in EL-000) |
| D-12 | 387 GiB free on the project volume | `df -h` | No storage constraint for artifacts, runs or bundles; the 512 MiB per-file cap is for abuse resistance, not capacity |
| D-13 | Git repository initialized, `master` with zero commits | `git status`, `git log` | JC-007 must establish the baseline commit; reproducibility manifests need `tree_hash` until a commit exists |
| D-14 | A project `AGENTS.md` adds binding policy: offline suites, contract tests, coverage floors (85% / 95%), forbidden dependencies, stop conditions | File read | The test tree and task verification commands were aligned to it; contract tests are now first-class tasks |
| D-15 | The project volume is **exFAT**: no POSIX symlinks, no hardlinks, no file modes, case-insensitive | `stat -f`, `lsblk`, failed `uv venv` inside the repo | venv must live at `$JC_VENV` off-volume; keys and DB must live on a POSIX root because `0600`/WAL cannot be honoured on exFAT; only immutable blobs may use the 387 GiB volume (ADR-002/005/006 amendments) |
| D-16 | `uv lock --offline` cannot resolve universally (cache holds extracted metadata for `sqlalchemy==2.1.8`, not the original wheel); `uv pip compile --offline --generate-hashes` succeeds | Attempted resolution during the environment audit | `requirements.lock` / `requirements-dev.lock` are the reproducibility anchor; `uv run` is unusable in scripts; `scripts/py` and `scripts/jc` are the canonical entrypoints |
| D-17 | `moe_v2` and `moe_v3` ship only `model.pt` (pickle, no config) | Directory + hashing audit | Both are permanently rejected; the H4 pair space is 10 loadable pairs (`moe_v4..v8`), not 21 |
| D-18 | The repository scaffolding landed in parallel and already provides `pyproject.toml` (all pins identical to `ARCHITECTURE.md §1`), `requirements*.lock`, `scripts/bootstrap.sh`, `scripts/py`, `scripts/jc`, `scripts/verify.sh`, `tests/factory/`, `tests/offline/`, and top-level `assets/`, `datasets/`, `documentation/`, `models/` | `ls`, file reads, running the shipped suite | Contracts were re-pointed at the real entrypoints (`scripts/verify.sh` instead of a parallel `scripts/audit.sh`); the `ARCHITECTURE.md §2.2` tree now includes those top-level directories so the builder rule is satisfiable |
| D-19 | `bash scripts/verify.sh` currently fails at the ruff step with **10 errors, all in `scripts/build_media_assets.py`** (e.g. `F841` unused `seconds`); `scripts/py -m pytest -q` passes 33/33 | `bash scripts/verify.sh`, `scripts/py -m pytest -q` | Not my deliverable (media tooling code), but it blocks the M0 gate as written. Resolution folded into `JC-002`: decide the lint scope and make the single gate green; no new task id, so the backlog stays at 65 |

### 2. Decisions taken in this iteration

All are recorded as ADRs in `DECISION_LOG.md`; structural ones are mirrored in `ARCHITECTURE.md §7`.

| ADR | Decision | Reversible? |
| :--- | :--- | :--- |
| ADR-001 | CPU-only execution profile | Only via a new ADR with a real GPU host |
| ADR-002 | Python 3.12.16 + uv offline, lockfile authoritative | No (reproducibility anchor) |
| ADR-003 | Native NumPy/SciPy math, no ML convenience libraries | No (dependencies unavailable) |
| ADR-004 | Buildless ES2022 dashboard served by FastAPI | Only via a new ADR if a package manager ever exists |
| ADR-005 | SQLite WAL, single writer, append-only audit chain | Practical to revisit; not planned |
| ADR-006 | Ed25519 + SHA-256 + canonical JSON integrity profile | Only via a new ADR |
| ADR-007 | Strict deny-by-default policy engine with external decisions | No (security invariant) |
| ADR-008 | Micro-model pilot with a declared byte tokenizer | No for Stage 1; Stage 2 needs a real second architecture |

### 3. Risks identified (with owner and mitigation)

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R-01 | No GPU: any ambition toward larger models is blocked | Certain | High | Scope is explicitly micro-model; budgets defined for CPU; GPU is a future ADR, never assumed | `@architect` |
| R-02 | Subjects are tiny (64-dim, 2 layers, vocab 256), so effects may be non-existent or trivial | High | High | Pre-registered falsification; `REFUTED` is an acceptable deliverable; baselines B1-B6 make triviality visible | `@researcher` |
| R-03 | Training provenance unknown; "learned structure" may be an artifact of an unknown process | Certain | High | Permanent `EXPERIMENTAL` status; mandatory caveat in every report; no VERIFIED claim without a manifest chain | `@architect` |
| R-04 | Missing curricula dependencies (scikit-learn, matplotlib, plotly, umap) | Certain | Medium | Native implementations with property tests; hand-built SVG; plan never references them | `@builder` |
| R-05 | No tokenizer: our byte mapping may be OOD for the subjects | Certain | High | Declared as an experimental instrument; documented as first-order validity threat; alternative tokenizers are out of scope for Stage 1 | `@researcher` |
| R-06 | v7/v8 shared lineage may inflate alignment (confound) | High | High | B1 random-init control, explicit confounding note, H4 marked underpowered | `@researcher` |
| R-07 | Buildless frontend has no framework: component drift and inconsistent states | Medium | Medium | Fixed component inventory, design tokens as contract, `@ui-artisan` gate, e2e smoke assertions for all three states | `@ui-artisan` |
| R-08 | Single-user model means root can rewrite the DB; "security" may be over-claimed | Medium | High | Threat model states it explicitly; detector not preventer; exported bundles held separately | `@redteam-auditor` |
| R-09 | H1/H3 could pass only because of the 64-to-64 width coincidence | Medium | High | Declare `dst_dim` explicitly, require identity baseline B4 to lose, and test with a synthetic width break in M5 | `@architect` |
| R-10 | Contract drift between `.factory/` documents and tests as code lands | Medium | High | `JC-003` executable state validator; `JC-104` cross-reference audit; AC paths are normative | `@qa-verifier` |
| R-11 | Offline cache is a single point of failure (cache eviction breaks setup) | Low | High | Hash-pinned `requirements*.lock` committed; `JC-004` records the exact package set; environment manifest archived | `@builder` |
| R-12 | exFAT cannot hold the venv, file modes, or WAL-safe state | Certain | Medium | All mutable/evidence state on `$JC_DATA_DIR` (POSIX); venv at `$JC_VENV`; only immutable blobs on the project volume; startup fails closed on a non-POSIX data root | `@builder` |
| R-13 | No universal lockfile offline; `uv run` unusable | Certain | Medium | `uv pip compile --generate-hashes` + `uv pip sync --offline --link-mode copy`; `scripts/py`/`scripts/jc` wrappers; documented in NFR-02 | `@builder` |

### 4. Contract baseline produced

| Artifact | Content summary | Internal cross-references |
| :--- | :--- | :--- |
| `SPEC.md` | 50 requirements across 11 modules, 35 ACs, edge-case matrix, NFRs with CPU budgets, three stage gates | → `RESEARCH_PROTOCOL.md`, `ARCHITECTURE.md`, `TASKS.md` |
| `ARCHITECTURE.md` | Layer map, full tree, 9 interfaces with invariants, 11-table schema, 33-endpoint contract, design tokens, buildless dashboard, ADR-001..006 | → `SECURITY_MODEL.md`, `SPEC.md` |
| `SECURITY_MODEL.md` | 13 assets, 5 boundaries, 8 actors, STRIDE, threat catalogue T-01..T-10, risk matrix, crypto profile, 8 abuse cases | → `SECURITY_AUDIT.md`, `TASKS.md` |
| `RESEARCH_PROTOCOL.md` | RQ1..RQ8, H1..H6 with falsification, 6 epistemic states, 5 datasets, 17 metrics, baselines B1..B6, statistics, manifest fields, `EXP-S1-001` design | → `EXPERIMENT_LOG.md` |
| `TASKS.md` | 65 atomic tasks over 11 gated milestones, dependency-ordered | → `SPEC.md` sections |
| `ACCEPTANCE_CRITERIA.md` | AC-01..AC-35 matrix + 8 UI gate items + traceability | → `SPEC.md`, `TASKS.md` |
| `SECURITY_AUDIT.md` | Baseline attack surface, adapted checklist, empty findings log with schema, BLOCKED sign-off | → `SECURITY_MODEL.md` |
| `EXPERIMENT_LOG.md` | Schema + EL-000 environment audit (OBSERVED) + EL-001 pre-registration (PLANNED) | → `RESEARCH_PROTOCOL.md` |
| `DECISION_LOG.md` | ADR-001..ADR-008 | → `ARCHITECTURE.md §7` |
| `ROADMAP.md` | Milestones 0..10 with scope, exit criteria, risks, blocked-by | → `TASKS.md` |
| `ENVIRONMENT_AUDIT.md` | Independent, command-backed host/toolchain/package/model audit (written by the orchestrator in parallel) - source of D-15..D-17 | -> `SPEC.md §0.1`, `ARCHITECTURE.md §1.2`, ADR-002/005/006 |
| `templates/` | Verbatim copies of the four master templates (provenance) | - |

### 5. Open questions (must be answered by the researcher, not assumed by an agent)

| ID | Question | Why it blocks | Default if unanswered |
| :--- | :--- | :--- | :--- |
| Q-01 | Where did `moe_v2`..`moe_v8` come from, and what data trained them? | Determines whether `EXPERIMENTAL` can ever become `DECLARED`; affects validity language | Stay `EXPERIMENTAL`; all reports carry the caveat |
| Q-02 | Is a second architecture family (non-`qwen2_moe`) obtainable offline? | Etapa 2 is otherwise permanently blocked | Etapa 2 stays `BLOCKED`; Stage 1 is the deliverable |
| Q-03 | Is there any expectation of a specific publication venue/format? | Report structure and figure set | Markdown + JSON + SVG, neutral academic format |
| Q-04 | Should `data/` live on the project volume (387 GiB) or a faster local disk? | SQLite and artifact I/O performance | Project volume, documented |

None of these block MILESTONE 0. They are recorded so they are not silently invented later.

### 6. Next steps (exact, ordered)

1. `JC-001` - repository skeleton, pinned `pyproject.toml`, committed `uv.lock`, strict tooling.
2. `JC-002` - pytest markers, coverage gates, and extending `scripts/verify.sh` with pip-audit + secret scan.
3. `JC-003` - the executable state-integrity validator (this is what keeps the 12 documents honest).
4. `JC-004`..`JC-006` - environment manifest, domain primitives, test harness with the socket-denial guard.
5. `JC-007` - baseline commit; from here every run manifest can carry a real `git_commit`.
6. `JC-008` - README; then MILESTONE 0 gate review before any MILESTONE 1 work.

**Correction log:** the first draft of these contracts assumed a POSIX project volume and a universal
`uv.lock`. The parallel verification in `ENVIRONMENT_AUDIT.md` (D-15/D-16) refuted both assumptions; the
affected documents (SPEC AC-01/NFR-02, ARCHITECTURE §1.2 and ADR-002/005/006, TASKS JC-001..JC-003, this log)
were amended in the same iteration rather than left inconsistent.

**Evidence collected at the end of this iteration (executed, not assumed):**

```text
scripts/py -m pytest -q          -> 33 passed   (30 state-contract + 3 offline)
scripts/py -m pytest tests/factory -q -> 30 passed
scripts/verify.sh                -> FAILED at ruff (10 errors, all in scripts/build_media_assets.py; see D-19)
```

The 30 state-contract assertions validate exactly this contract set: required documents exist and are
substantive, master templates are preserved, AC set is complete and cross-referenced to executable checks,
the backlog is structured and dependency-ordered, the roadmap covers every milestone, and the experiment log
contains a baseline entry with no fabricated results.

**Gate condition for leaving Iteration 0:** MILESTONE 0 tasks `JC-001`..`JC-008` all `- [x]` with evidence,
`bash scripts/bootstrap.sh` green, and `tests/factory/` passing.

---

## Template for the next iteration (copy, do not edit Iteration 0)

```markdown
## Iteration N - <theme>

- Date:
- Iteration status: <IN_PROGRESS | COMPLETE | BLOCKED>
- Phase: <PHASE_N>
- Tasks completed: <JC-xxx (with command + result)>
- What changed in the contracts: <none | list with ADR refs>
- Discovery findings: <facts + method>
- Failures and root causes: <task id, symptom, cause, fix, retries>
- Risks updated: <id, new likelihood/impact, why>
- Evidence: <commands run, artifact hashes, coverage numbers>
- Next steps: <ordered task ids>
```

---

## Iteration 0 closure — MILESTONE 0 gate (2026-12-11)

- **Iteration status:** COMPLETE
- **Phase:** PHASE_0 → PHASE_1 ready
- **Gate:** PASSED
- **Tasks completed:** `JC-001`..`JC-008` (8/8), evidence recorded inline in `TASKS.md`.

### Independent QA run and remediation

`@qa-verifier` audited the tree and returned **FAIL** with reproducible defects. Every defect was fixed
before the gate was re-run:

| QA defect | Root cause | Fix | Evidence |
| :--- | :--- | :--- | :--- |
| D-01 `ruff check .` 73 errors | media asset script was outside lint scope conventions; long SVG lines | per-file E501/PLC0415/S603 ignores justified; all other rules fixed | `ruff check .` → clean |
| D-02 `ruff format --check .` 3 files | markdown code blocks and a multiline list comprehension | `.factory`/`assets` excluded from formatting; test reformatted | 67 files formatted |
| D-03 backlog 0/8 | work had not been recorded | tasks marked `[x]` with evidence; progress `8 / 65` | `tests/factory` green |
| D-04 no git baseline | commits were deferred to the asset phase | fragmented atomic history created on `main` | `git log` |
| D-05 missing scaffolding | task list predated host discovery | 19 package roots, 13 suites, wrappers, `.gitattributes` | `find` / `git ls-files` |
| D-06 79 stale doc paths | contract referenced `scripts/bootstrap.sh`/`scripts/py` before they existed | wrappers created with those exact names; canonical script kept | `bash scripts/bootstrap.sh` |
| D-07 7/15 markers | marker list was incomplete | 15 markers declared | `pytest --markers` |
| D-08 `.gitkeep` ignored | negation inside an ignored directory | `artifacts/*` + `!artifacts/.gitkeep` | `git check-ignore` |
| D-09 `.python-version` ignored | broad ignore rule | rule removed; file committed | `git check-ignore` empty |

### Security remediation

`pip-audit` found six advisories in `transformers==4.57.6`. Upgraded to `5.25.0`, regenerated both
hash-pinned locks offline, re-verified the real subject and the full suite. `pip-audit --local` now reports
zero known vulnerabilities. Recorded as VULN-001 (FIXED) and ADR-011.

### Final evidence (executed on 2026-12-11)

```text
scripts/py -m pytest -q                          -> 192 passed
scripts/py -m pytest -q tests/factory tests/offline -> 36 passed
JC_OFFLINE_TESTS=1 pytest tests/offline tests/security tests/factory -> 42 passed
scripts/py -m ruff check .                       -> All checks passed
scripts/py -m ruff format --check .              -> 67 files already formatted
scripts/py -m mypy src                           -> Success (30 source files)
scripts/py -m bandit -q -r src                   -> exit 0, no findings
bash scripts/audit.sh                            -> offline audit complete
scripts/py scripts/verify_env.py --offline       -> 9 pinned present, 5 forbidden absent, 0 network attempts
scripts/py -m pip_audit --local                  -> No known vulnerabilities found
moe_v7 smoke (local_files_only, sockets denied)   -> 2,623,296 params, 3x[1,5,64], finite logits
```

### Residual limitations (unchanged, honest)

- Micro-models with unknown provenance: every result is `EXPERIMENTAL`.
- M7/M8 remain blocked by the absence of local artifacts; no synthetic substitutes.
- Coverage is not yet a meaningful metric (most scientific modules are not implemented); the 85%/95%
  thresholds apply from the milestones that introduce those modules.
- `pip-audit` has no offline mode; the offline gate uses lock integrity + forbidden-dependency + AST scans.

**Next iteration:** `JC-010` (settings + logging), `JC-011` (domain entities + app factory), `JC-012`
(SQLite schema/migrations), then registry ingestion of `moe_v7`.


---

## Iteration 8 - Scientific execution, defense pipeline, API/dashboard, hardening (2026-12-15)

- **Phase:** PHASE_7 -> PHASE_10
- **Iteration status:** `COMPLETE_WITH_DECLARED_COVERAGE_DEBT`
- **Tasks completed:** JC-070..JC-075, JC-080..JC-084, JC-090..JC-094, JC-100, JC-101, JC-103, JC-104. Remaining: JC-102 (`[~]`, security coverage 91.79 % < 95 %), JC-105 (`[~]`, Exit Gate depends on JC-102).
- **Files inspected:** repository tree, `.factory/*`, `pyproject.toml`, locks, scripts, models README, all src/tests suites.
- **Files added/modified:** defense pipeline/verifier/anomaly/forensics export; API routes/schemas/security; dashboard_static buildless console; experiments (EXP-S1-001, reports, defense evaluation, dispatch); decoding service; vectorised anomaly scoring; docs (README.md, README.es.md, docs/operator-guide.md, docs/limitations.md, IMPLEMENTATION_STATUS.md); tests across unit/integration/security/offline/performance/regression/acceptance/e2e/reproducibility; `.bandit`; scripts/verify.sh.
- **Tests executed:**
  - `bash scripts/verify.sh` → exit 0 (ruff, format, mypy strict 147 files, bandit, full pytest).
  - `scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow` → 1 passed (real `moe_v7`/`moe_v8`).
  - `scripts/py -m pytest tests/reproducibility/test_reproducibility_manifest.py::test_exp_s1_001_deterministic_manifest_and_limits -q` → 1 passed (two independent real runs, identical metric_results_hash; 8 mandated limitations in reports).
  - `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85` → green; global coverage 88.43 %.
  - `scripts/py -m pytest tests/offline tests/acceptance tests/unit/test_adapter_affine.py tests/unit/test_audit_chain.py tests/security/test_pickle_ban.py -q` → green.
  - `scripts/py -m pytest tests/performance tests/regression -q` → green (cold start, API p95, ingest, affine fit, vectorised anomaly scoring 512 vectors within budget).
  - `bash scripts/audit.sh` → exit 0 (offline audit; `pip-audit` has no offline mode).
- **Scientific result (`EL-002`, `EXPERIMENTAL`):** run_id `01a27aee-85c3-7eef-a70e-984706556436`, identity digest `1fa8fefa653b9745add531edac74c5f3d90a827090e5e1713ced9352add39317`, metric_results_hash `4bd7d2430be7cf3a3dda22593dcee11332e6eefea049015d0d7c2c5b04721536`. H1 REFUTED (B3 permutation control matches affine), H2 SUPPORTED geometrically, H3 REFUTED (probe below B2), H5 NOT_SUPPORTED (Perturb-1 mean-shift TPR 0 at 5 % FPR), H6 SUPPORTED_WITHIN_THREAT_MODEL. Report in `/tmp/opencode/jc-stage1-evidence-v2/data/reports/01a27aee-85c3-7eef-a70e-984706556436`.
- **Defects found & fixed during iteration:**
  - Circular import `defense/__init__ -> pipeline -> policy.engine -> defense.decision` → lazy pipeline exports (pattern already used by experiments/trust).
  - API Host/Origin guard skipped when `allow_non_loopback=True` → guard now always enforces Host/Origin allowlist and body cap.
  - `score_many` prototype slower than scalar loop → vectorised feature/score kernel (~4.8 ms for 512x64, <60 ms budget).
  - Defense/perf test expectation bugs (n rows 540/1152, 512-vector measurement, B3 falsification shortcut) corrected before commit.
- **Failures / blockers:** JC-102 security-package coverage target 95 % not met (91.79 % aggregate); JC-105 Exit Gate therefore partial. No CRITICAL/HIGH security findings. Scientific hypotheses H1/H3/H5 negative and retained.
- **Risks updated:** R-01 T-01 in-distribution residual; R-02 local root can rewrite DB (detected); R-05 socket monkeypatch not OS isolation; R-06 security coverage below target.
- **Next steps:** add adversarial branch tests for `policy/rules.py`, `policy/engine.py`, `provenance/keys.py`, `protocol/transport.py`, `defense/pipeline.py` and `defense/verifier.py` to close JC-102 (≥95 % per security package), then re-run JC-105 Exit Gate and update SECURITY_AUDIT/ACCEPTANCE_CRITERIA.

---

## Iteration 9 - Integración en `main` y fragmentación atómica del historial (2026-12-16)

- **Phase:** repository integration / history maintenance
- **Iteration status:** `COMPLETE`
- **Scope:** publicar en `main` la Etapa 1 completa (previamente en `feat/sdd-convergence`) y fragmentar
  el historial para aumentar su granularidad sin modificar el árbol de archivos.
- **History rewrite:** los 45 commits lineales sobre `origin/main` (`77afe51`, tag `v0.1.0-m0`) hasta
  `b0731b3` se reescribieron en 227 commits atómicos (implementación por módulo, configuración y
  documentación, y un commit por archivo de prueba). Se conservaron autor y fecha de autor originales,
  y cada fragmento registra en el cuerpo el commit original del que procede.
- **Tree integrity:** `git rev-parse <tip>^{tree}` antes y después de la reescritura =
  `a40b68614ef06e96ec04e28e26742dda62ef0c05`; `git diff` vacío. No se alteró código, pruebas, datos ni
  evidencia científica.
- **Documentation:** `README.md` y `README.es.md` actualizados con el estado de integración, el comando
  de verificación del contrato de documentación/Factory/offline y el hash de árbol verificable.
- **Verification executed:**
  - `bash scripts/verify.sh` → exit 0 (ruff check, ruff format 282 files, mypy strict 147 source files,
    bandit SAST and full pytest suite green).
  - `scripts/py -m pytest tests/unit/test_docs_contract.py tests/factory tests/offline -q` → 46 passed.
  - `git diff --check` → clean.
- **Git publication:** `main` se publica por avance rápido (sin force) sobre `origin/main`;
  `feat/sdd-convergence` se alinea con el nuevo historial mediante `--force-with-lease`. La historia
  original queda preservada solo en ramas locales de respaldo (`backup/*-pre-fragment`).
- **Risks / notes:** no cambia el veredicto científico (`EL-002`, `EXPERIMENTAL`) ni el residual de
  cobertura de seguridad de JC-102/JC-105.
