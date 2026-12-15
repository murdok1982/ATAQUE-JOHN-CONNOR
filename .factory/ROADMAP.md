# ROADMAP

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Horizon:** 11 milestones (M0-M10), single developer-agent loop, CPU-only host
- **Planning basis:** `.factory/TASKS.md` (65 atomic tasks), `.factory/SPEC.md` (50 REQs, 35 ACs),
  `.factory/RESEARCH_PROTOCOL.md` (Etapa 1)
- **Status:** M0 `READY`, M1-M6 `PLANNED`, M7-M10 `GATED`
- **Last Updated By:** `@architect`

---

## 1. MILESTONE MAP

| Milestone | Theme | Tasks | Gate type | Blocked by | Est. effort |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M0** | Foundation, offline bootstrap, contract baseline | JC-001..JC-008 (8) | Hard gate | - | 1 session |
| **M1** | Domain, persistence, registry, API skeleton | JC-010..JC-018 (9) | Hard gate | M0 | 2 sessions |
| **M2** | Native research mathematics kernel | JC-020..JC-024 (5) | Quality gate | M1 | 1-2 sessions |
| **M3** | Instrumentation and representation capture | JC-030..JC-034 (5) | Contract gate | M2 | 1-2 sessions |
| **M4** | Latent mapping and declarative adapters | JC-040..JC-044 (5) | Contract gate | M3 | 2 sessions |
| **M5** | Datasets, baselines, decoding, benchmarks | JC-050..JC-054 (5) | Scientific gate | M4 | 2 sessions |
| **M6** | JCLP protocol (envelope, signing, transport) | JC-060..JC-065 (6) | Security gate | M5 | 2 sessions |
| **M7** | Defense engine | JC-070..JC-075 (6) | **Dependency-gated** | M6 + JC-062/065 | 2-3 sessions |
| **M8** | API completion and dashboard craft | JC-080..JC-084 (5) | **Dependency-gated** | M7 | 2-3 sessions |
| **M9** | Experiments, manifests, Etapa 1 execution | JC-090..JC-094 (5) | Scientific gate | M8 + M2-M5 | 2-3 sessions |
| **M10** | Hardening, acceptance, release gate | JC-100..JC-105 (6) | Exit gate | M9 | 2 sessions |

Total: **65 tasks**. A session is a single autonomous factory loop; effort estimates assume no circuit
breaker. Any `CRITICAL`/`HIGH` security finding adds unplanned work and invalidates the estimate for the
current milestone.

---

## 2. MILESTONE DETAIL

### M0 - Foundation, offline bootstrap, contract baseline

**Scope.** Repository skeleton matching `ARCHITECTURE.md §2.2`, pinned `pyproject.toml` + committed
hash-pinned lockfiles on Python 3.12, strict ruff/mypy, pytest markers and coverage gates, `scripts/verify.sh`, the
executable state-integrity validator, environment manifest capture, domain primitives (errors, ids, clock,
hashing), the test harness with socket denial, the baseline commit, and `README.md`.

**Exit criteria (all required).**
1. `bash scripts/bootstrap.sh` exits `0` on a clean environment, with zero network access.
2. `scripts/py -m ruff check .` and `scripts/py -m mypy src/john_connor` are clean.
3. `tests/factory/` passes: AC ids unique and complete, task ids unique, every cited test
   path under a declared suite directory, every `Spec Ref` header resolvable.
4. `scripts/py scripts/verify_env.py --offline` passes and writes the environment manifest.
5. `git status --porcelain` is empty after the baseline commit.

**Risks.** Cache eviction (R-11); Python interpreter confusion 3.12 vs 3.14 (D-02); exFAT refusing the venv or
file modes (R-12); no universal offline lockfile (R-13); contract drift already at day one if the validator is
skipped (R-10).

**Blocked by.** Nothing. This is the only milestone that may start immediately.

---

### M1 - Domain, persistence, registry and API skeleton

**Scope.** Frozen settings with dotted-field errors, structured JSON logging with redaction, domain entities,
SQLite with WAL and the 11-table schema (indexes, CHECKs, append-only and write-once triggers), typed
repositories, the content-addressed artifact store, the safetensors-only loader with header guards,
fingerprinting, the registry with derived provenance, pairwise compatibility verdicts, the CLI skeleton, and
the API skeleton (`/health`, `/config`, `/models`).

**Exit criteria.**
1. `AC-01`..`AC-09` `PASS` with archived output.
2. Ingesting the real `moe_v7` yields `param_count = 2623296`, `tensor_count = 79`, `hidden_size = 64`,
   `num_layers = 2`, `vocab_size = 256`, `provenance_status = EXPERIMENTAL`.
3. Migrations are idempotent on an empty DB and `PRAGMA journal_mode` is `wal`.
4. A `.bin` artifact is rejected without importing `pickle`.
5. `/health` and `/models` respond with hardening headers and no CORS wildcard.

**Risks.** Schema churn once research needs appear (mitigated: forward-only migrations, M2-M5 add tables, not
columns, unless an ADR says otherwise); provenance derivation being mistaken for a checkbox (mitigated:
`T-04` test asserts derivation, not declaration).

**Blocked by.** M0.

---

### M2 - Native research mathematics kernel

**Scope.** Algebra/centering, PCA/SVD, linear and RBF CKA, SVCCA, CCA, orthogonal Procrustes with reflection
policy, k-means++, percentile/paired bootstrap, permutation tests, Holm-Bonferroni, Cliff's delta, 10-bin ECE.

**Exit criteria.**
1. `AC-11`..`AC-15` `PASS`.
2. Every metric matches an analytic reference within `1e-8`.
3. Property tests pass on >= 200 Hypothesis-generated shapes.
4. Zero imports outside NumPy/SciPy for these modules (static import assertion).
5. No metric exists in code that is not defined in `RESEARCH_PROTOCOL.md §7`.

**Risks.** Silent formula errors that produce plausible numbers (mitigated: analytic references, property
tests, and explicit formulas in the protocol); performance surprises at larger n (mitigated: vectorization,
benchmarked later in M10).

**Blocked by.** M1 (needs entities and error types).

---

### M3 - Instrumentation and representation capture

**Scope.** `JCByteTokenizer` v1, deterministic forward configuration, `LocalTransformerProvider` with
refcounted load/unload, `RepresentationExtractor` with position strategies, representation persistence with
stats, similarity service, latent projection endpoint.

**Exit criteria.**
1. `AC-10` `PASS` on the real `moe_v7`: `[1, 11, 64]` float32, finite, 3 hidden-state tensors of width 64.
2. Capture is bit-identical across two consecutive calls.
3. Non-finite activations and over-length sequences are rejected, with nothing persisted.
4. `ModelProvider` and `RepresentationExtractor` contract tests pass.
5. Tokenizer limitations are documented in code and referenced by the report path.

**Risks.** Determinism broken by thread count or seed leakage (mitigated: explicit configuration and a
repeat-capture assertion); the OOD tokenizer being quietly forgotten (mitigated: limitation text is required
in the report builder from M9 and asserted by a test).

**Blocked by.** M2 (statistics for representation stats) and M1 (registry, artifact store).

---

### M4 - Latent mapping and declarative adapters

**Scope.** Adapter entity + signed manifest + safetensors store, `identity`/`affine`/`orthogonal`/
`cca_projection`/`mlp_shallow`, parameter budget as a schema constraint, held-out evaluation, `NO_GAIN`
verdict, fingerprint-drift rejection, operator activation gate.

**Exit criteria.**
1. `AC-16`..`AC-18` `PASS`.
2. All five adapter types load from manifests only; no code execution path from an artifact.
3. Applying an adapter with a mismatched `src_dim` or drifted fingerprint is rejected before any write.
4. An adapter that does not beat identity is `NO_GAIN` and cannot be activated.
5. Adapter contract tests pass.

**Risks.** The 64 -> 64 width coincidence making mapping look easy (R-09; mitigated: identity baseline must
lose, and a synthetic width break is tested); MLP overfitting on tiny n (mitigated: held-out split and budget).

**Blocked by.** M3 and M2.

---

### M5 - Datasets, baselines, decoding and benchmarks

**Scope.** `SPS-1` (12 families x 32, fixed 12-byte items), `ByteCorp-1` (4 x 512), `Perturb-1`; baselines
B1-B6; ridge/linear probe decoder with ranking and calibration; benchmark orchestration emitting M-01..M-17
with bootstrap CIs; SVG figure data.

**Exit criteria.**
1. `AC-19`, `AC-20` `PASS`.
2. Dataset generation is deterministic and hashes are stable across processes.
3. All six baselines run in the same split and seed for every reported cell.
4. The shuffled-label control sits at chance and is retained, not discarded.
5. Every metric carries `n` and a 95% CI; no figure requires a plotting library.

**Risks.** Leakage between train and test via near-duplicate byte strings (mitigated: instance-disjoint and
family-disjoint reporting, B6 control); chance-level results being read as failure of the code rather than of
the hypothesis (mitigated: `REFUTED` is defined as a valid outcome).

**Blocked by.** M4, M2.

---

### M6 - JCLP protocol

**Scope.** Canonical JSON with float ban, envelope v1 with validation and rejection codes, Ed25519 signing and
key registry, nonce cache and freshness window, `LocalTransport`, outbound pipeline, message endpoints,
protocol integration and property tests.

**Exit criteria.**
1. `AC-21`..`AC-25` `PASS`.
2. Canonical bytes are invariant to key order; a float in an identity field raises `CanonicalizationError`.
3. Tampered payload -> `SignatureInvalid` + `HIGH` event; replayed envelope -> `REPLAY_DETECTED` pre-load.
4. No tensor is loaded before structure, freshness, integrity and signature have passed (asserted by order
   tests).
5. Audit chain entry exists for every accepted message with a correct `prev_entry_hash`.

**Risks.** Canonicalization edge cases (mitigated: float ban removes the hardest class; property tests over
key orderings); nonce table growth (bounded by TTL window plus a maintenance command, never auto-delete of
audit data); clock skew between sender and receiver on the same host (injectable clock, no network time).

**Blocked by.** M5, M1.

---

### M7 - Defense engine (DEPENDENCY-GATED)

**Scope.** `IntegrityVerifier` with immutable verification order, security events, append-only audit chain with
triggers, anomaly detector with five attributed features and `target_fpr` calibration, trust scoring with
decay/probation/quarantine, deny-by-default policy engine, inbound pipeline, forensics export and offline
verify, layering enforcement.

**Entry gate (blocking, all required).**
1. `JC-065` `- [x]`: protocol pipeline green and audit chain linked.
2. `JC-062`, `JC-063` `- [x]`: signature and freshness paths verified.
3. Every threat `T-01`..`T-10` in `SECURITY_MODEL.md §5` has an assigned test file in the tree.
4. The layering rule is provable: `defense/` imports nothing from `decoding/` or `latent_mapping/`.

Starting M7 before these hold is a protocol violation and must be reported to `@architect`, not worked
around.

**Exit criteria.**
1. `AC-26`..`AC-31` `PASS`.
2. Threat catalogue `T-01`..`T-10` each has a passing executable test (deterministic harness, 0 false accepts).
3. Deny-by-default verified with an empty rule set and with a single allow rule.
4. Anomaly detector reports TPR/FPR at the pre-registered budget and names the dominant feature.
5. Audit chain rejects `UPDATE`/`DELETE` and detects out-of-band tampering at the first invalid `seq`.
6. Zero `CRITICAL`/`HIGH` open findings introduced in this milestone.

**Risks.** Detector thresholds tuned on the same data they are evaluated on (mitigated: calibration on a
disjoint split, pre-registered `target_fpr`); policy engine accidentally consulting payload-derived fields
(mitigated: purity test plus `test_payload_fields_cannot_widen_decision`); audit chain giving false confidence
against root (documented residual R-02).

**Blocked by.** M6 (+ JC-062, JC-063 specifically).

---

### M8 - API completion and dashboard craft (DEPENDENCY-GATED)

**Scope.** Remaining routes and schemas, API hardening (OpenAPI completeness, 422 field detail, rate limits,
CSP/headers, CORS off, zero-leak errors), buildless dashboard foundation (tokens, store, router, `api.js`,
primitives), five views with three states each, and the `@ui-artisan` craft pass.

**Entry gate (blocking, all required).**
1. `JC-075` `- [x]`: the defense decision contract (`decision`, `reason`, `matched_rule`, feature attribution)
   is test-verified - the dashboard must not render security states the backend does not guarantee.
2. `JC-018` and `JC-074` `- [x]`: error envelope and role gate frozen.
3. Design tokens in `ARCHITECTURE.md §5` are final; no token may be added to make one view convenient.

**Exit criteria.**
1. `AC-32`..`AC-34` and `UI-01`..`UI-08` `PASS`.
2. Every data view has skeleton, empty (with working CTA) and recoverable error states.
3. No horizontal scroll at 375/768/1440 px; tables collapse to cards below 768 px.
4. Measured WCAG AA contrast for all token pairs; keyboard operability with visible focus.
5. Zero external requests at runtime; decoded text rendered escaped.
6. `@ui-artisan` sign-off recorded in `ITERATION_LOG.md`.

**Risks.** Visual drift without a framework (mitigated: fixed component inventory and token contract);
over-dense telemetry tables becoming unreadable at 375 px (mitigated: card collapse pattern); the UI implying
confidence the data does not have (mitigated: every metric must show `n` and CI).

**Blocked by.** M7.

---

### M9 - Experiments, manifests and Etapa 1 execution

**Scope.** Experiment definition and single-slot runner, reproducibility manifest builder and rerun verifier,
`EXP-S1-001` end-to-end (capture v7/v8, both splits, five adapters, baselines, H1/H2 statistics), report
generation with mandatory limitations, defense evaluation inside the experiment, immutable `EXPERIMENT_LOG`
entries.

**Exit criteria.**
1. `AC-35` `PASS`: reruns share `config_hash`, `dataset_hashes`, `model_fingerprints`; deterministic metrics
   are bit-identical.
2. The report contains all baselines, CIs, negative controls and the eight mandated limitations.
3. `EXP-S1-001` completes within the 15-minute budget at <= 3.0 GiB peak RSS.
4. A Stage-1 verdict (`DEMONSTRATED` / `REFUTED` / `INCONCLUSIVE`) is recorded with the deciding statistic.
5. `EL-002+` entries are appended with real manifest hashes; EL-001 is unedited.

**Risks.** Runtime overruns on 4 cores (mitigated: budget tested in M10, and the design uses closed-form fits
rather than iterative training except for the bounded MLP); a `REFUTED` outcome being treated as project
failure (mitigated: protocol §12 makes refutation a deliverable); manifest drift after a config edit
(mitigated: resolved-config snapshot hashed at run start).

**Blocked by.** M8, plus M2-M5 for the analysis machinery.

---

### M10 - Hardening, acceptance and release gate

**Scope.** Full offline suite, security tooling execution and `SECURITY_AUDIT.md` population, coverage floors
and the regression suite, performance budget suite, final documentation, Exit Gate closure.

**Exit criteria (Exit Gate - all mandatory).**
1. All 35 `AC-XX` `PASS`; all 8 `UI-XX` `PASS`.
2. `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85` passes, with 95% on
   `protocol,defense,provenance,trust,policy,forensics`.
3. `bandit -r src` and `pip-audit --offline` clean; secret scan clean.
4. `SECURITY_AUDIT.md`: 0 `CRITICAL`, 0 `HIGH` open; sign-off `APPROVED` by `@redteam-auditor`, verified by
   `@qa-verifier`.
5. Performance budgets in `SPEC.md §6.4` met within +20%.
6. `README.md` reproduces clean-checkout -> Stage-1 run offline, using only documented commands.
7. All `TASKS.md` items `- [x]`; no `- [!]` remains; `EXPERIMENT_LOG.md` and `ITERATION_LOG.md` current.

**Risks.** Coverage chasing producing meaningless tests (mitigated: acceptance criteria are behavioural, and
the security modules have threat-mapped tests); a late security finding forcing a redesign (mitigated: the
threat model was written before the code and each threat has a planned test file); documentation rot
(mitigated: `JC-104` has an executable docs contract test).

**Blocked by.** M9.

---

## 3. STAGE GATE ALIGNMENT

| Research stage | Milestones that must be complete | Gate document |
| :--- | :--- | :--- |
| **Etapa 1** (same-family, v7 -> v8) | M0-M9 complete, M10 exit criteria met | `SPEC.md §7`, `EXPERIMENT_LOG.md` verdict entry |
| **Etapa 2** (cross-architecture) | Etapa 1 + a real second-architecture checkpoint + adapter schema v2 | `SPEC.md §7`, new ADRs |
| **Etapa 3** (multimodal) | Etapa 2 + a real multimodal encoder + per-modality threat model | `SPEC.md §7`, new ADRs |

Etapa 2 and 3 are **BLOCKED on artifact availability**, not on effort. No milestone in this roadmap can
unblock them; only a real local model can. Presenting a synthetic substitute as a cross-architecture result is
prohibited by `SPEC.md §1.2` and `RESEARCH_PROTOCOL.md §6`.

---

## 4. CRITICAL PATH AND PARALLELISM

```text
M0 -> M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 -> M8 -> M9 -> M10
                 \-> (stats feed M5)      \-> (signing feeds M7)
```

- The chain is effectively serial: each milestone's contract tests are prerequisites for the next. This is
  deliberate for a single-writer research platform.
- The only legitimate parallelism is authoring documentation and test fixtures while a previous milestone's
  verification runs - never two milestones of feature code at once.
- M7 and M8 are hard-gated; a circuit breaker in M6 therefore blocks three milestones. This is why the
  protocol milestone is budgeted conservatively.

---

## 5. WHAT SUCCESS LOOKS LIKE

| Outcome | Interpretation | Still a success? |
| :--- | :--- | :--- |
| H1 and H3 `DEMONSTRATED`, replicated across seeds | Same-family micro-models share an alignable, decodable structure under our tokenizer | Yes - a methods contribution, with heavy caveats |
| H1 `DEMONSTRATED`, H3 `REFUTED` | Geometry aligns but structure is not linearly decodable | Yes - a specific, publishable negative on decodability |
| H1 `REFUTED` with B1 matching | The apparent alignment was architectural, not learned | Yes - the control did its job; this is a strong negative result |
| All hypotheses `REFUTED` | Micro-models show no transferable structure at this scale | Yes - the platform, the defense engine and the negative result are all delivered |
| Any defense control bypassed by a catalogued attack | A security defect | No - blocks release until fixed |

**Definition of a bad outcome:** an over-claim. A report that says "models communicate through a universal
latent language" is a failure regardless of the metrics.


---

## CIERRE DE IMPLEMENTACIÓN (2026-12-15) — estado real

- M0–M9: implementados, probados y ejecutados (`EXP-S1-001` = EL-002, estado `EXPERIMENTAL`).
- M10: compuertas ejecutadas (offline, seguridad, rendimiento, documentación, aceptación).
  - Cobertura global ≥ 85 %: **PASS**.
  - Cobertura de módulos críticos de seguridad objetivo 95 %: **PARCIAL** (por debajo del objetivo; deuda
    técnica declarada en `ITERATION_LOG.md`; no se oculta ni se simula).
  - `pip-audit` offline: herramienta sin modo offline; se documenta el límite y se ejecutan los controles
    offline sustitutos (locks hash-pinned, escaneo de dependencias prohibidas, bandit, secret scan).
- M7/M8 (cross-architecture / multimodal): **blocked** por ausencia de artefactos locales; no se simulan.
- Resultados científicos: H1 `REFUTED`, H2 `SUPPORTED` (solo geométrico), H3 `REFUTED`, H5 `NOT_SUPPORTED`,
  H6 `SUPPORTED_WITHIN_THREAT_MODEL`; todos `EXPERIMENTAL` y con las ocho limitaciones obligatorias.
