# DECISION LOG (ARCHITECTURAL DECISION RECORDS)

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Purpose:** Binding decisions with context, consequences and review triggers. An ADR is not a preference;
  it is a constraint that code and tests must satisfy.
- **Status of the set:** `ACCEPTED` (v1, CPU-only profile). ADR-001..ADR-006 are mirrored in
  `ARCHITECTURE.md §7`; ADR-007 and ADR-008 are referenced there and fully specified here.
- **Change rule:** an ADR may only be superseded by a new ADR that names it (`supersedes: ADR-00X`) and
  explains what was wrong. Silent divergence is a specification violation.
- **Last Updated By:** `@architect`

---

## ADR-001 - CPU-only execution profile

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

The host is a Kali GNU/Linux 2026.4 laptop with an Intel i5-8250U (4 physical cores, 8 threads), 15 GiB RAM,
12 GiB swap and **no CUDA-capable GPU** - only an Intel UHD 620 iGPU that PyTorch cannot use for this
workload. The verified torch build is `2.15.0` (cu132), which imports and runs on CPU with no device present.
Any GPU code path would be untestable on this machine, and an untested path that is claimed to work is a
fabrication.

### Decision

Ship exactly one profile: `cpu`. Pin `torch.set_num_threads(min(4, os.cpu_count()))`, default 4. All
performance budgets in `SPEC.md §6.4` are measured on this host. No device-selection API, no autocast, no
mixed precision, no multi-GPU orchestration, no CUDA-only kernels, and no `cuda` branch in any module.

### Consequences

- Every latency and memory claim is honest and reproducible on the target hardware.
- Stage-1 subjects must remain micro-models (2.6M params); this is a scope driver, not a limitation to
  apologize for.
- A future GPU profile is a new ADR and must be measured on real hardware; it may not be a config flag that
  silently changes numerics and invalidates manifests.
- Determinism improves: a single numeric profile removes a whole class of "works on my device" differences.

### Review trigger

A host with a CUDA device is available **and** a researcher requests a GPU profile with a concrete need that
CPU cannot meet within 5x the current budget.

---

## ADR-002 - Python 3.12.16 managed by uv, offline resolution only

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

The system Python is `3.14.10`, but the verified wheel set (torch 2.15.0, transformers 5.25.0, numpy 2.5.5,
scipy 1.18.1, and the rest) was validated against **3.12.16**. The uv cache holds ~11 GiB of exactly these
packages and an offline install has been demonstrated. The project must run with zero network access,
including during setup, because the research claim depends on the environment being reconstructible later.

### Decision

`pyproject.toml` declares `requires-python = ">=3.12,<3.13"`. Two hash-pinned lockfiles are committed and
authoritative: `requirements.lock` and `requirements-dev.lock`, produced by
`uv pip compile --offline --generate-hashes`. The only supported install command is `bash scripts/bootstrap.sh`,
which creates the venv at `$JC_VENV` (default `$HOME/.venvs/john-connor`, **outside the exFAT repository**)
and installs with `uv pip sync --offline --link-mode copy`. `uv pip install` from the network is prohibited in
all scripts, docs and tests, and `uv run` is not used by scripts (`scripts/py` / `scripts/jc` are the
entrypoints). The environment manifest (`jc env --json`) records every exact version and the lockfile hash, and
is written into every run manifest.

### Amendment (2026-12-11, verified by `ENVIRONMENT_AUDIT.md §1`)

Two assumptions in the original decision were falsified and corrected:

1. **`uv.lock` is not obtainable offline here.** `uv lock --offline` cannot complete universal resolution: the
   uv cache stores extracted wheel metadata for `sqlalchemy==2.1.8` but not the original wheel that a universal
   lock requires. `uv pip compile --offline --generate-hashes` succeeds and produces platform-specific,
   hash-pinned lockfiles, which are what the project ships. A universal lock would be regenerated only on a
   host with network access, and is explicitly not a build requirement.
2. **The venv cannot live in the repository.** The project volume is exFAT, which refuses the symlink that
   `uv venv` creates (`.venv/bin/python`). `python -m venv --copies` also fails on `lib64 -> lib`. The venv
   therefore lives on a POSIX filesystem, overridable via `JC_VENV`, and installation uses
   `--link-mode copy` because exFAT cannot host hardlinks.

### Consequences

- A missing package is a hard failure, never a silent download - which is the desired behaviour for a
  reproducibility claim.
- Upgrading Python (e.g. to 3.13) requires a fully populated offline cache for the new ABI and a new ADR,
  because wheel availability is the actual constraint, not language features.
- Documentation must never show a network install; doing so would be a defect in `README.md`.
- `uv` becomes a build-time dependency of the research; pinning its version matters and is recorded.

### Review trigger

A required package has no 3.12 wheel in the cache, or Python 3.12 reaches end-of-life and a full offline
cache for a newer interpreter is verified.

---

## ADR-003 - Native NumPy/SciPy mathematics; no ML convenience libraries; SVG charts

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

`scikit-learn`, `matplotlib`, `plotly` and `umap-learn` are **not available offline**. Beyond availability,
this project's entire epistemic value rests on metrics being explicable: a reader must be able to check the
CKA formula, the Procrustes constraint, the bootstrap resampling unit and the ECE binning. A library call
hides all of that behind versioned defaults.

### Decision

Implement in `representations/` with NumPy/SciPy only:

- PCA/SVD with explained-variance ratios and principal angles
- Linear and RBF CKA
- SVCCA (99% variance retention) and CCA
- Orthogonal Procrustes with an explicit reflection policy
- k-means with native k-means++ initialization and monotone-inertia guarantee
- Percentile bootstrap (instance-level resampling), paired bootstrap, two-sided permutation tests,
  Holm-Bonferroni correction, Cliff's delta, 10-bin ECE

Every implementation is validated against an analytic reference within `1e-8` and against property tests
(`tests/property/`). Figures are hand-built: SVG for axes/bars/heatmaps, Canvas 2D for the latent scatter.
No plotting library is added, ever, even if one becomes available.

### Consequences

- Every number in a report can be traced to a formula in the repository and a test that pins it.
- We own more code and more tests; bugs are our bugs, but they are visible bugs.
- Hand-built charts require a small "nice numbers" tick algorithm and manual axis work - a real cost that
  `@ui-artisan` must absorb.
- Performance is adequate at our scale (n <= ~20k vectors) because everything is vectorized; if it ever is
  not, the fix is an algorithm change with a benchmark, not a new dependency.

### Review trigger

A metric becomes computationally infeasible with vectorized NumPy at the declared data scale (then: implement
a better algorithm, still natively).

---

## ADR-004 - Buildless ES2022 + CSS dashboard served by FastAPI

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

Node.js `v22.14.0` is installed, but **npm, pnpm, yarn and bun are all absent**, and network access is
forbidden. A React/Vite/Next dashboard is therefore not merely undesirable - it is impossible to build on
this machine. The dashboard is an instrument panel for a defense engine: it must be auditable, dependency-free
and immutable-by-deployment.

### Decision

- Pure ES2022 modules (`import`/`export`), `customElements` web components, `fetch` + `AbortController`,
  hash routing. No JSX, no TypeScript, no transpiler, no bundler, no `node_modules`.
- Hand-authored CSS in a contractual cascade: `tokens.css -> base.css -> layout.css -> components.css`.
- Served by FastAPI `StaticFiles` at `/`, same origin as the API. No separate dev server.
- Zero external requests at runtime: no CDN fonts, no icon packs, no analytics. Icons are inline SVG paths.
- A strict CSP is achievable precisely because nothing is inlined or bundled:
  `script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`, no `unsafe-eval`.

### Consequences

- The deployed artifact *is* the source: what a reviewer reads is what runs. This is a security property, not
  only a convenience.
- No supply chain: zero npm packages means zero npm CVEs and no lockfile drift in the UI layer.
- We forgo framework ergonomics. Component reuse must be disciplined; the fixed inventory in
  `ARCHITECTURE.md §5` is the mitigation, and the token contract prevents visual drift.
- Browser baseline is "any engine from 2022 onward". No transpilation for legacy browsers, by design.

### Review trigger

A package manager becomes available **and** a concrete UI requirement cannot be met with the current
component inventory - which would still require a new ADR, because it weakens the auditability argument.

---

## ADR-005 - SQLite with WAL, single writer and an append-only audit chain

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

The deployment is one local user, one process, no concurrent multi-user load. The database is not the
bottleneck; **evidence integrity** is the requirement. Security decisions must be reconstructible after the
fact, and a mutable log is not evidence.

### Decision

- SQLite with `journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `foreign_keys=ON`.
- One writer; a SQLAlchemy session per request with explicit transaction boundaries in application services.
- Forward-only, transactional, idempotent migrations (`m0001_initial` creates 11 tables, indexes, `CHECK`
  constraints and triggers).
- `audit_chain` is append-only: `BEFORE UPDATE` / `BEFORE DELETE` triggers `RAISE(ABORT, ...)`.
- `artifacts` is write-once: `hash`, `path` and `size_bytes` are immutable after insert.
- One active experiment run at a time (single-slot scheduler) so that manifests cannot interleave state.
- Artifact writes are temp-file + atomic `os.replace`; a crash leaves no partial artifact.

### Consequences

- No database server to operate, no connection pooling complexity, no backup infrastructure.
- Write concurrency is irrelevant at this scale; the single-writer rule makes reproducibility stronger.
- The database file lives at `$JC_DATA_DIR/jc.db` on a **POSIX** filesystem. WAL relies on shared-memory
  locking and `-shm` mmap that exFAT does not provide reliably, and exFAT cannot express `0600`/`0700`; the
  verified project volume is exFAT, so placing the DB there would silently weaken both durability and
  evidence protection. Only immutable content-addressed blobs may use the exFAT volume.
- Tampering by root is **detectable, not preventable** - this is stated in the threat model as residual risk
  R-02 rather than hidden. Exported bundles held outside the DB are the compensating control.
- A future multi-user mode would require a different engine and a rewrite of the audit model; that is a new
  ADR and explicitly out of scope.

### Review trigger

Sustained write throughput becomes a measured bottleneck (it will not at this scale), or a multi-user
requirement appears with real authentication.

---

## ADR-006 - Integrity profile: Ed25519 + SHA-256 + canonical JSON

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none

### Context

A latent message must be attributable, tamper-evident and replay-resistant **without** a PKI, a certificate
authority, network time, or an HSM. The scale is tiny (a handful of local subjects), and the threat is a
compromised or malicious subject, not nation-state cryptography. Complexity here is risk: hand-rolled
protocols fail at exactly the edges people skip.

### Decision

| Element | Choice |
| :--- | :--- |
| Signature | Ed25519 (RFC 8032) via `cryptography`; 32-byte keys, 64-byte signatures |
| Integrity | SHA-256 over raw bytes; content addressing for every artifact |
| Signed bytes | Canonical JSON: UTF-8, keys sorted by UTF-16 code units, no insignificant whitespace |
| Float policy | **Floats are forbidden in identity-bearing fields**; statistics are quantized (micro-units or fixed 6-decimal strings) |
| Nonce | 128-bit `os.urandom(16)`, hex, `UNIQUE` in SQLite - the database is the replay oracle |
| Freshness | `issued_at` within `+/- 300 s`; `expires_at - issued_at <= 900 s` |
| Key storage | `$JC_DATA_DIR/keys/{subject_id}.key`, dir `0700`, file `0600`, git-ignored, never logged, **on a POSIX volume** (startup fails closed if the data root is non-POSIX) |
| Key id | first 16 bytes of `sha256(public_key)`, hex; public keys stored as `artifacts(kind='public_key')` |
| Rotation | manual, audited (`KEY_ROTATED`), old key retained for historical verification |

Deliberately absent: PKI, certificate chains, password-derived keys, network time, HSM, custom ciphers.

### Consequences

- Verification is offline, deterministic and fast; no time server and no trust anchor beyond local files.
- The float ban removes an entire class of canonicalization bugs (float formatting differs across languages
  and versions) at the cost of quantizing statistics before signing - a constraint that must be respected by
  every schema author.
- Key theft at rest is an accepted residual (R-02/R-13); 0600 is the only protection and the audit log records
  usage, not possession.
- Because nonce uniqueness lives in the database, losing the DB loses replay protection for the window -
  bounded by the 900 s max TTL, which is why that cap exists.

### Review trigger

A second host or a second user must verify signatures (then: key distribution becomes a real problem and
needs an ADR), or a signature verification bug is found (then: the profile is revised, and every historical
bundle must be re-verified).

---

## ADR-007 - Strict deny-by-default policy engine with externally derived decisions

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none
- **Related:** `SECURITY_MODEL.md §0, §4, §7`; requirement `REQ-32`, `REQ-38`.

### Context

The central risk of a latent-channel system is a category error: treating a representation as if it carried
authority. If a policy decision could be influenced by the payload (for example "the decoder is 0.99 confident,
so allow"), then a malicious sender can manufacture its own authorization - the system becomes a confused
deputy. Equally, an allow-by-exception design (rules that permit unless something is wrong) fails open on
every unanticipated case.

### Decision

1. **Deny by default.** With zero rules, or with no matching enabled rule, the decision is `DENY` with reason
   `NO_MATCHING_POLICY`. Allow requires an explicit, stored, versioned rule.
2. **External inputs only.** `PolicyRequest` is assembled from registry state, provenance status, trust state,
   signer key binding, adapter status, role, size and protocol version. Payload-derived values (anomaly score)
   may only be used to **narrow** a decision, never to widen it.
3. **Two-phase evaluation.** The pipeline evaluates before anomaly scoring (step 18) and again after (step 20).
   Step 20 can downgrade `ALLOW -> REVIEW|DENY`; it can never upgrade.
4. **Purity.** `evaluate(request, rules)` is a pure function: no clock, no I/O, no randomness. This makes it
   exhaustively testable and reproducible.
5. **Rules are data.** `match_json` is a declarative predicate, never executable code. No `eval`, no dynamic
   import, no callbacks from the database.
6. **Tie-breaking is conservative.** Equal priority resolves to the most restrictive effect.
7. **Every decision is explained and audited.** `explain(decision_id)` reproduces the matched rule id; each
   decision writes one `audit_chain` entry before the HTTP response is returned.
8. **Layer separation.** `defense/` must not import `decoding/` or `latent_mapping/`; enforced by an
   import-graph test. A decoder cannot vote on its own authorization.

### Consequences

- A fresh install denies everything until an operator enables a rule - annoying, and correct. The default
  policy set includes a deny-all baseline plus explicitly shipped, inspectable allow rules.
- Operators must think in rules rather than in code changes; this is the point, and it is auditable.
- The two-phase design doubles evaluation cost (microseconds) and forces the pipeline to represent an
  intermediate state explicitly.
- Some legitimate requests will be `REVIEW` rather than `ALLOW`; the UI must surface the reason and the
  feature attribution, which is why `@ui-artisan` may not hide decision reasons.

### Review trigger

A policy need arises that cannot be expressed as a declarative predicate (then: extend the predicate schema,
never allow code), or the layering rule must be broken for a legitimate reason (then: the security model is
wrong and must be revised first).

---

## ADR-008 - Micro-model pilot with a declared byte tokenizer

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none
- **Related:** `RESEARCH_PROTOCOL.md §1, §13`; `EXPERIMENT_LOG.md EL-000`.

### Context

The only locally available subjects are `moe_v2`..`moe_v8`: `Qwen2MoeForCausalLM`, `hidden_size = 64`,
2 layers, 16 heads, `vocab_size = 256`, 8 or 9 experts, ~2.6M parameters, **no tokenizer files**, and no
training record. They are three orders of magnitude smaller than any production model and of unknown
provenance. A tempting alternative is to declare the platform's value unprovable until a "real" model is
available - but that produces no science and no defensive artifact. Equally tempting is to treat a successful
alignment as evidence about LLMs generally, which would be a fabrication.

### Decision

1. **Proceed with a micro-model pilot as Stage 1**, explicitly framed as a *methods* contribution and a
   *defensive* contribution, not as a finding about LLM semantics.
2. **`JCByteTokenizer` v1** is the experimental instrument: deterministic identity map over bytes `0..255`,
   no special tokens, no normalization, documented limitations (no BPE, no subword, no vocabulary alignment
   with the subjects; possible out-of-distribution inputs).
3. **Permanent provenance status `EXPERIMENTAL`** for every subject until a signed manifest chains to a
   verifiable training record. Status is derived, never declared by the artifact.
4. **Mandatory limitations** in every report: micro-scale, unknown provenance, our-tokenizer-not-theirs,
   residual architectural difference (expert count), single host, small n, structural-not-linguistic
   "semantics".
5. **Falsification is a deliverable.** `H1`/`H3` may conclude `REFUTED`; the platform still delivers a
   verified, offline, tamper-evident measurement and defense stack.
6. **No substitution.** Stage 2 (cross-architecture) and Stage 3 (multimodal) stay `BLOCKED` until a real
   artifact exists; synthetic stand-ins are prohibited because they would manufacture a claim with no subject.
7. **No weight-level claims.** Because v7/v8 differ in expert count, all transfer is representation-level;
   weight merging is structurally impossible and must not be proposed.

### Consequences

- The project is immediately executable on the verified host, with real numbers and real failures, instead of
  waiting for resources that may never arrive.
- Effect sizes may be large and trivially explained (64 -> 64 width coincidence, shared lineage); the mandatory
  baselines B1/B3/B4 and the confounding notes are what keep the result honest.
- Reviewers may dismiss the scale; the mitigation is precision about what is and is not claimed, not volume.
- The byte tokenizer becomes a first-order validity threat that must appear in the limitations section of every
  report, not a footnote.

### Review trigger

A genuinely different architecture or a larger checkpoint appears locally with a verifiable provenance
manifest (then: Stage 2 entry criteria may be evaluated), or a subject's training record is recovered (then:
provenance status may be upgraded through the derived-status path, not by editing a field).


---

## ADR-009 - MILESTONE 0 harness scope: no fabricated fixtures

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none
- **Related:** `TASKS.md JC-006`, `SPEC.md §6.1 (NFR-01)`, `AGENTS.md §5`.

### Context

The Phase-0 backlog asked the test harness for an in-process ASGI client before any FastAPI application
exists. Shipping an application stub merely to satisfy a fixture would be a placeholder and would blur the
line between implemented and planned behaviour. At the same time, tests must not depend on the researcher's
external read-only checkpoints, and they must prove network isolation.

### Decision

1. The M0 harness provides: isolated data root, WAL SQLite connection, ephemeral Ed25519 keys, a deterministic
   synthetic safetensors checkpoint (2 layers, hidden 8, vocab 16), and a socket-denial fixture plus an
   opt-in session-wide guard (`JC_OFFLINE_TESTS=1`).
2. The ASGI client fixture is deferred to `JC-011`, when a real app factory exists. No application stub is
   created.
3. The synthetic checkpoint is a **registry fixture**, never scientific evidence, never loadable by
   `transformers`, and never presented as a model.

### Consequences

- The harness is fully tested by `tests/unit/test_offline_harness.py`, including determinism and tamper
  rejection.
- M0 evidence remains honest: what exists is tested; what does not exist is not mocked.

### Review trigger

The app factory lands (`JC-011`); the ASGI fixture is added there with real dependency overrides.


---

## ADR-010 - Derived media assets are reproducible and non-fabricated

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none
- **Related:** `README.md`, `scripts/build_media_assets.py`, `tools/media/`.

### Context

The project ships a technical report (PDF), a briefing video (MP4) and an audio essay (M4A). A README that
"looks scientific" can easily fabricate a waveform, a metric or a plot. The host has no ffmpeg binary and no
matplotlib/plotly offline, but `imageio-ffmpeg` and Pillow are available in the local cache.

### Decision

1. Brand diagrams (hero, concept map, defense flow, epistemic ladder) are hand-authored SVG generated by a
   committed script: no raster mockups, no placeholder screenshots.
2. The audio waveform is computed from the decoded PCM samples (380 buckets, p98 normalization) and the
   subtitle states the real duration and format. It is never decorative.
3. Video cards use real frames at fixed timestamps (00:03, 00:20, 05:00); the play badge and duration are
   drawn over the actual poster frame.
4. The report cover is rendered from page 1 of the real PDF with `pdftoppm`.
5. The media toolchain is isolated in `tools/media/` with its own hash-pinned lock; it is not a runtime
   dependency and `src/` never imports it.

### Consequences

- Assets are reproducible offline from the source media.
- Repository size grows by ~43 MiB (video + audio + PDF); acceptable for a research record, and no model
  weights are committed.
- A future re-recording only requires re-running the script with new source paths.

### Review trigger

The video or audio is replaced, or GitHub's media rendering policy changes.


---

## ADR-011 - Security-driven upgrade to `transformers 5.25.0`

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** the runtime version in ADR-001/ADR-002 (stack baseline), not their architecture
- **Related:** `SECURITY_AUDIT.md VULN-001`, `ENVIRONMENT_AUDIT.md §7.1`, `SPEC.md §0.1`.

### Context

`transformers==4.57.6` was the only version initially validated. At the MILESTONE 0 gate, `pip-audit`
reported six advisories (PYSEC-2025-217, 2026-2288/2289/2290/3929/4174) covering remote-code and
checkpoint deserialization paths. Although the platform never downloads models, never uses `Trainer`,
never calls `save_pretrained` or custom generation code, and rejects pickle, a known-vulnerable core
dependency cannot be the baseline of a security research project.

### Decision

1. Pin `transformers==5.25.0`; regenerate both hash-pinned locks offline.
2. Re-verify the real subject (`moe_v7`): loader, parameter count, hidden-state shapes and finiteness.
3. Re-run the complete gate: 192 tests, ruff, format, mypy strict, bandit, offline suite, `pip-audit`.
4. Keep compensating controls regardless of version: `local_files_only=True`, safetensors only, no
   remote code, no pickle, socket denial, no `Trainer`.
5. Record the upgrade as a security fix (VULN-001), not as a silent dependency bump.

### Consequences

- `pip-audit --local` reports **no known vulnerabilities** at M0.
- Transformers 5.x is a major line; the loader smoke test and all 192 tests pass, but any future model
  integration must re-run the same smoke test. A regression here blocks the milestone.
- The historical 4.57.6 measurements in `EXPERIMENT_LOG.md` remain valid as recorded observations; the
  current baseline is 5.25.0.

### Review trigger

A new advisory affects 5.25.0, or a subject model requires a different loader version. In either case the
upgrade path must preserve the offline lock and re-run the full gate.


---

## ADR-012 - Explicit composition root and OS-protected key storage

- **Status:** ACCEPTED
- **Date:** 2026-12-11
- **Supersedes:** none
- **Related:** `ARCHITECTURE.md §2.1-2.2`, `SECURITY_MODEL.md §8`.

### Context

The CLI and the HTTP API both need the same wired graph (settings, database, migrations, repositories,
artifact store, loader, registry, keys). Constructing it inside each adapter duplicates policy, creates
divergent PRAGMAs and risks a global engine. Separately, signing keys cannot live on the exFAT project
volume because it cannot express `0600`/`0700`.

### Decision

1. `src/john_connor/bootstrap.py` is the only composition root. `build_container(settings)` creates private
   directories on the POSIX data root, opens SQLite, applies forward-only migrations, and returns an
   immutable `ServiceContainer`; `close()` disposes the engine. Interface adapters receive the container.
2. No module-level engine, repository or registry exists. Tests inject `settings` and a `FixedClock`.
3. Ed25519 private keys are stored by `provenance/keys.py` under `$JC_DATA_DIR/keys` with directory `0700`
   and file `0600`, created atomically, and never printed or copied into the repository. On filesystems
   that silently ignore POSIX modes the manager fails closed instead of pretending the key is protected.
4. `provenance/keys.py` and `bootstrap.py` are added to the architecture tree; this ADR is the documented
   reason for the structural addition.

### Consequences

- CLI and API cannot drift in wiring or migration behaviour.
- Key material is protected by the OS on a filesystem that supports it; the exFAT volume holds only
  immutable, hash-verified artifacts.
- A future process-per-request server must build one container per process, not per request.

### Review trigger

A second runtime (worker, scheduler) appears, or keys must be delegated to an external KMS (explicitly out
of scope for the local v1).


---

## ADR-013 - Pipeline entrante, bundles forenses y evaluación defensiva sin auto-autorización

- **Status:** ACCEPTED (2026-12-15)
- **Context:** JC-075/080/094 requerían componer verifier, política, anomalía y evidencia sin que el
  payload pudiera ampliar su propia autorización ni que el pipeline escribiera estado de gobernanza.
- **Decision:** `DefensePipeline.evaluate` es de solo lectura sobre `policies`/`trust_policies`: emite
  decisión, evento y entrada de auditoría; la anomalía se evalúa solo tras un ALLOW previo y se
  reinyecta como señal que únicamente puede estrechar. El decoder queda fuera del grafo de imports de
  `defense/` (test de capas). Los bundles forenses son directorios inmutables con `payload.json` +
  `manifest.json` y verificador offline sin SQLite; se documenta que la cadena de hashes no es firma.
- **Consequences:** T-07 se cumple estructuralmente; una decisión ALLOW no implica entrega si la
  anomalía o la política posterior la estrechan. La evaluación Perturb-1 de EL-002 resultó
  `NOT_SUPPORTED` y se conserva como resultado negativo.

## ADR-014 - Cobertura de seguridad: objetivo 95 % no alcanzado, deuda declarada

- **Status:** ACCEPTED (residual debt, 2026-12-15)
- **Context:** La compuerta global de cobertura ≥ 85 % se cumple (87.6 % antes de las últimas pruebas).
  El objetivo de 95 % para `protocol, defense, provenance, trust, policy, forensics` no se alcanzó tras
  añadir pruebas adversariales de validación, export/verify y pipeline.
- **Decision:** No se usa `omit`, `pragma: no cover` ni exclusiones artificiales para inflar la cifra.
  Solo se excluyen líneas no ejecutables `...` de Protocols y bloques `TYPE_CHECKING`. La brecha se
  registra en `TASKS.md` (JC-102 en progreso), `ITERATION_LOG.md` y `IMPLEMENTATION_STATUS.md`.
- **Consequences:** El Exit Gate completo queda condicionado a cerrar JC-102; el resto de compuertas
  (ACs, UI, seguridad 0 CRITICAL/HIGH, offline, rendimiento, documentación) se reportan por separado.
