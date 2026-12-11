# AGENTS.md — ATAQUE JOHN CONNOR FACTORY CONTRACT

This file binds every agent (orchestrator, architect, builder, ui-artisan, redteam-auditor,
qa-verifier) working on this repository. The global factory policy in
`~/.config/opencode/AGENTS.md` applies; this file adds project-specific, non-negotiable rules.

## 1. Mission and role

Build a **local, offline, reproducible scientific platform** for latent-representation communication
between AI models, together with an independent defensive engine. Evidence precedes claims; the
representation is not a credential; identity is not authority.

## 2. Specification-first development

1. Inspect before writing. Never overwrite working code without a logged decision.
2. Every feature must trace to a requirement (`REQ-XX`) and an acceptance criterion (`AC-XX`) in
   `.factory/SPEC.md`, and to a task (`JC-XXX`) in `.factory/TASKS.md`.
3. A task is `- [x]` only when its tests run and pass, typing/lint/build are clean, docs are updated,
   and evidence is recorded in `.factory/ITERATION_LOG.md`.
4. State lives on disk. After context compaction, re-read `.factory/TASKS.md` and resume at the first
   pending task; never redo verified work.

## 3. Scientific integrity (hard rules)

- Cite epistemic state explicitly: `HYPOTHESIS`, `PROPOSED`, `EXPERIMENTAL`, `DEMONSTRATED`,
  `REPLICATED`, `REFUTED`. Never present a hypothesis as a discovery.
- No fabricated metrics, no simulated experiment outputs, no cherry-picked results, no deletion of
  negative results.
- Every experiment records model/artifact/dataset fingerprints, versions, seeds, config, hardware,
  timestamps, exceptions and logs.
- Geometric similarity, dimensional compatibility, and decoder confidence are **not** semantic
  equivalence or correctness.

## 4. Security (hard rules)

- Runtime is offline: no network calls, no auto-download, no telemetry, no external API clients.
- **Never** deserialize pickle. Model artifacts are safetensors only; unknown-provenance artifacts are
  rejected. Adapters are declarative, versioned, hashed and signature-checked.
- All external input passes strict Pydantic schema validation with explicit size/shape/dtype bounds.
- Deny-by-default policy engine; a received representation can never grant itself authority.
- Sensitive actions require an explicit external policy decision and immutable audit events.
- No secrets in the repository. `.env` is git-ignored; `.env.example` contains placeholders only.
- `CRITICAL`/`HIGH` findings block completion and generate `SEC-FIX-XXX` tasks.

## 5. Engineering standards

- Python 3.12, strict `mypy`, `ruff` clean, `bandit` clean, zero `print()` in library code.
- Typed domain models; dependency injection; no global mutable state; no hidden side effects.
- No god classes, no circular imports, no business logic in API handlers.
- Explicit interfaces for `ModelProvider`, `RepresentationExtractor`, `RepresentationAdapter`,
  `SemanticDecoder`, `ProtocolTransport`, `IntegrityVerifier`, `AnomalyDetector`, `PolicyEngine`,
  `ExperimentRunner` — each with contract tests.
- Forbidden dependencies (unavailable offline): scikit-learn, matplotlib, plotly, umap-learn. Math is
  implemented with NumPy/SciPy; charts are hand-built SVG/Canvas. No npm-based build.
- Zero placeholders: no `TODO`, `FIXME`, stubs returning fake data, or truncated implementations in
  production paths.

## 6. Testing policy

- Minimum 85% global coverage; **95%** for security-critical modules
  (`protocol/`, `defense/`, `provenance/`, `trust/`, `policy/`, `forensics/`).
- Required suites: unit, integration, contract, property-based, security, reproducibility,
  performance, offline (socket-denied), regression.
- Every fixed defect gets a regression test. Every AC has an executable check.

## 7. Offline policy

- Install with `uv sync --offline`; the lockfile is authoritative.
- Tests must never touch the network. `tests/offline/` monkeypatches sockets and asserts zero
  outbound connections during startup and core flows.
- Models must already exist locally; the application never downloads them.

## 8. Stop conditions (ask the researcher)

Destructive data operations, missing external resources, unavailable dependencies, security-model
changes, contradictions between `.factory/` contracts, or undefined requirements. Do not invent
capabilities to avoid asking.

## 9. Definition of Done

See `.factory/ACCEPTANCE_CRITERIA.md` and `.factory/TASKS.md`. A milestone is done only when all its
tasks are `- [x]` with evidence, all mapped ACs pass, the build starts cleanly, security gates show
0 CRITICAL / 0 HIGH, and documentation is updated.
