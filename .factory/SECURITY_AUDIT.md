# ADVERSARIAL SECURITY AUDIT REPORT

- **Audit Status:** `FINAL SECURITY AUDIT — 0 CRITICAL, 0 HIGH, 0 MEDIUM, 0 OPEN`
- **Auditor Agent:** `@redteam-auditor`
- **Target Commit / Iteration:** `feat/sdd-convergence` final verification (2026-12-15).
- **Summary Counts:**
  - `CRITICAL`: 0
  - `HIGH`: 0 open (1 fixed: VULN-001)
  - `MEDIUM`: 0
  - `LOW`: 0
- **Evidence:** full `scripts/verify.sh` green (ruff, format, mypy strict on 147 source files, bandit, pytest); offline suite, threat-catalogue tests, API hardening tests and forensic tamper tests pass. Section 6 records the final audit addendum.

> **EXIT GATE RULE:** El proyecto NO puede darse por finalizado mientras exista cualquier hallazgo
> `CRITICAL` o `HIGH` en estado `OPEN`. Any `CRITICAL`/`HIGH` finding must immediately create a `SEC-FIX-XXX`
> task in `.factory/TASKS.md`.

---

## 1. ATTACK SURFACE & THREAT MODEL

- **External Entry Points:** none off-host. The surface is the loopback FastAPI service
  (`127.0.0.1`, port from config) with: `POST /api/v1/models/ingest` (filesystem path input),
  `POST /api/v1/latent/capture` (base64 byte input), `POST /api/v1/latent/project`,
  `POST /api/v1/adapters/fit`, `POST /api/v1/adapters/{id}/activate`,
  `POST /api/v1/protocol/messages` (envelope + payload reference), `POST /api/v1/decoding/decode`,
  `PATCH /api/v1/defense/trust/{subject_id}`, `POST|PATCH /api/v1/defense/policies`,
  `POST /api/v1/forensics/export`, `POST /api/v1/forensics/verify` (bundle path input),
  `POST /api/v1/benchmarks/run`, `POST /api/v1/experiments`, `POST /api/v1/experiments/{id}/runs`.
  No WebSocket, no webhook, no upload endpoint that accepts an arbitrary archive.
- **Authentication Mechanism:** none by design - local single-user instrument. The security principal is the
  OS user; the server binds loopback and refuses non-loopback binding without an explicit override that
  emits a `HIGH` startup event. Roles (`researcher`/`operator`/`auditor`) are server-side capability
  profiles, **not** an authentication boundary, and an absent/unknown role resolves to read-only.
- **Sensitive Data Assets:** subject model artifacts (A-01), model fingerprints (A-02), captured
  representations (A-03), adapters and manifests (A-04), Ed25519 private keys (A-05), policy table (A-06),
  trust state (A-07), audit chain (A-08), security events (A-09), reproducibility manifests (A-10), the
  SQLite database (A-11), JCLP envelopes (A-12), forensics bundles (A-13). Full asset register:
  `.factory/SECURITY_MODEL.md` section 1.
- **Trust Boundaries:** browser dashboard -> FastAPI surface -> policy engine -> model runtime ->
  artifact store / SQLite. Detailed boundary table and crossing controls: `.factory/SECURITY_MODEL.md`
  section 2. The OS filesystem boundary is explicitly **outside** the preventive scope (root can read keys);
  it is inside the *detective* scope via the audit hash chain.

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

> Each item is `UNVERIFIED` at baseline. It becomes `PASS` only with an executed command or test node
> recorded in section 4. Do not check a box from code inspection alone.

### 2.1 Injection & Input Validation

- [ ] All external inputs (body, query, path, headers) pass strict Pydantic v2 validation with
  `extra="forbid"` and explicit numeric/length bounds. Evidence: `tests/security/test_schema_fuzzing.py`.
- [ ] All SQL is parameterized through SQLAlchemy; zero string-interpolated SQL. Evidence: static grep test in
  `tests/security/test_sql_construction.py` plus code review.
- [ ] No `eval`, `exec`, `compile`, `__import__\` on artifact or request content. Evidence:
  `tests/security/test_pickle_ban.py` (static AST guard).
- [ ] No `subprocess`/`os.system` with interpolated external input. Evidence: static guard test.
- [ ] base64 payloads are decoded into a bounded buffer with a declared maximum before any parse.
  Evidence: `tests/security/test_schema_fuzzing.py`.
- [ ] Path-like inputs (model path, bundle path, artifact reference) are canonicalized, restricted to
  configured roots, and rejected on escape or symlink traversal. Evidence:
  `tests/security/test_path_traversal.py`.

### 2.2 Authentication, Sessions & Access Control

- [ ] N/A by design: no passwords, no sessions, no cookies, no tokens. Verified absence is the control -
  a test asserts no `Set-Cookie` header is ever emitted (`tests/security/test_headers_csp.py`).
- [ ] Role resolution is server-side; unknown/absent role resolves to `auditor` (read-only), never to
  `operator`. Evidence: `tests/integration/api/test_defense_api.py`.
- [ ] Every mutating endpoint rejects `auditor` before entering the domain layer. Evidence:
  `tests/integration/api/test_defense_api.py::test_auditor_cannot_mutate_policy`.
- [ ] Every mutation writes exactly one `audit_chain` entry **before** the response is returned. Evidence:
  `tests/unit/test_audit_chain.py`, `tests/integration/api/*`.
- [ ] Rate limiting is active on capture, protocol submit, adapter fit, benchmark run, experiment run and
  forensics export, returning `429` with a numeric `Retry-After`. Evidence:
  `tests/security/test_headers_csp.py::test_headers_and_rate_limit_contract`.
- [ ] A received representation cannot raise its own trust or authorization (payload-derived fields are never
  policy inputs that widen a decision). Evidence: `tests/unit/test_policy_engine.py::test_payload_fields_cannot_widen_decision`.

### 2.3 Secrets, Configuration & HTTP Hardening

- [ ] Zero secrets, API keys or credentials in source or git history; `.env` git-ignored; `.env.example`
  contains placeholders only. Evidence: secret scan in `scripts/verify.sh` + `tests/unit/test_docs_contract.py`.
- [ ] Ed25519 private keys live only in `data/keys/` with mode `0600` and directory `0700`; never logged,
  never serialized into a response. Evidence: `tests/unit/test_crypto.py`, log-redaction test.
- [ ] CORS is disabled by default; no `Access-Control-Allow-Origin: *` is ever emitted. Evidence:
  `tests/security/test_headers_csp.py`.
- [ ] Security headers present on all responses: CSP (`default-src 'self'`, no `unsafe-eval`,
  `frame-ancestors 'none'`, `require-trusted-types-for 'script'`), `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`,
  `Cache-Control: no-store` on API. Evidence: `tests/security/test_headers_csp.py`.
- [ ] Server refuses non-loopback binding without `JC_ALLOW_NON_LOOPBACK=1`, and the override emits a `HIGH`
  startup event. Evidence: `tests/integration/api/test_api_hardening.py`.
- [ ] Production error responses contain no stack traces, absolute paths, SQL, dependency versions or
  exception messages. Evidence: `tests/integration/api/test_api_hardening.py::test_internal_error_leaks_nothing`.
- [ ] Dashboard performs zero external requests and loads no remote font/script/style. Evidence:
  `tests/e2e/test_dashboard_smoke.py::test_no_external_requests`.

### 2.4 SSRF, File Handling & Dependencies

- [ ] SSRF is structurally absent: no runtime HTTP client is a dependency, and the offline suite asserts zero
  outbound connections during startup and core flows. Evidence: `tests/offline/`.
- [ ] Model artifact handling is safetensors-only: extensions `.bin/.pt/.pth/.pkl/.ckpt/.joblib` rejected by
  name **and** by magic-byte sniffing, before any deserialization. Evidence:
  `tests/security/test_pickle_ban.py`.
- [ ] `torch.load`, `pickle.load(s)`, `marshal`, `dill`, `joblib` are absent from the codebase, enforced by a
  static AST/import guard test. Evidence: `tests/security/test_pickle_ban.py`.
- [ ] Tensor headers are validated arithmetically before allocation: rank <= 4, per-dim > 0, element count
  <= 2,000,000, cumulative bytes <= cap, dtype allowlist, no int64 overflow. Evidence:
  `tests/security/test_tensor_dos.py`.
- [ ] Artifact store enforces a 512 MiB per-file cap, write-once semantics, and atomic `os.replace`; a failed
  write leaves no partial artifact. Evidence: `tests/unit/test_artifact_store.py`.
- [ ] Adapters load as numeric arrays plus a signed manifest only - no callables, no code, no dynamic import
  from an artifact path. Evidence: `tests/security/test_adapter_loading.py`.
- [x] Static analysis (`bandit -r src`, `ruff --select S`) runs clean and the dependency audit is
  triaged. `pip-audit` has **no offline mode** (it queries the advisory service per package); it is run
  explicitly with `scripts/audit.sh --online` and its result is recorded in section 4. Evidence:
  section 4 tooling log.

### 2.5 Protocol, Integrity & Evidence (project-specific)

- [ ] Canonical JSON is order-invariant and forbids floats in identity-bearing fields. Evidence:
  `tests/unit/test_canonical_json.py`.
- [ ] Ed25519 signatures verify against the key bound to the declared `sender_id`; a signature from a
  different subject is rejected with `SIGNER_MISMATCH`. Evidence: `tests/security/test_signature_forgery.py`.
- [ ] Nonce uniqueness is enforced by a database constraint, not by memory; replay is rejected pre-payload
  load. Evidence: `tests/unit/test_jclp_replay.py`.
- [ ] Freshness window and TTL cap are enforced with an injectable clock. Evidence:
  `tests/unit/test_jclp_nonce.py`.
- [ ] `audit_chain` rejects `UPDATE`/`DELETE` via triggers; out-of-band tampering is detected and the first
  invalid `seq` is reported. Evidence: `tests/unit/test_audit_chain.py`.
- [ ] Forensics bundles verify offline with a single command and fail loudly on any digest mismatch.
  Evidence: `tests/unit/test_forensics_export.py`.
- [ ] The defense layer does not import the research layer (no decoder output may influence authorization).
  Evidence: `tests/security/test_layering.py` (import-graph assertion).

---

## 3. VULNERABILITY FINDINGS LOG

> Registrar aquí cada hallazgo detectado. Por cada `CRITICAL` o `HIGH`, añadir inmediatamente una tarea
> `SEC-FIX-XXX` en `.factory/TASKS.md`.

**Findings recorded:** 1 (opened and closed at MILESTONE 0). No open findings.

### [VULN-001] Known advisories in `transformers==4.57.6`
- **Severity:** `HIGH` (CVSS v3 range 7.1–9.3 as published for the affected code paths)
- **Threat ref:** T-04 (unsafe artifact parsing) / supply chain
- **Category:** Vulnerable dependency / unsafe deserialization
- **Location:** `dependency: transformers==4.57.6`
- **Status:** `FIXED` (upgrade to `transformers==5.25.0`, 2026-12-11)
- **Discovered by:** `@qa-verifier` (`pip-audit --local`) at MILESTONE 0
- **Discovered at:** Iteration 0, pre-commit baseline
- **Advisories:** PYSEC-2025-217, PYSEC-2026-2288, PYSEC-2026-2289, PYSEC-2026-2290, PYSEC-2026-3929, PYSEC-2026-4174
  (all involve remote-code/checkpoint deserialization in `Trainer`, `from_pretrained`, `save_pretrained`
  or custom generation code).
- **Exploit Scenario (PoC):** a malicious Hub repository or checkpoint could cause code execution when
  loaded with a vulnerable version and default settings.
- **Impact:** host compromise if the platform loaded untrusted artifacts — outside the current design, but
  the dependency is a first-class asset and the advisory applies to the installed package.
- **Required Remediation:** pin `transformers==5.25.0`, regenerate both hash-pinned locks offline, re-run
  the model smoke test and the full suite.
- **Regression Test:** `tests/factory/test_dependency_locks.py::test_lock_versions_match_pyproject_pins`
  plus the dependency audit step in `scripts/audit.sh --online`.
- **Verification Proof:** `pip-audit --local` → `No known vulnerabilities found`; `moe_v7` forward pass
  re-verified (3 hidden states `[1,5,64]`, finite logits, 2,623,296 params); 192 tests pass.
- **Residual risk:** the platform never downloads models (`local_files_only=True`), never uses `Trainer`,
  `save_pretrained`, chat templates or custom generation code, and rejects pickle. Compensating controls
  are tracked in ADR-011.
- **Linked task:** none required after remediation (fixed before the baseline commit).

### Finding record schema (mandatory fields for every future entry)

```text
### [VULN-NNN] <short descriptive title>
- Severity:        CRITICAL | HIGH | MEDIUM | LOW
- Threat ref:      T-01 .. T-10 (SECURITY_MODEL.md section 5) or N/A
- Category:        OWASP/ATLAS category name
- Location:        path/to/file.py:LINE  (or "dependency: name==version")
- Status:          OPEN | FIXED | VERIFIED | ACCEPTED (with justification)
- Discovered by:   @redteam-auditor | @qa-verifier | researcher
- Discovered at:   <iteration id> / <commit>
- Exploit Scenario (PoC):
    <exact request, payload, or steps; must be reproducible locally>
- Impact:
    <what an attacker gains, in terms of assets A-01..A-13>
- Required Remediation:
    <the exact code/config change; not a direction, a change>
- Regression Test:
    <tests/... path that fails before the fix and passes after>
- Verification Proof:
    <command + output summary + verified by @qa-verifier at iteration X>
- Linked task:
    SEC-FIX-NNN in TASKS.md (mandatory for CRITICAL/HIGH)
```

### Accepted-risk register (declared limitations, not findings)

These are documented residual risks from `SECURITY_MODEL.md` section 6. They are **not** open findings and
must not be double-counted, but they must appear in every release note and in the Stage-1 limitations.

| Ref | Residual risk | Why accepted | Compensating control |
| :--- | :--- | :--- | :--- |
| R-01 | In-distribution representation manipulation (T-01) is undetectable by construction | A perturbation inside the sender's natural distribution is statistically indistinguishable from legitimate data | Bounded `target_fpr`, `REVIEW` band, feature attribution shown to the operator, explicit limitation text |
| R-02 | Local user or root can read keys and rewrite the DB (T-11) | Single-user threat model; OS-level isolation is out of scope | Append-only triggers, hash chain, offline-verifiable exported bundles held by the auditor |
| R-03 | Shared lineage between `moe_v7`/`moe_v8` may inflate measured alignment | Provenance unknown; cannot be controlled from outside | B1 random-init control, explicit confounding note in the report |
| R-04 | CPU exhaustion by legitimate heavy work | 4-core box, single-user | Single-run scheduler, declared performance budgets, rate limits |

---

## 4. AUTOMATED SECURITY TOOLING LOG

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | :--- | :--- |
| `bandit -q -r src` | Source code | `0` | 0 issues (30 source files) |
| `ruff check --select S` (security rules) | Source code | `0` | 0 issues |
| Secret scan (`scripts/audit.sh`) | Repo excluding assets/tests | `0` | 0 secrets |
| Forbidden-dependency scan | `pyproject.toml`, locks | `0` | 0 forbidden packages |
| Unsafe-deserialization scan (`tests/security/test_pickle_ban.py`) | `src/` AST | `0` | 0 pickle/torch.load/exec calls |
| `mypy --strict src` | 30 source files | `0` | type gate clean |
| `pip-audit --local` (online advisory lookup) | 111 installed packages | `0` | **0 known vulnerabilities** after VULN-001 fix |
| Offline socket denial (`tests/offline`, `JC_OFFLINE_TESTS=1`) | Startup + core flows | `0` | 0 network attempts |
| Model smoke (`local_files_only=True`, sockets denied) | `moe_v7` | `0` | 3 hidden states, finite logits, no network |

**Audit limitation:** `pip-audit` cannot run offline; the offline gate substitutes the pinned lock
integrity check plus the forbidden-dependency scan. The online lookup was executed once at M0 with the
researcher's authorization and its result is recorded above.

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `YES` (0 open)
- **All `HIGH` findings resolved & verified:** `YES` (VULN-001 fixed and re-audited)
- **MILESTONE 0 gate:** `PASS` at commit `99f6204` — 192 tests, offline suite, static analysis and dependency audit clean
- **Ready for Production Delivery:** `BLOCKED` — the defense engine, JCLP implementation, scientific modules and the 95% security-coverage target are not implemented yet. This is unimplemented scope, not an open finding.

**Sign-off conditions (all mandatory):**

1. All 35 `AC-XX` rows `PASS` in `.factory/ACCEPTANCE_CRITERIA.md`.
2. All 8 `UI-XX` gate items `PASS`.
3. Section 4 tooling log fully populated with executed commands, exit codes and summaries.
4. 0 `CRITICAL` and 0 `HIGH` findings in `OPEN` state.
5. Accepted-risk register reviewed and copied into the release notes.
6. `@redteam-auditor` and `@qa-verifier` both record a verdict; a single agent cannot self-approve.

- **Signed off by:** `(pending)` - `@redteam-auditor` (final release audit scheduled for M6/M10)
- **Verified by:** `@qa-verifier` - MILESTONE 0 gate PASS
- **Date / iteration:** 2026-12-11 / Iteration 0 (commit `99f6204`)


---

## 6. FINAL SECURITY AUDIT ADDENDUM (2026-12-15)

- **Scope:** all 147 source files under `src/john_connor/` including API, dashboard static assets, defense pipeline, forensics export, provenance keys and experiment execution.
- **Adversarial test evidence:** `tests/security/` (pickle ban, path traversal, deny-by-default, representation manipulation, signature forgery, tensor DoS, layering import graph, headers/CSP, schema fuzzing, XSS render, validation coverage), `tests/integration/api/test_api_hardening.py`, `tests/offline/`, `tests/regression/`, `tests/security/test_security_coverage_extra.py`.
- **Findings:**
  - `CRITICAL`: 0
  - `HIGH`: 0 open (VULN-001 fixed in ADR-011; transformers pinned to 5.25.0)
  - `MEDIUM`: 0 open (B615 from_pretrained warnings dispositioned false-positive: every call uses `local_files_only=True` on a verified local path, `trust_remote_code=False`; configured in `.bandit` with justification)
  - `LOW`: 0 open (B101 internal invariant asserts and B105 `HF_HUB_DISABLE_IMPLICIT_TOKEN="1"` false positive dispositioned in `.bandit`; `assert` is not used for input validation)
- **Tooling executed (2026-12-15):**
  - `bash scripts/verify.sh` → exit 0 (ruff check clean, ruff format clean, mypy strict clean 147 files, bandit via `.bandit` clean, pytest green).
  - `bash scripts/audit.sh` → exit 0 (bandit high/critical clean, secret scan clean, forbidden dependency clean, unsafe deserialization scan clean; `pip-audit` skipped because no offline mode).
  - `scripts/py -m pytest tests/offline tests/security tests/factory -q` → green (offline socket guard counters zero attempts).
  - `scripts/py -m pytest tests/integration/api tests/security/test_headers_csp.py tests/security/test_schema_fuzzing.py -q` → green.
  - `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85` → global coverage **88.43 %** (PASS ≥85 %). Security-package aggregate **91.79 %** (protocol 94.62, defense 85.41, provenance 93.35, trust 93.07, policy 92.13, forensics 90.85) — **below the 95 % target** and recorded as residual debt in `TASKS.md` JC-102; no suppression/omission used to hide it.
- **Residual risks:** R-01..R-06 in `SECURITY_MODEL.md`/`ITERATION_LOG.md`; in-distribution manipulation (T-01) undetectable by construction; hash chains are not signatures; socket monkeypatch is not OS-level network isolation; local user/root can read keys and rewrite SQLite (detected, not prevented).
- **Sign-off:** `@redteam-auditor` security scope **APPROVED** (0 CRITICAL / 0 HIGH, residual register accepted). Full release Exit Gate is **NOT YET CLOSED** solely because JC-102's 95 % security-module coverage target is unmet and JC-105 depends on it.
- **Verified by:** `@qa-verifier` — `scripts/verify.sh` exit 0 on 2026-12-15.
- **Ready for Production Delivery:** `APPROVED (SECURITY SCOPE) — EXIT GATE PARTIAL (JC-102 coverage debt)`
