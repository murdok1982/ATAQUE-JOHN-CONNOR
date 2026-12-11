# SECURITY MODEL (THREAT MODEL & DEFENSE CONTRACT)

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Document Role:** Normative. The defense engine is built to satisfy this document; `SECURITY_AUDIT.md`
  measures conformance to it.
- **Security Posture:** Local, offline, single-user, deny-by-default. Evidence over trust.
- **Status:** `LOCKED` v1 (CPU-only profile). Changes require an ADR in `DECISION_LOG.md`.
- **Last Updated By:** `@architect`

---

## 0. SECURITY PRINCIPLE

> **The representation is not a credential. Identity is not authority.**

A latent vector is untrusted input. The fact that it arrived inside a correctly signed envelope proves only
that a key-holder produced those bytes - not that the content is benign, semantically meaningful, correctly
mapped, or authorized. Every decision to *use* a representation is derived from data that lives **outside**
that representation: the registry, the provenance manifest, the trust store, the policy table and the audit
chain. No field inside an envelope, no tensor statistic, and no decoder confidence can widen its own
authorization (enforced by REQ-38 and the layering rule in `ARCHITECTURE.md` section 2.1).

---

## 1. ASSETS

| ID | Asset | Location | Why it matters | Impact if compromised |
| :--- | :--- | :--- | :--- | :--- |
| A-01 | Model artifacts (subject checkpoints) | read-only external dir | The scientific subjects; silent substitution invalidates every result | Fabricated science; irreproducible papers |
| A-02 | Model fingerprints | `models` table | The only link between a claim and the bytes that produced it | Provenance forgery becomes undetectable |
| A-03 | Captured representations | `artifacts`, `representations` | Primary experimental data | Results impossible to reproduce or verify |
| A-04 | Adapters + manifests | `adapters`, `artifacts` | Encode a claimed cross-model mapping | Attacker controls what model B "reads" |
| A-05 | Ed25519 private keys | `data/keys/` (0600) | Sign envelopes and manifests | Full impersonation of a subject |
| A-06 | Policy table | `policies` | Only source of authorization | Complete bypass of the defense gate |
| A-07 | Trust state | `trust_policies` | Reputation gating of subjects | Malicious subject becomes trusted |
| A-08 | Audit chain | `audit_chain` | Tamper-evident record of every decision | Incident reconstruction impossible |
| A-09 | Security events | `security_events` | Detection signal and incident timeline | Blindness to active attack |
| A-10 | Reproducibility manifests | `runs`, `artifacts` | Bind results to config/versions/seeds | Irreproducible or silent re-tuning |
| A-11 | Database file | `data/jc.db` | All of the above, at rest | Total loss of scientific integrity |
| A-12 | JCLP envelopes | `jclp_messages` | Provenance and freshness of every message | Replay and attribution ambiguity |
| A-13 | Forensics bundles | `artifacts(kind='bundle')` | Evidence handed to an auditor | Corrupted evidence, false exoneration |

---

## 2. TRUST BOUNDARIES

```text
[ B1 ] Browser (dashboard, same origin, no session)
          |
          |  HTTP over loopback only (127.0.0.1), CSP default-src 'self'
          v
[ B2 ] FastAPI surface: schema validation, size caps, rate limits, role resolution
          |
          |  typed application service calls only (no raw SQL, no raw tensors)
          v
[ B3 ] Policy engine: deny-by-default, pure function of (request, rules)
          |
          |  decision required before any payload use
          v
[ B4 ] Model runtime: transformers + torch, safetensors only, no network
          |
          |  content-addressed artifacts, verified digests
          v
[ B5 ] Artifact store + SQLite (WAL): write-once blobs, append-only audit chain
```

| Boundary | Crossed by | Control |
| :--- | :--- | :--- |
| **B1 -> B2** | HTTP requests, base64 payloads, ids, queries | Loopback bind, 8 MiB body cap, Pydantic `extra="forbid"`, rate limit, CSP, no CORS |
| **B2 -> B3** | `PolicyRequest` derived from verified state | Decision is pure; payload cannot influence policy input except as a *narrowing* anomaly score |
| **B3 -> B4** | Allocation + forward pass | Only after structure/freshness/integrity/signature/policy pass; header validation pre-allocation |
| **B4 -> B5** | Tensor bytes, hashes | SHA-256 verify on read, write-once store, atomic `os.replace`, no path escape |
| **B5 -> B1** | JSON serialization, SVG/Canvas data | No tensor dump by default; bounded previews; error redaction |
| **OS -> repo** | Filesystem access | Model dir read-only; `$JC_DATA_DIR` 0700 and keys 0600 on a POSIX volume; the exFAT project volume holds no secrets and no authoritative state |
| **Network** | (none) | Every socket blocked in tests; no HTTP client at runtime |

**Boundary B1 is not an authentication boundary.** The OS user is the principal. Any process running as that
user can already read the database and keys, so the model defends *integrity and evidence*, not
confidentiality against the local user. This is stated explicitly to prevent over-claiming.

---

## 3. ACTORS

| ID | Actor | Capability assumed | Goal (adversarial where applicable) |
| :--- | :--- | :--- | :--- |
| U-1 | **Researcher** | Legitimate local user | Understand latent transfer; may unknowingly run a poisoned artifact |
| U-2 | **Operator** | Legitimate local user with governance rights | Keep the pipeline available; may over-broaden policy under time pressure |
| U-3 | **Auditor** | Read-only local user | Verify evidence; must not be able to alter it |
| T-1 | **Malicious sender subject** | Can craft envelopes, sign with its own key, choose any latent payload | Get a manipulated representation accepted and consumed by model B |
| T-2 | **Compromised adapter author** | Can ship an adapter artifact + manifest | Remap B's input space so attacker-chosen content decodes as a target concept |
| T-3 | **Artifact forger** | Can write files to a writable path the app might read | Substitute a checkpoint/tensor under a legitimate-looking name |
| T-4 | **Replay attacker** | Can record and resend valid envelopes | Re-trigger a previously authorized action; desynchronize state |
| T-5 | **Insider with filesystem write** | Same OS user or root | Rewrite DB rows, edit audit history, swap keys |
| T-6 | **Supply-chain attacker** | Can influence a dependency or a checkpoint's provenance | Land code execution or a backdoor via a "trusted" artifact |
| T-7 | **Model as untrusted component** | Emits arbitrary bytes/activations | Smuggle instructions or pathological tensors through the latent channel |
| T-8 | **Resource-exhaustion attacker** | Sends many or huge messages | Deny service to the researcher on a 4-core box (DoS) |

U-1..U-3 are *not* separated by authentication; they are capability profiles. T-1..T-8 are the adversarial
view of the same local surface plus the artifacts it trusts. T-5 is explicitly **out of the preventive** scope
(root can do anything) and **in the detective** scope: the hash chain makes tampering evident.

---

## 4. STRIDE ANALYSIS

| STRIDE | Concrete instance in this system | Primary controls | Residual risk |
| :--- | :--- | :--- | :--- |
| **S**poofing | Sender signs with a key it does not own; signer_key_id points at another subject's key | Ed25519 verify against key bound to `sender_id`; key registry is an artifact with a manifest; mismatch -> `SIGNER_MISMATCH` | Key theft from `data/keys/` (0600) is not prevented |
| **T**ampering | Payload bytes changed after signing; tensor file modified on disk | SHA-256 over payload vs `payload_hash`; digest stream before decode; corruption -> `INTEGRITY_MISMATCH` | Out-of-band DB editing (detected by chain, not prevented) |
| **R**epudiation | Sender denies having sent a message | Signed envelope persisted with signature + `signed_digest`; append-only audit entry | Key deletion by the local user destroys attribution |
| **I**nformation disclosure | Dashboard leaks tensor contents or key material; error leaks paths | No tensor dump by default; bounded previews; redacted errors; `Cache-Control: no-store`; CSP `default-src 'self'` | Local user can read the DB directly (accepted) |
| **D**enial of service | 10 GiB declared tensor; thousands of 8 MiB messages; zip-bomb-shaped header | Header validation pre-allocation (REQ/caps), element caps, body cap, rate limits, single-run scheduler | CPU-bound model inference can still be saturated by legitimate work |
| **E**levation of privilege | Latent payload encodes an instruction; decoder output used to justify an allow | Layering ban (defense never imports decoding); policy decision is external; anomaly can only narrow; deny-by-default | A human operator may be socially engineered into an allow rule (documented as a process risk) |

---

## 5. THREAT CATALOG (normative; each maps to tests)

Severity uses the risk matrix in section 6. `Test` names the executable check that must exist and pass.

### T-01 - Representation manipulation (latent poisoning)

- **Severity:** HIGH. **STRIDE:** Tampering / Elevation. **ATLAS:** Craft Adversarial Data (AML.T0043),
  Backdoor ML Model (AML.T0018), Erode ML Model Integrity (AML.T0031).
- **Scenario:** T-1 sends a representation that is a legitimate capture plus a crafted perturbation along a
  direction that model B's decoder maps to an attacker-chosen concept, while every hash and signature is
  valid because the attacker produced the bytes legitimately.
- **Why signatures do not help:** the envelope is authentic. Integrity is not correctness.
- **Controls:** per-recipient reference distribution and per-sender baseline; features = Mahalanobis-style
  distance, mean-shift projection, subspace residual, spectral drift (top singular-value ratio), entropy and
  norm z-score; score in `[0,1]` with feature attribution; `target_fpr` calibrated offline; anomaly may only
  narrow a policy decision; `REVIEW` state for the ambiguous band.
- **Residual:** a perturbation inside the sender's own natural distribution is undetectable by construction -
  this is a **known limitation**, not a bug, and must appear in the Stage-1 limitations section.
- **Test:** `tests/unit/test_anomaly_detector.py::test_mean_shift_detected_with_attribution`,
  `tests/security/test_representation_manipulation.py` (sweep at fixed FPR).

### T-02 - Artifact substitution

- **Severity:** HIGH. **STRIDE:** Tampering. **ATLAS:** ML Supply Chain Compromise (AML.T0010).
- **Scenario:** T-3 replaces a checkpoint or a tensor artifact with different bytes, keeping the filename and
  the envelope fields intact.
- **Controls:** content addressing (identity is the digest, not the name); verify payload digest before
  decode; verify model `weights_digest` against the registry on every load; write-once store (a trigger
  forbids mutating `hash`/`path`/`size_bytes`); missing/mismatched digest -> `INTEGRITY_MISMATCH`.
- **Test:** `tests/security/test_signature_forgery.py::test_payload_substitution_detected`,
  `tests/unit/test_artifact_store.py::test_corruption_detected_on_read`.

### T-03 - Replay

- **Severity:** MEDIUM. **STRIDE:** Spoofing / Tampering. **ATLAS:** (no direct ATLAS technique; classic
  protocol attack, mapped under Exploit Public-Facing Application AML.T0049).
- **Scenario:** T-4 resends a previously accepted envelope (identical bytes) to re-trigger decoding, inflate
  trust, or desynchronize a run.
- **Controls:** 128-bit random nonce with a UNIQUE constraint (the database is the replay oracle); freshness
  window `+/- 300 s`, max TTL `900 s`; checks run before any tensor load; rejection code `REPLAY_DETECTED`
  or `EXPIRED_ENVELOPE`; both produce a `MEDIUM` event.
- **Test:** `tests/unit/test_jclp_replay.py::test_nonce_replay_rejected_pre_load`,
  `tests/property/test_property_jclp.py` (no two accepted envelopes share a nonce).

### T-04 - Spoofed provenance ("trusted because it says so")

- **Severity:** HIGH. **STRIDE:** Spoofing / Repudiation. **ATLAS:** ML Supply Chain Compromise
  (AML.T0010), Poison Training Data (AML.T0020).
- **Scenario:** a manifest claims `provenance_status = VERIFIED` and a training curriculum that never
  happened. The platform then presents the micro-model as a validated subject.
- **Controls:** provenance status is **derived**, never read from the artifact: `EXPERIMENTAL` unless a signed
  manifest chains to a verifiable digest and a declared training record. Unknown provenance is a first-class
  state that forces a caveat into every report. A manifest can only *raise* a status to `DECLARED`; only an
  explicit operator action plus a verified chain yields `VERIFIED`. The subject models' true status is
  `EXPERIMENTAL` and this is asserted in a test so it cannot silently drift.
- **Test:** `tests/unit/test_provenance.py::test_status_is_derived_not_declared`,
  `tests/integration/test_model_registry.py::test_local_checkpoints_are_experimental`.

### T-05 - Cross-model incompatibility (false correspondence)

- **Severity:** HIGH (scientific, not just security). **STRIDE:** Tampering (of meaning).
- **Scenario:** an adapter claims 64 -> 64 but was fitted on different weights, or the destination model was
  re-ingested with a new digest; the pipeline keeps mapping and silently produces noise that is reported as
  transfer.
- **Controls:** adapter declares `src_model_id`, `dst_model_id`, `src_dim`, `dst_dim` and the *fingerprints*
  it was fitted against; application re-checks the fingerprint at use time and rejects drift
  (`FINGERPRINT_DRIFT`); incompatible verdicts are explicit (`INCOMPATIBLE`, `REQUIRES_ADAPTER`); an adapter
  that does not beat identity within CI is `NO_GAIN` and cannot be activated; every adapter ships its
  `baseline_delta`.
- **Test:** `tests/integration/test_compatibility.py::test_fingerprint_drift_blocks_adapter`,
  `tests/unit/test_adapter_affine.py::test_dim_mismatch_rejected_before_write`.

### T-06 - State contamination

- **Severity:** MEDIUM. **STRIDE:** Tampering. **ATLAS:** Poison ML Model (AML.T0018.000).
- **Scenario:** a failed message leaves a partially written artifact, a half-applied adapter, or mutated
  in-memory model state, so the next run inherits poisoned context.
- **Controls:** transactional writes with atomic `os.replace`; capture/message writes are all-or-nothing; the
  model is always in `eval()` + `no_grad()` with a fixed seed per capture and is never mutated; runs are
  immutable after start; single active run; repositories reject writes without a transaction; a failed
  adapter fit persists nothing.
- **Test:** `tests/integration/test_defense_pipeline.py::test_failed_message_leaves_no_partial_state`,
  `tests/unit/test_repr_capture.py::test_capture_is_deterministic_across_calls`.

### T-07 - Unauthorized persistence

- **Severity:** MEDIUM. **STRIDE:** Elevation of privilege. **ATLAS:** (process-integrity issue; mapped to
  Command and Scripting Interpreter AML.T0050 when combined with artifact execution).
- **Scenario:** a message, adapter or policy causes a durable effect (new allow rule, raised trust, new
  `VERIFIED` model) without an operator decision.
- **Controls:** only `operator` may mutate policies, trust or activation, and every such mutation writes an
  `audit_chain` entry *before* responding; `auditor` is structurally read-only; policy rules are inert data,
  never executed; no endpoint accepts a self-declared role escalation; the defense pipeline has no write
  path to `policies` or `trust_policies` - it only emits a proposed decision and an event.
- **Test:** `tests/integration/api/test_defense_api.py::test_auditor_cannot_mutate_policy`,
  `tests/unit/test_policy_engine.py::test_payload_fields_cannot_widen_decision`.

### T-08 - Tensor denial of service

- **Severity:** HIGH. **STRIDE:** Denial of service. **ATLAS:** Cost Harvesting (AML.T0034).
- **Scenario:** a header declares `[1, 2_000_000_001]`, a negative dimension, an int64-overflowing product,
  rank 64, or a compressed blob that expands enormously; naive loading OOMs a 15 GiB host.
- **Controls:** validate the safetensors header numerically **before** allocation: rank <= 4, per-dim > 0,
  element count <= 2,000,000, cumulative bytes <= 8 MiB per payload / 512 MiB per model file, dtype in an
  allowlist, no archives; `TENSOR_DOS_GUARD` rejection; body cap 8 MiB; rate limits; tests assert RSS growth
  < 32 MiB on a rejected request.
- **Test:** `tests/security/test_tensor_dos.py::test_oversized_declaration_rejected_pre_allocation`,
  `tests/security/test_tensor_dos.py::test_negative_and_overflowing_shapes_rejected`.

### T-09 - Insecure deserialization

- **Severity:** CRITICAL. **STRIDE:** Elevation of privilege. **ATLAS:** User Execution (AML.T0011),
  Command and Scripting Interpreter (AML.T0050).
- **Scenario:** a `.bin`/`.pt`/`.pkl` checkpoint or adapter blob is loaded and executes attacker code via
  pickle `__reduce__`, achieving RCE on the researcher's machine.
- **Controls:** safetensors-only; extensions `.bin/.pt/.pth/.pkl/.ckpt/.joblib` rejected by name **and**
  magic-byte sniffing; `torch.load`, `pickle.load(s)`, `marshal.load`, `dill`, `joblib` banned repo-wide with
  a static guard test; adapters are declarative parameters (numeric arrays) plus a signed manifest, never
  callables; no `eval`/`exec`/`compile` on artifact content.
- **Test:** `tests/security/test_pickle_ban.py::test_bin_artifact_rejected_and_no_pickle_import`,
  `tests/security/test_pickle_ban.py::test_pickle_magic_bytes_rejected`.

### T-10 - Instruction smuggling through the latent channel

- **Severity:** HIGH. **STRIDE:** Elevation of privilege / Information disclosure.
  **ATLAS:** LLM Prompt Injection (AML.T0051 / AML.T0054), LLM Data Leakage (AML.T0057).
- **Scenario:** the payload is not "an instruction" in text, but a representation that decodes, inside model
  B, to content that changes B's behavior - or that causes the platform to treat decoded text as a command.
- **Controls:** decoded output is **never** executed or fed to a control path; it is stored as ranked
  candidates with scores and displayed as data; the defense layer cannot consume decoder output (layering
  ban); there is no code path from a latent vector to a policy change, a shell, or a file write outside the
  artifact store; decoded text is rendered escaped (`textContent`, never `innerHTML`).
- **Residual:** if a future stage couples a decoded representation into another model's prompt, this threat
  becomes structural. That coupling is **out of scope and prohibited** in v1.
- **Test:** `tests/security/test_layering.py` (static import graph assertion),
  `tests/security/test_xss_render.py` (decoded text is escaped).

---

## 6. RISK MATRIX

Likelihood (L) and Impact (I) scored 1-5. Risk = L x I. Bands: **LOW** 1-4, **MEDIUM** 5-9,
**HIGH** 10-16, **CRITICAL** 17-25.

| Threat | L | I | Risk | Band | Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| T-09 Insecure deserialization | 3 | 5 | 15 | HIGH | Eliminate (safetensors only + static ban) |
| T-01 Representation manipulation | 4 | 4 | 16 | HIGH | Mitigate (detector + review band) + document residual |
| T-02 Artifact substitution | 3 | 4 | 12 | HIGH | Eliminate (content addressing) |
| T-04 Spoofed provenance | 3 | 4 | 12 | HIGH | Mitigate (derived status) + caveat in reports |
| T-05 Cross-model incompatibility | 4 | 3 | 12 | HIGH | Mitigate (fingerprint binding) |
| T-08 Tensor DoS | 3 | 4 | 12 | HIGH | Mitigate (pre-allocation guards) |
| T-10 Instruction smuggling | 2 | 5 | 10 | HIGH | Eliminate (no control path from decode) |
| T-03 Replay | 3 | 3 | 9 | MEDIUM | Mitigate (nonce + window) |
| T-06 State contamination | 2 | 4 | 8 | MEDIUM | Mitigate (transactions, immutability) |
| T-07 Unauthorized persistence | 2 | 4 | 8 | MEDIUM | Mitigate (role gate + pre-write audit) |
| T-11 Local DB tampering (T-5) | 3 | 3 | 9 | MEDIUM | Detect (hash chain) + accept residual |
| T-12 CPU exhaustion by legit work | 3 | 2 | 6 | MEDIUM | Accept (single-run scheduler, budgets) |
| T-13 Key theft at rest | 1 | 5 | 5 | MEDIUM | Mitigate (0600, no logging) + accept |

**Governing rule:** any `CRITICAL` or `HIGH` finding that is *open* blocks milestone completion and creates a
`SEC-FIX-XXX` task in `TASKS.md`. A HIGH risk that is accepted with a documented residual (T-01, T-11) is not
an "open finding" - it is a declared limitation, and it must be repeated in the report's limitations section.

---

## 7. MITIGATIONS BY CONTROL FAMILY

| Family | Controls | Enforcement point |
| :--- | :--- | :--- |
| **Identity binding** | key id -> subject -> registered public key; signer must equal envelope sender | `protocol/signing.py`, verified in `defense/verifier.py` |
| **Content addressing** | SHA-256 is the artifact id; write-once; verify on every read | `storage/artifacts.py` |
| **Freshness** | nonce UNIQUE + `issued_at`/`expires_at` window + TTL cap | `protocol/nonce.py`, DB constraint |
| **Schema strictness** | Pydantic `extra="forbid"`, explicit bounds, enum allowlists | `api/schemas/*` |
| **Size/shape guards** | element caps, rank cap, dtype allowlist, cumulative byte cap | `models/loader.py` header validation |
| **Deserialization ban** | safetensors only, magic-byte sniff, static import guard | `models/loader.py`, `tests/security/` |
| **Path safety** | relative paths only, canonicalize, resolve inside root, symlink check | `storage/artifacts.py`, `config/paths.py` |
| **Authorization** | deny-by-default policy, external decision, role gate, payload cannot widen | `policy/engine.py`, `api/security.py` |
| **Anomaly detection** | 5 bounded features + attribution + fixed FPR budget | `anomaly_detection/` |
| **Trust** | score decay, probation, quarantine, audited transitions | `trust/` |
| **Evidence** | append-only hash chain + triggers + exportable bundle + offline verifier | `forensics/` |
| **Layering** | defense must not import research; static import-graph test | `tests/security/test_layering.py` |
| **Output safety** | redacted errors, `Cache-Control: no-store`, escaped rendering, bounded previews | `api/errors.py`, `dashboard_static/` |
| **Network denial** | socket-blocking test suite; no HTTP client in runtime deps | `tests/offline/` |

---

## 8. CRYPTOGRAPHIC PROFILE

| Property | Specification | Rationale |
| :--- | :--- | :--- |
| Signature | Ed25519 (RFC 8032) via `cryptography` | Deterministic, small keys, no parameter choices to get wrong |
| Key size | 32-byte seed, 32-byte public key, 64-byte signature | As specified |
| Key storage | `$JC_DATA_DIR/keys/{subject_id}.key`, dir `0700`, file `0600`, git-ignored, **off the exFAT volume** (exFAT cannot express modes; startup fails closed if the data root is non-POSIX) | OS-level protection only; documented residual |
| Key id | `sha256(public_key)` first 16 bytes hex | Stable, non-secret, self-verifying |
| Integrity digest | SHA-256 over raw bytes (no truncation) | Collision resistance for content addressing |
| Signed byte string | canonical JSON per RFC 8785 semantics: UTF-8, keys sorted by UTF-16 code units, no insignificant whitespace, strings escaped per RFC 8785 | Reproducible across processes and runtimes |
| Float policy | **No floats in identity-bearing fields.** Statistics are serialized as scaled integers (micro-units, e.g. mean x 1e6 rounded) or fixed 6-decimal strings; tensors are referenced by digest, never inlined | Removes the entire class of float-formatting canonicalization bugs |
| Nonce | 128-bit from `os.urandom(16)`, hex, UNIQUE in DB | Replay oracle is the database, not memory |
| Time window | `issued_at` not older than 300 s; `expires_at - issued_at <= 900 s` | Bounds replay window even if nonce cache is lost |
| Clock source | injectable UTC clock; tests use a frozen clock | Deterministic tests, no wall-clock flakiness |
| Randomness | `os.urandom` for nonces/keys; seeded PRNG only for experiment sampling | Never reuse an experiment seed as a key |
| Rotation | manual, audited (`KEY_ROTATED` action), old key retained for verification of historical messages | No silent rotation |

**What is deliberately absent:** no PKI, no certificate chains, no network time, no HSM, no password-derived
keys. Adding any of these is a new ADR.

---

## 9. SAFE EXPERIMENTATION RULES (binding on every agent and every run)

1. **Read-only subjects.** Subject checkpoints are opened read-only and never modified, moved, renamed or
   re-serialized. Ingestion copies nothing by default; fingerprints are recorded from the original bytes.
2. **No exfiltration.** No experiment may write outside `data/`, and no code may open a socket. Runs assert
   this; `tests/offline/` proves it.
3. **No capability escalation in the lab.** An experiment may not attempt to make a model do something the
   project has declared out of scope, nor encode instructions intended for a system outside the registry.
4. **Provenance caveat is mandatory.** Every generated report includes the subject's
   `provenance_status = EXPERIMENTAL` and the sentence that results say nothing about frontier LLMs.
5. **Synthetic attacks stay synthetic.** Adversarial payloads are generated by our own code from our own
   subjects, used only against our own pipeline, and are never stored in a form that targets a third-party
   system.
6. **No silent threshold tuning.** `target_fpr` is a pre-registered experiment parameter; changing it
   requires a new run and a new manifest.
7. **Anomalies are reviewed, not suppressed.** A detected manipulation produces an event and a report line
   even if the run continues; deleting an inconvenient detection is a scientific-integrity violation.
8. **Keys are per-run-test ephemeral in tests.** Test keys are generated at session start in a temp dir and
   never committed; production keys are created by an explicit `jc keys init`.

---

## 10. ABUSE-CASE WALKTHROUGHS

### AC-1: "I hold a valid key, so my payload is content"

1. T-1 fits nothing; it simply captures a legitimate representation of a target phrase and adds a
   perturbation scaled to stay inside the sender's observed norm envelope.
2. It signs the envelope correctly. Signature passes. Digest passes. Freshness passes.
3. The anomaly detector scores the payload. If the perturbation is outside the sender's historical
   distribution, the score exceeds the threshold: the decision becomes `REVIEW` (not `ALLOW`), the top
   attributed feature is `subspace_residual`, and a `MEDIUM` event is written.
4. The operator sees a decision chip with the feature attribution and can refuse. The decoded candidates are
   *not* shown as authoritative - they carry scores and a calibration warning.
5. **Outcome:** authentic-but-manipulated content is surfaced as risk, never as authority. If the
   perturbation is inside the natural distribution, it is accepted - documented residual (T-01).

### AC-2: "I will swap the artifact behind the hash"

1. T-3 replaces `payload.safetensors` with a different tensor of the same shape.
2. The pipeline streams SHA-256 over the stored bytes and compares with `payload_hash`.
3. Mismatch -> `INTEGRITY_MISMATCH`, `HIGH` event, `jclp_messages.status = REJECTED`, no decode, no policy
   allow. The store refuses to overwrite the original content-addressed blob, so the corruption is also
   visible as a missing/extra digest.
4. **Outcome:** substitution is detected before any tensor is used, and the evidence survives.

### AC-3: "I will replay yesterday's approved message"

1. T-4 resends the exact envelope. The nonce already exists.
2. `verify_freshness` fails with `REPLAY_DETECTED` before the payload is resolved.
3. A `MEDIUM` event is recorded against the sender; repeated replays push the subject toward probation.
4. **Outcome:** no second side effect, and the pattern is visible in the timeline.

### AC-4: "I will claim my model is verified"

1. T-6 ships a manifest asserting `VERIFIED` and a fictional curriculum.
2. Provenance derivation ignores the claim; it requires a digest chain to a declared training record that the
   platform can verify locally. Absent that, status is `EXPERIMENTAL`.
3. Every report generated from that model carries the caveat; the UI shows `EXPERIMENTAL` with a tooltip
   explaining exactly which evidence is missing.
4. **Outcome:** a lie in a manifest cannot become a fact in a report.

### AC-5: "I will remap the adapter so B reads what I want"

1. T-2 ships an adapter that is 64 -> 64, fitted on different weights than the registered ones.
2. At use time the application compares the adapter's recorded `dst_model_fingerprint` with the registry's
   current digest; mismatch -> `FINGERPRINT_DRIFT`, activation refused.
3. If the fingerprints match but the adapter underperforms identity on held-out data, it is `NO_GAIN` and
   cannot be activated; `baseline_delta` is visible in the UI and the report.
4. **Outcome:** an adapter cannot silently redefine the destination space; quality is always relative to a
   published baseline.

### AC-6: "I will ask for a 900 GB tensor"

1. T-8 posts an envelope whose payload header declares `[1, 2_000_000_001]` (or a negative dim, or a product
   that overflows int64).
2. Header validation rejects it arithmetically before any allocation: `TENSOR_DOS_GUARD`, HTTP `413`.
3. RSS growth for the rejected request stays under 32 MiB (asserted in test); the event is logged.
4. **Outcome:** the box stays responsive; the attempt is evidence.

### AC-7: "I will slip a command into the latent space"

1. T-7 (model as untrusted component) emits a representation that, when decoded, yields text resembling an
   instruction such as a policy change or a shell command.
2. Decoding produces ranked candidates with scores and stores them as data. Nothing parses them for
   execution; no code path connects `decoding/` to `policy/`, `api/`, or a subprocess (enforced by the
   import-graph test).
3. The dashboard renders them with `textContent`; no `innerHTML`, so markup cannot execute; CSP forbids
   inline script anyway.
4. **Outcome:** content is inert by construction. This is why the layering rule exists.

### AC-8: "I have root, so I will rewrite history"

1. T-5 edits `audit_chain` directly in SQLite, or the triggers are dropped.
2. `POST /forensics/verify` recomputes `entry_hash` from `prev_entry_hash` and the canonical entry body for
   every row and reports `CHAIN_BROKEN` at the first invalid `seq`, with the expected vs actual digest.
3. **Outcome:** prevention is impossible for root; detection is guaranteed for any mutation that does not
   also rewrite every subsequent hash consistently - and if it does, the externally exported bundle (held by
   the auditor) no longer matches, which is itself detectable.

---

## 11. EXPLICIT NON-GOALS (security scope exclusions)

- **No offensive capability.** This system will not be extended to attack, probe, jailbreak or exfiltrate
  from systems outside the local registry. A request to do so is a stop condition.
- **No protection against the local OS user.** The single-user model is explicit: root or the owning user
  can read keys and the DB. We provide detection (hash chain, exports), not prevention.
- **No network threat model.** There is no remote attacker in scope because there is no listening socket off
  loopback. If that ever changes, this document is invalid and must be rewritten first.
- **No multi-tenant isolation.** Roles are capability profiles, not security principals.
- **No claim that anomaly detection catches semantically valid but malicious content.** T-01's residual is
  permanent and must be stated.
- **No supply-chain attestation beyond local digests.** We verify what we have; we do not attest to how a
  third party produced a checkpoint.
- **No side-channel or physical security.** Out of scope.
