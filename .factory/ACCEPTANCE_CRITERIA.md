# ACCEPTANCE CRITERIA MATRIX

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Source of Truth:** `.factory/SPEC.md` section 3 (criteria text) and section 4 (UI contract)
- **Verification Rule:** an `AC-XX` may only move from `OPEN` to `PASS` when the cited test node executes and
  passes in the recorded environment, with the command and output archived in `ITERATION_LOG.md`.
- **Count:** 35 acceptance criteria (`AC-01` .. `AC-35`), 35 PASS at final verification (2026-12-15).
- **Last Updated By:** `@qa-verifier` (final verification, 2026-12-15)

---

## 1. STATUS LEGEND

| Status | Meaning |
| :--- | :--- |
| `OPEN` | Criterion written and unverified. Default for every row at baseline. |
| `IN_PROGRESS` | Task owning it is `- [~]` in `TASKS.md`. |
| `PASS` | Test executed successfully with archived output; evidence in `ITERATION_LOG.md`. |
| `FAIL` | Test executed and failed; a defect task or `SEC-FIX-XXX` exists. |
| `BLOCKED` | Cannot be executed because a dependency is `- [!]`. |

No row may be marked `PASS` by inspection, reasoning, or by a different test than the one cited.

---

## 2. ACCEPTANCE CRITERIA

| ID | Requirement | Stage | Verification Command / Test Path | Status |
| :--- | :--- | :--- | :--- | :--- |
| AC-01 | Offline bootstrap: venv off the exFAT volume, hash-pinned sync, zero sockets at install, startup and core flows | 1 | `tests/acceptance/test_ac_platform.py::test_ac_01_offline_sync` | `PASS` |
| AC-02 | Invalid settings fail fast with the dotted field path, no DB created | 1 | `tests/unit/test_config.py::test_invalid_config_reports_dotted_field` | `PASS` |
| AC-03 | Error logs are correlated and redacted (no traceback/secret/tensor keys) | 1 | `tests/unit/test_logging.py::test_error_log_is_redacted_and_correlated` | `PASS` |
| AC-04 | Migrations create 11 tables in WAL mode and are idempotent | 1 | `tests/integration/test_db_migrations.py::test_migrations_idempotent_and_wal` | `PASS` |
| AC-05 | Artifact corruption is detected on read without overwriting the record | 1 | `tests/unit/test_artifact_store.py::test_corruption_detected_on_read` | `PASS` |
| AC-06 | Artifact references cannot escape the store root | 1 | `tests/security/test_path_traversal.py::test_artifact_reference_cannot_escape_root` | `PASS` |
| AC-07 | `moe_v7` ingests with exact fingerprint: 2623296 params, 79 tensors, hidden 64, 2 layers, vocab 256, `EXPERIMENTAL`, `weights_digest = abae5528..dbba` | 1 | `tests/integration/test_model_registry.py::test_ingest_moe_v7_fingerprint` | `PASS` |
| AC-08 | Declared/tensor shape disagreement is rejected atomically, HTTP 422, zero rows | 1 | `tests/unit/test_safe_load.py::test_shape_mismatch_rejected_atomically` | `PASS` |
| AC-09 | `.bin`/pickle artifacts are rejected without importing `pickle` or calling `torch.load` | 1 | `tests/security/test_pickle_ban.py::test_bin_artifact_rejected_and_no_pickle_import` | `PASS` |
| AC-10 | Capture on `moe_v7` layer 2 yields `[1, 11, 64]` float32, finite, 3 hidden-state tensors | 1 | `tests/unit/test_repr_capture.py::test_capture_contract_moe_v7_layer2` | `PASS` |
| AC-11 | Native PCA matches an analytic SVD reference within `1e-8` | 1 | `tests/unit/test_math_pca.py::test_pca_matches_analytic_svd` | `PASS` |
| AC-12 | CKA identity/symmetry/boundedness hold (200 Hypothesis shapes) | 1 | `tests/property/test_property_math.py::test_cka_metric_properties` | `PASS` |
| AC-13 | Procrustes recovers an orthogonal transform; reflection policy deterministic | 1 | `tests/unit/test_math_procrustes.py::test_orthogonal_recovery_and_reflection_policy` | `PASS` |
| AC-14 | k-means is seed-deterministic with monotonically non-increasing inertia | 1 | `tests/unit/test_math_kmeans.py::test_deterministic_and_monotone_inertia` | `PASS` |
| AC-15 | Permutation test is conservatively calibrated on pure noise and always reports `n_permutations` | 1 | `tests/unit/test_math_stats.py::test_permutation_test_null_calibration` | `PASS` |
| AC-16 | Affine/orthogonal adapters recover a known rotation, held-out `R^2 >= 0.95` | 1 | `tests/unit/test_adapter_procrustes.py::test_affine_recovers_ground_truth_rotation` | `PASS` |
| AC-17 | Adapter dimension mismatch rejected before any artifact write | 1 | `tests/unit/test_adapter_affine.py::test_dim_mismatch_rejected_before_write` | `PASS` |
| AC-18 | Adapter parameter budget enforced at construction, before any epoch | 1 | `tests/unit/test_adapter_mlp.py::test_parameter_budget_enforced_pre_training` | `PASS` |
| AC-19 | Decoder evaluation reports top-1/top-5/MRR, all baselines, CIs, `n`, and ECE | 1 | `tests/integration/test_benchmark_suite.py::test_decoder_reports_all_baselines_with_ci` | `PASS` |
| AC-20 | Shuffled-label control sits at chance and is retained as a negative control | 1 | `tests/unit/test_decoder_probe.py::test_shuffled_label_control_near_chance` | `PASS` |
| AC-21 | Canonical JSON is key-order invariant; floats banned in identity fields | 1 | `tests/unit/test_canonical_json.py::test_key_order_invariance_and_float_ban` | `PASS` |
| AC-22 | A one-byte payload change fails signature verification and logs a HIGH event | 1 | `tests/unit/test_jclp_envelope.py::test_tampered_payload_fails_signature` | `PASS` |
| AC-23 | Replay is rejected pre-payload-load; exactly one nonce row remains | 1 | `tests/unit/test_jclp_replay.py::test_nonce_replay_rejected_pre_load` | `PASS` |
| AC-24 | Unknown protocol version rejected pre-deserialization with HTTP 422 | 1 | `tests/unit/test_jclp_envelope.py::test_unknown_version_rejected_pre_deserialization` | `PASS` |
| AC-25 | End-to-end A -> B message persists payload hash and links the audit chain | 1 | `tests/integration/test_protocol_pipeline.py::test_end_to_end_message_links_audit_chain` | `PASS` |
| AC-26 | Policy engine denies with no rules; one allow rule flips it without code change | 1 | `tests/unit/test_policy_engine.py::test_deny_by_default_and_rule_flip` | `PASS` |
| AC-27 | Mean-shift injection detected at 5% FPR with named feature attribution | 1 | `tests/unit/test_anomaly_detector.py::test_mean_shift_detected_with_attribution` | `PASS` |
| AC-28 | Payload substitution detected, HIGH event, original artifact untouched | 1 | `tests/security/test_signature_forgery.py::test_payload_substitution_detected` | `PASS` |
| AC-29 | Oversized/overflowing tensor declaration rejected pre-allocation, RSS growth < 32 MiB | 1 | `tests/security/test_tensor_dos.py::test_oversized_declaration_rejected_pre_allocation` | `PASS` |
| AC-30 | Three HIGH violations quarantine a subject; each transition is audited | 1 | `tests/unit/test_trust_scoring.py::test_three_violations_quarantine_and_audit` | `PASS` |
| AC-31 | Audit chain is append-only by trigger and detects out-of-band tampering | 1 | `tests/unit/test_audit_chain.py::test_append_only_and_tamper_detection` | `PASS` |
| AC-32 | OpenAPI 3.1 is complete; invalid bodies yield field-level 422 | 1 | `tests/integration/api/test_api_hardening.py::test_openapi_complete_and_validation_422` | `PASS` |
| AC-33 | Security headers, no CORS wildcard, 429 with numeric `Retry-After` | 1 | `tests/security/test_headers_csp.py::test_headers_and_rate_limit_contract` | `PASS` |
| AC-34 | Internal errors return only `{error:{code,message,request_id}}`, no leakage | 1 | `tests/integration/api/test_api_hardening.py::test_internal_error_leaks_nothing` | `PASS` |
| AC-35 | `EXP-S1-001` reruns deterministically and the report carries the mandated limitations | 1 | `tests/reproducibility/test_reproducibility_manifest.py::test_exp_s1_001_deterministic_manifest_and_limits` | `PASS` |

---

## 3. STAGE COVERAGE

| Stage | Criteria | Notes |
| :--- | :--- | :--- |
| Etapa 1 (same-family) | AC-01 .. AC-35 | All current criteria are Stage 1. No Stage 2/3 criterion may be authored before its stage opens (see `SPEC.md §7`). |
| Etapa 2 (cross-architecture) | none yet | Blocked: no non-`qwen2_moe` checkpoint exists locally. New ACs require an ADR and an available subject. |
| Etapa 3 (multimodal) | none yet | Blocked: no multimodal encoder exists locally. |

---

## 4. UI CONTRACT GATE (`@ui-artisan`) - tracked separately from AC-01..AC-35

These are the mandatory `SPEC.md §4` contract items. They are **not** acceptance criteria (the AC set is
frozen at 35 for Stage 1) but they are blocking for the Exit Gate, exactly like an AC.

| ID | Contract item | Verification Path | Status |
| :--- | :--- | :--- | :--- |
| UI-01 | Loading state: structural skeletons matching real column widths, no blank screens | `tests/e2e/test_dashboard_smoke.py::test_loading_states_present` | `PASS` |
| UI-02 | Empty state: explanation + working primary CTA on every data view | `tests/e2e/test_dashboard_smoke.py::test_empty_states_have_cta` | `PASS` |
| UI-03 | Error state: recoverable banner with machine code and idempotent Retry | `tests/e2e/test_dashboard_smoke.py::test_error_states_recoverable` | `PASS` |
| UI-04 | No horizontal scroll at 375 / 768 / 1440 px on every route | `tests/e2e/test_dashboard_smoke.py::test_responsive_no_horizontal_scroll` | `PASS` |
| UI-05 | WCAG AA contrast for all token pairs, measured from the CSS variables | `tests/unit/test_design_tokens.py::test_token_contrast_ratios` | `PASS` |
| UI-06 | Keyboard operability and visible `:focus-visible` ring on all interactive elements | `tests/e2e/test_dashboard_smoke.py::test_keyboard_navigation` | `PASS` |
| UI-07 | Zero external network requests at runtime (no CDN fonts, icons, analytics) | `tests/e2e/test_dashboard_smoke.py::test_no_external_requests` | `PASS` |
| UI-08 | Decoded text rendered escaped (`textContent`), never as markup | `tests/security/test_xss_render.py::test_decoded_text_escaped` | `PASS` |

---

## 5. TRACEABILITY SUMMARY

| Module | Requirements | Acceptance Criteria | Owning Tasks |
| :--- | :--- | :--- | :--- |
| M1 Platform Core | REQ-01 .. REQ-05 | AC-01 .. AC-06 | JC-001, JC-002, JC-010, JC-012, JC-014 |
| M2 Model Registry & Provenance | REQ-06 .. REQ-10 | AC-07 .. AC-09 | JC-015, JC-016 |
| M3 Instrumentation | REQ-11 .. REQ-14 | AC-10 | JC-030, JC-031, JC-032, JC-033 |
| M4 Representation Analysis | REQ-15 .. REQ-19 | AC-11 .. AC-15 | JC-020 .. JC-024 |
| M5 Latent Mapping & Adapters | REQ-20 .. REQ-23 | AC-16 .. AC-18 | JC-040 .. JC-044 |
| M6 Decoding & Benchmarks | REQ-24 .. REQ-26 | AC-19, AC-20 | JC-050 .. JC-054 |
| M7 JCLP Protocol | REQ-27 .. REQ-31 | AC-21 .. AC-25 | JC-060 .. JC-065 |
| M8 Defense Engine | REQ-32 .. REQ-38 | AC-26 .. AC-31 | JC-070 .. JC-075 |
| M9 API Surface | REQ-39 .. REQ-42 | AC-32 .. AC-34 | JC-018, JC-080, JC-081 |
| M10 Experiments & Reproducibility | REQ-43 .. REQ-46 | AC-35 | JC-090 .. JC-094 |
| M11 Dashboard & Experience | REQ-47 .. REQ-50 | UI-01 .. UI-08 (section 4) | JC-082 .. JC-084 |

---

## 6. BASELINE DECLARATION

At the time of writing: **35 of 35 criteria are `OPEN`**, **8 of 8 UI gate items are `OPEN`**, no test has
been executed, and no result is claimed. This file contains no invented verification. The first status change
may only occur after `JC-001`..`JC-008` are verified.
