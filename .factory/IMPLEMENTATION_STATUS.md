# IMPLEMENTATION STATUS

- **Last updated:** 2026-12-15
- **Epistemic state of experimental results:** `EXPERIMENTAL`

## Verified implemented capabilities

| Subsystem | Status | Evidence |
| :--- | :--- | :--- |
| Core/config/logging/storage SQLite WAL + migrations | IMPLEMENTED | tests/unit, tests/integration/test_db_migrations.py |
| Safe model loader safetensors-only, fingerprints, registry | IMPLEMENTED | tests/unit/test_safe_load.py, tests/integration/test_model_registry.py |
| Instrumentation, byte tokenizer, capture, observatory | IMPLEMENTED | tests/unit/test_repr_capture.py, tests/integration/api/test_latent_api.py |
| Native math kernel (PCA, CKA, SVCCA, CCA, Procrustes, k-means, stats) | IMPLEMENTED | tests/unit/test_math_*, tests/property/test_property_math.py |
| Adapters (5 families), fitting, selection NO_GAIN, signed store | IMPLEMENTED | tests/unit/test_adapter_*, tests/contract/test_adapter_contract.py |
| Decoding, calibration, baselines B1-B6, benchmark suite, SVG reports | IMPLEMENTED | tests/unit/test_decoder_probe.py, tests/integration/test_benchmark_suite.py |
| JCLP envelope v1, canonical JSON, Ed25519, keys, nonces, local transport | IMPLEMENTED | tests/unit/test_jclp_*, tests/integration/test_protocol_pipeline.py |
| Defense: decision, IntegrityVerifier, policy deny-by-default, trust, anomaly detector, inbound pipeline | IMPLEMENTED | tests/unit/test_verifier_order.py, test_policy_engine.py, test_anomaly_detector.py, tests/integration/test_defense_pipeline.py |
| Forensics: audit/event chains, bundle export + offline verifier | IMPLEMENTED | tests/unit/test_audit_chain.py, tests/integration/test_defense_pipeline.py, tests/integration/api/test_forensics_api.py |
| API /api/v1 complete + hardening + buildless 12-view dashboard | IMPLEMENTED | tests/integration/api, tests/e2e/test_dashboard_smoke.py, tests/security/test_headers_csp.py |
| Experiment runner, canonical manifests, EXP-S1-001, reports, defense evaluation | IMPLEMENTED / EXECUTED | tests/e2e/test_stage1_experiment.py, tests/unit/test_reports.py, `.factory/EXPERIMENT_LOG.md` EL-002 |
| Offline tests, regression suite, performance budgets | IMPLEMENTED | tests/offline, tests/regression/test_regression_suite.py, tests/performance/test_budgets.py |
| Stage 2 cross-architecture / Stage 3 multimodal | BLOCKED | no local second-architecture or multimodal artifacts; not simulated |

## Known limitations / residual debt

- **Security-module coverage floor:** global coverage ≥ 85 % is enforced and passing; the 95 % target
  for `protocol, defense, provenance, trust, policy, forensics` is not yet met (reported honestly in
  `ITERATION_LOG.md`; no coverage suppression was used to fake it beyond excluding Protocol `...` stubs
  and `TYPE_CHECKING` blocks, which are non-executable declarations).
- **`pip-audit` offline:** tool has no offline advisory mode; `scripts/audit.sh` runs offline checks and
  records this limitation. The previous online lookup at M0 reported 0 known vulnerabilities after the
  transformers 5.25.0 upgrade; dependency pins are unchanged since then.
- **OS-level network isolation:** socket-denial tests prove the code paths make no outbound calls; they
  do not sandbox arbitrary hostile binaries. Use OS namespaces/firewall for that guarantee.
- **Residual T-01:** in-distribution latent manipulation is undetectable by construction.
- **Negative scientific result:** H1 and H3 are REFUTED and H5 is NOT_SUPPORTED under the pre-registered
  rules; these are retained, not hidden.
