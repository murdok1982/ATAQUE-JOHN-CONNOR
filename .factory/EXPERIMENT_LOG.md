# EXPERIMENT LOG (APPEND-ONLY)

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Scope:** Every executed run, environment audit, and observation - including failures, nulls and voids.
- **Immutability:** Entries are appended, never edited. A correction is a new entry with
  `supersedes: EL-XXX` and an explanation. Deleting an entry is a scientific-integrity violation.
- **Epistemic rule:** An `OBSERVED` entry records a fact about the environment or a run's mechanics.
  It supports **no** scientific claim. Claims live in `RESEARCH_PROTOCOL.md` states and are only ever
  produced by an analysis run with baselines and CIs.
- **Last Updated By:** `@architect`

---

## 1. ENTRY SCHEMA

Every entry must contain all fields below. Empty fields are written as `none`, never omitted.

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `entry_id` | `EL-NNN` | Monotonic, never reused |
| `logged_at_utc` | ISO-8601 | When the observation was recorded |
| `kind` | `ENVIRONMENT` \| `RUN` \| `CALIBRATION` \| `INCIDENT` \| `VOID` | Entry class |
| `status` | `PLANNED` \| `OBSERVED` \| `RUNNING` \| `COMPLETED` \| `FAILED` \| `VOID` | Execution state |
| `epistemic_claim` | `NONE` \| `HYPOTHESIS` \| `PROPOSED` \| `EXPERIMENTAL` \| `DEMONSTRATED` \| `REPLICATED` \| `REFUTED` | `NONE` for any observation that does not test a hypothesis |
| `experiment` | slug or `none` | `EXP-S1-001` etc. |
| `run_id` | uuid or `none` | Manifest-linked run |
| `manifest_hash` | 64 hex or `none` | Reproducibility manifest digest |
| `seed` | int or `none` | Primary seed used |
| `subject_models` | list | Model ids + fingerprints touched |
| `datasets` | list | Dataset ids + `dataset_hash` |
| `environment` | object | OS, CPU, RAM, python, package versions, threads |
| `command` | string | Exact argv executed |
| `duration_s` | float or `none` | Wall clock |
| `metrics` | object or `none` | Raw metric values (never rounded) |
| `artifacts` | list | Artifact hashes produced |
| `anomalies` | list | Non-finite values, warnings, threshold hits |
| `limitations` | list | What this entry cannot support |
| `supersedes` | `EL-NNN` or `none` | Correction linkage |
| `verified_by` | agent + command | Who confirmed, with what command |

**Promotion rule:** an entry may only be referenced by a report if `status = COMPLETED` and its
`manifest_hash` resolves. An `OBSERVED` environment entry may be cited for facts only, never for effects.

---

## 2. ENTRIES

### EL-000 - Environment baseline audit

```yaml
entry_id: EL-000
logged_at_utc: 2026-12-11T16:20:00Z
kind: ENVIRONMENT
status: OBSERVED
epistemic_claim: NONE
experiment: none
run_id: none
manifest_hash: none
seed: none
subject_models:
  - moe_v7  (weights_digest: abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba;
             param_count: 2623296; tensor_count: 79)
  - moe_v8  (weights_digest: c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2;
             param_count: 2672576; tensor_count: 85)
  - moe_v2, moe_v3  (rejected: model.pt only, pickle, no config)
datasets: []
environment:
  os: "Kali GNU/Linux Rolling 2026.4"
  arch: x86_64
  cpu: "Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz"
  cores_physical: 4
  threads_logical: 8
  ram_gib: 15
  swap_gib: 12
  gpu: "none usable (Intel UHD 620 iGPU only; no CUDA device)"
  project_volume: "/run/media/fsociety/Extension (466G total, 387G free)"
  project_filesystem: "exFAT (no POSIX symlinks, no hardlinks, no file modes, case-insensitive)"
  venv_location: "$HOME/.venvs/john-connor (POSIX; uv venv inside the repo fails - symlink not permitted)"
  lockfile_strategy: "uv pip compile --offline --generate-hashes -> requirements*.lock; uv pip sync --offline --link-mode copy. uv lock cannot resolve universally offline; uv run is unusable in scripts.
  python: "3.12.16 (uv-managed)"
  system_python_unused: "3.14.10"
  uv: "0.13.9"
  uv_cache: "~/.cache/uv (11G)"
  node: "v22.14.0"
  node_package_managers: "npm / pnpm / yarn / bun ABSENT"
  torch: "2.15.0 (cu132 wheel, executed CPU-only)"
  transformers: "4.57.6"
  safetensors: "0.8.0"
  numpy: "2.5.5"
  scipy: "1.18.1"
  fastapi: "offline-available (version pinned at JC-001)"
  pydantic: "v2 (offline-available)"
  uvicorn: "offline-available"
  sqlalchemy: "offline-available"
  cryptography: "offline-available"
  pytest: "offline-available"
  hypothesis: "offline-available"
  mypy: "offline-available"
  ruff: "offline-available"
  bandit: "offline-available"
  pip-audit: "offline-available"
  httpx: "offline-available"
  unavailable_offline: [scikit-learn, matplotlib, plotly, umap-learn]
command: >
  cat /etc/os-release; uname -m; nproc; lscpu; free -g; df -h .;
  uv --version; python3.12 --version; node --version; npm --version;
  ls /run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints;
  python3 <safetensors-header-audit> moe_v7 moe_v8
duration_s: none
metrics:
  moe_v7:
    param_count: 2623296
    tensor_count: 79
    dtype: "F32 (all tensors)"
    file_size_bytes: 10501888
    hidden_size: 64
    num_hidden_layers: 2
    num_attention_heads: 16
    num_key_value_heads: 16
    vocab_size: 256
    intermediate_size: 128
    moe_intermediate_size: 128
    num_experts: 8
    num_experts_per_tok: 2
    shared_expert_intermediate_size: 5632
    max_position_embeddings: 32768
    architecture: "Qwen2MoeForCausalLM"
    model_type: "qwen2_moe"
    config_declared_transformers_version: "5.13.0"
    safetensors_metadata: {format: pt}
  moe_v8:
    param_count: 2672576
    tensor_count: 85
    dtype: "F32 (all tensors)"
    hidden_size: 64
    num_hidden_layers: 2
    num_attention_heads: 16
    num_key_value_heads: 16
    vocab_size: 256
    intermediate_size: 128
    moe_intermediate_size: 128
    num_experts: 9
    num_experts_per_tok: 2
    shared_expert_intermediate_size: 5632
    architecture: "Qwen2MoeForCausalLM"
    model_type: "qwen2_moe"
    tokenizer_files: "absent (config.json, generation_config.json, model.safetensors only)"
artifacts: []
anomalies:
  - "moe_v7 and moe_v8 differ in num_experts (8 vs 9) and tensor count (79 vs 85); weights are NOT interchangeable."
  - "config.json files declare transformers_version 5.13.0, while the verified runtime is 4.57.6. The declared value is stale metadata, not a runtime requirement; the 4.57.6 load is the verified path."
  - "No tokenizer files exist for any checkpoint; a byte tokenizer is therefore an instrument we impose, not one the models were trained with."
  - "safetensors header metadata is {'format': 'pt'} even though the payload is safetensors; the loader must rely on the file format, not this metadata string."
  - "moe_v2 and moe_v3 ship only model.pt (pickle) with no config.json; they are permanently unloadable under the safetensors-only policy and must never be counted as available subjects."
  - "The project volume is exFAT: the venv, SQLite WAL database, Ed25519 keys and audit evidence cannot live there (no modes, no symlinks, no reliable shared-memory locking). Only immutable content-addressed blobs may be stored on it."
  - "config_digest attested for moe_v7: 5c8b943fd4e2cdd6b48d1ebd251506633e5edf3c82a5c21f7ec708a5ff35288e (sha256 of config.json); the registry must reproduce it.
limitations:
  - "This entry records environment facts only. It supports no scientific claim about latent communication."
  - "Parameter and tensor counts were derived from the safetensors headers, not from a full tensor load."
  - "The forward-pass observation below was reported by the pre-architecture environment audit; it was not re-executed by @architect while writing this entry and must be re-verified by tests/contract/test_model_provider_contract.py (JC-031)."
  - "Training provenance of every checkpoint is unknown. Status is EXPERIMENTAL, permanently, until a signed manifest with a declared training record exists."
supersedes: none
verified_by: "@architect - safe header parse plus OS/tooling commands listed above; forward-pass claim pending independent re-verification in JC-031"
```

**Attributed prior observation (imported, not independently re-executed here):** `moe_v7` loads with
transformers 5.25.0 on CPU, reports 2,623,296 parameters, produces a finite forward pass, and
`output_hidden_states=True` yields 3 hidden-state tensors of shape `[1, seq_len, 64]`. Recorded because it
determines the capture contract (`AC-10`), and flagged for re-verification rather than trusted.

**Consequences for the protocol (mechanical, not scientific):**

1. Layer indices available for study: 0, 1, 2 (3 tensors; the third is the final layer output).
2. Hidden width is 64 for both subjects, so an isometric adapter is applicable; however `dst_dim` must still
   be declared and validated, because Etapa 2 will break equality.
3. Because expert counts differ, no weight-level transfer is possible. `EXP-S1-001` is correctly a
   representation-level experiment (see `RESEARCH_PROTOCOL.md` section 13).
4. With `vocab_size = 256` and no tokenizer, `JCByteTokenizer` is the only admissible encoding, and its
   out-of-distribution risk is a first-order validity threat, not a footnote.

---

### EL-001 - `EXP-S1-001` pre-registration

```yaml
entry_id: EL-001
logged_at_utc: 2026-12-11T16:20:00Z
kind: RUN
status: PLANNED
epistemic_claim: HYPOTHESIS
experiment: EXP-S1-001
run_id: none
manifest_hash: none
seed: none
subject_models: [moe_v7, moe_v8]
datasets: [SPS-1, ByteCorp-1, Perturb-1]
environment: "as EL-000"
command: "scripts/jc experiments run EXP-S1-001 --seed 0 --offline"
duration_s: none
metrics: none
artifacts: []
anomalies: []
limitations:
  - "Pre-registration only. No data has been collected. H1, H2, H3, H5 and H6 thresholds are locked and may not be changed after seeing results."
  - "H4 is pre-registered as exploratory, underpowered (n = 21 pairs) and confounded by shared lineage."
supersedes: none
verified_by: "@architect - design reviewed against RESEARCH_PROTOCOL.md section 13"
```

**Note:** this entry exists so the decision rules are timestamped before any run. Executing `EXP-S1-001`
creates `EL-002+` with real `manifest_hash` and metrics; EL-001 is never edited afterwards.

---

## 3. LOG STATISTICS (auto-updated by the runner, maintained manually until JC-090)

| Kind | Count | Completed | Failed | Void |
| :--- | :--- | :--- | :--- | :--- |
| ENVIRONMENT | 1 | 0 (OBSERVED) | 0 | 0 |
| RUN | 1 | 0 (PLANNED) | 0 | 0 |
| CALIBRATION | 0 | 0 | 0 | 0 |
| INCIDENT | 0 | 0 | 0 | 0 |

**Claims supported by this log so far:** `0`. No metric has been produced. No hypothesis has been tested.
Any document in this repository that implies otherwise is in error.
