# ENVIRONMENT AUDIT — MILESTONE 0 (REPOSITORY DISCOVERY)

- **Project:** ATAQUE JOHN CONNOR — BEYOND THE PROMPT
- **Researcher:** Gustavo Lobato Clara | MuRDoK
- **Audit date:** 2026-12-11
- **Auditor:** `@architect`-orchestrator (Principal Orchestrator)
- **Audit type:** Read-only discovery. No downloads, no external service calls used for project state, no production code written.
- **Classification:** Internal / professional scientific research

> Every fact below was produced by an executed command in this session. Nothing is inferred or invented.
> Commands were executed on the local host only. No model download, no package download, no telemetry.

---

## 1. HOST & HARDWARE

| Item | Observed value | Evidence |
| :--- | :--- | :--- |
| OS | Kali GNU/Linux Rolling 2026.4 (kernel 7.1.5+kali-amd64) | `cat /etc/os-release`, `uname -a` |
| Architecture | x86_64 | `lscpu` |
| CPU | Intel Core i5-8250U @ 1.60 GHz, 4 cores / 8 threads, 1 socket | `lscpu` |
| RAM | 15 GiB total, ~12 GiB available at audit time | `free -h` |
| Swap | 12.3 GiB partition (`/dev/nvme0n1p3`) | `swapon --show` |
| GPU | **None available for compute.** Intel UHD Graphics 620 (integrated) only; `nvidia-smi` absent; `torch.cuda.is_available()` unavailable because torch was not installed system-wide | `lspci`, `nvidia-smi` |
| Storage (project) | 466 GB volume, 387 GB free, rotational device `/dev/sda1` | `df -h .`, `lsblk` |
| Project filesystem | **exFAT** (`stat -f` → `exfat`); no POSIX symlinks, no hardlinks, case-insensitive | `stat -f -c '%T' .` |
| Storage (system) | 225 GB NVMe partition, 167 GB free | `df -h /` |
| Resource limits | `nofile` 524288, `nproc` 62168, stack 8 MB; no artificial memory cap | `ulimit -a` |
| LSM | AppArmor available (`aa-status` present); SELinux not present | `aa-status`, `getenforce` |

**Consequence:** the mandatory execution profile is **CPU-only**. A GPU profile remains a documented, configurable target but cannot be validated on this host. All performance budgets must be CPU-calibrated.

**exFAT consequence (verified failure):** `uv venv` inside the repository fails with
`Operation not permitted` while creating `.venv/bin/python` → symlink. `python -m venv --copies`
also fails on the `lib64 → lib` symlink. The virtual environment must therefore live on a POSIX
filesystem (`$HOME/.venvs/john-connor` by default, overridable with `JC_VENV`), and package
installation uses `--link-mode copy`. This is a host constraint, not a product dependency.

**Lockfile consequence (verified):** `uv lock --offline` cannot complete universal resolution for
`sqlalchemy==2.1.8` because the local cache holds the extracted wheel metadata but not the original
wheel required by the universal lock. `uv pip compile --offline --generate-hashes` succeeds and
produces platform-specific, hash-pinned lockfiles (`requirements.lock`, `requirements-dev.lock`).
The reproducible installation path is therefore `uv pip sync --offline` against those locks, and
`uv run` is not used by the scripts.

---

## 2. TOOLCHAIN

| Tool | Version / Status | Evidence |
| :--- | :--- | :--- |
| Python (system) | 3.14.10 | `python3 --version` |
| Python (project) | 3.12.16 (uv-managed CPython) | `uv python list` |
| uv | 0.13.9 | `uv --version` |
| pip | 26.3 (system, 3.14) | `python3 -m pip --version` |
| git | present | `command -v git` |
| Node.js | v22.14.0 | `node --version` |
| npm / pnpm / yarn / bun | **all absent** | `command -v` |
| ruff | 0.17.6 (offline-capable) | probe venv |
| pytest | 9.2.0 (offline-capable) | probe venv |
| mypy | 2.4.1 (offline-capable) | probe venv |
| bandit | 1.9.4 (offline-capable) | probe venv |
| pip-audit | 2.10.1 (offline-capable) | probe venv |
| sqlite3 | present | `command -v sqlite3` |
| PostgreSQL | client config present (`pg_config`), not required for the initial phase | `command -v pg_config` |

**Python selection:** 3.12.16, because the offline wheel set for torch/transformers is `cp312`. The system 3.14 interpreter is not used for the project.

---

## 3. OFFLINE PACKAGE ENVELOPE (VERIFIED BY INSTALLATION)

A throw-away venv was created at `/tmp/jc_probe` with `uv venv --python 3.12 --offline` and packages were resolved with `uv pip install --offline`, i.e. **exclusively from the local uv cache**. No network fetch occurred. Installed and imported successfully:

| Package | Version | Needed for |
| :--- | :--- | :--- |
| torch | 2.15.0 (`+cu132` build, executed CPU-only) | model runtime |
| transformers | 4.57.6 | architecture loading, hidden states |
| safetensors | 0.8.0 | artifact storage |
| numpy | 2.5.5 | linear algebra core |
| scipy | 1.18.1 | CCA / Procrustes / statistics |
| fastapi | 0.166.0 | local API |
| pydantic | 2.14.4 | schemas |
| uvicorn | 0.56.0 | ASGI server |
| sqlalchemy | 2.1.8 | persistence |
| cryptography | 50.0.2 | Ed25519, SHA-256 |
| pytest | 9.2.0 | tests |
| hypothesis | 6.170.40 | property-based tests |
| mypy | 2.4.1 | strict typing |
| ruff | 0.17.6 | lint/format |
| bandit | 1.9.4 | SAST |
| pip-audit | 2.10.1 | dependency audit |
| python-multipart | 0.0.34 | FastAPI forms |
| pydantic-settings | 2.16.4 | configuration |
| httpx | 0.29.0 | API integration tests |

**Verified unavailable offline (do not add as dependencies):**

| Package | Status | Mitigation adopted |
| :--- | :--- | :--- |
| scikit-learn | only ancient cp36–cp38 wheels in cache | implement PCA / CKA / SVCCA / CCA / Procrustes / k-means natively with NumPy + SciPy |
| matplotlib | absent | hand-built SVG/Canvas visualizations in the dashboard; numeric exports as JSON/CSV |
| plotly | absent | same |
| umap-learn | absent | PCA + t-SNE (native or deferred), UMAP documented as future optional extra |

**Network policy:** external DNS/HTTPS happened to be reachable at audit time on this host, but the product contract is **offline-first and zero-cloud**. Runtime components must never initiate network calls; dependency installation is restricted to the local uv cache (`--offline`). A dedicated automated offline test will enforce this (see `SPEC.md`, `AC-01`; the acceptance node asserts zero sockets at install, startup and across the core flows).

---

## 4. LOCAL MODEL INVENTORY

Location (read-only, outside the repository): `/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints/`

| Artifact | Files | Architecture | Parameters | Status |
| :--- | :--- | :--- | :--- | :--- |
| `moe_v2` | `model.pt` only | unknown (no config) | unknown | **Rejected**: pickle-based artifact, no schema, no config |
| `moe_v3` | `model.pt` only | unknown (no config) | unknown | **Rejected**: same reason |
| `moe_v4` | `config.json`, `model.safetensors`, `generation_config.json` | Qwen2MoE, 8 experts | ~2.4 M | Candidate (loader not yet validated) |
| `moe_v5` | same | Qwen2MoE, 8 experts | ~2.5 M | Candidate |
| `moe_v6` | same | Qwen2MoE, 8 experts | ~2.5 M | Candidate |
| `moe_v7` | same | Qwen2MoE, 8 experts | 2,623,296 (79 tensors, counted) | **Validated loader + forward pass** |
| `moe_v8` | same | Qwen2MoE, 9 experts | 2,672,576 (85 tensors, counted) | Candidate (same family; 9 vs 8 experts) |

Common configuration (`moe_v7`, `moe_v8`): `model_type=qwen2_moe`, `hidden_size=64`, `num_hidden_layers=2`, `num_attention_heads=16`, `num_key_value_heads=16`, `intermediate_size=128`, `moe_intermediate_size=128`, `num_experts_per_tok=2`, `vocab_size=256`, `tie_word_embeddings=false`, `max_position_embeddings=32768`.

Hash evidence (SHA-256):

```text
abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba  moe_v7/model.safetensors
c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2  moe_v8/model.safetensors
5c8b943fd4e2cdd6b48d1ebd251506633e5edf3c82a5c21f7ec708a5ff35288e  moe_v7/config.json
```

Load + inference smoke test (`transformers==5.25.0`, CPU, dtype float32):

```text
params 2623296
logits torch.Size([1, 5, 256])  hidden_states 3 x torch.Size([1, 5, 64])
finite True
```

Throughput probe (4 threads, seq_len=128, batch=1, 5 warm runs): **18.8 ms/forward ≈ 6,825 tokens/s**. Full latent experiments on micro-models are therefore computationally feasible on this host. Real 7B-class models would not be (documented limitation).

### 4.1 Tokenizer gap

No tokenizer files (`tokenizer.json`, `vocab.json`, `merges.txt`) exist for any checkpoint. `vocab_size=256` is consistent with a byte-level alphabet. Therefore:

- A deterministic **JCByteTokenizer** (UTF-8 bytes ↔ IDs 0..255, lossless, reversible) is specified as an **experimental instrument**, not as a claim about how the upstream checkpoints were trained.
- A byte tokenizer restricts textual baselines (no wordpiece semantics) and must be declared in every report.
- These checkpoints are microscopic, of uncertain training provenance, and must be labelled `EXPERIMENTAL`. No result obtained with them may be generalized to production LLMs or to a "universal latent language".

---

## 5. REPOSITORY STATE

| Item | State | Evidence |
| :--- | :--- | :--- |
| Project directory | existed and was empty | `ls -la` |
| Git | **not** a repository at start; `git init` executed during Milestone 0 | `git status` → fatal, then `git rev-parse --is-inside-work-tree` → true |
| Existing source code | none | `ls -la` |
| Existing SDD documents | none | `ls -la` |
| Local model registry | none | `find` |
| Datasets | none in project; external corpora not assumed | `find` |
| Secrets in tree | none (empty tree) | n/a |

---

## 6. CAPABILITY MATRIX (HONEST FEASIBILITY)

| Capability | Feasible now | Constraint / note |
| :--- | :--- | :--- |
| Load local safetensors micro-models on CPU | **Yes** (verified) | transformers 5.25.0, no network |
| Extract embeddings and hidden states | **Yes** (verified `output_hidden_states`) | memory bounded, 2 layers × 64 dims |
| Same-family A→B experiment (Etapa 1) | **Yes** | moe_v7 → moe_v8, byte tokenizer, declared caveats |
| Cross-architecture experiment (Etapa 2) | **No, blocked** | only one architecture family exists locally; cannot fabricate a second architecture |
| Multimodal experiment (Etapa 3) | **No, blocked** | no image/audio encoders available locally |
| Native PCA / CKA / SVCCA / CCA / Procrustes | **Yes** | NumPy/SciPy only |
| UMAP | **No** | dependency unavailable offline; deferred, PCA/t-SNE instead |
| Scientific plots as image files | **No** (library) | buildless SVG/Canvas in dashboard; JSON/CSV export |
| Local FastAPI + SQLite service | **Yes** | offline install verified |
| Buildless dashboard (no npm) | **Yes** | ES2022 modules + CSS, served locally |
| GPU acceleration | **No** | no CUDA device |
| Ed25519 signing / SHA-256 / hash-chain audit | **Yes** | `cryptography` available |

---

## 7. RISK REGISTER (M0)

| ID | Risk | Severity | Likelihood | Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| R-01 | Micro-models with unknown provenance produce semantically meaningless results | HIGH (scientific validity) | HIGH | Label all findings EXPERIMENTAL; require baselines and permutation controls; never generalize; report negative results |
| R-02 | No second architecture available → Etapa 2 blocked | MEDIUM (scope) | CERTAIN | Gate M7; document as blocked pending authorized local artifacts; no fake second model |
| R-03 | No scikit-learn/matplotlib → hidden dependency creep | MEDIUM | MEDIUM | Ban imports in CI via import-guard test; native implementations only |
| R-04 | CPU-only host makes larger models infeasible | MEDIUM | CERTAIN | Micro-model pilot; memory/tensor caps; lazy loading; document limits |
| R-05 | torch wheel is a CUDA build on a CPU host (large, but functional) | LOW | CERTAIN | Pin in lockfile; CI verifies CPU execution; size documented |
| R-06 | Lack of npm blocks conventional React/Vite build | LOW | CERTAIN | Buildless dashboard architecture (ADR-004) |
| R-07 | Pickle artifacts (`moe_v2/v3`) could enable code execution if loaded | HIGH (security) | LOW | Hard ban on pickle; safetensors-only loader; bandit + tests |
| R-08 | Network accidentally reachable → silent remote calls | HIGH (contract) | LOW | Offline contract test with socket monkeypatching + startup guard |

---

## 7.1 FINALIZATION UPDATE (2026-12-11)

The baseline facts above were verified with `transformers==4.57.6`. During the MILESTONE 0 gate,
`pip-audit` reported six known advisories in that version (remote-code / checkpoint deserialization
paths). The dependency was upgraded to **`transformers==5.25.0`**, both hash-pinned locks were
regenerated offline, and the full verification was repeated:

| Check | Result |
| :--- | :--- |
| Offline resolution with `transformers==5.25.0` | PASS (`uv pip compile --offline --generate-hashes`) |
| Model smoke `moe_v7` (`local_files_only=True`) | PASS: 2,623,296 params, 3 hidden states `[1,5,64]`, logits finite |
| Full test suite | PASS: 192 tests |
| `pip-audit --local` | PASS: no known vulnerabilities |
| `ruff`, `ruff format --check`, `mypy --strict`, `bandit`, `scripts/audit.sh` | PASS |

The historical measurements (4.57.6) remain recorded in `EXPERIMENT_LOG.md`; the current runtime
baseline is 5.25.0. See `DECISION_LOG.md` ADR-011.

---

## 8. GATE DECISION FOR THIS ITERATION

MILESTONE 0 **PASSED** on 2026-12-11 against these conditions:

1. All `.factory/` contracts exist and are internally consistent.
2. The repository skeleton and offline bootstrap manifest exist, and `bash scripts/bootstrap.sh` resolves.
3. Factory-state validation tests pass (documents present, tasks well-formed, AC/task cross-references valid).
4. The environment audit (this file) is committed.
5. Only foundational code (core primitives, environment CLI, test harness) was written — no scientific module or claim.

MILESTONE 1 is only *prepared* (tasks and acceptance criteria), not implemented, per the master prompt ordering.

---

## 9. REPRODUCTION COMMANDS

```bash
# Host
uname -a; lscpu; free -h; df -h .; lsblk; command -v nvidia-smi || echo "no cuda"

# Toolchain
python3 --version; uv --version; uv python list

# Offline environment (from repo root)
JC_VENV="${JC_VENV:-$HOME/.venvs/john-connor}"
uv venv --python 3.12 --offline "$JC_VENV"
uv pip sync --offline --link-mode copy --python "$JC_VENV/bin/python" requirements-dev.lock
uv pip install --offline --link-mode copy --python "$JC_VENV/bin/python" \
  --no-build-isolation --no-deps -e .
"$JC_VENV/bin/python" -m pytest -q tests/factory tests/offline

# Model smoke test (no network; planned CLI entry point for M2)
"$JC_VENV/bin/python" -m john_connor.cli models probe --path /run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints/moe_v7
```

---

## 10. CROSS-REFERENCE AMENDMENT (by `@architect`, 2026-12-11)

This audit is the authoritative source for the environment facts above, and three of them changed the
contract set during the same iteration. For traceability:

| Audit fact | Contract that was amended | Nature of the correction |
| :--- | :--- | :--- |
| §1 exFAT filesystem (no symlinks, no modes, no hardlinks) | `ARCHITECTURE.md §1.2` (new), `ADR-002/005/006`, `SPEC.md §0.1`, `SECURITY_MODEL.md §8` | venv, DB, keys and audit state must live on a POSIX data root; only immutable blobs may use the 387 GiB exFAT volume |
| §1 `uv lock` cannot resolve offline; `uv run` unusable | `SPEC.md AC-01/NFR-02`, `TASKS.md JC-001` | hash-pinned `requirements*.lock` + `uv pip sync --offline --link-mode copy`; `scripts/py` / `scripts/jc` entrypoints |
| §4 `moe_v2`/`moe_v3` are pickle-only and rejected | `RESEARCH_PROTOCOL.md H4` | the loadable pair space is 10 (`moe_v4..v8`), not 21 |
| §3 exact verified versions | `ARCHITECTURE.md §1` | concrete pins recorded instead of "pinned" |

The offline network-policy citation in §3 was corrected from `AC-33` to `AC-01` because `AC-33` covers HTTP
header/rate-limit hardening, while `AC-01` is the offline criterion.
