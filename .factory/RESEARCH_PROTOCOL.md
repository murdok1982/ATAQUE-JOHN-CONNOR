# RESEARCH PROTOCOL (SCIENTIFIC CONTRACT)

- **Project Name:** ATAQUE JOHN CONNOR (codename: BEYOND THE PROMPT)
- **Document Role:** Normative. No result may be reported outside this protocol. A deviation is a new run
  with a new manifest, never an edit to a result.
- **Primary Domain:** Latent-representation transfer between independently trained language models
- **Secondary Domain:** Defensive detection of manipulated latent channels
- **Status:** `LOCKED` v1 for Etapa 1 (same-family, CPU-only). Later stages are gated and not yet specified in
  executable detail.
- **Last Updated By:** `@architect`

---

## 1. WHAT THIS PROGRAM CAN AND CANNOT ESTABLISH

**Can establish (within the tested scope):** whether, between two specific micro-checkpoints of the same
architecture family, a measured representation mapping beats explicitly named controls on a pre-registered
metric with a confidence interval; whether manipulation of that channel is detectable at a stated false
positive rate; whether the envelope/provenance controls reject a defined catalogue of attacks.

**Cannot establish, and must never be claimed:** that latent channels constitute a universal inter-model
language; that results transfer to production-scale LLMs; that a decoded meaning is the sender's intended
meaning; that a passed integrity check implies benign content; that two models "understand" each other.

**Scope of "semantic" in this protocol.** The subjects have `vocab_size = 256`, a 64-dimensional hidden
state, two layers and no tokenizer files. "Semantic decoding" here means **recovering a category label for a
structured byte pattern from its hidden state**, where categories are structural/algorithmic families of a
byte string (repetition, alternation, nesting, periodic runs). This is a deliberately narrow, auditable
definition. It is *not* natural-language meaning, and every report must say so in the first paragraph.

---

## 2. RESEARCH QUESTIONS

| ID | Research question | Stage | Primary metric |
| :--- | :--- | :--- | :--- |
| **RQ1** | Do two independently trained same-family checkpoints (`moe_v7`, `moe_v8`) place structurally similar inputs into a linearly alignable region of representation space, beyond what random initialization would produce? | 1 | Held-out alignment `R^2` and retrieval top-1 vs B1 |
| **RQ2** | Among identity, affine, orthogonal (Procrustes), CCA-projection and shallow-MLP mappings of equal capacity budget, which maximizes cross-model retrieval of matched inputs? | 1 | Retrieval top-1 / top-5 |
| **RQ3** | Is the structural category of a byte pattern linearly decodable from layer-2 hidden states above a surface-statistics baseline? | 1 | Probe accuracy vs B2 |
| **RQ4** | Does representational similarity (linear CKA, SVCCA similarity) between two checkpoints predict transfer accuracy across model pairs? | 1 (underpowered) / 2 | Spearman rho across pairs |
| **RQ5** | How much perturbation of a valid representation is required to change the decoded category, and can such perturbation be detected at a fixed false-positive rate? | 1 | Detection TPR at FPR <= 5% |
| **RQ6** | Do content-addressed payloads, Ed25519-bound envelopes and derived provenance prevent substitution, replay and provenance spoofing in a cross-model pipeline? | 1 | Attack rejection rate (must be 100% of catalogue) |
| **RQ7** | Does trust scoring with decay and quarantine suppress malicious messages without materially blocking benign traffic? | 1 | Benign acceptance rate vs malicious acceptance rate |
| **RQ8** | Do the Stage-1 findings replicate across seeds and instance orderings under the pre-registered decision rules? | 1 | Agreement of verdicts across 5 seeds |

**RQ priority for Etapa 1:** RQ1 > RQ3 > RQ2 > RQ6 > RQ5 > RQ7 > RQ8 > RQ4 (RQ4 is explicitly underpowered with
the available checkpoints and is reported as exploratory only).

---

## 3. EPISTEMIC STATES

Every claim in any artifact carries exactly one state. States are ordered by evidence strength; a claim may
only move forward with new evidence, and may move to `REFUTED` at any time.

| State | Definition | Minimum evidence required | Allowed language |
| :--- | :--- | :--- | :--- |
| `HYPOTHESIS` | A stated, falsifiable proposition with a decision rule. | Written in this document with a falsification criterion | "We hypothesize", "we predict" |
| `PROPOSED` | A concrete experimental design intended to test a hypothesis; not yet executed. | Registered in `experiments.design_json` with seeds and metrics | "We propose to test" |
| `EXPERIMENTAL` | A result from a completed run that has not been replicated. Includes all subject-model provenance status. | Run in `SUCCEEDED` state, manifest present, baselines computed, CI reported | "In our run (n=...), we observed" |
| `DEMONSTRATED` | A result that passed its pre-registered decision rule, with baselines and a reported effect size, on a held-out split, and survived the negative controls. | + holdout evaluation, + control results, + `p`/CI per rule | "We demonstrate, within this setup" |
| `REPLICATED` | A `DEMONSTRATED` result reproduced independently: different seed set, and either a different data split or a rerun from the same manifest on a clean data directory. | + >= 3 seeds agreeing, + rerun manifest match | "We replicate" |
| `REFUTED` | The pre-registered decision rule failed. A first-class delivered outcome. | Rule + the statistic that failed it | "We refute", "our hypothesis failed" |

**Transition rules**
1. `HYPOTHESIS -> DEMONSTRATED` is forbidden; it must pass through `PROPOSED -> EXPERIMENTAL`.
2. `EXPERIMENTAL -> DEMONSTRATED` requires the decision rule to have been written **before** the run
   (pre-registration is the manifest's `decision_rule` field, hashed at run start).
3. `DEMONSTRATED -> REPLICATED` requires at least 3 seeds and a manifest-identical rerun.
4. Any state -> `REFUTED` requires only a failed decision rule, and must be recorded even if inconvenient.
5. Provenance status of subjects (`EXPERIMENTAL`) is orthogonal: it caps how strongly a *result* may be
   phrased, but does not change a claim's epistemic state.

---

## 4. HYPOTHESES, DECISION RULES AND FALSIFICATION

All thresholds are **pre-registered**. Changing one after seeing data is a protocol violation and requires a
new hypothesis ID (e.g. `H1b`) with its own run.

### H1 - Linear alignability of same-family representations

- **Statement:** Layer-2 hidden states of `moe_v7` and `moe_v8` for the same byte input are related by an
  affine map that generalizes to held-out inputs.
- **Prediction:** held-out `R^2(affine) >= 0.90` and recomputed from an instance-disjoint split.
- **Falsification:** `R^2(affine) < 0.70`, **or** the 95% bootstrap CI upper bound on `R^2` is `< 0.80`.
- **Controls that must lose:** B1 (random-init model) must not reach `R^2 >= 0.70`; B3 (dimension-permuted
  latent) must not reach `R^2 >= 0.50`.
- **Stage:** 1. **Metrics:** `r2_holdout`, bootstrap CI, `mse_holdout`.

### H2 - The shared structure is rotation-like, not arbitrary

- **Statement:** an orthogonal (Procrustes) map captures most of the alignable structure, i.e. the two spaces
  differ mainly by rotation/reflection rather than by anisotropic rescaling.
- **Prediction:** `top1(orthogonal) >= top1(affine) - 0.05`.
- **Falsification:** `top1(orthogonal) < top1(affine) - 0.10` absolute (the rotation constraint is materially
  costly), or `R^2(orthogonal) < 0.75` while `R^2(affine) >= 0.90`.
- **Stage:** 1. **Metrics:** retrieval top-1 for both adapters, `R^2` both.

### H3 - Structural category is linearly decodable from latent state, above surface statistics

- **Statement:** a linear probe on layer-2 hidden states recovers the SPS-1 family of a held-out byte string
  better than a surface n-gram baseline that sees the raw bytes.
- **Prediction:** `top1(probe) - top1(B2_surface) >= 0.10` absolute on the family-disjoint holdout.
- **Falsification:** the gain is `< 0.03` absolute, **or** the 95% CI on the difference includes 0.
- **Controls:** B6 (shuffled labels) must sit within the CI of chance; B3 (permuted dimensions) must lose at
  least 50% of the gain.
- **Stage:** 1. **Metrics:** top-1, top-5, MRR, ECE, paired bootstrap difference CI.

### H4 - Representational similarity predicts transfer (exploratory, underpowered)

- **Statement:** across all loadable checkpoint pairs (`moe_v4`..`moe_v8`, **10** unordered pairs), linear CKA
  between layer-2 states correlates with cross-model retrieval top-1.
- **Prediction:** Spearman `rho >= 0.60`.
- **Falsification:** `rho < 0.30`, **or** the 95% CI includes 0.
- **Explicit caveat, pre-registered:** with n = 10 pairs and non-independent pairs (shared lineage), this test
  is **underpowered and confounded**. It is reported as `EXPERIMENTAL` at best, never `DEMONSTRATED`, and must
  carry the words "exploratory, underpowered, confounded by shared lineage" in the same paragraph as the
  number. A null result here is more informative than a positive one.
- **Stage:** 1 (exploratory) / 2 (proper).
- **Pair exclusion (verified):** `moe_v2` and `moe_v3` ship only `model.pt` (pickle, no `config.json`) and are
  permanently rejected by the safetensors-only loader (`SECURITY_MODEL.md T-09`). They contribute **zero**
  pairs. Claiming otherwise would require loading a pickle artifact, which the security model forbids.

### H5 - Manipulation of a valid representation is detectable

- **Statement:** a representation perturbed enough to flip the decoded category is separable from clean
  representations at a controlled false-positive rate.
- **Prediction:** at `target_fpr = 0.05`, `TPR >= 0.80` on the synthetic injection battery (mean shift along a
  reference subspace, amplitude swept to the minimum that flips the category).
- **Falsification:** `TPR < 0.60` at `FPR <= 0.05`.
- **Controls:** clean payloads from the same model must have `FPR <= 0.05` (measured, not assumed); a
  perturbation *below* the category-flip threshold is expected to be undetectable and is reported as the
  detector's sensitivity floor.
- **Stage:** 1. **Metrics:** TPR, FPR, AUROC, threshold, feature attribution agreement.

### H6 - Envelope, provenance and policy controls eliminate the catalogued attacks

- **Statement:** the defense pipeline rejects 100% of the attacks in the `SECURITY_MODEL.md` section 5
  catalogue (T-02, T-03, T-04, T-07, T-08, T-09, T-10) and never accepts a message that fails a control.
- **Prediction:** rejection rate `= 1.000` over the deterministic attack harness (>= 50 crafted cases per
  threat), with zero false accepts.
- **Falsification:** **any single** false accept. This is a deterministic property test, not a statistical
  claim; there is no CI and no tolerance.
- **Stage:** 1. **Metrics:** rejects/attempts per threat, false-accept count (must be 0).

---

## 5. VARIABLES

| Class | Variable | Levels / range | Handling |
| :--- | :--- | :--- | :--- |
| **Independent** | Source model | `moe_v7` (primary), `moe_v8` (primary target) | Fixed per run; fingerprints recorded |
| | Adapter type | identity, affine, orthogonal, cca_projection, mlp_shallow | One level per cell, same capacity budget |
| | Layer | 0 (embeddings), 1, 2 (final) | Layer 2 primary; 0 and 1 reported as secondary |
| | Position strategy | mean (primary), last, all | Mean-pool primary to remove length confound |
| | Split | instance-disjoint (primary), family-disjoint (holdout) | Both reported |
| | Seed | 0, 1, 2, 3, 4 | All five for adapters, probes and bootstraps |
| | Perturbation amplitude | 0, 0.5, 1, 2, 4 sigma (sweep) | Defense sweep |
| **Dependent** | Retrieval top-1 / top-5 / MRR | `[0, 1]` | Primary for RQ1/RQ2 |
| | Alignment `R^2`, MSE | `(-inf, 1]`, `[0, inf)` | Primary for H1 |
| | Probe accuracy, ECE | `[0, 1]` | Primary for H3 |
| | CKA (linear, RBF), SVCCA similarity | `[0, 1]` | RQ4 predictor |
| | Detection TPR / FPR / AUROC | `[0, 1]` | RQ5 |
| | Decision code, rejection rate | categorical / `[0, 1]` | RQ6/RQ7 |
| **Controlled** | Sequence length | exactly 12 bytes for every probe item | Removes the largest confound |
| | Tokenizer | `JCByteTokenizer` v1, deterministic, no special tokens | Identical for all subjects |
| | Batch size | 1 | Deterministic, no padding |
| | Torch threads | 4 | Fixed |
| | Compute dtype | float32 | No mixed precision on CPU |
| | Dropout | 0 (eval mode) | Determinism |
| | Seeds (library) | `random`, `numpy`, `torch` all seeded from one run seed | Recorded in manifest |
| **Confounders (declared)** | Training corpus overlap between v7 and v8 | Unknown | Cannot be controlled; bounds interpretation |
| | Parameter-count difference (2,623,296 vs 2,672,576) | Known | Extra expert changes capacity; alignment may be partly trivial |
| | Shared lineage / initialization | Unknown | A high `R^2` may reflect shared ancestry, not learned convergence |
| | No tokenizer files | Known | Byte tokenizer is our instrument, not theirs; vocabulary mismatch is possible |
| | Single hardware profile | Known | No claim of portability |

---

## 6. DATASETS

All datasets are generated deterministically from a seed by code in `benchmarks/datasets.py`. No dataset is
downloaded. Golden generators are versioned; changing a generator requires a new dataset version and
invalidates cross-version comparisons.

### D1 - `SPS-1` Structural Probe Set v1

- **Size:** 12 families x 32 instances = 384 sequences. Every sequence is exactly **12 bytes**.
- **Families (structural/algorithmic, not natural language):**

| ID | Family | Construction | Why it is interesting |
| :--- | :--- | :--- | :--- |
| F01 | `single_repeat` | one symbol repeated 12x | Degenerate baseline; must be easy, checks for triviality |
| F02 | `period_2` | ABAB... | Minimal periodicity |
| F03 | `period_3` | ABCABC... | Period-3 grouping |
| F04 | `period_4` | ABCDABCD... | Period-4 grouping |
| F05 | `ascending_run` | consecutive byte values | Ordered magnitude |
| F06 | `descending_run` | reverse of F05 | Direction sensitivity |
| F07 | `mirror` | 6 bytes + their reverse | Palindrome structure |
| F08 | `nested` | balanced delimiters at depth 3 | Hierarchical structure |
| F09 | `alternating_class` | alternating printable/non-printable | Feature switching |
| F10 | `arithmetic_stride` | arithmetic progression mod 256, stride 7 | Modular structure |
| F11 | `uniform_random` | uniform bytes (seeded) | Noise control: must be *hard* |
| F12 | `block_repeat` | 3-byte block repeated 4x | Chunking |

- **Split discipline:** instance-disjoint first (70/15/15 by instance within family, 268/58/58), then
  **family-disjoint**: families F03, F08, F11 are entirely held out (96 sequences) to test generalization to
  unseen structure, not memorization of family identity.
- **Confound control:** identical length (12) for all items; no delimiters/padding; byte values drawn from the
  full 0-255 range but with a per-family constraint that is documented in code.

### D2 - `ByteCorp-1` Baseline Byte Corpus v1

- **Size:** 4 shards x 512 sequences = 2048 sequences of length 12.
- **Shards:** `printable_ascii` (English-like token salad), `code_like` (brackets, operators, identifiers),
  `uniform_bytes`, `low_entropy_repeat`.
- **Role:** a broader, less curated distribution to test whether probe accuracy survives outside the probe set,
  and to give the anomaly detector a realistic reference distribution.

### D3 - `Perturb-1` Defense Perturbation Battery v1

- **Content:** for each of 96 sampled clean representations: (a) amplitude sweep of mean shift along the
  reference subspace, (b) isotropic Gaussian noise at matched norm, (c) dimension permutation, (d) swap with
  another family's representation (semantic substitution), (e) exact replay, (f) truncated/reordered positions.
- **Role:** RQ5/H5 sensitivity and false-positive measurement. Ground truth is known by construction.
- **Rule:** perturbations are generated from our own subjects only; they are never exported as an attack
  against a third-party system.

### D4 - Cross-architecture corpus (Etapa 2) - **NOT AVAILABLE**

No non-`qwen2_moe` checkpoint exists locally. D4 is `BLOCKED`. Substituting synthetic "different
architectures" would produce a cross-architecture claim with no cross-architecture subject, which is
prohibited. Stage 2 remains closed until a real artifact is present.

### D5 - Multimodal corpus (Etapa 3) - **NOT AVAILABLE**

No local multimodal encoder. D5 is `BLOCKED`.

### Dataset integrity

Every dataset has a `dataset_hash` = SHA-256 over the canonical serialization of its generated items plus the
generator version constant. The hash is recorded in every run manifest; a changed hash with the same version
string is a defect.

---

## 7. METRICS

All metrics are computed natively (NumPy/SciPy) with formulas fixed here. No metric may be added to a report
without a definition in this table.

| ID | Metric | Definition | Range | Role |
| :--- | :--- | :--- | :--- | :--- |
| M-01 | `retrieval_top1` | For each source vector, the nearest destination vector by cosine similarity; correct if it corresponds to the same input instance | `[0,1]` | Primary RQ1/RQ2 |
| M-02 | `retrieval_top5` | Correct instance present in the 5 nearest destination vectors | `[0,1]` | Secondary |
| M-03 | `mrr` | Mean of `1/rank` of the correct destination vector | `(0,1]` | Ranking quality |
| M-04 | `cosine_alignment` | Mean cosine similarity between mapped source and target for matched pairs | `[-1,1]` | Directional agreement |
| M-05 | `cka_linear` | `||Yc^T Xc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)` on centered features | `[0,1]` | RQ4 predictor |
| M-06 | `cka_rbf` | Same with an RBF kernel, bandwidth = median pairwise distance | `[0,1]` | Nonlinear similarity |
| M-07 | `svcca_similarity` | Mean canonical correlation after per-neuron SVCCA with 99% variance retention | `[0,1]` | RQ4 predictor |
| M-08 | `reconstruction_mse` | `mean(||f(x) - y||^2)` on held-out pairs | `[0,inf)` | H1 |
| M-09 | `r2_holdout` | `1 - SS_res/SS_tot` on held-out pairs | `(-inf,1]` | H1 primary |
| M-10 | `spearman_rho` | Rank correlation between per-pair CKA and per-pair top-1 | `[-1,1]` | H4 |
| M-11 | `probe_top1` | Linear-probe accuracy on family-disjoint holdout | `[0,1]` | H3 primary |
| M-12 | `transfer_accuracy_delta` | `probe_top1 - baseline_top1` for the same split | `[-1,1]` | H3 primary |
| M-13 | `ece` | `sum_b (n_b/N) * |acc_b - conf_b|`, 10 equal-width confidence bins | `[0,1]` | Calibration |
| M-14 | `tpr_at_fpr` | True positive rate at the threshold achieving the target FPR | `[0,1]` | H5 |
| M-15 | `auroc` | Area under the ROC curve, computed by trapezoid on the empirical curve | `[0,1]` | H5 secondary |
| M-16 | `attack_rejection_rate` | Rejected / attempted, per threat | `[0,1]` | H6 (must be 1.0) |
| M-17 | `benign_acceptance_rate` | Accepted benign / benign attempted at a given trust configuration | `[0,1]` | RQ7 |

**Prohibited metrics/claims:** no "accuracy" without naming the split; no percentage without `n`; no
correlation without the number of pairs; no decoder confidence presented as probability of correctness
without an ECE number in the same view.

---

## 8. BASELINES (B1-B6) - all mandatory in every relevant run

A result that does not beat the appropriate baseline is reported as a null result. Baselines are computed in
the same run, same splits, same seeds.

| ID | Baseline | What it controls for | Implementation |
| :--- | :--- | :--- | :--- |
| **B1** | Random-init control | "Did training do anything at all?" | Same architecture, weights drawn from the configured `initializer_range` with the run seed; identical tokenizer and capture path |
| **B2** | Surface/textual baseline | "Can you do it without latents?" | Multinomial naive Bayes over byte 3-grams on raw bytes, implemented in NumPy; same train/test split |
| **B3** | Degraded-latent control | "Is it the geometry or just the marginals?" | Source vectors with dimensions permuted by a fixed seed (destroys correspondence, preserves distribution) |
| **B4** | Identity adapter | "Does any mapping help?" | `dst = src` with dimension check; if `src_dim != dst_dim`, the baseline is declared `NOT_APPLICABLE` and reported as such |
| **B5** | Mean-pooled nearest centroid | "Is a learned mapping needed?" | Class centroid in destination space, nearest-centroid assignment; no learned transform |
| **B6** | Shuffled-label control | "Is the probe learning signal or leakage?" | Labels permuted with the run seed; expected near chance (`1/12`); a result far above chance indicates leakage and invalidates the run |

**Mandatory baseline matrix**

| Research question | Required baselines | Additional control |
| :--- | :--- | :--- |
| RQ1 (alignability) | B1, B3, B4 | family-disjoint holdout |
| RQ2 (adapter choice) | B4, B5 | equal capacity budget across adapters |
| RQ3 (decodability) | B2, B6, B3 | family-disjoint holdout |
| RQ4 (similarity predicts) | - | 10 loadable pairs, declare underpowered |
| RQ5 (detectability) | clean-distribution FPR | amplitude sweep |
| RQ6 (attack rejection) | - | deterministic harness, 0 false accepts |
| RQ7 (trust utility) | no-trust configuration | benign vs malicious acceptance |

---

## 9. EXPERIMENTAL CONTROLS

1. **Seeds:** adapter fitting, probe training, bootstrap resampling and dataset shuffling all use the run seed;
   the report aggregates over seeds `0..4` and reports per-seed values plus the mean.
2. **Split independence:** train/val/test are instance-disjoint. A second evaluation on the family-disjoint
   holdout is always reported separately and never averaged with the instance-disjoint number.
3. **Permutation tests:** for every "beats baseline" claim, the null distribution is built by permuting the
   correspondence between source and target vectors (`n = 10,000`), and the observed statistic is compared to
   that null.
4. **Shuffled-label control (B6):** runs on every probe training; a B6 result above the chance CI aborts the
   claim and opens a defect task.
5. **Permutation of dimensions (B3):** proves the effect is geometric, not a marginal-distribution artifact.
6. **Determinism check:** each configuration is run twice in the same process; identical bytes expected for
   deterministic stages (capture, hashing, adapter application).
7. **No test-set peeking:** the test split is evaluated once per configuration per run. All model/capacity
   selection uses validation only. Re-selecting after seeing test results is a protocol violation and must be
   logged as such.
8. **Frozen pretrained weights:** subject models are never fine-tuned. Any parameter update to a subject is a
   different experiment class and is out of scope.
9. **Fixed thread count and dtype:** no runtime variation that could change numerics between cells.

---

## 10. STATISTICS

| Topic | Specification |
| :--- | :--- |
| Estimator reporting | Every metric is reported as `point [ci_low, ci_high]`, with `n` and the number of resamples |
| Confidence intervals | Percentile bootstrap, `n_resamples = 10,000`, `alpha = 0.05`, resampling at the **instance** level (not the vector level) to respect within-instance dependence |
| Paired comparisons | Paired bootstrap on the per-instance difference (adapter vs baseline, probe vs B2) |
| Hypothesis tests | Permutation test (`n = 10,000`), two-sided, statistic = the metric difference |
| Multiple comparisons | Holm-Bonferroni across the six primary hypotheses (H1, H2, H3, H5, H6 and the H4 exploratory test is *excluded* from correction because it is not confirmatory) |
| Effect size | Cliff's delta for paired ordinal comparisons; absolute delta in the metric's own units otherwise |
| Significance language | "significant at alpha = 0.05 after Holm correction over 5 confirmatory tests" - never bare "significant" |
| Minimum n | >= 58 held-out instances per cell (instance-disjoint); >= 96 for family-disjoint; a cell with fewer is reported as `UNDERPOWERED` and cannot support `DEMONSTRATED` |
| Power note | With n = 58 and a two-sided alpha = 0.05, the design detects a large effect (delta >= 0.25 in accuracy) with adequate power; medium effects will often be inconclusive, and the report must say so rather than interpret a null as evidence of absence |
| Missing data | No imputation. A failed cell is reported as failed with its error code; it is never silently dropped |
| Rounding | Metrics to 4 decimals, CIs to 4 decimals; raw values stored at full precision in JSON |

---

## 11. REPRODUCIBILITY MANIFEST (required fields)

Persisted **before** any metric is computed (`runs.manifest_hash`), and emitted by
`GET /api/v1/reports/{run_id}/manifest`.

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `manifest_version` | string | `"1"` |
| `run_id` | uuid | The run this manifest belongs to |
| `experiment_slug` | string | `EXP-S1-001` |
| `stage` | int | 1 |
| `decision_rule` | object | The pre-registered rule text + hashed thresholds |
| `git_commit` | string | Commit hash, or `"NO_GIT"` |
| `tree_hash` | string | SHA-256 over the tracked source tree (used when `NO_GIT`) |
| `python_version` | string | `3.12.16` |
| `platform` | string | OS/arch string |
| `cpu_model` | string | `Intel(R) Core(TM) i5-8250U` |
| `torch_threads` | int | 4 |
| `lockfile_hash` | string | SHA-256 of `uv.lock` |
| `package_versions` | object | name -> exact version for every runtime dependency |
| `seeds` | object | `{"run": 0, "split": 0, "init": 0, "bootstrap": 0}` |
| `dataset_hashes` | object | dataset id -> `dataset_hash` |
| `model_fingerprints` | object | model id -> `{weights_digest, config_digest, param_count}` |
| `adapter_hashes` | object | adapter id -> artifact + manifest digest |
| `config_hash` | string | SHA-256 of the resolved config snapshot |
| `commands` | array | Exact argv list(s) executed |
| `started_at_utc` / `finished_at_utc` | string | ISO-8601 with microseconds |
| `offline_enforced` | bool | `true` (socket guard active) |
| `network_connections_observed` | int | Must be `0` |
| `metric_results_hash` | string | SHA-256 over the canonical metric JSON |
| `artifact_hashes` | array | Every artifact produced |
| `tolerance` | object | Per-metric declared tolerance for rerun comparison |
| `warnings` | array | Non-fatal issues (e.g. `UNDERPOWERED_CELL`, `NO_GAIN` adapter) |

**Rerun equality rule:** deterministic fields (`config_hash`, `dataset_hashes`, `model_fingerprints`,
fingerprints, decision codes, audit hashes) must be identical. Stochastic metrics must agree within the
declared `tolerance`; exceeding tolerance is a `REPRODUCIBILITY_FAILURE` and blocks `DEMONSTRATED`.

---

## 12. NEGATIVE RESULTS POLICY

1. **Every run is logged**, including failures, nulls and crashes, in `EXPERIMENT_LOG.md` with an immutable
   entry id. There is no "delete the bad run" operation.
2. **A refuted hypothesis is a deliverable.** It is reported in the same format as a positive result, with the
   same baselines and CIs, and is not buried in an appendix.
3. **No selective reporting.** All pre-registered metrics appear in the report, not only the favorable ones.
4. **No post-hoc metric swapping.** If the primary metric fails, secondary metrics may be reported as
   secondary, explicitly labeled exploratory.
5. **No silent threshold changes.** A changed threshold creates a new hypothesis id and a new run; the old one
   stays.
6. **Inconclusive is a valid verdict** and must be used rather than over-claiming from a wide CI.
7. **Nulls are published with their power context**, so a reader can distinguish "no effect" from "no
   evidence".

---

## 13. ETAPA 1 - CONCRETE EXPERIMENT DESIGN

### `EXP-S1-001` - Byte-level latent transfer `moe_v7` -> `moe_v8`

**Status:** `PROPOSED` (this section is the pre-registration; the run happens in MILESTONE 9).

**Rationale.** The two checkpoints share `hidden_size = 64`, `num_layers = 2`, `num_attention_heads = 16`,
`vocab_size = 256`, and differ in expert count (8 vs 9) and parameter count (2,623,296 vs 2,672,576). They are
therefore *the same family with a real architectural difference*: weights cannot be swapped, so any transfer
must be representational. This makes them a legitimate, if tiny, Stage-1 subject pair.

**Inputs**

| Input | Value |
| :--- | :--- |
| Source model | `moe_v7` (weights_digest recorded) |
| Target model | `moe_v8` (weights_digest recorded) |
| Tokenizer | `JCByteTokenizer` v1 (identity map over 0..255, no BOS/EOS) |
| Dataset | `SPS-1` (384 seq) primary; `ByteCorp-1` (2048 seq) secondary |
| Layer | 2 (final hidden state) primary; 0 and 1 secondary |
| Position | `mean` primary; `last` secondary |
| Seeds | 0, 1, 2, 3, 4 |

**Pipeline (per seed, per cell)**

```text
1. capture   v7.states[family, instance, position] -> X [4608, 64]
2. capture   v8.states[...]                        -> Y [4608, 64]
3. center    Xc = X - mean(X_train); Yc = Y - mean(Y_train)   (statistics from train only)
4. split     instance-disjoint 70/15/15 by sequence; family-disjoint holdout F03/F08/F11
5. fit       identity, affine (least squares), orthogonal (SVD Procrustes),
             cca_projection (k = 32 components), mlp_shallow (64 -> 128 -> 64, <= 200k params)
6. controls  B1 random-init, B3 dim-permuted, B4 identity, B5 nearest-centroid
7. evaluate  M-01..M-04, M-08, M-09 on holdouts; M-05..M-07 pairwise similarity
8. decode    linear ridge probe on v8 states; M-11..M-13; B2 and B6 controls
9. defense   Perturb-1 sweep; M-14, M-15 at target_fpr = 0.05
10. manifest persist manifest, then metrics; write report
```

**Expected artifacts**

| Artifact | Kind | Content |
| :--- | :--- | :--- |
| `runs/{run_id}/manifest.json` | manifest | Section 11 fields |
| `runs/{run_id}/metrics.json` | report | All metrics with CIs and `n` |
| `runs/{run_id}/states_v7.npz`, `states_v8.npz` | dataset | Captured states (float32) |
| `runs/{run_id}/adapter_affine.safetensors` | adapter | Fitted parameters + manifest |
| `runs/{run_id}/adapter_orth.safetensors` | adapter | Fitted parameters + manifest |
| `runs/{run_id}/report.md` | report | Narrative with baselines, CIs, limitations |
| `runs/{run_id}/figures/*.svg` | figure | Retrieval-vs-baseline bar chart, CKA heatmap, reliability plot |
| DB rows | - | `runs`, `representations`, `adapters`, `artifacts`, `audit_chain` entries |

**Decision procedure (pre-registered)**

1. Evaluate H1 on the instance-disjoint holdout, then on the family-disjoint holdout. Both must pass for
   `DEMONSTRATED`; passing only instance-disjoint yields `EXPERIMENTAL`.
2. Evaluate H3 against B2 with a paired bootstrap CI on the per-instance accuracy difference.
3. Apply Holm-Bonferroni over the confirmatory tests; report adjusted and unadjusted p-values.
4. If H1 and H3 both fail, record `REFUTED` for both and publish the null with the baseline table intact.
5. Never re-run with a different layer/position and report it as the primary result; those are secondary and
   must be labeled.

**Falsification shortcuts (any one is enough to refute H1)**

- `R^2(affine) < 0.70` on the instance-disjoint holdout.
- B1 (random-init) reaches within 0.05 of the trained-model `R^2` - meaning the "alignment" is architectural,
  not learned.
- B3 (dimension-permuted) matches the affine result - meaning the effect is a marginal artifact.

**Honest limitations (must appear verbatim in the report)**

1. **Micro-scale subjects.** 2.6M parameters, 64-dimensional hidden state, 256-symbol vocabulary, 2 layers.
   These are research toys relative to production models. No result here licenses a claim about frontier LLMs.
2. **Uncertain training provenance.** The checkpoints were found locally without a training record, tokenizer,
   or curriculum. They are `EXPERIMENTAL`, not validated subjects; their training objective and data are
   unknown, so "learned structure" may be an artifact of an unknown process.
3. **Our tokenizer, not theirs.** `JCByteTokenizer` is an experimental instrument that maps bytes 0..255 to
   ids 0..255. If the models were trained with a different vocabulary mapping, our inputs are out of
   distribution - a first-order threat to validity.
4. **Architectural difference is not eliminated.** v7 and v8 differ in expert count; a shared representation
   may reflect shared ancestry or a common random initialization, not convergence.
5. **Single host, single numeric profile.** float32, 4 threads, one CPU. No portability claim.
6. **Small n.** 58 instance-disjoint held-out sequences; the design detects large effects, not medium ones.
7. **Defense claims are scoped to our own attacker model.** T-01's residual (in-distribution manipulation) is
   undetectable by construction and must be stated next to any detection number.
8. **"Semantic" is structural.** Category recovery over byte patterns is not language understanding.

**Reproduction command (target, implemented in MILESTONE 9)**

```bash
scripts/jc experiments run EXP-S1-001 --seed 0 --offline
scripts/jc reports verify runs/<run_id>/manifest.json
```

---

## 14. STAGE ADVANCEMENT SUMMARY

| Stage | Subject requirement | Can start when | May conclude |
| :--- | :--- | :--- | :--- |
| Etapa 1 | two same-family checkpoints present locally | now (both present) | `DEMONSTRATED` / `REFUTED` / `INCONCLUSIVE` |
| Etapa 2 | at least one different-architecture checkpoint present locally | Etapa 1 exit criteria + a real artifact exists | same, plus cross-architecture caveats |
| Etapa 3 | a multimodal encoder present locally | Etapa 2 exit criteria + modality contract versioned | same, plus per-modality threat model |

No stage may be "simulated" with synthetic stand-ins. A missing artifact is `BLOCKED`, and blocked is an
acceptable, honest state.
