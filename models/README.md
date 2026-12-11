# Local model artifacts

Model weights are **never committed** to this repository and are **never downloaded** by the
platform. The researcher authorizes a local directory through `JC_MODEL_ROOT`; the registry reads it
in place, read-only, records a SHA-256 fingerprint of every artifact, and stores metadata in SQLite.

## Accepted artifacts

- `config.json` — architecture declaration used for identification and compatibility checks.
- `model.safetensors` — weights, loaded through `safetensors`. Pickle-based `.bin` / `.pt` artifacts
  are rejected by policy, regardless of provenance.
- Optional tokenizer files. When absent, the documented `JCByteTokenizer` experimental instrument is
  used and every report must declare it.

## Provenance states

| State | Meaning | Allowed use |
| :--- | :--- | :--- |
| `VERIFIED` | Fingerprint, signature and manifest match an approved artifact | All experiments |
| `EXPERIMENTAL` | Local artifact with declared but unverified provenance | Stage-1 experiments, labelled |
| `QUARANTINED` | Fingerprint mismatch, mutation or missing manifest | Never loaded |
| `REJECTED` | Unsafe format, unsupported architecture or policy violation | Never loaded |

## Current local subjects

The only locally available artifacts are the `moe_v4` … `moe_v8` micro-checkpoints under
`/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints/`. They are `EXPERIMENTAL`, of
uncertain training provenance, and 64-dimensional. No result from them may be presented as evidence
about frontier LLMs. `moe_v2` and `moe_v3` are pickle-only and therefore `REJECTED`.
