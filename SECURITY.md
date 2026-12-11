# Security policy

## Scope

ATAQUE JOHN CONNOR is a local, offline research platform. In scope:

- the JCLP envelope and its canonical serialisation, signature and replay defenses;
- the defense engine (provenance, integrity, anomaly detection, trust, policy, forensics);
- safe loading of local model artifacts (safetensors only, size/shape/dtype bounds);
- the local FastAPI service and its loopback-only binding;
- dependency and supply-chain integrity.

Out of scope: third-party systems, hosted model APIs, and any use against infrastructure the
researcher does not own or is not expressly authorized to test.

## Reporting a vulnerability

Do **not** open a public issue with exploit details. Report privately through GitHub Security
Advisories on this repository, or contact the maintainer via
[github.com/murdok1982](https://github.com/murdok1982).

Include: affected component, version/commit, reproduction steps, expected vs observed behaviour, and
impact assessment. You will receive an acknowledgement, a triage decision, and coordinated
disclosure terms.

## Handling rules

1. `CRITICAL` and `HIGH` findings block release and create a `SEC-FIX-XXX` task.
2. Every finding is recorded in `.factory/SECURITY_AUDIT.md` with severity and evidence.
3. Fixes require a regression test and must not weaken the offline contract.
4. Never upload real keys, model weights or personal data to reproduce an issue.

## Supported versions

Only the current `main` branch is supported during the research phase (pre-1.0).
