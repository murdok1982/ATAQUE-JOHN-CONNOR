# Documentation map

The authoritative project contracts live in `.factory/`. This directory holds human-facing,
long-form documentation that is derived from — never a substitute for — those contracts.

| Area | Authoritative source | Human-facing document |
| :--- | :--- | :--- |
| Scope and acceptance criteria | `.factory/SPEC.md` | `documentation/scientific/` |
| Architecture and interfaces | `.factory/ARCHITECTURE.md` | `documentation/architecture/` |
| Threat model and defenses | `.factory/SECURITY_MODEL.md` | `documentation/security/` |
| JCLP wire format | `.factory/ARCHITECTURE.md` §JCLP | `documentation/protocol/` |
| Hypotheses, metrics, baselines | `.factory/RESEARCH_PROTOCOL.md` | `documentation/scientific/` |
| Operations and recovery | `README.md`, `scripts/` | `documentation/operations/` |

## Publication rules

1. Every scientific statement carries an epistemic state (`HYPOTHESIS`, `PROPOSED`, `EXPERIMENTAL`,
   `DEMONSTRATED`, `REPLICATED`, `REFUTED`).
2. Generated reports must reference an immutable experiment ID and the fingerprints recorded in the
   experiment manifest.
3. No result obtained with the local micro-checkpoints may be generalized to production LLMs.
4. Negative and refuted results are published alongside positive ones.
5. All references require title, authors, date, source and editorial status.

## Planned deliverables (M10)

- Technical whitepaper
- Research methodology
- Architecture document
- Threat model
- JCLP protocol specification
- Benchmark report
- Security assessment
- Reproducibility guide
- Installation manual
- API documentation

Until M10, this directory intentionally contains no generated reports: empty folders are not
committed and no placeholder document is created.
