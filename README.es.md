<div align="center">

<img src="assets/brand/hero.svg" alt="ATAQUE JOHN CONNOR — Beyond the Prompt" width="100%">

<br>

**Plataforma local, offline y reproducible para investigar representaciones internas de modelos de IA y su defensa.**

`Python 3.12.16` · `PyTorch 2.15.0 CPU` · `transformers 5.25.0` · `JCLP` · `Neural State Integrity` · `100 % offline`

</div>

---

## Estado real (corregido)

Esta versión corrige el README anterior: **no** estamos solo en M0, la suite ya no tiene 192 tests y el
dashboard **no** está pendiente. La Etapa 1 (`EXP-S1-001`) se ejecutó sobre `moe_v7`/`moe_v8` y está
registrada como `EL-002` (`EXPERIMENTAL`) en `.factory/EXPERIMENT_LOG.md`.

> **Integración verificada (2026-12-16):** `main` contiene la Etapa 1 completa en un historial
> fragmentado en 227 commits atómicos (implementación → configuración/documentación → pruebas). La
> reescritura conserva exactamente el mismo árbol de archivos que la ejecución de `EL-002`
> (`a40b68614ef06e96ec04e28e26742dda62ef0c05`) y se verificó de nuevo con `bash scripts/verify.sh`.

| Área | Estado verificado |
| :--- | :--- |
| Núcleo, registro, loader safetensors | Implementado y probado |
| Observatorio de representaciones y matemática nativa | Implementado y probado |
| Adaptadores, decodificación, baselines, benchmarks | Implementado y probado |
| JCLP (envelope v1, Ed25519, nonces, transporte local) | Implementado y probado |
| Motor defensivo NSI + pipeline entrante + forense | Implementado y probado |
| API FastAPI `/api/v1` endurecida | Implementado y probado |
| Dashboard buildless (12 vistas, SVG/Canvas propios) | Implementado y probado |
| `EXP-S1-001` + informes + evaluación Perturb-1 | Ejecutado (`EL-002`, `EXPERIMENTAL`) |
| Etapa 2 (cross-architecture) | ⛔ Bloqueada: sin segundo modelo local de otra arquitectura |
| Etapa 3 (multimodal) | ⛔ Bloqueada: sin encoder multimodal local |

### Resultado de `EL-002` (semilla 0)

- **H1 alineabilidad lineal: `REFUTED`** — el control B3 de permutación de dimensiones (R² 0.999987)
  iguala a affine (R² 0.999980): el efecto observado es geometría casi idéntica / artefacto marginal.
- **H2 alineamiento rotacional: `SUPPORTED`** solo en sentido geométrico; no es equivalencia semántica.
- **H3 decodificación estructural: `REFUTED`** — top-1 0.1083 [0.0583, 0.1667] frente a B2 0.3833
  [0.3000, 0.4667], delta −0.2750, n=120.
- **H5 detección de manipulación: `NOT_SUPPORTED`** — FPR limpio 0.0444, TPR mean-shift 0.0 a 2σ/4σ,
  precision 0.9891, recall 0.2370, F1 0.3824, ROC-AUC 0.5604.
- **H6 controles: `SUPPORTED_WITHIN_THREAT_MODEL`** — el residual T-01 in-distribution es indetectable
  por construcción; detección no es prevención.

Limitaciones obligatorias: sujetos micro-escala (2.6M params, 64d, 2 capas), provenance incierta,
`JCByteTokenizer` propio potencialmente OOD, diferencia 8 vs 9 expertos, un solo host CPU, `n` pequeño,
residual T-01 y “semántico” = estructural. Ver [`docs/limitations.md`](docs/limitations.md).

---

## Instalación y uso offline

```bash
./scripts/bootstrap_offline.sh          # uv pip sync --offline --link-mode copy en $HOME/.venvs/john-connor
make verify                             # ruff + format + mypy strict + bandit + pytest
scripts/py -m uvicorn --factory john_connor.api.app:create_app --host 127.0.0.1 --port 8765
```

- Consola: `http://127.0.0.1:8765/` · OpenAPI: `/api/v1/openapi.json` · Docs: `/docs`
- Modelos: define `JC_MODEL_ROOT` con `moe_v7/` y `moe_v8/` (read-only, safetensors; nunca se descargan).
- Datos mutables (SQLite, claves, bundles) deben vivir en POSIX; el runtime falla cerrado en exFAT.
- Experimento real: `scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow`
- Cobertura: `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85`
- Contrato de documentación y Factory: `scripts/py -m pytest tests/unit/test_docs_contract.py tests/factory tests/offline -q`

## Seguridad

Sin pickle, sin red en runtime, validación pre-asignación de tensores, política externa deny-by-default,
la anomalía solo estrecha, cuarentena no anulable por reglas allow, auditoría/eventos append-only con
hash chaining, separación `defense/` ↛ `decoding/`/`latent_mapping/`. La autenticidad criptográfica no
concede autoridad; la similitud geométrica no es equivalencia semántica; la detección no es prevención.

## Documentación

[`README.md`](README.md) (inglés) · [`docs/operator-guide.md`](docs/operator-guide.md) ·
[`docs/limitations.md`](docs/limitations.md) · [`.factory/SPEC.md`](.factory/SPEC.md) ·
[`.factory/ARCHITECTURE.md`](.factory/ARCHITECTURE.md) ·
[`.factory/SECURITY_MODEL.md`](.factory/SECURITY_MODEL.md) ·
[`.factory/RESEARCH_PROTOCOL.md`](.factory/RESEARCH_PROTOCOL.md) ·
[`.factory/TASKS.md`](.factory/TASKS.md) · [`.factory/EXPERIMENT_LOG.md`](.factory/EXPERIMENT_LOG.md) ·
[`.factory/ITERATION_LOG.md`](.factory/ITERATION_LOG.md) · [`.factory/SECURITY_AUDIT.md`](.factory/SECURITY_AUDIT.md)

<div align="center">

**ATAQUE JOHN CONNOR** · *Beyond the Prompt*
Gustavo Lobato Clara · **MuRDoK** · 2026

<sub>© 2026 Gustavo Lobato Clara. Todos los derechos reservados. Repositorio publicado para revisión e
investigación; no se concede licencia comercial implícita.</sub>

</div>
