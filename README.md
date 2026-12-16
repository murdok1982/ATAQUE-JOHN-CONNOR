<div align="center">

<img src="assets/brand/hero.svg" alt="ATAQUE JOHN CONNOR — Beyond the Prompt" width="100%">

<br>

**Plataforma local, offline y reproducible para investigar representaciones internas de modelos de IA y su defensa.**

`Python 3.12.16` · `PyTorch 2.15.0 CPU` · `transformers 5.25.0` · `JCLP` · `Neural State Integrity` · `100 % offline`

</div>

---

> **ABSTRACT — EN.**
> ATAQUE JOHN CONNOR is an offline-first scientific platform for studying whether internal model
> representations can carry information between models under controlled conditions, and an independent
> defense engine that decides whether such a channel may be used. It does not assume a universal latent
> language, does not treat a representation as a credential, and does not convert geometric similarity
> into semantic equivalence. Every result carries an explicit epistemic state and is reproducible from
> a canonical manifest.

> **RESUMEN — ES.**
> ATAQUE JOHN CONNOR es una plataforma científica *offline-first* para estudiar si las representaciones
> internas de un modelo pueden transportar información entre modelos bajo condiciones controladas,
> junto a un motor defensivo independiente que decide si ese canal puede utilizarse. No presupone un
> lenguaje latente universal, no trata una representación como una credencial y no convierte la
> similitud geométrica en equivalencia semántica. Cada resultado declara su estado epistémico y es
> reproducible a partir de un manifiesto canónico.

---

## 📍 Estado real del proyecto (corregido)

> **Estado:** implementación funcional de Etapa 1 (`EXP-S1-001` ejecutado). Las etapas 2
> (cross-architecture) y 3 (multimodal) siguen **BLOQUEADAS** por ausencia de artefactos locales; no se
> simulan con modelos ficticios. Esta sección corrige las afirmaciones obsoletas de versiones anteriores
> del README (que indicaban “solo M0 completado”, “192 tests” y “dashboard pendiente”).

| Campo | Valor verificado |
| :--- | :--- |
| Host de verificación | Kali Linux Rolling · Intel i5-8250U (4c/8t) · 15 GiB RAM · CPU-only |
| Runtime | Python 3.12.16 · torch 2.15.0 (CPU) · transformers 5.25.0 · safetensors 0.8.0 |
| Matemática | numpy 2.5.5 · scipy 1.18.1 — PCA, CKA, SVCCA, CCA, Procrustes, k-means nativos |
| Persistencia | SQLite WAL (11 tablas, triggers append-only) · FastAPI + Pydantic v2 · Ed25519/SHA-256 |
| Sujetos locales | `moe_v7` (2 623 296 params, 79 tensores) y `moe_v8` (2 672 576 params, 85 tensores), 64 dims, 2 capas |
| Tokenizer | Ausente en los checkpoints → `JCByteTokenizer` v1 (identidad bytes 0..255), instrumento experimental |
| Red en runtime | **Cero** por diseño; sin CDN, telemetría ni descargas automáticas. Aislamiento OS no está verificado en este host |
| Dashboard | Consola buildless de 12 vistas en `/` (`src/john_connor/dashboard_static/`) |
| Evidencia científica | `EL-002` en `.factory/EXPERIMENT_LOG.md` — ver resumen abajo |
| Compuertas | `scripts/verify.sh` (ruff, format, mypy strict, bandit, pytest) · cobertura global ≥ 85 % |
| Integración | Rama `main` con la Etapa 1 completa; historial atómico fragmentado por módulo, documento y prueba (sin cambios de código respecto de `EL-002`) |

> **Integración verificada (2026-12-16):** los 45 commits funcionales de la Etapa 1 se reescribieron en
> 227 commits atómicos (implementación → configuración/documentación → pruebas) conservando
> exactamente el mismo árbol de archivos. `main` se actualizó por avance rápido sobre
> `v0.1.0-m0` y se verificó de nuevo con `bash scripts/verify.sh`.

### Resultado corregido de `EXP-S1-001` (EL-002, `EXPERIMENTAL`)

Ejecución real con semilla 0, 384 secuencias SPS-1 (4608 estados por modelo), `moe_v7 → moe_v8`,
manifiesto `1fa8fefa…39317`, informe en `/tmp/opencode/jc-stage1-evidence-v2/data/reports/01a27aee-85c3-7eef-a70e-984706556436`.

| Hipótesis / control | Resultado observado | Lectura honesta |
| :--- | :--- | :--- |
| **H1** alineabilidad lineal | `REFUTED` | El control B3 (permutación de dimensiones) obtiene R² 0.999987, casi idéntico a affine 0.999980: el efecto es un artefacto marginal / geometría casi idéntica, no transferencia aprendida |
| **H2** alineamiento rotacional | `SUPPORTED` (solo geométrico) | Orthogonal R² 0.999980; no implica equivalencia semántica |
| **H3** decodificación estructural | `REFUTED` | Probe top-1 0.1083 [0.0583, 0.1667] vs B2 byte 3-gram 0.3833 [0.3000, 0.4667]; delta −0.2750; n=120 |
| **H5** detección de manipulación | `NOT_SUPPORTED` | A FPR objetivo 0.05 (FPR limpio 0.0444), TPR mean-shift 0.0 a 2σ y 4σ; precision 0.9891, recall 0.2370, F1 0.3824, ROC-AUC 0.5604 |
| **H6** controles dentro del modelo de amenaza | `SUPPORTED_WITHIN_THREAT_MODEL` | El residual T-01 (manipulación in-distribution) es indetectable por construcción; detección ≠ prevención |
| Controles B1/B4 | B1 random-init R² −0.3917; B4 identidad pooled 0.999992 (n=45) | La geometría casi idéntica entre checkpoints domina; se conserva como resultado negativo |

**Limitaciones obligatorias** (texto completo en cada informe y en [`docs/limitations.md`](docs/limitations.md)):
sujetos micro-escala (2.6M params, 64d, 2 capas), provenance incierta (`EXPERIMENTAL`), tokenizer propio
(`JCByteTokenizer`) potencialmente OOD, diferencia arquitectónica 8 vs 9 expertos no eliminada, un solo
host/perfil numérico, `n` pequeño, residual T-01 in-distribution, y “semántico” = estructural (no
comprensión del lenguaje). Ningún resultado autoriza afirmaciones sobre LLMs de frontera.

---

## 🧠 Arquitectura

```text
src/john_connor/
├── core/                 errores tipados, reloj, hashing, logging, rendering seguro
├── config/               settings congelados, validación dotted-field, rutas privadas
├── models/               loader safetensors-only, fingerprints, registry, provider CPU
├── instrumentation/      hooks reversibles, tokenizer de bytes, extractor de posiciones
├── representations/      entidades, álgebra, métricas nativas, similitud, servicio
├── latent_mapping/       fitting/evaluación/selección de adaptadores (gate NO_GAIN)
├── adapters/             identity, affine, orthogonal, CCA projection, MLP acotado
├── decoding/             ridge probe, ranking, calibración (ECE), servicio de decodificación
├── benchmarks/           SPS-1, ByteCorp-1, Perturb-1, baselines B1-B6, suite, SVG/Markdown
├── protocol/             JCLP: envelope v1, JSON canónico, Ed25519, nonces, transporte local
├── defense/              decision, IntegrityVerifier, pipeline entrante (pasos 11-24)
├── anomaly_detection/    features acotadas, ReferenceDistribution, score vectorizado, umbrales
├── trust/                scoring, decay, probation, cuarentena auditada, estados
├── policy/               motor deny-by-default, reglas declarativas, baseline deny-all
├── forensics/            audit chain, event chain, bundles exportables + verificación offline
├── provenance/           manifiestos firmados, derivación de estado, KeyManager POSIX 0600
├── experiments/          definición, runner single-slot, manifiestos, EXP-S1-001, informes
├── storage/              SQLite WAL, migraciones, repositorios tipados, artifact store
├── api/                  FastAPI /api/v1 + middlewares de seguridad + estáticos del dashboard
├── dashboard_static/     consola buildless ES2022/CSS (12 vistas, SVG/Canvas propios)
├── cli/                  `jc` con salida JSON y códigos de salida tipados
└── bootstrap.py          composition root explícito
```

**Invariantes de seguridad:** sin pickle (safetensors-only), red denegada por defecto, validación de
tensores pre-asignación (rank≤4, ≤2M elementos, 4 MiB payload, 512 MiB modelo), política externa
deny-by-default, anomalía solo puede estrechar (nunca ampliar) una decisión, cuarentena no puede ser
anulada por reglas allow, auditoría y eventos append-only con hash chaining, y separación estricta
`defense/` ↛ `decoding/` / `latent_mapping/`.

---

## ⚙️ Instalación 100 % offline

Los paquetes se instalan **exclusivamente desde la caché local de `uv`**, con versiones fijadas y
hashes (`requirements.lock`, `requirements-dev.lock`):

```bash
./scripts/bootstrap_offline.sh
```

> **Nota de host.** El checkout puede vivir en un volumen exFAT sin symlinks; por eso el entorno se crea
> en `$HOME/.venvs/john-connor` (configurable con `JC_VENV`) y se usa `--link-mode copy`. Los datos
> mutables (SQLite, claves, bundles) **deben** residir en un filesystem POSIX; el runtime falla cerrado
> si el directorio de datos no puede aplicar `0700`/`0600`.

| Comando | Función |
| :--- | :--- |
| `make setup` | crea el entorno y valida el estado de la Factory |
| `make verify` | ruff + format + mypy strict + bandit + pytest |
| `make test` | suite completa |
| `make factory` | contratos SDD + aislamiento de red |
| `scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow` | `EXP-S1-001` real sobre `moe_v7`/`moe_v8` |
| `scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85` | suite + cobertura global |

### Modelos locales

Los pesos **no se incluyen ni se descargan**. Configura `JC_MODEL_ROOT` (por defecto
`/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints` en este host) con los
checkpoints `moe_v7/` y `moe_v8/`. El registro los lee en modo read-only y deriva provenance
`EXPERIMENTAL`; `.bin`/`.pt`/pickle se rechazan por política.

### Arrancar API + dashboard

```bash
scripts/py -m uvicorn --factory john_connor.api.app:create_app --host 127.0.0.1 --port 8765
# abrir http://127.0.0.1:8765/  (consola)  ·  /api/v1/openapi.json  ·  /docs (perfil cpu)
```

La API escucha solo en loopback, sin CORS, con CSP `default-src 'self'`, límite de cuerpo 8 MiB,
rate limit global con `Retry-After`, guardas de `Host`/`Origin` y envelope de error
`{"error":{"code","message","request_id"}}`. El rol local (`X-JC-Role`: auditor/researcher/operator/admin)
es una etiqueta de capacidad, no autenticación.

### Ejecutar el experimento por Python (API/CLI)

```python
from john_connor.bootstrap import build_container
from john_connor.config.settings import JCSettings
from john_connor.core.ids import uuid7
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.exp_s1_001 import run_stage1_experiment_full

container = build_container(JCSettings.load())
clock = container.clock
definition = ExperimentDefinition(
    id=str(uuid7(clock)),
    slug="EXP-S1-001",
    title="EXP-S1-001",
    stage=Stage.STAGE_1,
    hypothesis_refs=("H1", "H2", "H3", "H5", "H6"),
    design={"dataset": "SPS-1", "primary_layer": 2},
    tolerance=1e-9,
    created_at=clock.now(),
).lock()
container.repositories.experiments.add(definition)
result = run_stage1_experiment_full(container, definition, seed=0, config={})
print(result.run.status, result.report_dir)
```

---

## 🧪 Verificación y evidencia

El estado final se comprueba con:

```bash
bash scripts/verify.sh
bash scripts/audit.sh                 # bandit, secret scan, dependencias prohibidas, deserialización
scripts/py -m pytest tests/offline tests/security tests/factory -q
scripts/py -m pytest -q --cov=src/john_connor --cov-fail-under=85
scripts/py -m pytest tests/e2e/test_stage1_experiment.py -q --runslow
```

Evidencia principal:

- `.factory/ACCEPTANCE_CRITERIA.md` — 35 AC + 8 UI con estado y comandos ejecutables.
- `.factory/ITERATION_LOG.md` — sesiones, comandos, resultados reales y riesgos residuales.
- `.factory/SECURITY_AUDIT.md` — auditoría adversarial, hallazgos y sign-off.
- `.factory/EXPERIMENT_LOG.md` — `EL-002` con métricas crudas, hashes y limitaciones.
- `docs/operator-guide.md`, `docs/limitations.md`, `README.es.md`.

## Verificación tras la integración

```bash
bash scripts/verify.sh
scripts/py -m pytest tests/unit/test_docs_contract.py tests/factory tests/offline -q
```

El árbol de código es idéntico al de la ejecución de `EL-002` previa a la fragmentación del historial
(hash de árbol `a40b68614ef06e96ec04e28e26742dda62ef0c05`). La reescritura no alteró código, datos,
pruebas ni evidencia: solo dividió cada commit original en commits atómicos por módulo, archivo de
documentación y archivo de prueba.

**Nota de honestidad sobre cobertura:** la compuerta global exige ≥ 85 % (alcanzada). La meta de 95 %
para módulos críticos de seguridad está configurada como objetivo de mejora continua y su estado real
se registra en `ITERATION_LOG.md`; no se presenta como alcanzada si no lo está.

---

## 🗺️ Roadmap (con puertas reales)

| Fase | Alcance | Estado |
| :--- | :--- | :--- |
| **M0–M1** | Contratos SDD, bootstrap offline, config, SQLite, registro, CLI | ✅ implementado y verificado |
| **M2–M3** | Instrumentación, captura, observatorio, matemática nativa | ✅ implementado y verificado |
| **M4–M5** | Adaptadores declarativos, decodificación, baselines, benchmarks | ✅ implementado y verificado |
| **M6** | JCLP: envelope v1, firmas, nonces, transporte local | ✅ implementado y verificado |
| **M7** | Motor defensivo: verifier, anomaly, trust, policy, pipeline, forense | ✅ implementado y verificado |
| **M8** | API completa, hardening y dashboard buildless (12 vistas) | ✅ implementado y verificado |
| **M9** | `EXP-S1-001`, manifiestos, informes, evaluación defensiva, `EL-002` | ✅ ejecutado (Etapa 1) |
| **M10** | Offline, seguridad, cobertura, rendimiento, documentación | ✅ compuertas ejecutadas; residuales documentados |
| **Etapa 2** | Cross-architecture | ⛔ bloqueado: no hay modelo de otra arquitectura local |
| **Etapa 3** | Multimodal | ⛔ bloqueado: no hay encoder multimodal local |

---

## 📚 Material del proyecto

- **Vídeo:** [`assets/media/john-connor-briefing.mp4`](assets/media/john-connor-briefing.mp4) · storyboard en `assets/media/video-storyboard.png`
- **Audio:** [`assets/media/hackear-la-ia-susurros-matematicos.m4a`](assets/media/hackear-la-ia-susurros-matematicos.m4a)
- **Informe técnico:** [`assets/media/ataque-john-connor-report.pdf`](assets/media/ataque-john-connor-report.pdf)
- **Mapas conceptuales:** `assets/brand/*.svg`
- **Documentación viva:** [`SPEC.md`](.factory/SPEC.md) · [`ARCHITECTURE.md`](.factory/ARCHITECTURE.md) · [`SECURITY_MODEL.md`](.factory/SECURITY_MODEL.md) · [`RESEARCH_PROTOCOL.md`](.factory/RESEARCH_PROTOCOL.md) · [`TASKS.md`](.factory/TASKS.md) · [`ROADMAP.md`](.factory/ROADMAP.md) · [`EXPERIMENT_LOG.md`](.factory/EXPERIMENT_LOG.md) · [`DECISION_LOG.md`](.factory/DECISION_LOG.md)

---

## 🔐 Seguridad y ética

- **Solo local.** Modelos, datos y procesos propios o autorizados. Sin capacidad ofensiva ni exfiltración.
- **Sin pickle.** Safetensors + validación estricta de esquema, dtype, shape y tamaño.
- **Deny-by-default.** La autoridad procede de políticas externas verificables, nunca del contenido.
- **La autenticidad no es legitimidad.** Un mensaje firmado puede ser malicioso; la detección no es prevención.
- **Divulgación responsable:** consulta [`SECURITY.md`](SECURITY.md).

> La similitud geométrica no es equivalencia semántica. La compatibilidad dimensional no es
> compatibilidad cognitiva. La confianza no es autorización.

---

## 📝 Cómo citar

```bibtex
@techreport{lobato2026johnconnor,
  title       = {ATAQUE JOHN CONNOR --- Beyond the Prompt: Latent AI Communication
                 and Neural State Integrity},
  author      = {Lobato Clara, Gustavo (MuRDoK)},
  year        = {2026},
  month       = {12},
  type        = {Technical research report},
  note        = {JCLP / John Connor Latent Protocol; NSI / Neural State Integrity.
                 Local, offline-first research platform.},
  url         = {https://github.com/murdok1982/ATAQUE-JOHN-CONNOR}
}
```

<div align="center">

**ATAQUE JOHN CONNOR** · *Beyond the Prompt*
Gustavo Lobato Clara · **MuRDoK**
Investigación profesional · 2026

<sub>© 2026 Gustavo Lobato Clara. Todos los derechos reservados. Repositorio publicado para revisión e
investigación; no se concede licencia comercial implícita.</sub>

</div>
