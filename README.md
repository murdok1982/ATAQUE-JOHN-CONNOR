<div align="center">

<img src="assets/brand/hero.svg" alt="ATAQUE JOHN CONNOR — Beyond the Prompt" width="100%">

<br>

**Laboratorio científico local para estudiar la comunicación latente entre modelos de IA y el motor defensivo que la hace verificable.**

`Python 3.12` · `PyTorch CPU` · `transformers 5.25` · `JCLP` · `Neural State Integrity` · `100 % offline`

</div>

---

> **ABSTRACT — EN.**
> ATAQUE JOHN CONNOR is an offline-first research platform that studies whether internal model
> representations (embeddings, hidden states, activations) can carry semantic information between
> models under controlled conditions — and an independent defense engine that decides whether such a
> channel may be used. It does not assume a universal latent language, does not treat a representation
> as a credential, and does not convert semantic similarity into authority. Every result carries an
> explicit epistemic state and must be reproducible from a recorded manifest.

> **RESUMEN — ES.**
> ATAQUE JOHN CONNOR es una plataforma de investigación *offline-first* que estudia si las
> representaciones internas de un modelo (embeddings, hidden states, activaciones) pueden transportar
> información semántica entre modelos bajo condiciones controladas, junto a un motor defensivo
> independiente que decide si ese canal puede utilizarse. No presupone un lenguaje latente universal,
> no trata una representación como una credencial y no convierte la similitud semántica en autoridad.
> Cada resultado declara su estado epistémico y debe ser reproducible a partir de un manifiesto.

<br>

<table>
<tr>
<td width="33%" valign="top">

### 🔬 Research Lab
Instrumenta modelos locales, captura representaciones, mide geometría, alinea espacios y evalúa qué
información se recupera realmente — con baselines y controles negativos.

</td>
<td width="33%" valign="top">

### 🛡️ Defense Engine
Verifica procedencia, integridad, compatibilidad, frescura y anomalías. Un modelo puede **proponer**
una acción; nunca **concederse** permiso.

</td>
<td width="33%" valign="top">

### 📡 JCLP
Protocolo experimental de transporte y validación. Versionado, firmado, con nonce, cadena de
procedencia y scope de autorización externo.

</td>
</tr>
</table>

---

## 📍 Estado real del proyecto

> **MILESTONE 0 — completado.** Contratos SDD, auditoría de entorno, instalación reproducible 100 %
> offline y esqueleto verificable. **Todavía no se ha ejecutado ningún experimento científico** y este
> README no presenta resultados experimentales. Las cifras que aparecen son hechos del entorno,
> verificados con comandos, no hallazgos.

| Campo | Valor verificado |
| :--- | :--- |
| Host | Kali Linux Rolling · Intel i5-8250U (4c/8t) · 15 GiB RAM · **sin GPU CUDA** |
| Runtime | Python 3.12.16 · torch 2.15.0 (CPU) · transformers 5.25.0 · safetensors 0.8.0 |
| Matemática | numpy 2.5.5 · scipy 1.18.1 — PCA/CKA/SVCCA/CCA/Procrustes nativos |
| Persistencia | SQLite (WAL) · FastAPI + Pydantic v2 · cryptography (Ed25519, SHA-256) |
| Sujetos locales | `moe_v7` (2 623 296 params) y `moe_v8` (2 672 576 params), Qwen2MoE de 64 dims |
| Tokenizer | Ausente en los checkpoints → `JCByteTokenizer` documentado como instrumento experimental |
| Red en runtime | **Cero**. Sin cloud, sin telemetría, sin descargas automáticas |
| Gate actual | `pytest` 192/192 · ruff limpio · mypy strict limpio · bandit 0 · pip-audit 0 |

<sub>Evidencia completa en [`.factory/ENVIRONMENT_AUDIT.md`](.factory/ENVIRONMENT_AUDIT.md) y [`ITERATION_LOG.md`](.factory/ITERATION_LOG.md).</sub>

---

## 🧠 Mapa conceptual del sistema

Dos subsistemas desacoplados, un protocolo experimental y **una frontera de autoridad explícita**.

<img src="assets/brand/concept-map.svg" alt="Mapa conceptual: Research Lab, JCLP y Defense Engine" width="100%">

El laboratorio puede proponer que una representación *significa* algo. El motor defensivo **no**
convierte esa interpretación en permiso: la autorización se resuelve en un *policy engine* externo,
deny-by-default, con decisiones auditables.

---

## 🚦 JCLP — ciclo de aceptación

Ninguna representación llega al modelo receptor sin superar todas las puertas. El rechazo es seguro,
auditable y no provoca ejecución parcial.

<img src="assets/brand/defense-flow.svg" alt="Ciclo de aceptación JCLP" width="100%">

**Invariantes de seguridad**

- Un mensaje sin firma válida **no es auténtico**.
- Un mensaje auténtico puede ser **semánticamente incorrecto o malicioso**.
- Una representación compatible en forma puede ser **incompatible en significado**.
- Un emisor autenticado **no tiene permisos implícitos** sobre el receptor.
- Un nonce válido **no acredita** que el contenido sea benigno.

```mermaid
sequenceDiagram
    autonumber
    participant A as Emisor (modelo A)
    participant Q as Cuarentena JCLP
    participant D as Defense Engine
    participant P as Policy Engine externo
    participant B as Receptor (modelo B)

    A->>Q: sobre + payload + firma Ed25519
    Q->>Q: límites de tamaño, dtype y shape
    Q->>D: esquema y hash canónico
    D->>D: firma · nonce · expiración · procedencia
    D->>D: compatibilidad modelo/capa/tokenizer + anomalía
    D->>P: solicitud de autorización (scope, contexto)
    P-->>D: allow / deny (deny-by-default)
    alt autorizado
        D->>B: representación validada en sandbox
    else rechazado
        D-->>A: rechazo seguro + evento inmutable
    end
```

---

## 📚 Escalera de evidencia

Ningún resultado se presenta como descubrimiento antes de su reproducción. Los resultados negativos
se conservan y se publican.

<img src="assets/brand/epistemic-ladder.svg" alt="Escalera de evidencia epistémica" width="100%">

---

## 🎬 Material del proyecto

### Vídeo · Ataque John Connor

<div align="center">
<a href="https://github.com/murdok1982/ATAQUE-JOHN-CONNOR/raw/main/assets/media/john-connor-briefing.mp4">
<img src="assets/media/video-card.png" alt="Ver el vídeo de presentación (5:12)" width="88%">
</a>
<br>
<sub><b>▶ Reproducir vídeo (05:12, 720p)</b> · <a href="assets/media/john-connor-briefing.mp4">archivo local</a> · <a href="assets/media/video-storyboard.png">storyboard</a></sub>
</div>

<br>

<div align="center">
<img src="assets/media/video-storyboard.png" alt="Storyboard: tres momentos del vídeo" width="100%">
</div>

### Audio · *Hackear la IA con susurros matemáticos*

<div align="center">
<a href="https://github.com/murdok1982/ATAQUE-JOHN-CONNOR/raw/main/assets/media/hackear-la-ia-susurros-matematicos.m4a">
<img src="assets/brand/audio-waveform.svg" alt="Forma de onda del audio, calculada de las muestras reales" width="100%">
</a>
<br>
<sub><b>▶ Escuchar (24:02, AAC mono)</b> · forma de onda calculada de las muestras reales, no decorativa</sub>
</div>

### Informe técnico · *Beyond the Prompt*

<table>
<tr>
<td width="46%" align="center">
<a href="assets/media/ataque-john-connor-report.pdf">
<img src="assets/media/report-card.png" alt="Portada del informe técnico" width="100%">
</a>
</td>
<td width="54%" valign="top">

**ATAQUE JOHN CONNOR — Beyond the Prompt**

Investigación técnica y propuesta de arquitectura para estudiar la comunicación entre modelos mediante
representaciones internas y desarrollar controles de integridad, procedencia, confianza y autorización.

- **14 páginas** · español · PDF · 11 de diciembre de 2026
- Taxonomía de representaciones, modelo de amenaza ampliado, JCLP, NSI, métricas y roadmap
- Documento de investigación: **no** es una auditoría de producto, certificación ni asesoramiento jurídico

<a href="assets/media/ataque-john-connor-report.pdf"><kbd>📄 Abrir el informe</kbd></a>

</td>
</tr>
</table>

---

## 🏗️ Arquitectura

```text
src/john_connor/
├── core/               configuración, logging, errores, tiempo
├── models/             registro, fingerprints, carga segura (safetensors)
├── instrumentation/    hooks reversibles, captura de embeddings/hidden states
├── representations/    esquemas, validación, pooling, normalización
├── latent_mapping/     PCA, CKA, SVCCA, CCA, Procrustes (NumPy/SciPy)
├── adapters/           identidad, afín, ortogonal, MLP acotado
├── decoding/           probes, top-k, calibración, baselines
├── benchmarks/         manifiestos, semillas, IC bootstrap, controles
├── protocol/           JCLP: esquema, serialización canónica, firmas, nonce
├── defense/            firewall, límites, sandbox lógico
├── provenance/         manifiestos firmados, fingerprints, allowlists
├── anomaly_detection/  distancia, residuo de subespacio, deriva
├── trust/              pares permitidos, decay, cuarentena, revocación
├── policy/             deny-by-default, capabilities, aprobación externa
├── forensics/          cadena de hashes, evidencia exportable
├── experiments/        runner reproducible + manifiestos
├── storage/            SQLite WAL, migraciones, repositorios
├── api/                FastAPI (sin lógica de negocio en handlers)
└── cli/                operaciones del investigador
```

Diseño completo, contratos de interfaz, esquema de 11 tablas y sistema de diseño:
[`.factory/ARCHITECTURE.md`](.factory/ARCHITECTURE.md).

---

## ⚙️ Instalación 100 % offline

Los paquetes se instalan **exclusivamente desde la caché local de `uv`**, con versiones fijadas y
hashes (`requirements.lock`, `requirements-dev.lock`):

```bash
./scripts/bootstrap_offline.sh
```

> **Nota de host.** Este checkout vive en un volumen **exFAT** que no admite symlinks. Por eso el
> entorno se crea en `$HOME/.venvs/john-connor` (configurable con `JC_VENV`) y la instalación usa
> `--link-mode copy`. No es una dependencia del producto: es una restricción del sistema de archivos.

| Comando | Función |
| :--- | :--- |
| `make setup` | crea el entorno y valida el estado de la Factory |
| `make verify` | ruff + format + mypy strict + bandit + pytest |
| `make test` | suite completa |
| `make factory` | contratos SDD + aislamiento de red |

### Modelos locales

Los pesos **no se incluyen ni se descargan**. Se autoriza una ruta local con `JC_MODEL_ROOT`; el
registro la lee en modo read-only y calcula fingerprints SHA-256. Artefactos pickle (`.bin`, `.pt`)
son **rechazados por política**.

---

## ✅ Verificación ejecutada

| Gate | Comando | Resultado |
| :--- | :--- | :--- |
| Suite completa | `pytest -q` | **192 passed** |
| Contratos SDD + offline | `pytest tests/factory tests/offline` | **passed** |
| Lint / formato | `ruff check .` · `ruff format --check .` | **limpio** |
| Tipado | `mypy src` (strict) | **sin errores** |
| SAST | `bandit -r src` | **0 hallazgos** |
| Modelo local | forward `moe_v7`, `local_files_only=True` | **3 hidden states · [1,5,64] · finito** |
| Red | socket denegado en import y arranque | **0 intentos** |
| Dependencias | `pip-audit --local` (auditoría online puntual) | **0 vulnerabilidades conocidas** |

---

## 🗺️ Roadmap (con puertas reales)

| Hito | Alcance | Estado |
| :--- | :--- | :--- |
| **M0** | Descubrimiento, contratos SDD, bootstrap offline | ✅ **completado** |
| **M1** | Config, logging, SQLite, registro de modelos, CLI | ▶ siguiente |
| **M2** | Instrumentación: embeddings, hidden states, hooks | pendiente |
| **M3** | Análisis latente: PCA, CKA, SVCCA, observatorio | pendiente |
| **M4** | Comunicación misma familia `moe_v7 → moe_v8` | pendiente |
| **M5** | JCLP: esquemas, firmas, nonce, versionado | pendiente |
| **M6** | Defense Engine completo + forense | pendiente |
| **M7** | Cross-architecture | ⛔ bloqueado: no hay segunda arquitectura local |
| **M8** | Multimodal | ⛔ bloqueado: no hay encoders multimodales locales |
| **M9** | Consola científica (dashboard buildless) | pendiente |
| **M10** | Hardening, auditoría, packaging, documentación | pendiente |

Las etapas 2 y 3 no comienzan hasta que la etapa 1 cumpla sus criterios de salida. Los bloqueos de
M7/M8 son **de disponibilidad de artefactos**, no de diseño, y no se simulan con modelos ficticios.

---

## 🔐 Seguridad y ética

- **Solo local.** Modelos, datos y procesos propios o expresamente autorizados.
- **Sin capacidad ofensiva.** No se desarrolla exfiltración, persistencia encubierta, evasión de
  controles ajenos ni automatización de jailbreaks contra terceros.
- **Sin pickle.** Safetensors + validación estricta de esquema, dtype, shape y tamaño.
- **Deny-by-default.** La autoridad procede de políticas externas verificables, nunca del contenido.
- **Trazabilidad.** Cadena de auditoría append-only con hashes y evidencia exportable.
- **Divulgación responsable.** Vulnerabilidades: consulte [`SECURITY.md`](SECURITY.md).

> La similitud geométrica no es equivalencia semántica. La compatibilidad dimensional no es
> compatibilidad cognitiva. La confianza no es autorización.

---

## 🗂️ Estructura del repositorio

<details>
<summary>Expandir árbol</summary>

```text
.
├── .factory/            contratos SDD (fuente de verdad)
├── assets/
│   ├── brand/           hero, mapas conceptuales, waveform (SVG generados)
│   └── media/           vídeo, audio, informe, tarjetas (PNG)
├── dashboard/           consola buildless (M9)
├── datasets/            sondas sintéticas + manifiestos
├── documentation/       documentación científica y técnica
├── models/              registro local, adaptadores, compatibilidad
├── scripts/             bootstrap, verificación, generación de assets
├── src/john_connor/     paquete Python (lab + defense)
├── tests/               factory · offline · unit · integration · security · ...
├── AGENTS.md            contrato operativo de la Factory
├── CITATION.cff         metadatos de citación
├── Makefile
├── pyproject.toml
├── requirements.lock
├── requirements-dev.lock
└── SECURITY.md
```

</details>

## 📖 Documentación

| Documento | Contenido |
| :--- | :--- |
| [`SPEC.md`](.factory/SPEC.md) | Alcance, 50 requisitos, 35 criterios de aceptación |
| [`ARCHITECTURE.md`](.factory/ARCHITECTURE.md) | Capas, interfaces, esquema SQLite, API, design system |
| [`SECURITY_MODEL.md`](.factory/SECURITY_MODEL.md) | Activos, STRIDE/ATLAS, amenazas y mitigaciones |
| [`RESEARCH_PROTOCOL.md`](.factory/RESEARCH_PROTOCOL.md) | Hipótesis, métricas, baselines, refutación |
| [`TASKS.md`](.factory/TASKS.md) | Backlog atómico con reintentos y circuit breaker |
| [`ROADMAP.md`](.factory/ROADMAP.md) | Hitos, criterios de salida y dependencias |
| [`EXPERIMENT_LOG.md`](.factory/EXPERIMENT_LOG.md) | Registro de experimentos (EL-000: baseline) |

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

---

<div align="center">

**ATAQUE JOHN CONNOR** · *Beyond the Prompt*
Gustavo Lobato Clara · **MuRDoK**
Investigación profesional · 2026

<sub>© 2026 Gustavo Lobato Clara. Todos los derechos reservados. Repositorio publicado para revisión e
investigación; no se concede licencia comercial implícita.</sub>

</div>
