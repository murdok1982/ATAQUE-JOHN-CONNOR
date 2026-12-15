# Guía del operador — ATAQUE JOHN CONNOR

## 1. Requisitos y bootstrap offline

- Python 3.12 (gestionado por `uv`), Linux o Windows con filesystem POSIX para datos mutables.
- Instalación exclusivamente desde caché local: `./scripts/bootstrap_offline.sh`.
- El entorno se crea en `$HOME/.venvs/john-connor` (`JC_VENV` lo cambia); `scripts/py` y `scripts/jc` son
  los wrappers canónicos.
- `JC_MODEL_ROOT` debe contener los checkpoints locales (`moe_v7/`, `moe_v8/` con `config.json` y
  `model.safetensors`). No hay descargas automáticas.

## 2. Configuración

Precedencia: overrides explícitos > variables `JC_*` > TOML pasado explícitamente > defaults.
`config/jc.toml` es referencia, no se carga implícitamente. Errores de configuración fallan rápido e
indican el campo dotted (p. ej. `storage.max_payload_bytes`) sin crear la base de datos.

Variables clave: `JC_DATA_DIR`, `JC_ARTIFACT_DIR`, `JC_KEY_DIR`, `JC_MODEL_ROOT`,
`JC_ALLOW_NON_LOOPBACK=0` (por defecto), `JC_RATE_LIMIT_PER_MINUTE`, `JC_OFFLINE_MODE=true`.

## 3. Operación diaria

### CLI

- `scripts/jc env --json` — manifiesto de entorno y locks.
- `scripts/jc db migrate|status --json` — migraciones forward-only.
- `scripts/jc keys init|list|show --json` — claves Ed25519 (directorio `0700`, clave `0600`).
- `scripts/jc models ingest|list|show --json` — registro read-only con fingerprint SHA-256.
- Añadir `--offline` para activar el guard de sockets del proceso.

### API local

```bash
scripts/py -m uvicorn --factory john_connor.api.app:create_app --host 127.0.0.1 --port 8765
```

- `/` consola buildless; `/api/v1/openapi.json` contrato; `/docs` solo perfil `cpu`.
- Rol local por cabecera `X-JC-Role`: `auditor` (lectura), `researcher` (captura/análisis/fit),
  `operator` (mutaciones, claves, trust, políticas, export), `admin`. Ausente = `auditor`.
  **No es autenticación**: la frontera es loopback + permisos del sistema operativo.
- Guardas: loopback obligatorio, `Host`/`Origin` allowlist, cuerpo ≤ 8 MiB, rate limit con
  `Retry-After`, CSP `default-src 'self'`, sin CORS, errores sin fugas.
- Un servidor expuesto fuera de loopback exige `JC_ALLOW_NON_LOOPBACK=1` (no recomendado).

### Endpoints principales (`/api/v1`)

Salud/sistema: `/health`, `/system`, `/config`. Registro: `/models`, `/models/ingest`,
`/models/{id}`, `/models/{id}/fingerprint`, `/compatibility`, `/adapters`, `/adapters/fit`,
`/adapters/{id}/activate`. Latentes: `/latent/capture`, `/latent/{id}`, `/latent/similarity`,
`/decoding/decode`. JCLP: `/protocol/messages`, `/protocol/messages/{id}`. Defensa:
`/defense/events`, `/defense/trust`, `/defense/trust/{subject}`, `/defense/policies`,
`/defense/policies/{id}`, `/defense/policies/evaluate`. Forense: `/forensics/export`,
`/forensics/bundles/{id}`, `/forensics/verify`. Experimentos: `/experiments`,
`/experiments/{id}`, `/experiments/{id}/lock`, `/experiments/{id}/runs`, `/reports/{run_id}`,
`/reports/{run_id}/manifest`. Benchmarks: `/benchmarks/run`, `/benchmarks/results/{run_id}`.

## 4. Flujo científico Etapa 1

1. Registrar `moe_v7` y `moe_v8` (la ejecución de `EXP-S1-001` los ingiere read-only si faltan y están
   bajo `JC_MODEL_ROOT`).
2. Crear definición `EXP-S1-001`, bloquearla y ejecutar con semilla; el runner pre-registra el
   manifiesto antes de medir y rechaza ejecuciones concurrentes.
3. Resultado en `<data_dir>/reports/<run_id>/`: `report.md`, `metrics.json`, `manifest.json`,
   `figures/*.svg`. Nunca se sobrescribe un directorio existente.
4. Verificar el manifiesto con `manifest_from_json` o vía `GET /reports/{id}/manifest`.
5. Registrar cada corrida en `.factory/EXPERIMENT_LOG.md` (append-only) con métricas crudas,
   limitaciones y hashes.

## 5. Respuesta a incidentes y forense

- Cada rechazo del pipeline produce exactamente un `security_events` y una entrada `audit_chain`.
- Exportar evidencia: `POST /api/v1/forensics/export` (operador). Guarda el `manifest_hash` en un
  checkpoint independiente. Verificar: `POST /api/v1/forensics/verify` con `bundle_id`.
- La cadena de hashes detecta edición/truncamiento/desorden dentro del bundle; **no es una firma**.
  Un atacante que reescriba payload y manifiesto puede fabricar un bundle coherente.
- Claves privadas nunca aparecen en logs, bundles ni respuestas.

## 6. Backup, restore y migraciones

- Backup SQLite en caliente con `sqlite3 <db> ".backup <destino>"`; restaurar con la aplicación detenida.
- WAL, foreign keys y `busy_timeout=5000` están activos; las migraciones son forward-only e idempotentes.
- Ante corrupción de un artefacto, el store verifica SHA-256 y falla cerrado; no sobrescribe el registro.

## 7. Aislamiento de red (límites)

El runtime bloquea clientes de red y las pruebas offline sustituyen sockets por contadores que fallan
ante cualquier intento. Eso demuestra que el código no realiza llamadas salientes, **no** que un binario
hostil arbitrario esté aislado. Para aislamiento real use namespaces de red / firewall del sistema
operativo (p. ej. `unshare -n` en Linux) y verifique con `ss -tupn` durante la ejecución.

## 8. Solución de problemas

| Síntoma | Causa probable | Acción |
| :--- | :--- | :--- |
| `directory is group/world accessible` | datos en volumen sin modos POSIX (exFAT) | mover `JC_DATA_DIR`/claves a POSIX (`$HOME`) |
| `no protocol signing key` | falta clave | `scripts/jc keys init protocol` |
| `409 RUNNER_NOT_REGISTERED` | slug sin implementación | usar `EXP-S1-001` |
| `422` en `/protocol/messages` | envelope/payload inválido | revisar `error.details.errors` |
| `jarque`/`H1 REFUTED` en EL-002 | control B3 iguala affine | resultado negativo válido; no reinterpretar |
