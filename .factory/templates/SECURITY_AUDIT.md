# ADVERSARIAL SECURITY AUDIT REPORT

- **Audit Status:** `FAIL (OPEN FINDINGS)` | `PASS (0 CRITICAL / 0 HIGH)`
- **Auditor Agent:** `@redteam-auditor`
- **Target Commit / Iteration:** `[hash o número de iteración]`
- **Summary Counts:**
  - `CRITICAL`: 0
  - `HIGH`: 0
  - `MEDIUM`: 0
  - `LOW`: 0

> **EXIT GATE RULE:** El proyecto NO puede darse por finalizado mientras exista cualquier hallazgo `CRITICAL` o `HIGH` en estado `OPEN`.

---

## 1. ATTACK SURFACE & THREAT MODEL

- **External Entry Points:** [Listar rutas API públicas, webhooks, formularios, uploads, WebSockets]
- **Authentication Mechanism:** [Ej. JWT en cookies `HttpOnly; Secure; SameSite=Strict` / OAuth2 / Session ID]
- **Sensitive Data Assets:** [Ej. Contraseñas hasheadas con Argon2id, tokens API, PII de usuarios]
- **Trust Boundaries:** [Ej. Cliente navegador -> Edge Middleware -> API Server -> Base de Datos]

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

### 2.1 Injection & Input Validation
- [ ] Todas las entradas externas (body, query, params, headers) pasan por validación estricta de esquema (Zod / Pydantic / Valibot).
- [ ] Consultas a base de datos 100% parametrizadas (sin concatenación de strings en SQL/NoSQL).
- [ ] Sin uso inseguro de `dangerouslySetInnerHTML`, `eval()`, `new Function()`, o `child_process.exec()` con input de usuario.

### 2.2 Authentication, Sessions & Access Control
- [ ] Contraseñas almacenadas con Argon2id o bcrypt (cost >= 12); prohibido MD5/SHA1/SHA256 plano.
- [ ] Verificación de autorización (ownership/RBAC) ejecutada en el servidor en **cada** endpoint y Server Action (prevención de IDOR).
- [ ] Cookies de sesión configuradas con `HttpOnly`, `Secure` y `SameSite=Lax/Strict`.
- [ ] Rate limiting activo en endpoints de login, registro, recuperación de contraseña y mutaciones críticas.

### 2.3 Secrets, Configuration & HTTP Hardening
- [ ] Cero secretos, API keys o credenciales hardcodeadas en el código fuente o historial Git (`.env` en `.gitignore` y `.env.example` creado).
- [ ] CORS configurado con orígenes explícitos (prohibido `Access-Control-Allow-Origin: *` en APIs autenticadas).
- [ ] Cabeceras de seguridad configuradas: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`.
- [ ] Los mensajes de error en producción ocultan stack traces, rutas internas y versiones de servidor.

### 2.4 SSRF, File Handling & Dependencies
- [ ] Si existen descargas de URLs externas o webhooks, se bloquean rangos IP privados (`127.0.0.1`, `169.254.169.254`, `10.0.0.0/8`).
- [ ] Si hay subida de archivos, se valida MIME real (magic bytes), tamaño máximo y nombres sanitizados fuera del webroot ejecutable.
- [ ] Auditoría de dependencias ejecutada sin CVEs críticos/altos explotables.

---

## 3. VULNERABILITY FINDINGS LOG

> Registrar aquí cada hallazgo detectado. Por cada `CRITICAL` o `HIGH`, añadir inmediatamente una tarea `SEC-FIX-XXX` en `.factory/TASKS.md`.

### [VULN-001] [Título descriptivo de la vulnerabilidad]
- **Severity:** `CRITICAL` | `HIGH` | `MEDIUM` | `LOW`
- **Category:** [Ej. Broken Access Control (IDOR) / SQL Injection / XSS / Hardcoded Secret]
- **Location:** `ruta/al/archivo.ts:L42`
- **Status:** `OPEN` | `FIXED` | `VERIFIED`
- **Exploit Scenario (PoC):**
  [Descripción exacta de cómo un atacante explotaría el fallo, incluyendo payload o petición HTTP.]
- **Required Remediation:**
  [Cambio exacto de código o configuración necesario para cerrar el vector.]
- **Verification Proof:**
  [Comando ejecutado, test de regresión añadido o diff verificado por `@qa-verifier`.]

---

## 4. AUTOMATED SECURITY TOOLING LOG

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | :--- | :--- |
| `npm audit --audit-level=high` (o `pip-audit`) | Dependencias | `0` | [0 vulnerabilidades altas/críticas] |
| Secret scan (`grep` / `gitleaks`) | Todo el repo | `0` | [Sin claves expuestas] |
| Linter seguridad (`eslint-plugin-security` / `bandit`) | Código fuente | `0` | [Sin alertas bloqueantes] |

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `YES` | `NO`
- **All `HIGH` findings resolved & verified:** `YES` | `NO`
- **Ready for Production Delivery:** `APPROVED` | `BLOCKED`
