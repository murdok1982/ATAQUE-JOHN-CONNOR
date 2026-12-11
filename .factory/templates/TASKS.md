# AUTONOMOUS EXECUTION BACKLOG

- **Project Name:** [Nombre del Proyecto]
- **Current Phase:** `PHASE_0` | `PHASE_1` | `PHASE_2` | `PHASE_3` | `COMPLETED`
- **Progress:** `0 / 0` tasks verified (`0%`)
- **State Legend:**
  - `- [ ]` Pending (Listo para ejecutar)
  - `- [~]` In Progress (Asignado a subagente activo)
  - `- [x]` Verified Done (`@qa-verifier` aprobó build + tests + AC)
  - `- [!]` Blocked (Alcanzó 3/3 reintentos — requiere intervención de `@architect`)

---

## PHASE 0: SCAFFOLDING, TOOLING & SECURITY BASELINE

- [ ] **TASK-001:** Inicializar estructura del proyecto, TypeScript estricto, linter, test runner y `.env.example`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `NONE`
  - **Spec Ref:** `ARCHITECTURE.md §1-2`
  - **Target Files:** `package.json`, `tsconfig.json`, `.env.example`, `.gitignore`
  - **Verification:** `npm run typecheck && npm run lint`
  - **Retries:** `0/3`

- [ ] **TASK-002:** Configurar middleware global de cabeceras de seguridad (CSP, X-Frame-Options, CORS estricto) y rate limiter base.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `ARCHITECTURE.md §6`, `SECURITY_AUDIT.md §2.3`
  - **Target Files:** `src/middleware.ts`, `src/lib/security/headers.ts`, `src/lib/security/rate-limit.ts`
  - **Verification:** `npm run test tests/unit/security-headers.test.ts`
  - **Retries:** `0/3`

---

## PHASE 1: DATA LAYER, AUTH & CORE BACKEND

- [ ] **TASK-003:** Implementar esquema de base de datos, migraciones iniciales y cliente singleton de conexión.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `ARCHITECTURE.md §3`
  - **Target Files:** `src/lib/db/schema.ts`, `src/lib/db/index.ts`
  - **Verification:** `npm run db:generate && npm run typecheck`
  - **Retries:** `0/3`

- [ ] **TASK-004:** Implementar autenticación, hashing Argon2id, gestión de sesiones `HttpOnly` y guards RBAC/Ownership.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-002, TASK-003`
  - **Spec Ref:** `SPEC.md §2`, `ARCHITECTURE.md §4`
  - **Target Files:** `src/lib/auth/session.ts`, `src/lib/auth/guards.ts`, `src/app/api/auth/**`
  - **Verification:** `npm run test tests/integration/auth.test.ts`
  - **Retries:** `0/3`

- [ ] **TASK-005:** Implementar endpoints CRUD principales con validación estricta de esquemas y aislamiento por `owner_id`.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-004`
  - **Spec Ref:** `REQ-01`, `AC-01`, `AC-02`
  - **Target Files:** `src/lib/validations/*.ts`, `src/app/api/**`
  - **Verification:** `npm run test tests/integration/crud-rbac.test.ts`
  - **Retries:** `0/3`

---

## PHASE 2: DESIGN SYSTEM & FRONTEND CRAFT

- [ ] **TASK-006:** Implementar Design Tokens CSS, tipografía, tema base y primitivas UI reutilizables (incluyendo Skeleton, EmptyState y ErrorBanner).
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `SPEC.md §4`, `ARCHITECTURE.md §5`
  - **Target Files:** `src/app/globals.css`, `src/components/ui/**`
  - **Verification:** `npm run build`
  - **Retries:** `0/3`

- [ ] **TASK-007:** Construir vistas principales y flujos de usuario conectados a la API con cobertura completa de estados Loading, Empty y Error.
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `TASK-005, TASK-006`
  - **Spec Ref:** `REQ-01`, `REQ-02`, `SPEC.md §4`
  - **Target Files:** `src/app/(dashboard)/**`, `src/components/features/**`
  - **Verification:** `npm run build && npm run test:e2e`
  - **Retries:** `0/3`

---

## PHASE 3: END-TO-END ACCEPTANCE & SECURITY GATE

- [ ] **TASK-008:** Ejecutar suite E2E completa verificando cada criterio `AC-XX` de `SPEC.md` y matriz de casos borde.
  - **Owner:** `@qa-verifier`
  - **Depends On:** `TASK-007`
  - **Spec Ref:** `SPEC.md §3 & §5`
  - **Target Files:** `tests/e2e/**`, `.factory/SPEC.md`
  - **Verification:** `npm run test:e2e`
  - **Retries:** `0/3`

- [ ] **TASK-009:** Ejecutar auditoría adversarial AppSec completa sobre código, dependencias y configuración, volcando resultados en `.factory/SECURITY_AUDIT.md`.
  - **Owner:** `@redteam-auditor`
  - **Depends On:** `TASK-008`
  - **Spec Ref:** `SECURITY_AUDIT.md §1-5`
  - **Target Files:** `.factory/SECURITY_AUDIT.md`
  - **Verification:** `0 CRITICAL and 0 HIGH findings in .factory/SECURITY_AUDIT.md`
  - **Retries:** `0/3`

---

## DYNAMIC SECURITY & QA REMEDIATION QUEUE

> `@redteam-auditor` o `@qa-verifier` añaden aquí tareas `SEC-FIX-XXX` si detectan fallos antes del Exit Gate.

*(Vacío inicialmente)*

---

## CIRCUIT BREAKER & FAILURE ESCALATION LOG

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| — | — | — | — |
