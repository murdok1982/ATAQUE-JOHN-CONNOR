# PROJECT SPECIFICATION (SINGLE SOURCE OF TRUTH)

- **Project Name:** [Nombre del Proyecto]
- **Status:** `DRAFT` | `IN_PROGRESS` | `VERIFIED`
- **Target Stack:** [Ej. Next.js 15 + TypeScript + Tailwind CSS + PostgreSQL + Prisma]
- **Last Updated By:** `@architect`

---

## 1. SCOPE & BOUNDARIES

### 1.1 In-Scope (Entregables Obligatorios)
- [Funcionalidad principal 1]
- [Funcionalidad principal 2]
- [Funcionalidad principal 3]

### 1.2 Out-of-Scope (Exclusiones Explícitas)
- [Lo que NO se debe construir para evitar scope creep]

---

## 2. USER ROLES & ACCESS MATRIX

| Role | Description | Auth Required | Allowed Resources / Actions |
| :--- | :--- | :--- | :--- |
| `guest` | Usuario no autenticado | No | [Ej. Landing, Login, Registro] |
| `user` | Usuario estándar | Sí (JWT/Session) | [Ej. CRUD de sus propios recursos] |
| `admin` | Administrador del sistema | Sí (RBAC `admin`) | [Ej. Gestión global, auditoría, métricas] |

---

## 3. FUNCTIONAL REQUIREMENTS & ACCEPTANCE CRITERIA

> **Regla para `@qa-verifier`:** Ningún `AC-XX` puede marcarse `[x]` sin un test automatizado o comando de verificación ejecutado con éxito.

### Feature 1: [Nombre del Módulo / Flujo]
- **REQ-01:** [Descripción técnica precisa del comportamiento esperado.]
  - [ ] **AC-01:** **Dado** [contexto inicial], **cuando** [acción del usuario/API], **entonces** [resultado observable y código HTTP/estado UI].
    - *Verification Test:* `tests/e2e/feature1.spec.ts` (o comando exacto)
  - [ ] **AC-02:** **Dado** [entrada inválida o borde], **cuando** [acción], **entonces** [mensaje de error controlado sin caída del servidor].
    - *Verification Test:* `tests/unit/validation.test.ts`

### Feature 2: [Nombre del Módulo / Flujo]
- **REQ-02:** [Descripción técnica precisa.]
  - [ ] **AC-03:** **Dado** [contexto], **cuando** [acción], **entonces** [resultado].
    - *Verification Test:* `[ruta del test]`

---

## 4. UI/UX & AESTHETIC CONTRACT (`@ui-artisan` Gate)

- **Visual Direction:** [Ej. Minimalismo técnico oscuro / Editorial limpio / Dashboard de alta densidad]
- **Design Tokens (CSS Variables / Tailwind):**
  - Background Primary / Surface: `[#HEX]` / `[#HEX]`
  - Text Primary / Muted: `[#HEX]` / `[#HEX]`
  - Accent Primary / Hover: `[#HEX]` / `[#HEX]`
  - Semantic (Success / Warning / Danger): `[#HEX]` / `[#HEX]` / `[#HEX]`
  - Typography (Display / Body / Mono): `[Fuente 1]`, `[Fuente 2]`, `[Fuente Mono]`
- **Mandatory UI States (100% de vistas con datos):**
  - [ ] **Loading State:** Skeletons estructurales (prohibido pantallas en blanco o spinners genéricos sin contexto).
  - [ ] **Empty State:** Ilustración/icono + mensaje claro + botón CTA primario para crear el primer registro.
  - [ ] **Error State:** Banner o tarjeta recuperable con opción de reintento (`Retry`).
- **Responsiveness & Accessibility:**
  - [ ] Layout funcional sin scroll horizontal en `375px` (móvil), `768px` (tablet) y `1440px` (desktop).
  - [ ] Contraste de texto mínimo WCAG AA (`4.5:1`) y navegación completa por teclado (`focus-visible`).

---

## 5. EDGE CASES & ERROR HANDLING MATRIX

| Scenario | Trigger | Expected System Behavior | HTTP Status |
| :--- | :--- | :--- | :--- |
| Payload malformado | JSON inválido o tipos incorrectos | Rechazo inmediato con esquema de errores por campo | `400` |
| Token expirado/ausente | Petición a ruta protegida sin sesión | Redirección a `/login` o respuesta JSON estructurada | `401` |
| Acceso cruzado (IDOR) | Usuario A solicita recurso de Usuario B | Denegación explícita sin filtrar existencia del ID | `403` / `404` |
| Rate Limit excedido | Más de N peticiones/minuto en auth/API | Bloqueo temporal con cabecera `Retry-After` | `429` |
| Fallo de base de datos | Timeout o caída de conexión | Captura controlada, log estructurado sin stack trace al cliente | `503` |
