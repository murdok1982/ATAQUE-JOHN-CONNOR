# SYSTEM ARCHITECTURE & DESIGN SYSTEM BLUEPRINT

- **Project Name:** [Nombre del Proyecto]
- **Architecture Status:** `DRAFT` | `LOCKED` | `REVISED_BY_CIRCUIT_BREAKER`
- **Primary Runtime & Stack:** [Ej. Node.js 22 + Next.js 15 (App Router) + TypeScript Strict + PostgreSQL + Drizzle ORM]
- **Last Updated By:** `@architect`

---

## 1. TECH STACK & PINNED DEPENDENCIES

| Layer | Technology / Package | Version | Purpose & Architectural Justification |
| :--- | :--- | :--- | :--- |
| **Frontend / UI** | [Ej. React + Tailwind CSS + Lucide] | `^19.0` | [Renderizado SSR/CSR, sistema de tokens] |
| **Backend / API** | [Ej. Next.js Route Handlers / FastAPI] | `^15.0` | [Endpoints REST/RPC tipados] |
| **Validation** | [Ej. Zod / Pydantic v2] | `^3.23` | [Validación estricta en frontera de entrada] |
| **Database / ORM** | [Ej. PostgreSQL + Prisma / Drizzle] | `^0.35` | [Persistencia relacional y migraciones] |
| **Auth & Crypto** | [Ej. Auth.js / Argon2id + Jose] | `^5.0` | [Sesiones seguras y hashing de contraseñas] |
| **Testing & QA** | [Ej. Vitest + Playwright] | `^2.1` | [Tests unitarios, integración y E2E] |

---

## 2. DIRECTORY & MODULE TOPOLOGY

> **Regla para `@builder`:** Prohibido crear archivos fuera de esta estructura sin actualizar primero este árbol.

```text
src/
├── app/                    # Rutas, layouts, páginas y endpoints API
│   ├── (auth)/             # Flujos públicos de login/registro
│   ├── (dashboard)/        # Vistas protegidas de la aplicación
│   └── api/                # Route handlers con validación de esquema
├── components/
│   ├── ui/                 # Primitivas base del Design System (Button, Input, Card, Skeleton)
│   └── features/           # Componentes de dominio conectados a datos
├── lib/
│   ├── db/                 # Cliente DB, esquema y migraciones
│   ├── auth/               # Middleware de sesión, helpers RBAC y verificación de ownership
│   ├── security/           # Rate limiter, sanitizadores, cabeceras CSP
│   └── validations/        # Esquemas Zod/Pydantic compartidos cliente-servidor
└── types/                  # Tipos e interfaces globales de dominio
tests/
├── unit/                   # Tests de lógica pura y validaciones
├── integration/            # Tests de endpoints API y permisos RBAC/IDOR
└── e2e/                    # Tests Playwright de flujos críticos y estados UI
```

---

## 3. DATA LAYER & SCHEMA CONTRACTS

### Entity: [NombreTabla, ej. users]

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | UUID | PRIMARY KEY, DEFAULT gen_random_uuid() | Prohibido IDs secuenciales predecibles en URLs públicas |
| `email` | VARCHAR(255) | UNIQUE, NOT NULL | Normalizado en minúsculas |
| `password_hash` | TEXT | NOT NULL | Hash Argon2id; nunca devolver en serializaciones API |
| `role` | ENUM('user','admin') | NOT NULL, DEFAULT 'user' | Control RBAC en servidor |
| `created_at` | TIMESTAMPTZ | NOT NULL, DEFAULT NOW() | Auditoría temporal |

### Entity: [NombreTabla2, ej. resources]

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | UUID | PRIMARY KEY | Identificador único |
| `owner_id` | UUID | FOREIGN KEY -> users.id ON DELETE CASCADE | Clave obligatoria para verificación anti-IDOR |
| `[campo]` | `[tipo]` | `[restricciones]` | `[notas]` |

---

## 4. API & SERVER CONTRACTS

| Method | Endpoint | Auth / Role | Input Schema (lib/validations) | Success Response | Error Codes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| POST | `/api/auth/login` | Public (Rate-limited) | `LoginSchema` | `200 { user }` + Cookie HttpOnly | `400, 401, 429` |
| GET | `/api/items` | user / admin | `PaginationQuerySchema` | `200 { data[], meta }` | `401` |
| POST | `/api/items` | user / admin | `CreateItemSchema` | `201 { data }` | `400, 401` |
| PATCH | `/api/items/:id` | Owner or admin | `UpdateItemSchema` | `200 { data }` | `400, 401, 403, 404` |
| DELETE | `/api/items/:id` | Owner or admin | `UuidParamSchema` | `204 No Content` | `401, 403, 404` |

---

## 5. UI DESIGN SYSTEM (`@ui-artisan` CONTRACT)

- **Aesthetic Personality:** [Ej. Precisión técnica limpia, alto contraste, superficies en capas sutiles]
- **Color Tokens (globals.css):**
  - `--bg-canvas: [#HEX]` | `--bg-surface: [#HEX]` | `--bg-elevated: [#HEX]`
  - `--border-subtle: [#HEX]` | `--border-strong: [#HEX]`
  - `--text-primary: [#HEX]` | `--text-secondary: [#HEX]` | `--text-muted: [#HEX]`
  - `--accent-primary: [#HEX]` | `--accent-foreground: [#HEX]`
  - `--status-success: [#HEX]` | `--status-warning: [#HEX]` | `--status-danger: [#HEX]`
- **Typography & Rhythm:**
  - Font Sans: [Ej. Plus Jakarta Sans / Inter] | Font Mono: [Ej. JetBrains Mono]
  - Escala espacial estricta: múltiplos de 4px (`gap-2`, `gap-4`, `p-6`, `p-8`).
  - Radios de borde consistentes: `--radius-sm: 6px`, `--radius-md: 10px`, `--radius-lg: 14px`.
- **Mandatory Component Standards:**
  - Todo formulario muestra validación inline por campo y deshabilita el botón submit durante el envío (`aria-busy="true"`).
  - Toda tabla o lista asíncrona implementa `<TableSkeleton />`, `<EmptyState />` y `<ErrorBanner onRetry={...} />`.

---

## 6. SECURITY & INFRASTRUCTURE HARDENING

- **Authentication & Sessions:** [Ej. Token firmado en cookie `HttpOnly; Secure; SameSite=Strict`, rotación de sesión tras login].
- **Authorization (Anti-IDOR):** Toda consulta de lectura/escritura sobre recursos privados filtra explícitamente por `WHERE id = :id AND owner_id = :sessionUserId`.
- **HTTP Security Headers (Middleware global):** CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`.
- **Error Handling & Logging:** Handler centralizado que captura excepciones, registra el error interno con `requestId` y devuelve al cliente únicamente `{ error: { code, message, requestId } }`.

---

## 7. ARCHITECTURAL DECISION RECORDS (ADR) & CIRCUIT BREAKER LOG

> `@architect` registra aquí cualquier cambio estructural motivado por un bloqueo de 3 fallos consecutivos en `TASKS.md`.

- **ADR-001:** [Decisión inicial de arquitectura y motivo].
