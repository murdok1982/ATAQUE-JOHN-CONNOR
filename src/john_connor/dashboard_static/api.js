/* Fetch wrapper: 15 s timeout, typed error envelope, idempotent GET retries only. */
const API_BASE = "/api/v1";
const TIMEOUT_MS = 15_000;
const RETRY_DELAYS_MS = [300, 900];
const ROLE_KEY = "jc.dashboard.role";

export class ApiError extends Error {
  constructor({ code, message, requestId, details, status }) {
    super(message || "request failed");
    this.name = "ApiError";
    this.code = code || "jc.dashboard.unknown";
    this.requestId = requestId || "";
    this.details = details || null;
    this.status = status || 0;
  }
}

export function getRole() {
  try {
    const stored = window.localStorage.getItem(ROLE_KEY);
    if (["auditor", "researcher", "operator", "admin"].includes(stored)) return stored;
  } catch {
    /* storage may be unavailable in private mode; fall back to read-only */
  }
  return "auditor";
}

export function setRole(role) {
  try {
    window.localStorage.setItem(ROLE_KEY, role);
  } catch {
    /* non-fatal */
  }
}

function delay(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function parseEnvelope(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (response.ok) return payload;
  const error = payload && payload.error ? payload.error : {};
  throw new ApiError({
    code: error.code || `jc.http.${response.status}`,
    message: error.message || `HTTP ${response.status}`,
    requestId: error.request_id || response.headers.get("X-Request-ID") || "",
    details: error.details || null,
    status: response.status,
  });
}

async function once(method, path, body, timeoutMs) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const headers = { Accept: "application/json", "X-JC-Role": getRole() };
  const init = { method, headers, signal: controller.signal };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  try {
    const response = await fetch(`${API_BASE}${path}`, init);
    return await parseEnvelope(response);
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error && error.name === "AbortError") {
      throw new ApiError({ code: "jc.dashboard.timeout", message: "La solicitud excedió 15 s.", status: 0 });
    }
    throw new ApiError({ code: "jc.dashboard.network", message: "No se pudo contactar la API local.", status: 0 });
  } finally {
    window.clearTimeout(timer);
  }
}

export async function apiRequest(method, path, body, { retries = 0 } = {}) {
  let lastError;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      return await once(method, path, body, TIMEOUT_MS);
    } catch (error) {
      lastError = error;
      const retryable = method === "GET" && (error.status === 0 || error.status >= 500);
      if (!retryable || attempt >= retries) break;
      await delay(RETRY_DELAYS_MS[Math.min(attempt, RETRY_DELAYS_MS.length - 1)]);
    }
  }
  throw lastError;
}

export const api = {
  get: (path) => apiRequest("GET", path, undefined, { retries: 2 }),
  post: (path, body) => apiRequest("POST", path, body ?? {}, { retries: 0 }),
  patch: (path, body) => apiRequest("PATCH", path, body ?? {}, { retries: 0 }),
  del: (path) => apiRequest("DELETE", path, undefined, { retries: 0 }),
};
