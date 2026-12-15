/* Buildless dashboard boot: observable store, role capability selector, hash router. */
import { getRole, setRole } from "./api.js";
import { createRouter, navigate } from "./router.js";
import { views, notFoundView } from "./views.js";

const store = (() => {
  let state = { role: getRole(), route: "/" };
  const listeners = new Set();
  return {
    get: () => state,
    set(patch) {
      state = { ...state, ...patch };
      for (const listener of listeners) listener(state);
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
})();

function boot() {
  const roleSelect = document.getElementById("role-select");
  if (roleSelect) {
    roleSelect.value = store.get().role;
    roleSelect.addEventListener("change", (event) => {
      setRole(event.target.value);
      store.set({ role: event.target.value });
    });
  }

  const shell = document.getElementById("app-shell");
  const toggle = document.getElementById("menu-toggle");
  if (toggle && shell) {
    toggle.addEventListener("click", () => {
      const open = shell.classList.toggle("nav-open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
    document.getElementById("sidebar")?.addEventListener("click", (event) => {
      if (event.target.closest("a")) {
        shell.classList.remove("nav-open");
        toggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  store.subscribe((state) => {
    if (roleSelect) roleSelect.value = state.role;
    const context = document.getElementById("page-context");
    if (context) context.textContent = `Consola local · capacidad ${state.role} · offline`;
  });

  const router = createRouter(views, notFoundView);
  window.addEventListener("hashchange", () => {
    store.set({ route: window.location.hash || "#/" });
  });
  if (!window.location.hash) navigate("/");
  void router.render();
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
else boot();
