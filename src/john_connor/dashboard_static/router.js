/* Hash router with explicit route table and query parsing. */
export function parseHash(hash = window.location.hash) {
  const raw = (hash || "#/").replace(/^#/, "") || "/";
  const [pathPart, queryPart = ""] = raw.split("?");
  const path = pathPart.startsWith("/") ? pathPart : `/${pathPart}`;
  const query = Object.fromEntries(new URLSearchParams(queryPart).entries());
  return { path, query };
}

export function navigate(path, query = {}) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
  }
  const suffix = params.toString() ? `?${params.toString()}` : "";
  const target = `#${path}${suffix}`;
  if (window.location.hash === target) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = target;
  }
}

export function createRouter(routes, notFound) {
  let generation = 0;

  async function render() {
    const token = ++generation;
    const { path, query } = parseHash();
    const view = routes[path] || notFound;
    document.querySelectorAll("[data-route-link]").forEach((link) => {
      if (link.getAttribute("href") === `#${path}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    const root = document.getElementById("view-root");
    if (!root) return;
    await view({ root, query, path, isCurrent: () => token === generation });
  }

  window.addEventListener("hashchange", () => { void render(); });
  return { render };
}
