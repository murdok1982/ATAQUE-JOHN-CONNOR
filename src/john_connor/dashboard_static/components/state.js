/* Mandatory async states: structural skeletons, empty state with real CTA, error banner. */
import { h } from "./dom.js";
import { ICONS, icon } from "./badge.js";

export function skeletonTable(rows = 5, cols = 5, label = "Cargando datos") {
  const wrap = h("div", { class: "card", role: "status", "aria-live": "polite", "aria-label": label });
  wrap.appendChild(h("div", { class: "skeleton skeleton-title" }));
  const table = h("div", { class: "skeleton-table" });
  for (let r = 0; r < rows; r += 1) {
    const row = h("div", { class: "skeleton-row", style: { "--cols": String(cols) } });
    for (let c = 0; c < cols; c += 1) {
      row.appendChild(h("div", { class: "skeleton skeleton-cell", style: { width: c === 0 ? "85%" : c === cols - 1 ? "55%" : "70%" } }));
    }
    table.appendChild(row);
  }
  wrap.appendChild(table);
  return wrap;
}

export function skeletonCards(count = 4) {
  const grid = h("div", { class: "grid grid-4", role: "status", "aria-live": "polite", "aria-label": "Cargando métricas" });
  for (let i = 0; i < count; i += 1) {
    const card = h("div", { class: "card" });
    card.appendChild(h("div", { class: "skeleton skeleton-line", style: { width: "45%" } }));
    card.appendChild(h("div", { class: "skeleton skeleton-title", style: { width: "65%", height: "28px" } }));
    card.appendChild(h("div", { class: "skeleton skeleton-line", style: { width: "80%" } }));
    grid.appendChild(card);
  }
  return grid;
}

export function emptyState({ title, message, actionLabel, onAction, iconName = "inbox" }) {
  return h("div", { class: "state" },
    h("div", { class: "state-icon" }, icon(ICONS[iconName] || ICONS.inbox, 28)),
    h("div", { class: "state-title", text: title || "Sin datos" }),
    h("p", { text: message || "La fuente respondió correctamente pero todavía no hay registros." }),
    actionLabel ? h("button", { class: "btn btn-primary", type: "button", onClick: onAction, text: actionLabel }) : null,
  );
}

export function errorBanner(error, onRetry) {
  const code = error && error.code ? error.code : "jc.dashboard.unknown";
  const message = error && error.message ? error.message : "Error inesperado.";
  const requestId = error && error.requestId ? error.requestId : "";
  return h("div", { class: "error-banner", role: "alert" },
    h("div", { class: "row row-between" },
      h("span", { class: "error-code", text: code }),
      h("span", { class: "small muted", text: requestId ? `request ${requestId}` : "" }),
    ),
    h("div", { text: message }),
    onRetry ? h("div", {},
      h("button", { class: "btn btn-sm", type: "button", onClick: onRetry }, icon(ICONS.refresh, 12), "Retry"),
    ) : null,
  );
}

export function statTile(label, value, meta = "") {
  return h("div", { class: "stat-tile" },
    h("span", { class: "stat-label", text: label }),
    h("span", { class: "stat-value", text: value }),
    meta ? h("span", { class: "stat-meta", text: meta }) : null,
  );
}

export function toast(message, tone = "success") {
  let region = document.getElementById("toast-region");
  if (!region) {
    region = h("div", { id: "toast-region", class: "toast-region", "aria-live": "polite" });
    document.body.appendChild(region);
  }
  const item = h("div", { class: `toast toast-${tone}`, text: message });
  region.appendChild(item);
  window.setTimeout(() => item.remove(), 4500);
}
