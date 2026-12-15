/* JSON viewer rendered strictly via textContent. */
import { h } from "./dom.js";

export function jsonViewer(value, title = "JSON") {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return h("div", { class: "stack" },
    title ? h("div", { class: "card-subtitle", text: title }) : null,
    h("pre", { class: "json-viewer", "aria-label": title, text: text }),
  );
}
