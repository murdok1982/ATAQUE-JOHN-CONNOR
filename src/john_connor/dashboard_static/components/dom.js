/* Minimal DOM builder: all untrusted strings become text nodes (never markup). */
export function h(tag, attrs = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class" || key === "className") element.className = value;
    else if (key === "text") element.textContent = String(value);
    else if (key === "style" && typeof value === "object") Object.assign(element.style, value);
    else if (key.startsWith("on") && typeof value === "function") {
      element.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === "dataset" && typeof value === "object") Object.assign(element.dataset, value);
    else if (value === true) element.setAttribute(key, "");
    else element.setAttribute(key, String(value));
  }
  appendChildren(element, children);
  return element;
}

export function appendChildren(element, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    if (child instanceof Node) element.appendChild(child);
    else element.appendChild(document.createTextNode(String(child)));
  }
}

export function clear(element) {
  while (element.firstChild) element.removeChild(element.firstChild);
  return element;
}

export function mount(element, ...children) {
  clear(element);
  appendChildren(element, children);
  return element;
}

export function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toISOString().replace("T", " ").slice(0, 19) + "Z";
}

export function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const number = Number(value);
  if (Number.isInteger(number)) return String(number);
  return number.toFixed(digits);
}

export function shortHash(value, length = 12) {
  if (!value) return "—";
  const text = String(value);
  return text.length > length * 2 ? `${text.slice(0, length)}…${text.slice(-4)}` : text;
}

export function field(labelText, input, hint) {
  const id = input.id || `f-${Math.random().toString(36).slice(2)}`;
  input.id = id;
  const wrap = h("div", { class: "field" },
    h("label", { for: id, text: labelText }),
    input,
    hint ? h("span", { class: "hint", text: hint }) : null,
  );
  return wrap;
}

export function input(attrs = {}) {
  return h("input", { class: "input", ...attrs });
}

export function select(options, attrs = {}) {
  const element = h("select", { class: "select", ...attrs });
  for (const option of options) {
    element.appendChild(h("option", { value: option.value, text: option.label }));
  }
  return element;
}

export function textarea(attrs = {}) {
  return h("textarea", { class: "textarea", ...attrs });
}
