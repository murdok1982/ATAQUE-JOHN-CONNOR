/* Status badges and decision chips: text label + icon + color (never color alone). */
import { h } from "./dom.js";

const SVG_NS = "http://www.w3.org/2000/svg";

export function icon(pathData, size = 14) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", pathData);
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

export const ICONS = {
  check: "M20 6 9 17l-5-5",
  x: "M18 6 6 18M6 6l12 12",
  alert: "M12 9v4m0 4h.01M10.3 3.9 2.5 17a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z",
  eye: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z",
  shield: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z",
  inbox: "M4 4h16v16H4zM4 13h5l2 3h2l2-3h5",
  pulse: "M3 12h4l2-7 4 14 2-7h6",
  database: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3Zm0 0v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6m-16 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6",
  refresh: "M21 12a9 9 0 1 1-2.6-6.4M21 3v6h-6",
};

export function statusBadge(label, tone = "neutral") {
  const toneClass = {
    success: "badge-success",
    warning: "badge-warning",
    danger: "badge-danger",
    accent: "badge-accent",
  }[tone] || "";
  return h("span", { class: `badge ${toneClass}`.trim() }, icon(tone === "danger" ? ICONS.alert : ICONS.check, 12), label);
}

export function decisionChip(effect) {
  const value = String(effect || "REVIEW").toUpperCase();
  const cls = value === "ALLOW" ? "decision-allow" : value === "DENY" ? "decision-deny" : "decision-review";
  const glyph = value === "ALLOW" ? ICONS.check : value === "DENY" ? ICONS.x : ICONS.alert;
  return h("span", { class: `decision-chip ${cls}` }, icon(glyph, 12), value);
}

export function severityTone(severity) {
  const value = String(severity || "").toUpperCase();
  if (value === "CRITICAL" || value === "HIGH") return "danger";
  if (value === "MEDIUM") return "warning";
  if (value === "LOW") return "accent";
  return "neutral";
}

export function statusTone(status) {
  const value = String(status || "").toLowerCase();
  if (["trusted", "delivered", "succeeded", "ok", "active", "fitted", "verified", "healthy"].includes(value)) return "success";
  if (["probation", "queued", "in_flight", "running", "draft", "no_gain", "experimental"].includes(value)) return "warning";
  if (["quarantined", "rejected", "failed", "expired", "unhealthy", "incompatible", "critical", "high"].includes(value)) return "danger";
  return "neutral";
}
