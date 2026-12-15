/* Accessible responsive data table: every cell becomes a labelled card under 768 px. */
import { h } from "./dom.js";

export function dataTable({ columns, rows, caption, empty }) {
  if (!rows || rows.length === 0) return empty || h("div", { class: "state", text: "Sin registros" });
  const table = h("table", { class: "responsive" });
  if (caption) table.appendChild(h("caption", { class: "sr-only", text: caption }));
  const thead = h("thead");
  const headRow = h("tr");
  for (const column of columns) headRow.appendChild(h("th", { scope: "col", text: column.label }));
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = h("tbody");
  for (const row of rows) {
    const tr = h("tr");
    for (const column of columns) {
      const value = column.render ? column.render(row) : (row[column.key] ?? "—");
      const td = h("td", { "data-label": column.label });
      if (value instanceof Node) td.appendChild(value);
      else td.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  return h("div", { class: "table-wrap" }, table);
}
