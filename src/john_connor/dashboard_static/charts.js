/* Hand-built SVG/Canvas charts with computed nice-number ticks. No external libraries. */
const SVG_NS = "http://www.w3.org/2000/svg";

function token(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

export function niceTicks(min, max, target = 5) {
  let low = Number.isFinite(min) ? min : 0;
  let high = Number.isFinite(max) ? max : 1;
  if (low === high) { low -= 1; high += 1; }
  const span = high - low;
  const step0 = span / Math.max(1, target);
  const magnitude = 10 ** Math.floor(Math.log10(step0));
  const residual = step0 / magnitude;
  const step = (residual >= 7.5 ? 10 : residual >= 3.5 ? 5 : residual >= 1.5 ? 2 : 1) * magnitude;
  const start = Math.floor(low / step) * step;
  const end = Math.ceil(high / step) * step;
  const ticks = [];
  for (let value = start; value <= end + step * 0.001; value += step) {
    ticks.push(Number(value.toPrecision(12)));
  }
  return { min: start, max: end, ticks };
}

function svgEl(name, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== null && value !== undefined) node.setAttribute(key, String(value));
  }
  if (text !== undefined) node.textContent = String(text);
  return node;
}

function prepareSvg(svg, title, description) {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", title || "Gráfico");
  if (title) {
    const titleEl = svgEl("title", {}, title);
    const titleId = `chart-title-${Math.random().toString(36).slice(2)}`;
    titleEl.setAttribute("id", titleId);
    svg.setAttribute("aria-labelledby", titleId);
    svg.appendChild(titleEl);
  }
  if (description) svg.appendChild(svgEl("desc", {}, description));
  svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 720, height: 360, fill: token("--bg-surface", "#11161C") }));
}

export function barSeries(svg, points, opts = {}) {
  const width = opts.width || 720;
  const height = opts.height || 360;
  const labels = (points || []).map((p) => String(p.label));
  const values = (points || []).map((p) => Number(p.value) || 0);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  prepareSvg(svg, opts.title || "Bar chart", opts.description || `${labels.length} values`);
  const margin = { top: 28, right: 20, bottom: 64, left: 60 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  if (values.length === 0) {
    svg.appendChild(svgEl("text", { x: width / 2, y: height / 2, "text-anchor": "middle", fill: token("--text-muted", "#8B9BAD"), "font-size": 13 }, "Sin datos"));
    return svg;
  }
  const scale = niceTicks(Math.min(0, ...values), Math.max(0, ...values), 4);
  const span = scale.max - scale.min || 1;
  const yOf = (value) => margin.top + plotH * (scale.max - value) / span;
  const grid = token("--border-strong", "#2E3F4E");
  const muted = token("--text-muted", "#8B9BAD");
  const accent = token("--accent-primary", "#22D3EE");
  for (const tick of scale.ticks) {
    const y = yOf(tick);
    svg.appendChild(svgEl("line", { x1: margin.left, x2: width - margin.right, y1: y, y2: y, stroke: grid, "stroke-width": 1, "stroke-dasharray": "2 4" }));
    svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: muted, "font-size": 11 }, tick));
  }
  const slot = plotW / values.length;
  const barW = Math.max(3, slot * 0.62);
  const zeroY = yOf(0);
  values.forEach((value, index) => {
    const x = margin.left + slot * index + (slot - barW) / 2;
    const y = Math.min(zeroY, yOf(value));
    const barH = Math.max(1, Math.abs(yOf(value) - zeroY));
    svg.appendChild(svgEl("rect", { x, y, width: barW, height: barH, rx: 2, fill: value < 0 ? token("--status-danger", "#F43F5E") : accent }));
    if (labels[index]) {
      const label = labels[index].length > 14 ? `${labels[index].slice(0, 13)}…` : labels[index];
      svg.appendChild(svgEl("text", { x: x + barW / 2, y: height - margin.bottom + 18, "text-anchor": "middle", fill: muted, "font-size": 11 }, label));
    }
    svg.appendChild(svgEl("text", { x: x + barW / 2, y: value >= 0 ? y - 5 : y + barH + 12, "text-anchor": "middle", fill: token("--text-primary", "#E6EDF3"), "font-size": 10 }, Number(value.toFixed(4))));
  });
  return svg;
}

export function lineSeries(svg, points, opts = {}) {
  const width = opts.width || 720;
  const height = opts.height || 360;
  const series = (points || []).map((p) => ({ x: Number(p.x), y: Number(p.y) }));
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  prepareSvg(svg, opts.title || "Line chart", opts.description || `${series.length} points`);
  const margin = { top: 28, right: 20, bottom: 48, left: 60 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  if (series.length === 0) return svg;
  const xs = series.map((p) => p.x);
  const ys = series.map((p) => p.y);
  const xScale = niceTicks(Math.min(...xs), Math.max(...xs), 5);
  const yScale = niceTicks(Math.min(...ys), Math.max(...ys), 4);
  const xSpan = xScale.max - xScale.min || 1;
  const ySpan = yScale.max - yScale.min || 1;
  const xOf = (x) => margin.left + plotW * (x - xScale.min) / xSpan;
  const yOf = (y) => margin.top + plotH * (yScale.max - y) / ySpan;
  const grid = token("--border-strong", "#2E3F4E");
  const muted = token("--text-muted", "#8B9BAD");
  for (const tick of yScale.ticks) {
    const y = yOf(tick);
    svg.appendChild(svgEl("line", { x1: margin.left, x2: width - margin.right, y1: y, y2: y, stroke: grid, "stroke-width": 1, "stroke-dasharray": "2 4" }));
    svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: muted, "font-size": 11 }, tick));
  }
  for (const tick of xScale.ticks) {
    const x = xOf(tick);
    svg.appendChild(svgEl("text", { x, y: height - margin.bottom + 18, "text-anchor": "middle", fill: muted, "font-size": 11 }, tick));
  }
  const path = series.map((p, index) => `${index === 0 ? "M" : "L"}${xOf(p.x).toFixed(2)},${yOf(p.y).toFixed(2)}`).join(" ");
  svg.appendChild(svgEl("path", { d: path, fill: "none", stroke: token("--accent-primary", "#22D3EE"), "stroke-width": 2 }));
  for (const point of series) {
    svg.appendChild(svgEl("circle", { cx: xOf(point.x), cy: yOf(point.y), r: 3, fill: token("--accent-primary", "#22D3EE") }));
  }
  return svg;
}

export function scatterCanvas(canvas, points, opts = {}) {
  const width = opts.width || 720;
  const height = opts.height || 360;
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = `${width}px`;
  canvas.style.maxWidth = "none";
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const bg = token("--bg-surface", "#11161C");
  const grid = token("--border-strong", "#2E3F4E");
  const muted = token("--text-muted", "#8B9BAD");
  const accent = token("--accent-primary", "#22D3EE");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);
  const margin = { top: 24, right: 24, bottom: 48, left: 60 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const data = (points || []).filter((p) => Number.isFinite(Number(p.x)) && Number.isFinite(Number(p.y)));
  if (data.length === 0) {
    ctx.fillStyle = muted;
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(opts.emptyText || "Sin puntos para representar", width / 2, height / 2);
    return canvas;
  }
  const xScale = niceTicks(Math.min(...data.map((p) => Number(p.x))), Math.max(...data.map((p) => Number(p.x))), 5);
  const yScale = niceTicks(Math.min(...data.map((p) => Number(p.y))), Math.max(...data.map((p) => Number(p.y))), 4);
  const xOf = (x) => margin.left + plotW * (x - xScale.min) / (xScale.max - xScale.min || 1);
  const yOf = (y) => margin.top + plotH * (yScale.max - y) / (yScale.max - yScale.min || 1);
  ctx.strokeStyle = grid;
  ctx.fillStyle = muted;
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "right";
  for (const tick of yScale.ticks) {
    const y = yOf(tick);
    ctx.beginPath();
    ctx.setLineDash([2, 4]);
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
    ctx.fillText(String(tick), margin.left - 8, y + 4);
  }
  ctx.setLineDash([]);
  ctx.textAlign = "center";
  for (const tick of xScale.ticks) {
    const x = xOf(tick);
    ctx.fillText(String(tick), x, height - margin.bottom + 18);
  }
  for (const point of data) {
    const x = xOf(Number(point.x));
    const y = yOf(Number(point.y));
    ctx.fillStyle = point.color || accent;
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
    if (point.label) {
      ctx.fillStyle = muted;
      ctx.textAlign = "left";
      ctx.fillText(String(point.label).slice(0, 18), x + 6, y - 4);
    }
  }
  if (opts.xLabel) {
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(opts.xLabel, width / 2, height - 8);
  }
  return canvas;
}
