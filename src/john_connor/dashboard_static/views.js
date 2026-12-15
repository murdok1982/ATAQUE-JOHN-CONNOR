/* All twelve dashboard views. Every value comes from the local API; nothing is simulated. */
import { api } from "./api.js";
import { navigate } from "./router.js";
import { barSeries, scatterCanvas } from "./charts.js";
import { h, mount, clear, formatTime, formatNumber, shortHash, field, input, select, textarea } from "./components/dom.js";
import { decisionChip, icon, ICONS, severityTone, statusBadge, statusTone } from "./components/badge.js";
import { emptyState, errorBanner, skeletonCards, skeletonTable, statTile, toast } from "./components/state.js";
import { dataTable } from "./components/table.js";
import { jsonViewer } from "./components/json-viewer.js";

function setTitle(title, context) {
  const heading = document.getElementById("page-title");
  if (heading) heading.textContent = title;
  document.title = `${title} · ATAQUE JOHN CONNOR`;
  const subtitle = document.getElementById("page-context");
  if (subtitle && context) subtitle.textContent = context;
}

function pageHead(title, description) {
  return h("div", { class: "page-head" },
    h("h2", { text: title }),
    h("p", { text: description }),
  );
}

async function runView({ root, title, description, context, loading, load, render, isCurrent }) {
  setTitle(title, context);
  const head = pageHead(title, description);
  const body = h("div", { class: "stack" });
  mount(root, head, body);

  async function execute() {
    mount(body, loading ? loading() : skeletonTable());
    try {
      const data = await load();
      if (isCurrent && !isCurrent()) return;
      mount(body, render(data));
    } catch (error) {
      if (isCurrent && !isCurrent()) return;
      mount(body, errorBanner(error, () => { void execute(); }));
    }
  }
  await execute();
  return body;
}

function errorInline(error) {
  return errorBanner(error);
}

function parseJsonField(value, label) {
  try {
    return JSON.parse(value || "{}");
  } catch {
    throw new Error(`${label}: JSON inválido`);
  }
}

function safeSvg(raw, title) {
  try {
    const parsed = new DOMParser().parseFromString(String(raw), "image/svg+xml");
    const root = parsed.documentElement;
    if (!root || root.nodeName.toLowerCase() !== "svg") return null;
    if (parsed.querySelector("parsererror")) return null;
    if (root.querySelector("script, foreignObject, iframe, object, embed")) return null;
    for (const node of [root, ...root.querySelectorAll("*")]) {
      for (const attr of Array.from(node.attributes)) {
        const name = attr.name.toLowerCase();
        const value = String(attr.value || "").trim().toLowerCase();
        if (name.startsWith("on")) return null;
        if ((name === "href" || name === "xlink:href") && !value.startsWith("#")) return null;
      }
    }
    const imported = document.importNode(root, true);
    imported.setAttribute("role", "img");
    imported.setAttribute("aria-label", title || "figura");
    imported.classList.add("chart-svg");
    return imported;
  } catch {
    return null;
  }
}

function newSvg() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "chart-svg");
  return svg;
}

function refreshButton(onClick, label = "Recargar") {
  return h("button", { class: "btn btn-sm", type: "button", onClick }, icon(ICONS.refresh, 12), label);
}

/* ---------------------------------------------------------------- 1. Overview */
async function overview({ root, isCurrent }) {
  await runView({
    root, title: "Overview", description: "Estado real del laboratorio local: salud del almacén, sujetos registrados, eventos de seguridad y actividad reciente.", isCurrent,
    loading: () => skeletonCards(4),
    load: async () => {
      const [health, system, models, events] = await Promise.all([
        api.get("/health"),
        api.get("/system"),
        api.get("/models?limit=5"),
        api.get("/defense/events?limit=5"),
      ]);
      return { health, system, models, events };
    },
    render: ({ health, system, models, events }) => {
      const tiles = h("div", { class: "grid grid-4" },
        statTile("Estado", String(health.status).toUpperCase(), `DB ${health.database} · schema v${health.migration.current}`),
        statTile("Modelos", String(system.models_registered), `perfil ${system.profile}`),
        statTile("Eventos", String(events.meta.total), "append-only, hash-chained"),
        statTile("Runtime", system.offline_mode ? "OFFLINE" : "ONLINE", `Python ${system.python_version}`),
      );
      const modelSection = h("section", { class: "card" },
        h("div", { class: "card-header" },
          h("div", {}, h("div", { class: "card-title", text: "Modelos recientes" }), h("div", { class: "card-subtitle", text: "Metadatos del registro local; los pesos no salen del disco" })),
          h("button", { class: "btn btn-sm", type: "button", onClick: () => navigate("/models"), text: "Ver registro" }),
        ),
        models.data.length === 0
          ? emptyState({ title: "Todavía no hay modelos", message: "Registra un checkpoint safetensors local para poder inspeccionarlo y capturar representaciones.", actionLabel: "Registrar modelo", onAction: () => navigate("/inspector"), iconName: "database" })
          : dataTable({
              caption: "Modelos recientes",
              columns: [
                { label: "Nombre", key: "name" },
                { label: "Arquitectura", render: (row) => `${row.family} · ${row.hidden_size}d` },
                { label: "Params", key: "param_count" },
                { label: "Provenance", render: (row) => statusBadge(row.provenance_status, statusTone(row.provenance_status)) },
              ],
              rows: models.data,
            }),
      );
      const eventSection = h("section", { class: "card" },
        h("div", { class: "card-header" },
          h("div", {}, h("div", { class: "card-title", text: "Eventos de seguridad recientes" }), h("div", { class: "card-subtitle", text: "Cada fila está encadenada por SHA-256" })),
          h("button", { class: "btn btn-sm", type: "button", onClick: () => navigate("/defense"), text: "Abrir NSI Defense" }),
        ),
        events.data.length === 0
          ? emptyState({ title: "Sin eventos registrados", message: "No hay rechazos ni transiciones de confianza todavía. El centro defensivo explicará cada alerta cuando ocurra.", actionLabel: "Abrir NSI Defense", onAction: () => navigate("/defense"), iconName: "shield" })
          : h("div", { class: "timeline" }, events.data.map((event) => h("div", { class: "timeline-item" },
              h("div", {},
                h("div", { class: "row" }, statusBadge(event.severity, severityTone(event.severity)), h("strong", { text: event.category })),
                h("div", { class: "small muted mono break", text: `${formatTime(event.occurred_at)} · ${event.request_id}` }),
              ),
            ))),
      );
      return h("div", { class: "stack" }, tiles, h("div", { class: "grid grid-2" }, modelSection, eventSection),
        h("div", { class: "footnote", text: "La similitud geométrica no es equivalencia semántica; la autenticidad criptográfica no concede autorización." }));
    },
  });
}

/* ---------------------------------------------------------------- 2. Model Registry */
async function modelsView({ root, isCurrent }) {
  await runView({
    root, title: "Model Registry", description: "Checkpoints locales registrados con fingerprint SHA-256 y provenance derivada (no declarada).", isCurrent,
    load: () => api.get("/models?limit=200"),
    render: (data) => h("section", { class: "card" },
      h("div", { class: "card-header" },
        h("div", {}, h("div", { class: "card-title", text: `${data.meta.total} modelo(s) registrados` }), h("div", { class: "card-subtitle", text: "Ordenados del más reciente al más antiguo" })),
        h("button", { class: "btn btn-primary btn-sm", type: "button", onClick: () => navigate("/inspector"), text: "Inspeccionar / registrar" }),
      ),
      dataTable({
        caption: "Modelos registrados",
        columns: [
          { label: "Nombre", key: "name" },
          { label: "Arquitectura", render: (row) => `${row.family}` },
          { label: "Hidden", key: "hidden_size" },
          { label: "Capas", key: "num_layers" },
          { label: "Parámetros", render: (row) => Number(row.param_count).toLocaleString("es-ES") },
          { label: "Provenance", render: (row) => statusBadge(row.provenance_status, statusTone(row.provenance_status)) },
          { label: "Peso SHA-256", render: (row) => h("span", { class: "mono", title: row.weights_digest, text: shortHash(row.weights_digest) }) },
          { label: "Acción", render: (row) => h("button", { class: "btn btn-sm", type: "button", onClick: () => navigate("/inspector", { model_id: row.id }), text: "Abrir" }) },
        ],
        rows: data.data,
        empty: emptyState({ title: "Registro vacío", message: "Aún no hay checkpoints registrados. El registro lee safetensors en modo read-only y calcula su identidad.", actionLabel: "Registrar checkpoint", onAction: () => navigate("/inspector"), iconName: "database" }),
      }),
    ),
  });
}

/* ---------------------------------------------------------------- 3. Model Inspector */
async function inspectorView({ root, query, isCurrent }) {
  await runView({
    root, title: "Model Inspector", description: "Registra un checkpoint local y examina su fingerprint medido, arquitectura declarada y límites aplicados.", isCurrent,
    load: async () => {
      const [models, config] = await Promise.all([api.get("/models?limit=200"), api.get("/config")]);
      let fingerprint = null;
      const selected = query.model_id || (models.data[0] && models.data[0].id);
      if (selected) {
        try { fingerprint = await api.get(`/models/${selected}/fingerprint`); } catch { fingerprint = null; }
      }
      return { models, config, fingerprint, selected };
    },
    render: (state) => {
      const status = h("div", { class: "stack" });
      const pathInput = input({ placeholder: "/ruta/dentro/de/JC_MODEL_ROOT/checkpoint", autocomplete: "off" });
      const nameInput = input({ placeholder: "slug-opcional", autocomplete: "off" });
      const notesInput = input({ placeholder: "nota opcional", autocomplete: "off" });
      const submit = h("button", { class: "btn btn-primary", type: "submit", text: "Registrar checkpoint" });
      const form = h("form", { class: "stack" },
        h("div", { class: "form-grid" }, field("Ruta local (relativa al model root o absoluta permitida)", pathInput), field("Nombre", nameInput), field("Notas", notesInput)),
        h("div", { class: "form-actions" }, submit, h("span", { class: "small muted", text: "Requiere capacidad operator. El servidor valida contención, dtype, shapes y safetensors antes de escribir." })),
      );
      const onIngest = async (event) => {
        event.preventDefault();
        submit.disabled = true;
        submit.setAttribute("aria-busy", "true");
        clear(status);
        try {
          const body = { path: pathInput.value.trim() };
          if (nameInput.value.trim()) body.name = nameInput.value.trim();
          if (notesInput.value.trim()) body.notes = notesInput.value.trim();
          const record = await api.post("/models/ingest", body);
          toast(`Modelo ${record.name} registrado`, "success");
          navigate("/inspector", { model_id: record.id });
        } catch (error) {
          mount(status, errorBanner(error));
        } finally {
          submit.disabled = false;
          submit.removeAttribute("aria-busy");
        }
      };
      form.addEventListener("submit", onIngest);

      const selector = select(state.models.data.map((m) => ({ value: m.id, label: `${m.name} · ${m.hidden_size}d` })), {});
      if (state.selected) selector.value = state.selected;
      selector.addEventListener("change", () => navigate("/inspector", { model_id: selector.value }));
      const fpPanel = state.fingerprint
        ? h("div", { class: "stack" },
            h("div", { class: "grid grid-2" },
              statTile("Parámetros", Number(state.fingerprint.param_count).toLocaleString("es-ES"), "medidos en safetensors"),
              statTile("Tensores", String(state.fingerprint.tensor_count), `${state.fingerprint.file_size_bytes} bytes`),
            ),
            jsonViewer(state.fingerprint, "Fingerprint verificado"),
          )
        : emptyState({ title: "Selecciona un modelo", message: "Elige un checkpoint registrado para ver su fingerprint o registra uno nuevo arriba.", actionLabel: "Ver registro", onAction: () => navigate("/models"), iconName: "eye" });

      return h("div", { class: "stack" },
        h("section", { class: "card" }, h("div", { class: "card-title", text: "Registrar checkpoint local" }), form, status),
        h("section", { class: "card" },
          h("div", { class: "card-header" }, h("div", { class: "card-title", text: "Inspección de fingerprint" }), h("div", { class: "row" }, h("span", { class: "small muted", text: "Modelo" }), selector)),
          fpPanel,
        ),
        jsonViewer({ limits: state.config.limits, profile: state.config.settings.profile, offline_mode: state.config.settings.offline_mode }, "Límites aplicados"),
      );
    },
  });
}

/* ---------------------------------------------------------------- 4. Neural Representation Observatory */
async function observatoryView({ root, isCurrent }) {
  await runView({
    root, title: "Neural Representation Observatory", description: "Captura hidden states reales mediante hooks reversibles y valida forma, dtype, finitud y estadísticas antes de persistir el artefacto.", isCurrent,
    load: () => api.get("/models?limit=200"),
    render: (models) => {
      if (models.data.length === 0) {
        return emptyState({ title: "No hay modelos para instrumentar", message: "El observatorio necesita un checkpoint registrado. Registra uno primero; no se usan modelos simulados.", actionLabel: "Ir a Model Inspector", onAction: () => navigate("/inspector"), iconName: "database" });
      }
      const modelSelect = select(models.data.map((m) => ({ value: m.id, label: `${m.name} · ${m.num_layers + 1} estados` })), {});
      const textInput = textarea({ placeholder: "Texto de sonda (se tokeniza con JCByteTokenizer; máximo 512 bytes)", rows: 3 });
      const layerInput = input({ type: "number", min: "0", max: "64", value: "2" });
      const strategySelect = select([
        { value: "mean", label: "mean (pooling)" }, { value: "last", label: "last" }, { value: "all", label: "all (secuencia)" }, { value: "slice", label: "slice" },
      ], {});
      const startInput = input({ type: "number", min: "0", placeholder: "start (slice)" });
      const endInput = input({ type: "number", min: "0", placeholder: "end (slice)" });
      const submit = h("button", { class: "btn btn-primary", type: "submit", text: "Capturar representación" });
      const feedback = h("div", { class: "stack" });
      const placeholder = emptyState({ title: "Sin captura en esta sesión", message: "Completa la sonda y captura una representación para ver sus estadísticas y su preview verificado por digest.", actionLabel: "Enfocar formulario", onAction: () => textInput.focus(), iconName: "pulse" });
      mount(feedback, placeholder);
      const form = h("form", { class: "stack" },
        h("div", { class: "form-grid" }, field("Modelo", modelSelect), field("Capa (0 = embedding)", layerInput), field("Estrategia de posición", strategySelect), field("Slice start", startInput), field("Slice end", endInput)),
        field("Texto de sonda", textInput, "JCByteTokenizer v1: identidad sobre bytes 0..255; no es un tokenizer semántico."),
        h("div", { class: "form-actions" }, submit, h("span", { class: "small muted", text: "Requiere capacidad researcher. Una secuencia vacía o no finita se rechaza." })),
      );
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        submit.disabled = true;
        submit.setAttribute("aria-busy", "true");
        try {
          const body = { model_id: modelSelect.value, text: textInput.value, layer: Number(layerInput.value), strategy: strategySelect.value };
          if (strategySelect.value === "slice") { body.start = Number(startInput.value); body.end = Number(endInput.value); }
          const record = await api.post("/latent/capture", body);
          const preview = await api.get(`/latent/${record.id}`);
          toast(`Representación ${shortHash(record.id)} capturada`, "success");
          mount(feedback, h("section", { class: "card card-elevated" },
            h("div", { class: "card-header" }, h("div", { class: "card-title", text: "Última captura" }), statusBadge(`capa ${record.layer_index}`, "accent")),
            h("div", { class: "grid grid-4" },
              statTile("Media", formatNumber(preview.representation.stats.mean), `n=${record.shape.reduce((a, b) => a * b, 1)}`),
              statTile("Desviación", formatNumber(preview.representation.stats.std), "std poblacional"),
              statTile("Norma L2", formatNumber(preview.representation.stats.norm), `dtype ${record.dtype}`),
              statTile("Finite", `${(preview.representation.stats.finite_fraction * 100).toFixed(1)} %`, "sin NaN/Inf"),
            ),
            (() => {
              const points = preview.preview.map((value, index) => ({ x: index, y: Number(value) }));
              const canvas = h("canvas", { class: "chart-canvas", "aria-label": "Scatter de valores del preview", width: "720", height: "300" });
              scatterCanvas(canvas, points, { width: 720, height: 300, xLabel: "índice del valor", emptyText: "Sin valores de preview" });
              return h("div", { class: "chart-canvas-wrap" }, canvas);
            })(),
            jsonViewer(preview, "Registro y preview verificado"),
          ));
        } catch (error) {
          mount(feedback, errorBanner(error));
        } finally {
          submit.disabled = false;
          submit.removeAttribute("aria-busy");
        }
      });
      return h("div", { class: "stack" },
        h("section", { class: "card" }, form),
        feedback,
        h("div", { class: "footnote", text: "Las representaciones son observaciones geométricas; su similitud no demuestra equivalencia semántica." }),
      );
    },
  });
}

/* ---------------------------------------------------------------- 5. Latent Analysis */
async function latentView({ root, isCurrent }) {
  await runView({
    root, title: "Latent Analysis", description: "Compara dos representaciones persistidas con estimadores nativos (CKA lineal/RBF, SVCCA, CCA) y reporta n y limitaciones.", isCurrent,
    load: async () => null,
    render: () => {
      const left = input({ placeholder: "UUID representación izquierda" });
      const right = input({ placeholder: "UUID representación derecha" });
      const method = select([
        { value: "cka_linear", label: "Linear CKA" }, { value: "cka_rbf", label: "RBF CKA" }, { value: "svcca", label: "SVCCA" }, { value: "cca", label: "CCA" },
      ], {});
      const submit = h("button", { class: "btn btn-primary", type: "submit", text: "Calcular similitud" });
      const result = h("div", {});
      mount(result, emptyState({ title: "Sin análisis todavía", message: "Introduce dos representaciones capturadas para medir su similitud geométrica. El resultado no se interpreta como equivalencia semántica.", actionLabel: "Ir al Observatorio", onAction: () => navigate("/observatory"), iconName: "pulse" }));
      const form = h("form", { class: "stack" },
        h("div", { class: "form-grid" }, field("Representación A", left), field("Representación B", right), field("Método", method)),
        h("div", { class: "form-actions" }, submit, h("span", { class: "small muted", text: "Requiere researcher. Muestras distintas o pooled de un solo vector se rechazan." })),
      );
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        submit.disabled = true;
        submit.setAttribute("aria-busy", "true");
        try {
          const report = await api.post("/latent/similarity", { left_id: left.value.trim(), right_id: right.value.trim(), method: method.value });
          mount(result, h("div", { class: "stack" },
            h("div", { class: "grid grid-3" },
              statTile("Similitud", formatNumber(report.value, 6), `${report.method} · n=${report.n}`),
              statTile("n", String(report.n), "instancias comparadas"),
              statTile("Método", report.method, "estimador nativo NumPy/SciPy"),
            ),
            h("div", { class: "card" }, h("div", { class: "card-title", text: "Notas del estimador" }), ...report.notes.map((note) => h("p", { class: "secondary", text: note }))),
            barSeries(newSvg(), [{ label: "similitud", value: report.value }, { label: "resto", value: Math.max(0, 1 - report.value) }], { title: "Similitud frente a 1", description: `${report.method} = ${report.value}` }),
          ));
        } catch (error) {
          mount(result, errorBanner(error));
        } finally { submit.disabled = false; submit.removeAttribute("aria-busy"); }
      });
      return h("div", { class: "stack" }, h("section", { class: "card" }, form), result);
    },
  });
}

/* ---------------------------------------------------------------- 6. Alignment Lab */
async function alignmentView({ root, query, isCurrent }) {
  await runView({
    root, title: "Alignment Lab", description: "Evalúa compatibilidad entre checkpoints y revisa adaptadores declarativos firmados. Compatibilidad dimensional no equivale a correspondencia semántica.", isCurrent,
    load: async () => {
      const [models, adapters] = await Promise.all([api.get("/models?limit=200"), api.get("/adapters?limit=200")]);
      let compatibility = null;
      const src = query.src || (models.data[0] && models.data[0].id) || "";
      const dst = query.dst || (models.data[1] && models.data[1].id) || src;
      if (src && dst) {
        try { compatibility = await api.get(`/compatibility?src=${encodeURIComponent(src)}&dst=${encodeURIComponent(dst)}`); } catch { compatibility = null; }
      }
      return { models, adapters, compatibility, src, dst };
    },
    render: (state) => {
      if (state.models.data.length === 0) {
        return emptyState({ title: "Sin modelos que comparar", message: "Registra al menos dos checkpoints locales para evaluar compatibilidad y adaptadores.", actionLabel: "Registrar modelo", onAction: () => navigate("/inspector"), iconName: "shield" });
      }
      const srcSelect = select(state.models.data.map((m) => ({ value: m.id, label: `${m.name} · ${m.hidden_size}d` })), {});
      const dstSelect = select(state.models.data.map((m) => ({ value: m.id, label: `${m.name} · ${m.hidden_size}d` })), {});
      srcSelect.value = state.src; dstSelect.value = state.dst;
      const form = h("form", { class: "form-grid" },
        field("Modelo origen", srcSelect), field("Modelo destino", dstSelect),
        h("div", { class: "field" }, h("label", { text: "Acción" }), h("button", { class: "btn btn-primary", type: "submit", text: "Evaluar compatibilidad" })),
      );
      form.addEventListener("submit", (event) => { event.preventDefault(); navigate("/alignment", { src: srcSelect.value, dst: dstSelect.value }); });
      const compat = state.compatibility
        ? h("section", { class: "card card-elevated" },
            h("div", { class: "card-header" }, h("div", { class: "card-title", text: "Veredicto de compatibilidad" }), statusBadge(state.compatibility.verdict, state.compatibility.compatible_for_representation ? "success" : "danger")),
            h("div", { class: "grid grid-3" },
              statTile("Representación", state.compatibility.compatible_for_representation ? "Compatible" : "Incompatible", "solo estructura, no significado"),
              statTile("Pesos", state.compatibility.weight_swappable ? "Intercambiables" : "No intercambiables", "identidad SHA-256"),
              statTile("Razones", String(state.compatibility.reasons.length), state.compatibility.reasons.join(", ")),
            ),
            jsonViewer(state.compatibility.dimensions, "Dimensiones comparadas"),
          )
        : emptyState({ title: "Sin veredicto", message: "Elige un par de modelos y evalúa su compatibilidad.", actionLabel: "Evaluar ahora", onAction: () => form.requestSubmit(), iconName: "shield" });
      const adapterTable = dataTable({
        caption: "Adaptadores persistidos",
        columns: [
          { label: "Nombre", key: "name" },
          { label: "Tipo", key: "adapter_type" },
          { label: "Dimensiones", render: (row) => `${row.src_dim} → ${row.dst_dim}` },
          { label: "Params", key: "parameter_count" },
          { label: "R² test", render: (row) => row.r2_score === null ? "—" : formatNumber(row.r2_score, 4) },
          { label: "Delta vs identidad", render: (row) => row.baseline_delta === null ? "—" : formatNumber(row.baseline_delta, 4) },
          { label: "Estado", render: (row) => statusBadge(row.status, statusTone(row.status)) },
        ],
        rows: state.adapters.data,
        empty: emptyState({ title: "Sin adaptadores", message: "Aún no se ha ajustado ningún adaptador declarativo. Solo un adaptador con baseline_delta > 0 puede activarse.", actionLabel: "Recargar", onAction: () => navigate("/alignment", { src: state.src, dst: state.dst }), iconName: "inbox" }),
      });
      return h("div", { class: "stack" }, h("section", { class: "card" }, form), compat,
        h("section", { class: "card" }, h("div", { class: "card-title", text: "Adaptadores" }), adapterTable));
    },
  });
}

/* ---------------------------------------------------------------- 7. JCLP Monitor */
async function protocolView({ root, isCurrent }) {
  await runView({
    root, title: "JCLP Monitor", description: "Mensajes JCLP persistidos: estado de entrega, hashes, nonces y evidencia enlazada. Un mensaje firmado no es necesariamente benigno.", isCurrent,
    load: () => api.get("/protocol/messages?limit=100"),
    render: (data) => {
      const detail = h("div", {});
      const tableCard = h("section", { class: "card" },
        h("div", { class: "card-header" },
          h("div", {}, h("div", { class: "card-title", text: `${data.meta.total} mensaje(s)` }), h("div", { class: "card-subtitle", text: "Estados: QUEUED → IN_FLIGHT → DELIVERED | REJECTED | EXPIRED" })),
          refreshButton(() => navigate("/protocol")),
        ),
        dataTable({
          caption: "Mensajes JCLP",
          columns: [
            { label: "Message ID", render: (row) => h("span", { class: "mono", title: row.message_id, text: shortHash(row.message_id, 10) }) },
            { label: "Emisor → Receptor", render: (row) => `${row.sender_id} → ${row.recipient_id}` },
            { label: "Estado", render: (row) => statusBadge(row.status, statusTone(row.status)) },
            { label: "Payload", render: (row) => h("span", { class: "mono", title: row.payload_hash, text: shortHash(row.payload_hash) }) },
            { label: "Emitido", render: (row) => formatTime(row.issued_at) },
            { label: "Detalle", render: (row) => h("button", { class: "btn btn-sm", type: "button", onClick: async () => {
                try {
                  const record = await api.get(`/protocol/messages/${row.message_id}`);
                  mount(detail, h("section", { class: "card card-elevated" },
                    h("div", { class: "card-header" }, h("div", { class: "card-title", text: `Evidencia de ${shortHash(row.message_id)}` }), statusBadge(row.status, statusTone(row.status))),
                    h("div", { class: "grid grid-3" },
                      statTile("Eventos", String(record.events.length), "filas de security_events"),
                      statTile("Auditoría", String(record.audit.length), "entradas de audit_chain"),
                      statTile("Nonce", shortHash(record.message.nonce, 8), "reservado"),
                    ),
                    jsonViewer(record.events, "Eventos enlazados"),
                  ));
                } catch (error) { mount(detail, errorBanner(error)); }
              }, text: "Ver" }) },
          ],
          rows: data.data,
          empty: emptyState({ title: "Sin mensajes JCLP", message: "No hay sobres firmados persistidos. El transporte local entregará aquí cada mensaje verificado y auditará también los rechazos.", actionLabel: "Recargar", onAction: () => navigate("/protocol"), iconName: "inbox" }),
        }),
      );
      return h("div", { class: "stack" }, tableCard, detail);
    },
  });
}

/* ---------------------------------------------------------------- 8. NSI Defense Center */
async function defenseView({ root, isCurrent }) {
  await runView({
    root, title: "NSI Defense Center", description: "Eventos inmutables, posturas de confianza y políticas declarativas externas. Deny-by-default: el payload nunca concede autoridad.", isCurrent, loading: () => skeletonTable(6, 5),
    load: async () => {
      const [events, trust, policies] = await Promise.all([
        api.get("/defense/events?limit=100"), api.get("/defense/trust"), api.get("/defense/policies"),
      ]);
      return { events, trust, policies };
    },
    render: (state) => {
      const actionFeedback = h("div", {});
      const eventsCard = h("section", { class: "card" },
        h("div", { class: "card-header" }, h("div", { class: "card-title", text: `Eventos (${state.events.meta.total})` }), refreshButton(() => navigate("/defense"))),
        dataTable({
          caption: "Eventos de seguridad",
          columns: [
            { label: "Severidad", render: (row) => statusBadge(row.severity, severityTone(row.severity)) },
            { label: "Categoría", key: "category" },
            { label: "Fuente", key: "source" },
            { label: "Cuándo", render: (row) => formatTime(row.occurred_at) },
            { label: "Entry hash", render: (row) => h("span", { class: "mono", title: row.entry_hash, text: shortHash(row.entry_hash) }) },
          ],
          rows: state.events.data,
          empty: emptyState({ title: "Sin eventos", message: "No hay rechazos ni violaciones registradas. Los eventos aparecen aquí cuando el pipeline o la API rechazan una operación.", actionLabel: "Abrir JCLP Monitor", onAction: () => navigate("/protocol"), iconName: "shield" }),
        }),
      );

      const subjectInput = input({ placeholder: "subject_id (p. ej. sender_model)" });
      const statusSelect = select([{ value: "", label: "sin cambio" }, { value: "trusted", label: "trusted" }, { value: "probation", label: "probation" }, { value: "quarantined", label: "quarantined" }], {});
      const scoreInput = input({ type: "number", min: "0", max: "1", step: "0.05", placeholder: "score 0..1" });
      const trustForm = h("form", { class: "form-grid" },
        field("Sujeto", subjectInput), field("Estado", statusSelect), field("Score", scoreInput),
        h("div", { class: "field" }, h("label", { text: "Decisión (operator)" }), h("button", { class: "btn btn-primary", type: "submit", text: "Aplicar cambio auditado" })),
      );
      trustForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        try {
          const body = {};
          if (statusSelect.value) body.status = statusSelect.value;
          if (scoreInput.value !== "") body.score = Number(scoreInput.value);
          const record = await api.patch(`/defense/trust/${encodeURIComponent(subjectInput.value.trim())}`, body);
          toast(`Trust ${record.subject_id}: ${record.status}`, "success");
          navigate("/defense");
        } catch (error) { mount(actionFeedback, errorBanner(error)); }
      });
      const trustCard = h("section", { class: "card" },
        h("div", { class: "card-title", text: "Trust postures" }),
        trustForm, actionFeedback,
        dataTable({
          caption: "Trust postures",
          columns: [
            { label: "Sujeto", key: "subject_id" }, { label: "Tipo", key: "subject_kind" },
            { label: "Score", render: (row) => formatNumber(row.trust_score, 3) },
            { label: "Estado", render: (row) => statusBadge(row.status, statusTone(row.status)) },
            { label: "Razón", key: "reason" }, { label: "Versión", key: "version" },
          ],
          rows: state.trust.data,
          empty: emptyState({ title: "Sin sujetos evaluados", message: "Aún no hay posturas de confianza. Un sujeto desconocido se trata como probation; solo un operador puede cambiarlo.", actionLabel: "Actualizar", onAction: () => navigate("/defense"), iconName: "shield" }),
        }),
      );

      const nameInput = input({ placeholder: "allow-latent-deliver" });
      const priorityInput = input({ type: "number", value: "10" });
      const effectSelect = select([{ value: "allow", label: "allow" }, { value: "deny", label: "deny" }], {});
      const matchInput = textarea({ rows: 2, textContent: '{"action": "latent.deliver"}' });
      const policyForm = h("form", { class: "stack" },
        h("div", { class: "form-grid" }, field("Nombre", nameInput), field("Prioridad", priorityInput), field("Efecto", effectSelect)),
        field("Match JSON (vocabulario cerrado)", matchInput, "Las reglas allow nunca pueden referenciar anomaly_score; deny solo puede usar gte."),
        h("button", { class: "btn btn-primary", type: "submit", text: "Crear política" }),
      );
      policyForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        try {
          const body = { name: nameInput.value.trim(), priority: Number(priorityInput.value), effect: effectSelect.value, match: parseJsonField(matchInput.value, "match"), conditions: {}, version: 1, enabled: true };
          const created = await api.post("/defense/policies", body);
          toast(`Política ${created.name} creada`, "success");
          navigate("/defense");
        } catch (error) { mount(actionFeedback, errorBanner(error)); }
      });
      const togglePolicy = async (policy) => {
        try {
          await api.patch(`/defense/policies/${policy.id}`, { enabled: !policy.enabled });
          toast(`Política ${policy.enabled ? "deshabilitada" : "habilitada"}`, "success");
          navigate("/defense");
        } catch (error) { mount(actionFeedback, errorBanner(error)); }
      };
      const policiesCard = h("section", { class: "card" },
        h("div", { class: "card-title", text: "Políticas declarativas" }), policyForm,
        dataTable({
          caption: "Políticas",
          columns: [
            { label: "Nombre", key: "name" }, { label: "Prioridad", key: "priority" }, { label: "Efecto", render: (row) => decisionChip(row.effect === "allow" ? "ALLOW" : "DENY") },
            { label: "Match", render: (row) => h("span", { class: "mono", text: JSON.stringify(row.match) }) },
            { label: "Condiciones", render: (row) => h("span", { class: "mono", text: JSON.stringify(row.conditions) }) },
            { label: "Estado", render: (row) => statusBadge(row.enabled ? "ENABLED" : "DISABLED", row.enabled ? "success" : "neutral") },
            { label: "Acción", render: (row) => h("button", { class: "btn btn-sm", type: "button", onClick: () => togglePolicy(row), text: row.enabled ? "Deshabilitar" : "Habilitar" }) },
          ],
          rows: state.policies.data,
          empty: emptyState({ title: "Tabla de políticas vacía", message: "Deny-by-default: sin reglas allow, toda evaluación se deniega con NO_MATCHING_POLICY. Crea una regla explícita para autorizar.", actionLabel: "Enfocar formulario", onAction: () => nameInput.focus(), iconName: "shield" }),
        }),
      );
      return h("div", { class: "stack" }, eventsCard, h("div", { class: "grid grid-2" }, trustCard, policiesCard));
    },
  });
}

/* ---------------------------------------------------------------- 9. Experiment Workbench */
async function experimentsView({ root, query, isCurrent }) {
  await runView({
    root, title: "Experiment Workbench", description: "Definiciones inmutables, ejecuciones reproducibles y manifiestos con SHA-256. Una observación no es automáticamente una conclusión.", isCurrent,
    load: async () => {
      const list = await api.get("/experiments?limit=100");
      let detail = null;
      if (query.id) { try { detail = await api.get(`/experiments/${query.id}`); } catch { detail = null; } }
      return { list, detail };
    },
    render: (state) => {
      const feedback = h("div", {});
      const slugInput = input({ placeholder: "EXP-S1-001" });
      const titleInput = input({ placeholder: "Título de la hipótesis" });
      const stageSelect = select([{ value: "1", label: "Etapa 1 · misma familia" }, { value: "2", label: "Etapa 2 · cross-architecture (bloqueada)" }, { value: "3", label: "Etapa 3 · multimodal (bloqueada)" }], {});
      const hypInput = input({ placeholder: "H1,H2", value: "H1" });
      const toleranceInput = input({ type: "number", step: "any", value: "0.000000001" });
      const designInput = textarea({ rows: 3, textContent: '{"dataset": "SPS-1", "seed": 0}' });
      const createForm = h("form", { class: "stack" },
        h("div", { class: "form-grid" }, field("Slug", slugInput), field("Título", titleInput), field("Etapa", stageSelect), field("Hipótesis (coma)", hypInput), field("Tolerancia", toleranceInput)),
        field("Diseño JSON (pre-registro)", designInput),
        h("button", { class: "btn btn-primary", type: "submit", text: "Registrar definición DRAFT" }),
      );
      createForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        try {
          const body = { slug: slugInput.value.trim(), title: titleInput.value.trim(), stage: Number(stageSelect.value), hypothesis_refs: hypInput.value.split(",").map((s) => s.trim()).filter(Boolean), design: parseJsonField(designInput.value, "design"), tolerance: Number(toleranceInput.value) };
          const created = await api.post("/experiments", body);
          toast(`Experimento ${created.slug} creado`, "success");
          navigate("/experiments", { id: created.id });
        } catch (error) { mount(feedback, errorBanner(error)); }
      });

      const openExperiment = (row) => navigate("/experiments", { id: row.id });
      const listCard = h("section", { class: "card" },
        h("div", { class: "card-title", text: "Definiciones registradas" }),
        dataTable({
          caption: "Experimentos",
          columns: [
            { label: "Slug", key: "slug" }, { label: "Título", key: "title" }, { label: "Etapa", key: "stage" },
            { label: "Hipótesis", render: (row) => row.hypothesis_refs.join(", ") },
            { label: "Estado", render: (row) => statusBadge(row.status, statusTone(row.status)) },
            { label: "Acción", render: (row) => h("button", { class: "btn btn-sm", type: "button", onClick: () => openExperiment(row), text: "Abrir" }) },
          ],
          rows: state.list.data,
          empty: emptyState({ title: "Sin experimentos", message: "Registra una definición DRAFT con hipótesis, diseño, semilla y tolerancia antes de ejecutar cualquier corrida.", actionLabel: "Enfocar formulario", onAction: () => slugInput.focus(), iconName: "inbox" }),
        }),
      );

      const detail = state.detail;
      let detailCard = null;
      if (detail) {
        const exp = detail.experiment;
        const lockBtn = h("button", { class: "btn btn-sm", type: "button", text: exp.status === "DRAFT" ? "Bloquear diseño" : "Diseño bloqueado", disabled: exp.status !== "DRAFT" });
        lockBtn.addEventListener("click", async () => {
          try { await api.post(`/experiments/${exp.id}/lock`, {}); toast("Diseño bloqueado", "success"); navigate("/experiments", { id: exp.id }); }
          catch (error) { mount(feedback, errorBanner(error)); }
        });
        const seedInput = input({ type: "number", min: "0", value: "0", style: { maxWidth: "110px" } });
        const runBtn = h("button", { class: "btn btn-primary btn-sm", type: "button", text: "Ejecutar corrida" });
        runBtn.addEventListener("click", async () => {
          runBtn.disabled = true; runBtn.setAttribute("aria-busy", "true");
          try {
            const run = await api.post(`/experiments/${exp.id}/runs`, { seed: Number(seedInput.value), config: {} });
            toast(`Corrida ${run.status}`, "success");
            navigate("/experiments", { id: exp.id });
          } catch (error) { mount(feedback, errorBanner(error)); }
          finally { runBtn.disabled = false; runBtn.removeAttribute("aria-busy"); }
        });
        detailCard = h("section", { class: "card card-elevated" },
          h("div", { class: "card-header" }, h("div", {}, h("div", { class: "card-title", text: `${exp.slug} · ${exp.title}` }), h("div", { class: "card-subtitle", text: `ID ${exp.id}` })), statusBadge(exp.status, statusTone(exp.status))),
          h("div", { class: "form-actions" }, lockBtn, h("span", { class: "small muted", text: "semilla" }), seedInput, runBtn, h("button", { class: "btn btn-sm", type: "button", onClick: () => navigate("/experiments", { id: exp.id }), text: "Recargar" })),
          jsonViewer(exp.design, "Diseño pre-registrado"),
          dataTable({
            caption: "Corridas del experimento",
            columns: [
              { label: "Run ID", render: (row) => h("span", { class: "mono", text: shortHash(row.id, 10) }) },
              { label: "Semilla", key: "seed" }, { label: "Estado", render: (row) => statusBadge(row.status, statusTone(row.status)) },
              { label: "Manifest SHA-256", render: (row) => h("span", { class: "mono", title: row.manifest_hash, text: shortHash(row.manifest_hash) }) },
              { label: "Terminado", render: (row) => formatTime(row.finished_at) },
              { label: "Reporte", render: (row) => h("button", { class: "btn btn-sm", type: "button", onClick: () => navigate("/reports", { run_id: row.id }), text: "Ver reporte" }) },
            ],
            rows: detail.runs,
            empty: emptyState({ title: "Sin corridas", message: "El diseño está listo para ejecutarse. Cada corrida pre-registra su manifiesto antes de medir.", actionLabel: "Enfocar ejecución", onAction: () => runBtn.focus(), iconName: "inbox" }),
          }),
        );
      }
      return h("div", { class: "stack" }, feedback, detailCard, listCard, h("section", { class: "card" }, h("div", { class: "card-title", text: "Nueva definición" }), createForm, feedback));
    },
  });
}

/* ---------------------------------------------------------------- 10. Forensics */
async function forensicsView({ root, isCurrent }) {
  await runView({
    root, title: "Forensics", description: "Exporta bundles de evidencia autocontenidos con audit_chain, security_events, políticas y confianza; verifica su integridad sin base de datos.", isCurrent,
    load: async () => null,
    render: () => {
      const result = h("div", {});
      const verifyInput = input({ placeholder: "UUID del bundle a verificar" });
      const inspectInput = input({ placeholder: "UUID del bundle a inspeccionar" });
      const exportBtn = h("button", { class: "btn btn-primary", type: "button" }, icon(ICONS.shield, 14), "Exportar bundle de evidencia");
      const status = h("div", {});
      mount(result, emptyState({ title: "Sin bundles en esta sesión", message: "Exporta la cadena de auditoría y los eventos de seguridad a un directorio privado con manifiesto SHA-256; después podrás verificarlo offline.", actionLabel: "Exportar bundle ahora", onAction: () => exportBtn.click(), iconName: "shield" }));
      exportBtn.addEventListener("click", async () => {
        exportBtn.disabled = true; exportBtn.setAttribute("aria-busy", "true");
        try {
          const exported = await api.post("/forensics/export", {});
          toast(`Bundle ${shortHash(exported.bundle_id)} exportado`, "success");
          verifyInput.value = exported.bundle_id; inspectInput.value = exported.bundle_id;
          mount(result, h("section", { class: "card card-elevated" },
            h("div", { class: "card-header" }, h("div", { class: "card-title", text: "Bundle exportado" }), statusBadge("INMUTABLE", "success")),
            h("div", { class: "grid grid-4" },
              statTile("Auditoría", String(exported.audit_count), "entradas exportadas"),
              statTile("Eventos", String(exported.event_count), "cadena completa"),
              statTile("Manifest SHA-256", shortHash(exported.manifest_hash, 10), "checkpoint externo recomendado"),
              statTile("Creado", formatTime(exported.created_at), exported.bundle_id),
            ),
          ));
        } catch (error) { mount(result, errorBanner(error)); }
        finally { exportBtn.disabled = false; exportBtn.removeAttribute("aria-busy"); }
      });
      const verifyBtn = h("button", { class: "btn", type: "button", text: "Verificar offline" });
      verifyBtn.addEventListener("click", async () => {
        try {
          const verified = await api.post("/forensics/verify", { bundle_id: verifyInput.value.trim() });
          mount(status, h("section", { class: "card" },
            h("div", { class: "card-header" }, h("div", { class: "card-title", text: `Verificación ${shortHash(verified.bundle_id)}` }), statusBadge(verified.valid ? "VÁLIDO" : "INVÁLIDO", verified.valid ? "success" : "danger")),
            h("div", { class: "grid grid-3" },
              statTile("Resultado", verified.valid ? "OK" : "FAIL", verified.reason),
              statTile("Primer seq inválido", verified.first_invalid_seq === null ? "—" : String(verified.first_invalid_seq), "si la cadena se rompe"),
              statTile("Registros", `${verified.audit_count} / ${verified.event_count}`, "auditoría / eventos"),
            ),
          ));
        } catch (error) { mount(status, errorBanner(error)); }
      });
      const inspectBtn = h("button", { class: "btn", type: "button", text: "Leer manifiesto" });
      inspectBtn.addEventListener("click", async () => {
        try {
          const meta = await api.get(`/forensics/bundles/${encodeURIComponent(inspectInput.value.trim())}`);
          mount(status, h("section", { class: "card" }, jsonViewer(meta, "Manifiesto del bundle")));
        } catch (error) { mount(status, errorBanner(error)); }
      });
      return h("div", { class: "stack" },
        h("section", { class: "card" },
          h("div", { class: "card-header" }, h("div", {}, h("div", { class: "card-title", text: "Exportación y custodia" }), h("div", { class: "card-subtitle", text: "Limitación: una cadena de hashes prueba consistencia interna, no autenticidad frente a quien reescriba ambos archivos." })), exportBtn),
          h("div", { class: "form-grid" }, field("Verificar bundle por ID", verifyInput), h("div", { class: "field" }, h("label", { text: "Verificación" }), verifyBtn)),
          h("div", { class: "form-grid" }, field("Inspeccionar manifiesto por ID", inspectInput), h("div", { class: "field" }, h("label", { text: "Manifiesto" }), inspectBtn)),
        ),
        result, status,
        h("div", { class: "footnote", text: "Las claves privadas nunca se registran ni se incluyen en un bundle. El verificador offline no toca SQLite." }),
      );
    },
  });
}

/* ---------------------------------------------------------------- 11. Reports */
async function reportsView({ root, query, isCurrent }) {
  await runView({
    root, title: "Reports", description: "Informes materializados de una corrida: narrativa Markdown, métricas con n e IC, figuras SVG y manifiesto reproducible.", isCurrent: false,
    load: async () => {
      if (!query.run_id) return null;
      const report = await api.get(`/reports/${encodeURIComponent(query.run_id)}`);
      let manifest = null;
      try { manifest = await api.get(`/reports/${encodeURIComponent(query.run_id)}/manifest`); } catch { manifest = null; }
      return { report, manifest };
    },
    render: (state) => {
      const runInput = input({ placeholder: "UUID de la corrida", value: query.run_id || "" });
      const loadForm = h("form", { class: "form-grid" },
        field("Run ID", runInput),
        h("div", { class: "field" }, h("label", { text: "Abrir" }), h("button", { class: "btn btn-primary", type: "submit", text: "Cargar reporte" })),
      );
      loadForm.addEventListener("submit", (event) => { event.preventDefault(); navigate("/reports", { run_id: runInput.value.trim() }); });
      if (!state) {
        return h("div", { class: "stack" }, h("section", { class: "card" }, loadForm),
          emptyState({ title: "Sin corrida seleccionada", message: "Abre el informe de una corrida ejecutada desde Experiment Workbench; allí se muestra cada reporte materializado.", actionLabel: "Ir a Experiment Workbench", onAction: () => navigate("/experiments"), iconName: "inbox" }));
      }
      const { report, manifest } = state;
      const figures = report.figures.map((figure) => {
        const svg = safeSvg(figure.svg, figure.name);
        return h("section", { class: "card" }, h("div", { class: "card-title", text: figure.name }), svg || h("p", { class: "muted", text: "Figura SVG no disponible o rechazada por el sanitizador." }));
      });
      return h("div", { class: "stack" },
        h("section", { class: "card" }, loadForm),
        h("section", { class: "card" }, h("div", { class: "card-header" }, h("div", { class: "card-title", text: "Narrativa del informe" }), statusBadge("EXPERIMENTAL", "warning")), h("div", { class: "report-md", text: report.report_md })),
        h("section", { class: "card" }, h("div", { class: "card-title", text: "Métricas" }), jsonViewer(report.metrics, "Métricas materializadas")),
        figures.length ? h("div", { class: "grid grid-2" }, figures) : emptyState({ title: "Sin figuras", message: "El reporte no contiene figuras SVG materializadas.", actionLabel: "Abrir Experiment Workbench", onAction: () => navigate("/experiments"), iconName: "inbox" }),
        manifest ? h("section", { class: "card" }, h("div", { class: "card-title", text: "Manifiesto de reproducibilidad" }), jsonViewer(manifest, "Manifiesto canónico")) : null,
      );
    },
  });
}

/* ---------------------------------------------------------------- 12. System Health */
async function healthView({ root, isCurrent }) {
  await runView({
    root, title: "System Health", description: "Salud del almacén SQLite, migraciones, límites aplicados y configuración redactada del proceso local.", isCurrent,
    loading: () => skeletonCards(4),
    load: async () => {
      const [health, system, config] = await Promise.all([api.get("/health"), api.get("/system"), api.get("/config")]);
      return { health, system, config };
    },
    render: ({ health, system, config }) => {
      const limits = config.limits;
      const limitRows = Object.entries(limits).map(([key, value]) => ({ key, value: Array.isArray(value) ? value.join(", ") : String(value) }));
      return h("div", { class: "stack" },
        h("div", { class: "grid grid-4" },
          statTile("Estado", String(health.status).toUpperCase(), health.database === "healthy" ? "SQLite responde" : "almacén degradado"),
          statTile("Migración", `v${health.migration.current}`, `última v${health.migration.latest} · ${health.migration.up_to_date ? "al día" : "pendiente"}`),
          statTile("Modelos", String(health.models), `${system.os}`),
          statTile("Red", system.offline_mode ? "OFFLINE" : "ONLINE", "sin telemetría ni descargas"),
        ),
        h("section", { class: "card" },
          h("div", { class: "card-title", text: "Límites de recursos aplicados" }),
          dataTable({ caption: "Límites", columns: [{ label: "Límite", key: "key" }, { label: "Valor", key: "value" }], rows: limitRows }),
        ),
        h("section", { class: "card" }, h("div", { class: "card-title", text: "Configuración redactada" }), jsonViewer(config.settings, "Settings")),
      );
    },
  });
}

function notFoundView({ root }) {
  setTitle("Ruta no encontrada", "La ruta solicitada no existe en la consola");
  mount(root, emptyState({ title: "Ruta no encontrada", message: "El hash de navegación no corresponde a ninguna vista de la consola.", actionLabel: "Volver al Overview", onAction: () => navigate("/"), iconName: "alert" }));
}

export const views = {
  "/": overview,
  "/models": modelsView,
  "/inspector": inspectorView,
  "/observatory": observatoryView,
  "/latent": latentView,
  "/alignment": alignmentView,
  "/protocol": protocolView,
  "/defense": defenseView,
  "/experiments": experimentsView,
  "/forensics": forensicsView,
  "/reports": reportsView,
  "/health": healthView,
};

export { notFoundView };
