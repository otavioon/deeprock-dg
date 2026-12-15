// DeepRock monitor: prediction visualizer ("Visualizer" tab).
//
// Shows the test-set predictions written by predict_best_runs.py
// (<run>/evaluate/<name>/predictions/<i>.npz: prob, pred, label), only for runs
// that have them (the server lists them in /api/runs as run.predictions).
//
// Panels live in groups. A group shows one sample at a time for all its panels
// of the same task/dataset (sample, zoom/pan and hover synchronized); panels of
// another dataset keep their own sample. Panel kinds:
//   run      one run: predicted labels, probability of a class, confidence
//            (max prob), entropy or errors against the ground truth
//   gt       ground truth of a dataset (labels of a run's predictions)
//   compare  two runs A/B: both correct, only A, only B, both wrong (+ metrics)
//   multi    N runs: number of runs correct at each pixel; all-wrong / all-correct
// Groups and panels can be created, renamed, copied, reordered (drag or arrows)
// and moved between groups; colormaps and rendering options per panel, or
// applied to a whole group / all panels.
//
// Uses the page's globals (state, el, api, parseRunName, save, applyScreen).
"use strict";

// ======================================================================
// Colormaps
// ======================================================================
const VZ_DISCRETE = {
  tab10: ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
  tab20: ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
          "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"],
  Set1: ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf", "#999999"],
  Set2: ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"],
  Set3: ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f"],
  Dark2: ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"],
  Paired: ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00", "#cab2d6", "#6a3d9a", "#ffff99", "#b15928"],
  Pastel1: ["#fbb4ae", "#b3cde3", "#ccebc5", "#decbe4", "#fed9a6", "#ffffcc", "#e5d8bd", "#fddaec", "#f2f2f2"],
};
const VZ_CONTINUOUS = {
  viridis: ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"],
  magma: ["#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf"],
  inferno: ["#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#f7d13d", "#fcffa4"],
  plasma: ["#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"],
  cividis: ["#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8779", "#a69d75", "#c4b56c", "#e4cf5b", "#fee838"],
  turbo: ["#30123b", "#4662d7", "#36aaf9", "#1ae4b6", "#72fe5e", "#c8ef34", "#faba39", "#f66b19", "#ca2a04", "#7a0403"],
  jet: ["#00007f", "#0000ff", "#007fff", "#00ffff", "#7fff7f", "#ffff00", "#ff7f00", "#ff0000", "#7f0000"],
  gray: ["#000000", "#ffffff"],
  RdYlGn: ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b", "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837"],
  coolwarm: ["#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#edd1c2", "#f7a889", "#e26952", "#b40426"],
  seismic: ["#00004c", "#0000ff", "#ffffff", "#ff0000", "#7f0000"],
  Blues: ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
  Reds: ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
};
const vzHex = h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
const vzLutCache = {};
function vzLut(name, reverse = false) {   // 256 x RGB
  const key = `${name}|${reverse}`;
  if (vzLutCache[key]) return vzLutCache[key];
  let stops = (VZ_CONTINUOUS[name] || VZ_CONTINUOUS.viridis).map(vzHex);
  if (reverse) stops = [...stops].reverse();
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1), j = Math.min(stops.length - 2, Math.floor(t)), f = t - j;
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(stops[j][c] * (1 - f) + stops[j + 1][c] * f);
  }
  return (vzLutCache[key] = lut);
}
// n class colors: a discrete map (cycled) or a continuous one sampled at n levels
function vzClassColors(name, n, reverse = false) {
  n = Math.max(1, n || 1);
  if (VZ_DISCRETE[name]) {
    const pal = VZ_DISCRETE[name].map(vzHex);
    const out = Array.from({ length: n }, (_, i) => pal[i % pal.length]);
    return reverse ? out.reverse() : out;
  }
  const lut = vzLut(name, reverse);
  return Array.from({ length: n }, (_, i) => {
    const k = n === 1 ? 255 : Math.round((i / (n - 1)) * 255);
    return [lut[k * 3], lut[k * 3 + 1], lut[k * 3 + 2]];
  });
}
const vzRgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;

// ======================================================================
// State (groups of panels), kept in this browser
// ======================================================================
const VZ_KEY = "deeprock-viz-v1";
const VZ_STYLE_KEYS = ["discrete", "discreteReverse", "continuous", "continuousReverse", "vmin", "vmax", "smooth",
                       "edges", "edgeColor", "ignoreColor", "opacity", "transpose", "colors", "multiMode", "legend",
                       "seisCmap", "seisReverse", "seisClip", "seisSym", "underlay", "overlayAlpha", "legendPos"];
const vz = { groups: [], seq: 1, target: null, info: {}, cache: new Map(), loading: new Map(), shown: false,
             pick: { q: "", facets: {}, sort: "name" }, sel: { a: "", b: "", n: [] } };

function vzNewPanel(kind, items, extra = {}) {
  return {
    id: vz.seq++, kind, items,            // items: [{run, pred}] (1 for run/gt, 2 for compare, N for multi)
    view: kind === "run" ? "label" : kind, title: "", probClass: 0, follow: true, sample: 0,
    discrete: "tab10", discreteReverse: false, continuous: "viridis", continuousReverse: false,
    vmin: null, vmax: null, smooth: false, edges: false, edgeColor: "#ffffff", ignoreColor: "#202020",
    opacity: 1, transpose: false, legend: true, legendPos: "top-center", multiMode: "count",
    colors: { both: "#4daf4a", onlyA: "#377eb8", onlyB: "#ff7f00", none: "#e41a1c" },
    // seismic (original input, `image` of the .npz): own panel kind, or under any panel
    seisCmap: "gray", seisReverse: false, seisClip: 99, seisSym: "auto", underlay: false, overlayAlpha: 0.5,
    ...extra,
  };
}
function vzNewGroup(name) {
  return { id: vz.seq++, name: name || `Group ${vz.groups.length + 1}`, panels: [], sample: 0, size: 380,
           syncZoom: true, zoom: { s: 1, x: 0, y: 0 }, collapsed: false };
}
function vzLoad() {
  try {
    const saved = JSON.parse(localStorage.getItem(VZ_KEY) || "null");
    if (saved && Array.isArray(saved.groups)) {
      vz.groups = saved.groups; vz.target = saved.target ?? null;
      if (saved.pick) vz.pick = { q: "", facets: {}, sort: "name", ...saved.pick };
      if (saved.sel) vz.sel = { a: "", b: "", n: [], ...saved.sel };
      vz.seq = 1 + Math.max(0, ...vz.groups.flatMap(g => [g.id, ...g.panels.map(p => p.id)]));
      for (const g of vz.groups) for (const p of g.panels) for (const k of Object.keys(vzNewPanel("run", []))) if (!(k in p)) p[k] = vzNewPanel(p.kind, [])[k];
    }
  } catch (e) { /* storage unavailable */ }
}
function vzSave() {
  try { localStorage.setItem(VZ_KEY, vzJSON({ groups: vz.groups, target: vz.target, pick: vz.pick, sel: vz.sel })); } catch (e) { /* ignore */ }
}
// JSON without the runtime fields ("_data", "_render", "_allStats", ...: loaded arrays, caches)
const vzJSON = (obj, space) => JSON.stringify(obj, (k, v) => (k.startsWith("_") ? undefined : v), space);
const vzClone = obj => JSON.parse(vzJSON(obj));

// ---------------------------------------------------------------------- //
// Import / export (JSON files): the whole visualizer or single groups
// ---------------------------------------------------------------------- //
const VZ_FILE_TYPE = "deeprock-visualizer";
function vzDownload(name, obj) {
  const url = URL.createObjectURL(new Blob([vzJSON(obj, 1)], { type: "application/json" }));
  const a = el("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const vzStamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
const vzSlug = t => String(t || "group").replace(/[^\w.-]+/g, "_").slice(0, 60);
function vzExportAll() {
  vzDownload(`visualizer_${vzStamp()}.json`, { type: VZ_FILE_TYPE, version: 1, scope: "all", exported: new Date().toISOString(),
    groups: vz.groups, target: vz.target, pick: vz.pick, sel: vz.sel });
}
function vzExportGroup(g) {
  vzDownload(`visualizer_group_${vzSlug(g.name)}_${vzStamp()}.json`, { type: VZ_FILE_TYPE, version: 1, scope: "groups",
    exported: new Date().toISOString(), groups: [g] });
}
// fresh ids + default values for missing keys (files from older versions)
function vzAdoptGroup(raw) {
  const g = { ...vzNewGroup(raw.name), ...vzClone(raw), id: vz.seq++ };
  g.zoom = g.zoom || { s: 1, x: 0, y: 0 };
  g.panels = (Array.isArray(raw.panels) ? raw.panels : []).filter(p => p && Array.isArray(p.items)).map(p => {
    const d = vzNewPanel(p.kind || "run", []);
    return { ...d, ...vzClone(p), id: vz.seq++, colors: { ...d.colors, ...(p.colors || {}) } };
  });
  return g;
}
// mode: "replace" | "append"; returns a summary text
function vzImport(obj, mode) {
  if (!obj || obj.type !== VZ_FILE_TYPE || !Array.isArray(obj.groups)) throw new Error("not a visualizer file (type deeprock-visualizer)");
  const groups = obj.groups.map(vzAdoptGroup);
  if (mode === "replace") {
    vz.groups = groups;
    if (obj.pick) vz.pick = { q: "", facets: {}, sort: "name", ...obj.pick };
    if (obj.sel) vz.sel = { a: "", b: "", n: [], ...obj.sel };
  } else vz.groups.push(...groups);
  vz.target = groups[0]?.id ?? vz.target;
  const known = new Set(vzRuns().flatMap(r => r.predictions.map(pr => `${r.id}|${pr}`)));
  const items = groups.flatMap(g => g.panels.flatMap(p => p.items.map(vzItemKey)));
  const missing = [...new Set(items.filter(k => !known.has(k)))];
  vzSave(); vzRenderScreen();
  return `${groups.length} group(s), ${groups.reduce((a, g) => a + g.panels.length, 0)} panel(s) imported` +
    (missing.length ? `; ${missing.length} config(s) not found in the watched log folders (add their folder, or the panels show an error):\n${missing.map(k => k.replace("|", "  [") + "]").join("\n")}` : "");
}
// file picker -> import; scope "all" asks replace vs append
function vzImportDialog(defaultMode = "ask") {
  const input = el("input", { type: "file", accept: ".json,application/json", style: "display:none" });
  input.addEventListener("change", async () => {
    const f = input.files[0]; input.remove();
    if (!f) return;
    try {
      const obj = JSON.parse(await f.text());
      let mode = defaultMode;
      if (mode === "ask") mode = obj.scope === "all" && vz.groups.length
        ? (confirm(`Import "${f.name}" (${(obj.groups || []).length} group(s)).\n\nOK: replace the current groups\nCancel: add them after the current groups`) ? "replace" : "append")
        : "append";
      alert(vzImport(obj, mode));
    } catch (e) { alert(`Import failed: ${e.message || e}`); }
  });
  document.body.append(input); input.click();
}
async function vzCopyGroup(g) {
  const text = vzJSON({ type: VZ_FILE_TYPE, version: 1, scope: "groups", groups: [g] });
  try { await navigator.clipboard.writeText(text); alert(`Group "${g.name}" copied as JSON: paste it with "Paste" in the Visualizer toolbar.`); }
  catch (e) { prompt("Copy this JSON:", text); }
}
function vzPasteDialog() {
  const text = prompt("Paste a visualizer / group JSON:");
  if (!text) return;
  try { alert(vzImport(JSON.parse(text), "append")); } catch (e) { alert(`Import failed: ${e.message || e}`); }
}

const vzGroupOf = panel => vz.groups.find(g => g.panels.includes(panel));
function vzTargetGroup() {
  let g = vz.groups.find(x => x.id === vz.target);
  if (!g) { g = vz.groups[0] || null; }
  if (!g) { g = vzNewGroup(); vz.groups.push(g); }
  vz.target = g.id;
  return g;
}

// ======================================================================
// Runs with predictions, dataset keys, labels
// ======================================================================
function vzRuns() { return (state.runs || []).filter(r => r.predictions && r.predictions.length); }
const vzItemKey = it => `${it.run}|${it.pred}`;
function vzParsed(runId) {
  const run = (state.runs || []).find(r => r.id === runId);
  try { return parseRunName(run, runId); } catch (e) { return {}; }
}
// Panels with the same key show the same samples: the test set of "<task>/<dataset>"
// (the "_augmented" variants share the test set of the plain dataset)
function vzDatasetKey(panel) {
  const it = panel.items[0];
  if (!it) return "";
  const p = vzParsed(it.run);
  return `${p.task || "?"}/${String(p.dataset || "?").replace(/_augmented$/, "")}`;
}
function vzRunLabel(runId, short = true) {
  const run = (state.runs || []).find(r => r.id === runId);
  const name = run ? run.name : runId;
  if (!short) return name;
  const p = vzParsed(runId);
  if (!p.model) return name;
  return [p.model, p.head, (p.args || "").replace(/^lr=/, "lr "), p.algo, p.dataset, p.run_no != null ? `#${p.run_no}` : ""]
    .filter(Boolean).join(" · ");
}
function vzPanelTitle(panel) {
  if (panel.title) return panel.title;
  const names = panel.items.map(it => vzRunLabel(it.run));
  if (panel.kind === "gt") return `Ground truth · ${vzDatasetKey(panel)}`;
  if (panel.kind === "seismic") return `Seismic · ${vzDatasetKey(panel)}`;
  if (panel.kind === "compare") return `A: ${names[0] || "?"}  vs  B: ${names[1] || "?"}`;
  if (panel.kind === "multi") return `${panel.items.length} runs: correct count`;
  return names[0] || "?";
}

// ======================================================================
// Server data: /api/pred_info, /api/pred_sample (binary)
// ======================================================================
async function vzEnsureInfo(items) {
  const missing = [...new Set(items.map(vzItemKey))].filter(k => !vz.info[k]);
  if (!missing.length) return;
  for (let i = 0; i < missing.length; i += 40) {
    const q = missing.slice(i, i + 40).map(k => `item=${encodeURIComponent(k)}`).join("&");
    const res = await api(`api/pred_info?${q}`);
    Object.assign(vz.info, res.items || {});
  }
}
function vzF16(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}
const VZ_F16 = (() => { const t = new Float32Array(65536); for (let i = 0; i < 65536; i++) t[i] = vzF16(i); return t; })();
function vzDecode(buf, m) {
  const d = m.dtype.replace(/^[<|=]/, ""), slice = buf.slice(m.offset, m.offset + m.nbytes);
  switch (d) {
    case "u1": return new Uint8Array(slice);
    case "i1": return new Int8Array(slice);
    case "b1": return new Uint8Array(slice);
    case "i2": return new Int16Array(slice);
    case "u2": return new Uint16Array(slice);
    case "i4": return new Int32Array(slice);
    case "u4": return new Uint32Array(slice);
    case "f4": return new Float32Array(slice);
    case "f8": return new Float64Array(slice);
    case "i8": { const a = new BigInt64Array(slice), o = new Int32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = Number(a[i]); return o; }
    case "f2": { const a = new Uint16Array(slice), o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = VZ_F16[a[i]]; return o; }
    default: throw new Error(`unsupported dtype ${m.dtype}`);
  }
}
// {name: {data, shape}} of a sample; cached (LRU)
async function vzSample(item, sample, arrays) {
  const key = `${vzItemKey(item)}|${sample}|${arrays.join(",")}`;
  if (vz.cache.has(key)) { const v = vz.cache.get(key); vz.cache.delete(key); vz.cache.set(key, v); return v; }
  // a cached superset (e.g. with prob) also serves pred,label
  for (const [k, v] of vz.cache) {
    if (k.startsWith(`${vzItemKey(item)}|${sample}|`) && arrays.every(a => a in v)) return v;
  }
  if (vz.loading.has(key)) return vz.loading.get(key);
  const p = (async () => {
    const url = `api/pred_sample?run=${encodeURIComponent(item.run)}&pred=${encodeURIComponent(item.pred)}&sample=${sample}&arrays=${arrays.join(",")}`;
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) { let msg = res.statusText; try { msg = (await res.json()).error || msg; } catch (e) { /* binary */ } throw new Error(msg); }
    const buf = await res.arrayBuffer();
    const hlen = new DataView(buf).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    const base = 4 + hlen, out = {};
    for (const [name, m] of Object.entries(head.arrays)) out[name] = { data: vzDecode(buf.slice(base), m), shape: m.shape };
    vz.cache.set(key, out);
    while (vz.cache.size > 48) vz.cache.delete(vz.cache.keys().next().value);
    return out;
  })();
  vz.loading.set(key, p);
  try { return await p; } finally { vz.loading.delete(key); }
}
// arrays a panel needs
function vzNeeds(panel) {
  let a;
  if (panel.kind === "gt") a = ["label"];
  else if (panel.kind === "seismic") a = ["image", "label"];
  else if (panel.kind === "run" && ["prob", "confidence", "entropy"].includes(panel.view)) a = ["prob", "pred", "label"];
  else a = ["pred", "label"];
  if (panel.underlay && !a.includes("image")) a.push("image");
  return a;
}
const VZ_NO_IMAGE = "No `image` (original input) in these predictions: run predict_best_runs.py --add-images";
// seismic amplitudes -> RGB with a percentile clip (symmetric around 0 for signed data)
function vzSeismicRGB(img, p) {
  const n = img.length, step = Math.max(1, Math.floor(n / 50000)), smp = [];
  let mn = Infinity;
  for (let i = 0; i < n; i += step) { const v = img[i]; if (Number.isFinite(v)) { smp.push(v); if (v < mn) mn = v; } }
  const clip = Math.max(50, Math.min(100, +p.seisClip || 99)) / 100;
  const sym = p.seisSym === "on" || (p.seisSym !== "off" && mn < 0);
  const q = (arr, t) => arr.length ? arr[Math.min(arr.length - 1, Math.max(0, Math.round(t * (arr.length - 1))))] : 0;
  let lo, hi;
  if (sym) { const a = smp.map(Math.abs).sort((x, y) => x - y); hi = q(a, clip) || 1; lo = -hi; }
  else { smp.sort((x, y) => x - y); lo = q(smp, 1 - clip); hi = q(smp, clip); if (hi <= lo) hi = lo + 1; }
  const lut = vzLut(p.seisCmap || "gray", p.seisReverse), rgb = new Uint8ClampedArray(n * 3), span = hi - lo;
  for (let i = 0; i < n; i++) {
    const v = img[i], k = Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round(((v - lo) / span) * 255))) * 3 : 0;
    rgb[i * 3] = lut[k]; rgb[i * 3 + 1] = lut[k + 1]; rgb[i * 3 + 2] = lut[k + 2];
  }
  return { rgb, lut, lo, hi };
}
function vzSampleOf(panel, group) {
  return panel.follow && vzDatasetKey(panel) === vzGroupKey(group) ? group.sample : panel.sample;
}
function vzGroupKey(group) { return group.panels.length ? vzDatasetKey(group.panels[0]) : ""; }
function vzNumSamples(panel) {
  const counts = panel.items.map(it => vz.info[vzItemKey(it)]?.num_samples).filter(n => n != null);
  return counts.length ? Math.min(...counts) : 0;
}
function vzNumClasses(panel) {
  for (const it of panel.items) {
    const inf = vz.info[vzItemKey(it)];
    if (inf?.num_classes) return inf.num_classes;
  }
  return 0;
}

// ======================================================================
// Rendering one panel into RGBA
// ======================================================================
// valid = label >= 0; correct = pred == label (binary: pred in {0,1} vs label)
function vzRender(panel, data) {
  const ref = data[0].label || data[0].pred || data[0].prob || data[0].image;
  const L = data[0].label, H = ref.shape.slice(-2)[0], W = ref.shape.slice(-1)[0];
  const n = H * W, rgba = new Uint8ClampedArray(n * 4), label = L ? L.data : null;
  const ign = vzHex(panel.ignoreColor || "#202020");
  const alpha = Math.round(255 * (panel.opacity ?? 1));
  const stats = {};
  const put = (i, c) => { rgba[i * 4] = c[0]; rgba[i * 4 + 1] = c[1]; rgba[i * 4 + 2] = c[2]; rgba[i * 4 + 3] = alpha; };
  const C = vzNumClasses(panel) || 0;
  let legend = null;
  const img = data[0].image && data[0].image.data.length === n ? data[0].image.data : null;
  if (panel.kind === "seismic") {
    if (!img) throw new Error(data[0].image ? "image and label shapes differ" : VZ_NO_IMAGE);
    const s = vzSeismicRGB(img, panel);
    for (let i = 0; i < n; i++) { rgba[i * 4] = s.rgb[i * 3]; rgba[i * 4 + 1] = s.rgb[i * 3 + 1]; rgba[i * 4 + 2] = s.rgb[i * 3 + 2]; rgba[i * 4 + 3] = 255; }
    legend = { type: "continuous", lut: s.lut, lo: s.lo, hi: s.hi, name: "amplitude" };
  } else if (panel.kind === "gt" || (panel.kind === "run" && panel.view === "label")) {
    const arr = panel.kind === "gt" ? label : data[0].pred.data;
    let maxc = C ? C - 1 : 0;
    if (!C) for (let i = 0; i < n; i++) if (arr[i] > maxc) maxc = arr[i];
    const cols = vzClassColors(panel.discrete, Math.max(2, maxc + 1), panel.discreteReverse);
    for (let i = 0; i < n; i++) { const v = arr[i]; put(i, v < 0 || (label && label[i] < 0) ? ign : cols[v % cols.length]); }
    legend = { type: "discrete", colors: cols, labels: cols.map((_, i) => String(i)) };
    if (panel.kind === "run" && label) Object.assign(stats, vzSegStats(arr, label, Math.max(2, maxc + 1)));
  } else if (panel.kind === "run" && panel.view === "error") {
    const pred = data[0].pred.data, ok = vzHex(panel.colors.both), bad = vzHex(panel.colors.none);
    for (let i = 0; i < n; i++) put(i, label[i] < 0 ? ign : pred[i] === label[i] ? ok : bad);
    legend = { type: "discrete", colors: [ok, bad, ign], labels: ["correct", "wrong", "ignored"] };
    Object.assign(stats, vzSegStats(pred, label, Math.max(2, C)));
  } else if (panel.kind === "run") {
    if (label && data[0].pred) Object.assign(stats, vzSegStats(data[0].pred.data, label, Math.max(2, C)));
    const prob = data[0].prob.data, Cp = data[0].prob.shape[0];
    const vals = new Float32Array(n);
    if (panel.view === "prob") {
      const c = Math.min(panel.probClass || 0, Cp - 1);
      vals.set(prob.subarray(c * n, (c + 1) * n));
    } else if (panel.view === "confidence") {
      for (let i = 0; i < n; i++) { let m = -Infinity; for (let c = 0; c < Cp; c++) m = Math.max(m, prob[c * n + i]); vals[i] = Cp === 1 ? Math.max(m, 1 - m) : m; }
    } else {   // entropy, normalized to [0, 1]
      const norm = Math.log(Math.max(2, Cp));
      for (let i = 0; i < n; i++) {
        let e = 0;
        if (Cp === 1) { const p = Math.min(1 - 1e-7, Math.max(1e-7, prob[i])); e = -(p * Math.log(p) + (1 - p) * Math.log(1 - p)); }
        else for (let c = 0; c < Cp; c++) { const p = prob[c * n + i]; if (p > 0) e -= p * Math.log(p); }
        vals[i] = e / norm;
      }
    }
    let lo = panel.vmin, hi = panel.vmax;
    if (lo == null || hi == null) {
      let a = Infinity, b = -Infinity;
      for (let i = 0; i < n; i++) { const v = vals[i]; if (v < a) a = v; if (v > b) b = v; }
      if (panel.view !== "prob" && panel.view !== "confidence" && panel.view !== "entropy") { lo = lo ?? a; hi = hi ?? b; }
      else { lo = lo ?? 0; hi = hi ?? 1; }
    }
    const lut = vzLut(panel.continuous, panel.continuousReverse), span = (hi - lo) || 1;
    for (let i = 0; i < n; i++) {
      if (label && label[i] < 0 && panel.maskIgnored) { put(i, ign); continue; }
      const k = Math.max(0, Math.min(255, Math.round(((vals[i] - lo) / span) * 255)));
      put(i, [lut[k * 3], lut[k * 3 + 1], lut[k * 3 + 2]]);
    }
    legend = { type: "continuous", lut, lo, hi };
  } else if (panel.kind === "compare") {
    const a = data[0].pred.data, b = data[1].pred.data;
    const col = { both: vzHex(panel.colors.both), onlyA: vzHex(panel.colors.onlyA), onlyB: vzHex(panel.colors.onlyB), none: vzHex(panel.colors.none) };
    const cnt = { both: 0, onlyA: 0, onlyB: 0, none: 0 };
    for (let i = 0; i < n; i++) {
      if (label[i] < 0) { put(i, ign); continue; }
      const ca = a[i] === label[i], cb = b[i] === label[i];
      const k = ca && cb ? "both" : ca ? "onlyA" : cb ? "onlyB" : "none";
      cnt[k]++; put(i, col[k]);
    }
    stats.compare = cnt;
    stats.runs = data.map(d => vzSegStats(d.pred.data, label, Math.max(2, C)));
    legend = { type: "discrete", colors: [col.both, col.onlyA, col.onlyB, col.none], labels: ["both correct", "only A", "only B", "both wrong"] };
  } else if (panel.kind === "multi") {
    const N = data.length, counts = new Array(N + 1).fill(0);
    const cols = vzClassColors("RdYlGn", N + 1), gray = [150, 150, 150];
    for (let i = 0; i < n; i++) {
      if (label[i] < 0) { put(i, ign); continue; }
      let k = 0;
      for (let j = 0; j < N; j++) if (data[j].pred.data[i] === label[i]) k++;
      counts[k]++;
      const mode = panel.multiMode;
      put(i, mode === "allwrong" ? (k === 0 ? cols[0] : gray) : mode === "allright" ? (k === N ? cols[N] : gray) : cols[k]);
    }
    stats.multi = counts;
    stats.runs = data.map(d => vzSegStats(d.pred.data, label, Math.max(2, C)));
    legend = { type: "discrete", colors: cols, labels: cols.map((_, k) => `${k}/${N}`) };
  }
  if (panel.underlay && panel.kind !== "seismic") {   // colors over the seismic (ignored pixels: seismic only)
    if (!img) stats.underlay = data[0].image ? "seismic: image and label shapes differ" : VZ_NO_IMAGE;
    else {
      const s = vzSeismicRGB(img, panel), a = Math.max(0, Math.min(1, panel.overlayAlpha ?? 0.5));
      for (let i = 0; i < n; i++) {
        const w = label && label[i] < 0 ? 0 : a;
        for (let c = 0; c < 3; c++) rgba[i * 4 + c] = rgba[i * 4 + c] * w + s.rgb[i * 3 + c] * (1 - w);
        rgba[i * 4 + 3] = 255;
      }
    }
  }
  if (panel.edges && label) {   // ground-truth boundaries
    const e = vzHex(panel.edgeColor || "#ffffff");
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x, v = label[i];
      if (v < 0) continue;
      if ((x + 1 < W && label[i + 1] >= 0 && label[i + 1] !== v) || (y + 1 < H && label[i + W] >= 0 && label[i + W] !== v)) { rgba[i * 4] = e[0]; rgba[i * 4 + 1] = e[1]; rgba[i * 4 + 2] = e[2]; rgba[i * 4 + 3] = 255; }
    }
  }
  return { rgba, H, W, legend, stats };
}
// confusion accumulator over many samples: {inter, uni, ok, valid} -> acc / mIoU of the pooled pixels
function vzConfNew(C) { return { inter: new Float64Array(C), uni: new Float64Array(C), ok: 0, valid: 0 }; }
function vzConfAdd(a, pred, label) {
  const C = a.inter.length;
  for (let i = 0; i < label.length; i++) {
    const t = label[i]; if (t < 0) continue;
    const p = pred[i]; a.valid++;
    if (p === t) { a.ok++; if (t < C) a.inter[t]++; }
    if (t < C) a.uni[t]++;
    if (p !== t && p < C) a.uni[p]++;
  }
}
function vzConfStats(a) {
  let s = 0, k = 0;
  for (let c = 0; c < a.inter.length; c++) if (a.uni[c] > 0) { s += a.inter[c] / a.uni[c]; k++; }
  return { acc: a.valid ? a.ok / a.valid : null, miou: k ? s / k : null, valid: a.valid };
}
// pixel accuracy and mean IoU (classes present in label or prediction) of one sample
function vzSegStats(pred, label, C) {
  const inter = new Float64Array(C), uni = new Float64Array(C);
  let ok = 0, valid = 0;
  for (let i = 0; i < label.length; i++) {
    const t = label[i]; if (t < 0) continue;
    const p = pred[i]; valid++;
    if (p === t) { ok++; if (t < C) inter[t]++; }
    if (t < C) uni[t]++;
    if (p !== t && p < C) uni[p]++;
  }
  let s = 0, k = 0;
  for (let c = 0; c < C; c++) if (uni[c] > 0) { s += inter[c] / uni[c]; k++; }
  return { acc: valid ? ok / valid : null, miou: k ? s / k : null, valid };
}

// ======================================================================
// Screen
// ======================================================================
function vzStyles() {
  if (document.getElementById("vz-style")) return;
  const css = `
  #viz { padding: 12px 16px 40px; display: flex; flex-direction: column; gap: 12px; }
  .vz-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: var(--surface); border: 1px solid var(--border);
            border-radius: 10px; padding: 10px 12px; box-shadow: var(--shadow); }
  .vz-bar .grow { flex: 1; min-width: 220px; }
  .vz-bar select[multiple] { min-height: 90px; }
  .vz-note { color: var(--ink-2); font-size: 12px; }
  .vz-group { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; box-shadow: var(--shadow); }
  .vz-group.target { border-color: var(--accent); }
  .vz-ghead { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  .vz-ghead .name { font: inherit; font-weight: 600; border: 1px dashed var(--border); background: transparent; color: var(--ink); padding: 3px 6px;
                    border-radius: 6px; min-width: 90px; max-width: 360px; }
  .vz-ghead .name:hover { border-color: var(--border-strong); }
  .vz-ghead .name:focus { border-style: solid; border-color: var(--accent); outline: none; }
  .vz-ghead .sample-num { width: 84px; flex: none; height: 28px; }
  .vz-ghead input[type=range] { width: 160px; }
  .vz-panels { display: grid; gap: 10px; padding: 10px; align-items: start; }
  .vz-panel { border: 1px solid var(--border); border-radius: 8px; background: var(--surface-2); display: flex; flex-direction: column; min-width: 0; }
  .vz-top { display: flex; flex-direction: column; }   /* header + metrics strip; same height in a group (vzAlign) */
  .vz-panel.drag-over { outline: 2px dashed var(--accent); }
  .vz-phead { display: flex; flex-direction: column; gap: 2px; padding: 4px 6px; border-bottom: 1px solid var(--border); font-size: 12px; }
  .vz-phead .t { font-weight: 600; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
                 overflow-wrap: anywhere; cursor: grab; line-height: 1.3; }
  .vz-tools { display: flex; gap: 2px; align-items: center; flex-wrap: wrap; }
  .vz-tools .kind { font-size: 10px; text-transform: uppercase; letter-spacing: .04em; color: var(--ink-3); margin-right: auto; padding-right: 6px; }
  .vz-tools .btn.icon { padding: 2px 5px; min-height: 0; font-size: 12px; }
  .vz-tools .btn.icon[aria-pressed=true] { color: var(--accent); border-color: var(--accent); }
  .vz-view { position: relative; overflow: hidden; background: repeating-conic-gradient(var(--grid) 0 25%, transparent 0 50%) 0 0 / 14px 14px; cursor: crosshair; }
  .vz-view canvas { position: absolute; left: 0; top: 0; transform-origin: 0 0; }
  .vz-view.pixelated canvas { image-rendering: pixelated; }
  .vz-view .cross { position: absolute; width: 9px; height: 9px; margin: -5px 0 0 -5px; border: 1.5px solid #fff; border-radius: 50%; box-shadow: 0 0 0 1px #000; pointer-events: none; display: none; }
  .vz-view .msg { position: absolute; inset: 0; display: grid; place-items: center; color: var(--ink-2); font-size: 12px; text-align: center; padding: 8px; }
  .vz-foot { padding: 4px 6px; font-size: 11.5px; color: var(--ink-2); display: flex; flex-direction: column; gap: 3px; }
  .vz-foot .vz-readout { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; min-height: 1.3em; color: var(--ink); }
  .vz-legend { display: flex; flex-wrap: wrap; gap: 2px 8px; align-items: center; }
  .vz-legend .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 3px; vertical-align: -1px; border: 1px solid var(--border-strong); }
  .vz-legend canvas { height: 10px; width: 120px; border-radius: 2px; vertical-align: middle; }
  .vz-metrics table { border-collapse: collapse; font-size: 11.5px; }
  .vz-metrics td, .vz-metrics th { padding: 1px 6px 1px 0; text-align: right; }
  .vz-metrics td:first-child, .vz-metrics th:first-child { text-align: left; }
  .vz-pop { position: fixed; z-index: 50; background: var(--surface); border: 1px solid var(--border-strong); border-radius: 10px; box-shadow: var(--shadow);
            padding: 10px 12px; width: 330px; max-height: 80vh; overflow: auto; font-size: 12.5px; display: grid; gap: 7px; }
  .vz-pop .row2 { display: grid; grid-template-columns: 110px 1fr; gap: 6px; align-items: center; }
  .vz-pop .acts { display: flex; flex-wrap: wrap; gap: 6px; border-top: 1px solid var(--border); padding-top: 8px; }
  .vz-pop h4 { margin: 4px 0 0; font-size: 12px; color: var(--ink-2); }
  .vz-badge { display: flex; flex-wrap: wrap; gap: 2px 12px; padding: 3px 6px; font-size: 11.5px;
              font-variant-numeric: tabular-nums; color: var(--ink); background: var(--surface); }
  .vz-badge[hidden] { display: none; }
  .vz-top + .vz-view { border-top: 1px solid var(--border); }
  .vz-save { width: 360px; }
  .vz-save .files { max-height: 140px; overflow: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; white-space: pre; }
  .vz-bm { display: inline-flex; gap: 6px; align-items: baseline; white-space: nowrap; }
  .vz-bm .tag { font-weight: 700; color: var(--accent); }
  .vz-bm .smp { color: var(--ink-2); }
  .vz-metrics h5 { margin: 6px 0 2px; font-size: 11.5px; color: var(--ink-2); font-weight: 600; }
  .vz-pickbtn { text-align: left; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 220px; flex: 1; cursor: pointer; }
  .vz-pickbtn.empty { color: var(--ink-3); }
  .vz-pop .vz-pickbtn { min-width: 0; width: 100%; }
  .vz-pick { position: fixed; z-index: 60; background: var(--surface); border: 1px solid var(--border-strong); border-radius: 10px; box-shadow: var(--shadow);
             padding: 8px; display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; }
  .vz-pick .input { flex: 1; }
  .vz-pick .facets { display: flex; flex-wrap: wrap; gap: 4px; }
  .vz-pick .facets .select { height: 26px; font-size: 12px; max-width: 200px; }
  .vz-pick .facets .select.on { border-color: var(--accent); background: var(--accent-wash); }
  .vz-pick .list { overflow: auto; min-height: 60px; flex: 1; border: 1px solid var(--border); border-radius: 6px; }
  .vz-pick .opt { display: grid; grid-template-columns: 18px 1fr auto 64px; gap: 6px; align-items: center; padding: 3px 8px; cursor: pointer; }
  .vz-pick .opt:hover, .vz-pick .opt.hi { background: var(--accent-wash); }
  .vz-pick .opt.on .lbl { font-weight: 600; }
  .vz-pick .opt .lbl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .vz-pick .opt .tag { color: var(--ink-3); font-size: 11px; }
  .vz-pick .opt .met { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink-2); }
  .vz-pick .pfoot { display: flex; gap: 6px; align-items: center; }
  .vz-pick .pfoot:empty { display: none; }
  .viz-btn { border: 0; background: transparent; cursor: pointer; padding: 0 3px; color: var(--accent); font-size: 13px; line-height: 1; }
  .viz-btn:hover { color: var(--ink); }
  .viz-btn.added { color: var(--good); }
  `;
  document.head.append(el("style", { id: "vz-style" }, css));
}

function vzShow() {
  vz.shown = true;
  vz.sig = vzRuns().map(r => `${r.id}:${r.predictions.join(",")}`).join(";");
  vzStyles();
  vzRenderScreen();
}
// after each /api/runs refresh: re-render only if the runs with predictions changed
function vzRunsChanged() {
  const sig = vzRuns().map(r => `${r.id}:${r.predictions.join(",")}`).join(";");
  if (sig === vz.sig) return;
  vz.sig = sig; vz.info = {};
  if (state.screen === "viz") vzRenderScreen();
}

// ---------------------------------------------------------------------- //
// Config picker: searchable, faceted dropdown (single or multiple choice)
// ---------------------------------------------------------------------- //
const VZ_FACETS = [["dataset", "Dataset"], ["model", "Model"], ["head", "Head"], ["pretrain", "Pretrain"],
                   ["scenario", "Scenario"], ["algo", "Algorithm"], ["args", "Args"], ["run_no", "Run no"], ["pred", "Predictions"],
                   ["root", "Log folder"]];
const vzParseKey = v => { const i = v.lastIndexOf("|"); return { run: v.slice(0, i), pred: v.slice(i + 1) }; };
function vzOptionRows() {
  const rows = [];
  for (const r of vzRuns()) for (const pred of r.predictions) {
    const p = vzParsed(r.id), name = r.name || r.id;
    const root = r.id.endsWith(name) ? r.id.slice(0, r.id.length - name.length).replace(/\/+$/, "") : "";
    rows.push({
      value: `${r.id}|${pred}`, name: r.name || r.id, label: vzRunLabel(r.id),
      f: { dataset: `${p.task || "?"}/${p.dataset || "?"}`, model: p.model || "", head: p.head || "", pretrain: p.pretrain || "",
           scenario: p.scenario || "", algo: p.algo || "", args: p.args || "", run_no: p.run_no != null ? String(p.run_no) : "", pred,
           root: root.split("/").pop() || root },
    });
  }
  // same label in several log folders: show the folder
  const n = {};
  for (const r of rows) n[r.label] = (n[r.label] || 0) + 1;
  for (const r of rows) r.dup = n[r.label] > 1;
  return rows;
}
// main test metric of a run's predictions (whole test set): {name, value}
function vzMainMetric(key) {
  const inf = vz.info[key];
  if (!inf || !inf.metrics) return null;
  const names = Object.keys(inf.metrics);
  if (names.includes("test_miou-macro")) return { name: "test_miou-macro", value: inf.metrics["test_miou-macro"] };
  const k = names.includes(inf.main_metric) ? inf.main_metric : names.find(m => m !== "test_loss");
  return k ? { name: k, value: inf.metrics[k] } : null;
}
// every whitespace-separated token must match (regex, * wildcard, or plain text)
function vzQueryTest(q) {
  const toks = (q || "").trim().split(/\s+/).filter(Boolean).map(t => {
    let re = null;
    try { re = new RegExp(t.replace(/\*/g, ".*").replace(/\?/g, "."), "i"); } catch (e) { re = null; }
    const low = t.toLowerCase();
    return s => (re ? re.test(s) : false) || s.toLowerCase().includes(low);
  });
  return text => toks.every(f => f(text));
}
function vzFilterRows(rows, skipFacet = null) {
  const test = vzQueryTest(vz.pick.q);
  return rows.filter(r => test(`${r.name} ${r.label} ${r.f.pred} ${r.f.root}`) &&
    Object.entries(vz.pick.facets).every(([k, v]) => k === skipFacet || !v || r.f[k] === v));
}
let vzPickOpen = null;
function vzClosePick() {
  if (!vzPickOpen) return;
  vzPickOpen.drop.remove(); document.removeEventListener("pointerdown", vzPickOpen.outside, true);
  const cb = vzPickOpen.onClose; vzPickOpen = null; cb && cb();
}
// {node, value, values}; onChange(value | values)
function vzPicker({ multiple = false, value = "", values = [], placeholder = "Choose a config…", onChange = () => {} }) {
  const st = { value, values: [...values] };
  const btn = el("button", { class: "vz-pickbtn select", type: "button", "aria-haspopup": "listbox" });
  const label = () => {
    const rows = vzOptionRows(), byV = Object.fromEntries(rows.map(r => [r.value, r]));
    const name = v => byV[v] ? `${byV[v].label}${byV[v].dup ? ` (${byV[v].f.root})` : ""}${byV[v].f.pred !== "best_val_loss" ? ` [${byV[v].f.pred}]` : ""}` : v ? `${v} (missing)` : "";
    if (!multiple) { btn.textContent = st.value ? name(st.value) : placeholder; btn.title = st.value || ""; }
    else { btn.textContent = st.values.length ? `${st.values.length} selected: ${st.values.map(name).join(", ")}` : "Choose 2 or more configs…"; btn.title = st.values.join("\n"); }
    btn.classList.toggle("empty", multiple ? !st.values.length : !st.value);
  };
  label();
  btn.addEventListener("click", () => {
    if (vzPickOpen && vzPickOpen.btn === btn) { vzClosePick(); return; }
    vzClosePick(); open();
  });
  function open() {
    const drop = el("div", { class: "vz-pick", role: "dialog" });
    const q = el("input", { class: "input", placeholder: "Search: words / regex / * (all must match)", value: vz.pick.q });
    const sort = el("select", { class: "select", title: "Order" },
      ...[["name", "name"], ["metric-desc", "test metric ↓"], ["metric-asc", "test metric ↑"]].map(([v, t]) => el("option", { value: v, text: t })));
    sort.value = vz.pick.sort;
    const count = el("span", { class: "vz-note" });
    const facets = el("div", { class: "facets" }), list = el("div", { class: "list", role: "listbox" });
    const foot = el("div", { class: "pfoot" });
    let hi = 0, shown = [];
    const fmt = v => v == null ? "" : (+v).toFixed(4);
    const renderFacets = () => {
      const rows = vzOptionRows();
      facets.replaceChildren();
      for (const [k, title] of VZ_FACETS) {
        const all = new Set(rows.map(r => r.f[k]));
        if (all.size < 2 && !vz.pick.facets[k]) continue;
        const counts = {};
        for (const r of vzFilterRows(rows, k)) counts[r.f[k]] = (counts[r.f[k]] || 0) + 1;
        const sel = el("select", { class: "select" + (vz.pick.facets[k] ? " on" : ""), title },
          el("option", { value: "", text: `${title}: all` }),
          ...[...all].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })).map(v => el("option", { value: v, text: `${v || "–"} (${counts[v] || 0})` })));
        sel.value = vz.pick.facets[k] || "";
        sel.addEventListener("change", () => { vz.pick.facets = { ...vz.pick.facets, [k]: sel.value }; vzSave(); renderFacets(); renderList(); });
        facets.append(sel);
      }
      if (Object.values(vz.pick.facets).some(Boolean) || vz.pick.q) {
        const c = el("button", { class: "btn ghost", type: "button", text: "Clear filters" });
        c.addEventListener("click", () => { vz.pick.facets = {}; vz.pick.q = ""; q.value = ""; vzSave(); renderFacets(); renderList(); });
        facets.append(c);
      }
    };
    const choose = v => {
      if (multiple) {
        st.values = st.values.includes(v) ? st.values.filter(x => x !== v) : [...st.values, v];
        label(); renderList(); renderFoot();
      } else { st.value = v; label(); vzClosePick(); onChange(v); }
    };
    const renderList = () => {
      shown = vzFilterRows(vzOptionRows());
      const m = r => vzMainMetric(r.value)?.value ?? null;
      if (vz.pick.sort === "name") shown.sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
      else { const d = vz.pick.sort === "metric-desc" ? -1 : 1; shown.sort((a, b) => (m(a) == null) - (m(b) == null) || d * ((m(a) ?? 0) - (m(b) ?? 0))); }
      hi = Math.max(0, Math.min(hi, shown.length - 1));
      count.textContent = `${shown.length} / ${vzOptionRows().length}`;
      list.replaceChildren(...shown.map((r, i) => {
        const on = multiple ? st.values.includes(r.value) : st.value === r.value;
        const mm = vzMainMetric(r.value);
        const row = el("div", { class: `opt${on ? " on" : ""}${i === hi ? " hi" : ""}`, role: "option", "aria-selected": on ? "true" : "false", title: `${r.name} [${r.f.pred}]` },
          el("span", { class: "mark", text: multiple ? (on ? "☑" : "☐") : (on ? "●" : "○") }),
          el("span", { class: "lbl", text: r.label }),
          el("span", { class: "tag", text: [r.dup ? r.f.root : "", r.f.pred === "best_val_loss" ? "" : r.f.pred].filter(Boolean).join(" · ") }),
          el("span", { class: "met", title: mm ? `${mm.name} (whole test set)` : "test metric: not loaded / unknown", text: mm ? fmt(mm.value) : "" }));
        row.addEventListener("click", () => { hi = i; choose(r.value); });
        return row;
      }));
      if (!shown.length) list.append(el("div", { class: "vz-note", style: "padding:8px", text: "No config matches." }));
      list.querySelector(".hi")?.scrollIntoView({ block: "nearest" });
    };
    const renderFoot = () => {
      foot.replaceChildren();
      if (!multiple) return;
      const b = (t, fn, cls = "btn ghost") => { const x = el("button", { class: cls, type: "button", text: t }); x.addEventListener("click", fn); return x; };
      foot.append(
        b("Select shown", () => { st.values = [...new Set([...st.values, ...shown.map(r => r.value)])]; label(); renderList(); renderFoot(); }),
        b("Unselect shown", () => { const sh = new Set(shown.map(r => r.value)); st.values = st.values.filter(v => !sh.has(v)); label(); renderList(); renderFoot(); }),
        b("Clear", () => { st.values = []; label(); renderList(); renderFoot(); }),
        el("span", { class: "vz-note", style: "flex:1", text: `${st.values.length} selected` }),
        b("Done", () => vzClosePick(), "btn primary"));
    };
    q.addEventListener("input", () => { vz.pick.q = q.value; vzSave(); hi = 0; renderFacets(); renderList(); });
    sort.addEventListener("change", () => { vz.pick.sort = sort.value; vzSave(); renderList(); });
    q.addEventListener("keydown", e => {
      if (e.key === "ArrowDown") { hi = Math.min(shown.length - 1, hi + 1); renderList(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { hi = Math.max(0, hi - 1); renderList(); e.preventDefault(); }
      else if (e.key === "Enter") { if (shown[hi]) choose(shown[hi].value); e.preventDefault(); }
      else if (e.key === "Escape") { vzClosePick(); btn.focus(); e.preventDefault(); }
    });
    drop.append(el("div", { class: "row", style: "gap:6px" }, q, sort, count), facets, list, foot);
    document.body.append(drop);
    const place = () => {
      const r = btn.getBoundingClientRect(), w = Math.min(window.innerWidth - 16, Math.max(520, r.width));
      drop.style.width = `${w}px`;
      drop.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left))}px`;
      const below = window.innerHeight - r.bottom - 12;
      if (below > 260 || below > r.top) { drop.style.top = `${r.bottom + 4}px`; drop.style.maxHeight = `${Math.max(200, below)}px`; drop.style.bottom = ""; }
      else { drop.style.bottom = `${window.innerHeight - r.top + 4}px`; drop.style.top = ""; drop.style.maxHeight = `${r.top - 12}px`; }
    };
    place();
    const outside = e => { if (!drop.contains(e.target) && e.target !== btn) vzClosePick(); };
    vzPickOpen = { btn, drop, outside, onClose: multiple ? () => onChange(st.values) : null };
    setTimeout(() => document.addEventListener("pointerdown", outside, true), 0);
    renderFacets(); renderList(); renderFoot();
    q.focus();
    // test metrics of every config (for the list and the sort)
    vzEnsureInfo(vzOptionRows().map(r => vzParseKey(r.value))).then(() => { if (vzPickOpen && vzPickOpen.drop === drop) renderList(); }).catch(() => {});
  }
  return { node: btn, get value() { return st.value; }, get values() { return st.values; } };
}

function vzToolbar() {
  const kind = el("select", { class: "select", "aria-label": "Panel kind" },
    el("option", { value: "run", text: "Prediction (one run)" }),
    el("option", { value: "gt", text: "Ground truth" }),
    el("option", { value: "seismic", text: "Seismic (input)" }),
    el("option", { value: "compare", text: "Compare A vs B" }),
    el("option", { value: "multi", text: "Multi-compare (N runs)" }));
  kind.value = vz.lastKind || "run";
  const pa = vzPicker({ value: vz.sel.a, onChange: v => { vz.sel.a = v; vzSave(); } });
  const pb = vzPicker({ value: vz.sel.b, onChange: v => { vz.sel.b = v; vzSave(); } });
  const pn = vzPicker({ multiple: true, values: vz.sel.n, onChange: v => { vz.sel.n = v; vzSave(); } });
  const view = el("select", { class: "select", "aria-label": "View" },
    ...[["label", "predicted labels"], ["prob", "probability of a class"], ["confidence", "confidence (max prob)"],
        ["entropy", "entropy"], ["error", "errors vs ground truth"]].map(([v, t]) => el("option", { value: v, text: t })));
  view.value = vz.lastView || "label";
  view.addEventListener("change", () => { vz.lastView = view.value; });
  const under = el("input", { type: "checkbox", checked: !!vz.lastUnderlay });
  under.addEventListener("change", () => { vz.lastUnderlay = under.checked; });
  const underBox = el("label", { class: "vz-note", title: "Draw the panel over the seismic (original input)" }, under, " on seismic");
  const groupSel = el("select", { class: "select", "aria-label": "Group" },
    ...vz.groups.map(g => el("option", { value: g.id, text: g.name })), el("option", { value: "new", text: "+ new group" }));
  groupSel.value = vz.groups.some(g => g.id === vz.target) ? vz.target : (vz.groups[0]?.id ?? "new");
  const aBox = el("span", { class: "row grow" }, el("span", { class: "vz-note", text: "A" }), pa.node);
  const bBox = el("span", { class: "row grow" }, el("span", { class: "vz-note", text: "B" }), pb.node);
  const nBox = el("span", { class: "row grow" }, pn.node);
  const sync = () => {
    const k = kind.value; vz.lastKind = k;
    aBox.hidden = k === "multi"; bBox.hidden = k !== "compare"; nBox.hidden = k !== "multi"; view.hidden = k !== "run";
    aBox.firstChild.textContent = k === "compare" ? "A" : "Config";
    underBox.hidden = k === "seismic";
  };
  kind.addEventListener("change", sync); sync();
  const msg = el("span", { class: "vz-note" });
  const add = el("button", { class: "btn primary", type: "button", text: "Add panel" });
  add.addEventListener("click", () => {
    const k = kind.value;
    let items;
    if (k === "multi") items = pn.values.map(vzParseKey);
    else if (k === "compare") items = [pa.value, pb.value].filter(Boolean).map(vzParseKey);
    else items = pa.value ? [vzParseKey(pa.value)] : [];
    const need = k === "multi" || k === "compare" ? 2 : 1;
    if (items.length < need) { msg.textContent = k === "multi" ? "Choose 2 or more configs." : k === "compare" ? "Choose A and B." : "Choose a config."; return; }
    let g;
    if (groupSel.value === "new") { g = vzNewGroup(); vz.groups.push(g); } else g = vz.groups.find(x => String(x.id) === groupSel.value);
    vz.target = g.id;
    g.panels.push(vzNewPanel(k, items, { ...(k === "run" ? { view: view.value } : {}), underlay: k !== "seismic" && under.checked }));
    msg.textContent = "";
    vzSave(); vzRenderScreen();
  });
  const newGroup = el("button", { class: "btn ghost", type: "button", text: "New group" });
  newGroup.addEventListener("click", () => { const g = vzNewGroup(); vz.groups.push(g); vz.target = g.id; vzSave(); vzRenderScreen(); });
  const clearAll = el("button", { class: "btn ghost", type: "button", text: "Remove all", title: "Remove every group and panel" });
  clearAll.addEventListener("click", () => { if (confirm("Remove every group and panel of the visualizer?")) { vz.groups = []; vz.target = null; vzSave(); vzRenderScreen(); } });
  const ioBtn = (text, title, fn) => { const x = el("button", { class: "btn ghost", type: "button", title, text }); x.addEventListener("click", fn); return x; };
  const io = [
    ioBtn("Export", "Save every group and panel (configs, views, styles) to a JSON file", vzExportAll),
    ioBtn("Import", "Load a visualizer or group JSON file (replace or add)", () => vzImportDialog()),
    ioBtn("Paste", "Add groups from JSON text (e.g. copied with ⎘ on a group)", vzPasteDialog),
  ];
  const n = vzRuns().length;
  return el("div", { class: "vz-bar" },
    el("div", { class: "row", style: "width:100%;gap:8px;flex-wrap:wrap" },
      el("b", { text: "Visualizer" }),
      el("span", { class: "vz-note", text: n ? `${n} run(s) with predictions (predict_best_runs.py). Pickers: search, filter by dataset/model/algorithm…, sort by test metric.` : "No run with predictions: run predict_best_runs.py (evaluate/<name>/predictions/PREDICT_DONE)." }),
      el("span", { class: "spacer", style: "flex:1" }), ...io, newGroup, clearAll),
    el("div", { class: "row", style: "width:100%;gap:8px;flex-wrap:wrap;align-items:center" },
      kind, aBox, bBox, nBox, view, underBox, el("span", { class: "vz-note", text: "to" }), groupSel, add, msg));
}

// inline metrics strip under the panel header: test metric of each run on the whole test set
// (test_miou-macro of its checkpoint, e.g. best_val; recomputed by predict_best_runs.py) and
// pixel accuracy / mIoU of the shown sample
const vzMetricName = n => n === "test_miou-macro" ? "mIoU" : n.replace(/^test_/, "");
function vzCkptName(inf) {
  if (inf?.ckpt) return inf.ckpt;
  const f = String(inf?.checkpoint || "").split("/").pop();
  return f.startsWith("best-val") ? "best_val" : f.startsWith("best-train") ? "best_train" : f.startsWith("last") ? "last" : f || "?";
}
function vzBadge(box, p, st) {
  box.replaceChildren();
  if (p.kind === "gt" || p.kind === "seismic") { box.hidden = true; return; }
  box.hidden = false;
  const pc = v => v == null ? "–" : `${(100 * v).toFixed(2)}%`;
  const one = (it, j, s) => {
    const key = vzItemKey(it), inf = vz.info[key], mm = vzMainMetric(key);
    const tag = p.kind === "compare" ? "AB"[j] : p.kind === "multi" ? String(j + 1) : "";
    const span = el("span", { class: "vz-bm" });
    if (tag) span.append(el("span", { class: "tag", text: tag }));
    if (mm) {
      const all = Object.entries(inf.metrics).map(([k, v]) => `${k} = ${(+v).toFixed(4)}`).join("\n");
      span.append(el("span", { class: "test", title: `Whole test set (${inf.num_samples} samples), checkpoint ${vzCkptName(inf)}:\n${all}` },
        `test ${vzMetricName(mm.name)} `, el("b", { text: (+mm.value).toFixed(4) }), el("span", { class: "vz-note", text: ` (${vzCkptName(inf)})` })));
    } else span.append(el("span", { class: "vz-note", text: "test: –" }));
    if (s && s.acc != null) span.append(el("span", { class: "smp", title: "This sample: pixel accuracy and mean IoU (classes in label or prediction), ignored pixels excluded" },
      `sample mIoU ${pc(s.miou)} · acc ${pc(s.acc)}`));
    return span;
  };
  const runs = st.runs || [st];
  p.items.forEach((it, j) => box.append(one(it, j, runs[j])));
  if (p.kind === "compare") {
    const a = vzMainMetric(vzItemKey(p.items[0])), b = vzMainMetric(vzItemKey(p.items[1]));
    if (a && b && a.name === b.name) { const d = a.value - b.value; box.append(el("span", { class: "vz-bm" }, `A−B ${d >= 0 ? "+" : ""}${d.toFixed(4)}`)); }
  }
}

function vzRenderScreen(keepToolbar = false) {
  const root = document.getElementById("viz");
  if (!root) return;
  vzStyles();
  if (vzPickOpen) { vzPickOpen.onClose = null; vzClosePick(); }
  root.replaceChildren(vzToolbar());
  if (!vz.groups.length) {
    root.append(el("div", { class: "vz-note", style: "padding:6px 2px" },
      "Add panels above, or with the ▣ button next to a run in the Leaderboard (runs with predictions only)."));
    return;
  }
  vz.groups.forEach((g, gi) => root.append(vzGroupNode(g, gi)));
  vzRefreshAll();
}

// ---------------------------------------------------------------------- //
// Group
// ---------------------------------------------------------------------- //
function vzGroupNode(g, gi) {
  const node = el("section", { class: `vz-group${g.id === vz.target ? " target" : ""}`, "data-group": g.id });
  const name = el("input", { class: "name", value: g.name, "aria-label": "Group name", title: "Group name: click to rename (Enter to apply)" });
  const fitName = () => { name.style.width = `${Math.max(8, name.value.length + 2)}ch`; };
  fitName();
  name.addEventListener("input", fitName);
  name.addEventListener("keydown", e => { if (e.key === "Enter") name.blur(); if (e.key === "Escape") { name.value = g.name; name.blur(); } });
  // renamed: refresh the group lists (toolbar, "move to" menus)
  name.addEventListener("change", () => { const v = name.value.trim(); if (v && v !== g.name) { g.name = v; vzSave(); vzRenderScreen(); } else { name.value = g.name; fitName(); } });
  const total = Math.max(0, ...g.panels.filter(p => vzDatasetKey(p) === vzGroupKey(g)).map(vzNumSamples));
  const num = el("input", { class: "input sample-num", type: "number", min: 0, value: g.sample, "aria-label": "Sample" });
  const range = el("input", { type: "range", min: 0, max: Math.max(0, total - 1), value: g.sample, "aria-label": "Sample" });
  const setSample = v => {
    const max = Math.max(0, Math.max(0, ...g.panels.filter(p => vzDatasetKey(p) === vzGroupKey(g)).map(vzNumSamples)) - 1);
    g.sample = Math.max(0, Math.min(max, v | 0)); num.value = g.sample; range.value = g.sample; vzSave(); vzRefreshGroup(g);
  };
  num.addEventListener("change", () => setSample(+num.value));
  range.addEventListener("input", () => setSample(+range.value));
  const btn = (text, title, fn, cls = "btn ghost icon") => { const b = el("button", { class: cls, type: "button", title, "aria-label": title, text }); b.addEventListener("click", fn); return b; };
  const size = el("input", { type: "range", min: 200, max: 1200, step: 20, value: g.size, title: "Panel width", "aria-label": "Panel width" });
  size.addEventListener("input", () => { g.size = +size.value; panels.style.gridTemplateColumns = `repeat(auto-fill, minmax(${g.size}px, 1fr))`; vzSave(); vzRefreshGroup(g, false); });
  const syncZoom = el("input", { type: "checkbox", checked: g.syncZoom });
  syncZoom.addEventListener("change", () => { g.syncZoom = syncZoom.checked; vzSave(); });
  const head = el("div", { class: "vz-ghead" },
    btn(g.collapsed ? "▸" : "▾", g.collapsed ? "Expand" : "Collapse", () => { g.collapsed = !g.collapsed; vzSave(); vzRenderScreen(); }),
    name, btn("✎", "Rename group", () => { name.focus(); name.select(); }),
    el("span", { class: "vz-note", text: `${g.panels.length} panel(s) · ${vzGroupKey(g) || "no dataset"}` }),
    btn("◀", "Previous sample (←)", () => setSample(g.sample - 1)), num,
    el("span", { class: "vz-note", text: `/ ${Math.max(0, total - 1)}` }),
    btn("▶", "Next sample (→)", () => setSample(g.sample + 1)), range,
    btn("⚄", "Random sample", () => setSample(Math.floor(Math.random() * total))),
    el("label", { class: "vz-note", title: "Zoom and pan all panels of the group together" }, syncZoom, " sync zoom"),
    btn("⤢", "Reset zoom", () => { g.zoom = { s: 1, x: 0, y: 0 }; for (const p of g.panels) p.zoom = null; vzSave(); vzRefreshGroup(g, false); }),
    el("label", { class: "vz-note", title: "Panel width" }, "size ", size),
    el("span", { style: "flex:1" }),
    btn("Add here", "New panels go to this group", () => { vz.target = g.id; vzSave(); vzRenderScreen(); }, "btn ghost"),
    btn("Style ▾", "Colormaps / rendering for every panel of the group", e => vzStylePopover(e.currentTarget, g.panels[0], g), "btn ghost"),
    btn("Save figures…", "Save every panel as a PDF (+ metadata .txt) in monitor_images/<group name>/ on the server", e => vzSavePopover(e.currentTarget, g), "btn ghost"),
    btn("↑", "Move group up", () => { if (gi > 0) { vz.groups.splice(gi - 1, 0, vz.groups.splice(gi, 1)[0]); vzSave(); vzRenderScreen(); } }),
    btn("↓", "Move group down", () => { if (gi < vz.groups.length - 1) { vz.groups.splice(gi + 1, 0, vz.groups.splice(gi, 1)[0]); vzSave(); vzRenderScreen(); } }),
    btn("⧉", "Duplicate group", () => {
      const copy = vzClone(g); copy.id = vz.seq++; copy.name = `${g.name} (copy)`;
      for (const p of copy.panels) p.id = vz.seq++;
      vz.groups.splice(gi + 1, 0, copy); vzSave(); vzRenderScreen();
    }),
    btn("⤓", "Export this group to a JSON file", () => vzExportGroup(g)),
    btn("⎘", "Copy this group as JSON (clipboard)", () => vzCopyGroup(g)),
    btn("✕", "Remove group", () => { if (!g.panels.length || confirm(`Remove group "${g.name}" and its ${g.panels.length} panel(s)?`)) { vz.groups.splice(gi, 1); vzSave(); vzRenderScreen(); } }));
  node.append(head);
  if (g.collapsed) return node;
  const panels = el("div", { class: "vz-panels", style: `grid-template-columns: repeat(auto-fill, minmax(${g.size}px, 1fr))` });
  // drop on the group area (end of the list)
  panels.addEventListener("dragover", e => { if (vz.drag) e.preventDefault(); });
  panels.addEventListener("drop", e => { if (!vz.drag || e.target !== panels) return; e.preventDefault(); vzMovePanel(vz.drag, g, g.panels.length); });
  g.panels.forEach((p, pi) => panels.append(vzPanelNode(g, p, pi)));
  if (!g.panels.length) panels.append(el("div", { class: "vz-note", text: "Empty group: add panels with the bar above or drag panels here." }));
  node.append(panels);
  node.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowRight") { setSample(g.sample + 1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { setSample(g.sample - 1); e.preventDefault(); }
  });
  node.tabIndex = -1;
  return node;
}
function vzMovePanel(panel, toGroup, index) {
  const from = vzGroupOf(panel);
  if (!from) return;
  const i = from.panels.indexOf(panel);
  from.panels.splice(i, 1);
  if (from === toGroup && index > i) index--;
  toGroup.panels.splice(Math.max(0, Math.min(index, toGroup.panels.length)), 0, panel);
  vzSave(); vzRenderScreen();
}

// ---------------------------------------------------------------------- //
// Panel
// ---------------------------------------------------------------------- //
function vzPanelNode(g, p, pi) {
  const node = el("div", { class: "vz-panel", "data-panel": p.id });
  const btn = (text, title, fn) => { const b = el("button", { class: "btn ghost icon", type: "button", title, "aria-label": title, text }); b.addEventListener("click", fn); return b; };
  const kindText = ({ run: p.view, gt: "ground truth", seismic: "seismic", compare: "compare", multi: `multi ×${p.items.length}` }[p.kind] || p.kind)
    + (p.underlay && p.kind !== "seismic" ? " + seismic" : "");
  const title = el("span", { class: "t", title: `${p.items.map(it => `${it.run} [${it.pred}]`).join("\n")}\n(drag to move)`, draggable: "true", text: vzPanelTitle(p) });
  title.addEventListener("dragstart", e => { vz.drag = p; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(p.id)); });
  title.addEventListener("dragend", () => { vz.drag = null; });
  node.addEventListener("dragover", e => { if (vz.drag && vz.drag !== p) { e.preventDefault(); node.classList.add("drag-over"); } });
  node.addEventListener("dragleave", () => node.classList.remove("drag-over"));
  node.addEventListener("drop", e => { if (!vz.drag || vz.drag === p) return; e.preventDefault(); e.stopPropagation(); node.classList.remove("drag-over"); vzMovePanel(vz.drag, g, g.panels.indexOf(p)); });
  const moveTo = el("select", { class: "select", title: "Move to group", "aria-label": "Move to group", style: "max-width:22px;padding:0 2px" },
    el("option", { value: "", text: "⇄" }), ...vz.groups.filter(x => x !== g).map(x => el("option", { value: x.id, text: `→ ${x.name}` })), el("option", { value: "new", text: "→ new group" }));
  moveTo.addEventListener("change", () => {
    if (!moveTo.value) return;
    let to = vz.groups.find(x => String(x.id) === moveTo.value);
    if (moveTo.value === "new") { to = vzNewGroup(); vz.groups.push(to); }
    vzMovePanel(p, to, to.panels.length);
  });
  const legendBtn = btn("▤", "Legend on/off (also in saved figures)", () => { p.legend = !p.legend; legendBtn.setAttribute("aria-pressed", String(p.legend)); vzSave(); vzDrawPanel(g, p, false); });
  legendBtn.setAttribute("aria-pressed", String(!!p.legend)); legendBtn.classList.add("lg");
  const head = el("div", { class: "vz-phead" }, title, el("div", { class: "vz-tools" },
    el("span", { class: "kind", text: kindText }),
    btn("⚙", "View, colormap and rendering options", e => vzStylePopover(e.currentTarget, p, null)),
    legendBtn,
    btn("◂", "Move left", () => { if (pi > 0) vzMovePanel(p, g, pi - 1); }),
    btn("▸", "Move right", () => { if (pi < g.panels.length - 1) vzMovePanel(p, g, pi + 2); }),
    moveTo,
    btn("⧉", "Copy panel (same configs, edit its view)", () => { const c = vzClone(p); c.id = vz.seq++; g.panels.splice(pi + 1, 0, c); vzSave(); vzRenderScreen(); }),
    btn("⤓", "Save this panel as a PDF (+ metadata) in monitor_images/<group name>/", e => vzSavePopover(e.currentTarget, g, p)),
    btn("✕", "Remove panel", () => { g.panels.splice(pi, 1); vzSave(); vzRenderScreen(); })));
  const view = el("div", { class: `vz-view${p.smooth ? "" : " pixelated"}`, style: "height:200px" },
    el("canvas"), el("div", { class: "cross" }), el("div", { class: "msg", text: "Loading…" }));
  const foot = el("div", { class: "vz-foot" },
    el("div", { class: "vz-readout", text: " " }), el("div", { class: "vz-legend" }), el("div", { class: "vz-metrics" }),
    el("div", { class: "vz-own" }));
  node.append(el("div", { class: "vz-top" }, head, el("div", { class: "vz-badge", hidden: true })), view, foot);
  vzAttachInteraction(g, p, view);
  return node;
}

// zoom (wheel) / pan (drag) / hover readout, synchronized within the group
function vzZoomOf(g, p) { return g.syncZoom ? g.zoom : (p.zoom || (p.zoom = { s: 1, x: 0, y: 0 })); }
function vzAttachInteraction(g, p, view) {
  let drag = null;
  view.addEventListener("wheel", e => {
    e.preventDefault();
    const z = vzZoomOf(g, p), r = view.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top, f = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    const s = Math.max(1, Math.min(64, z.s * f)), k = s / z.s;
    z.x = mx - (mx - z.x) * k; z.y = my - (my - z.y) * k; z.s = s;
    if (s === 1) { z.x = 0; z.y = 0; }
    vzApplyZoom(g, g.syncZoom ? null : p);
  }, { passive: false });
  view.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, z: { ...vzZoomOf(g, p) } }; view.setPointerCapture(e.pointerId); });
  view.addEventListener("pointermove", e => {
    if (drag && view.hasPointerCapture(e.pointerId)) {
      const z = vzZoomOf(g, p);
      z.x = drag.z.x + e.clientX - drag.x; z.y = drag.z.y + e.clientY - drag.y;
      vzApplyZoom(g, g.syncZoom ? null : p);
    }
    const r = view.getBoundingClientRect(), z = vzZoomOf(g, p), rend = p._render;
    if (!rend) return;
    const fit = view.clientWidth / rend.dw;
    const ix = Math.floor(((e.clientX - r.left - z.x) / z.s) / fit), iy = Math.floor(((e.clientY - r.top - z.y) / z.s) / fit);
    vzHover(g, p, ix, iy);
  });
  const end = e => { if (view.hasPointerCapture(e.pointerId)) view.releasePointerCapture(e.pointerId); drag = null; vzSave(); };
  view.addEventListener("pointerup", end); view.addEventListener("pointercancel", end);
  view.addEventListener("pointerleave", () => vzHover(g, p, -1, -1));
  view.addEventListener("dblclick", () => { const z = vzZoomOf(g, p); z.s = 1; z.x = 0; z.y = 0; vzApplyZoom(g, g.syncZoom ? null : p); vzSave(); });
}
function vzApplyZoom(g, only) {
  for (const p of g.panels) {
    if (only && p !== only) continue;
    if (!g.syncZoom && !only && p.zoom) { /* own zoom */ }
    const node = document.querySelector(`[data-panel="${p.id}"] .vz-view canvas`);
    if (!node || !p._render) continue;
    const z = vzZoomOf(g, p), view = node.parentElement, fit = view.clientWidth / p._render.dw;
    node.style.width = `${p._render.dw * fit}px`; node.style.height = `${p._render.dh * fit}px`;
    node.style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.s})`;
  }
}
// display (x, y) of the hovered image pixel in every panel of the group with the same dataset
function vzHover(g, src, ix, iy) {
  const key = vzDatasetKey(src);
  for (const p of g.panels) {
    const node = document.querySelector(`[data-panel="${p.id}"]`);
    if (!node || !p._render) continue;
    const same = vzDatasetKey(p) === key;
    const cross = node.querySelector(".cross"), out = node.querySelector(".vz-readout");
    const R = p._render;
    const inside = same && ix >= 0 && iy >= 0 && ix < R.dw && iy < R.dh;
    if (!inside) { cross.style.display = "none"; if (p === src || same) out.textContent = " "; continue; }
    const z = vzZoomOf(g, p), fit = node.querySelector(".vz-view").clientWidth / R.dw;
    cross.style.display = p === src ? "none" : "block";
    cross.style.left = `${z.x + (ix + 0.5) * fit * z.s}px`; cross.style.top = `${z.y + (iy + 0.5) * fit * z.s}px`;
    out.textContent = vzReadout(p, ix, iy);
  }
}
function vzReadout(p, dx, dy) {
  const R = p._render, d = R.data;
  const [x, y] = p.transpose ? [dy, dx] : [dx, dy];      // image (row y, col x)
  const i = y * R.W + x, lab = d[0].label ? d[0].label.data[i] : null;
  let gt = lab == null ? "" : lab < 0 ? " gt=ignored" : ` gt=${lab}`;
  if (d[0].image && d[0].image.data.length === R.H * R.W) gt += ` amp=${(+d[0].image.data[i]).toPrecision(4)}`;
  if (p.kind === "gt" || p.kind === "seismic") return `(${y}, ${x})${gt}`;
  if (p.kind === "compare" || p.kind === "multi") {
    const preds = d.map((a, j) => `${p.kind === "compare" ? "AB"[j] : j + 1}=${a.pred.data[i]}`).join(" ");
    return `(${y}, ${x})${gt}  ${preds}`;
  }
  if (d[0].prob) {
    const n = R.H * R.W, C = d[0].prob.shape[0];
    const probs = Array.from({ length: C }, (_, c) => d[0].prob.data[c * n + i]);
    const top = probs.map((v, c) => [v, c]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(([v, c]) => `${c}:${v.toFixed(3)}`).join(" ");
    return `(${y}, ${x})${gt}  p[${top}]`;
  }
  return `(${y}, ${x})${gt}  pred=${d[0].pred.data[i]}`;
}

// ---------------------------------------------------------------------- //
// Loading + drawing
// ---------------------------------------------------------------------- //
let vzRefreshToken = 0;
async function vzRefreshAll() {
  const token = ++vzRefreshToken;
  const items = vz.groups.flatMap(g => g.panels.flatMap(p => p.items));
  try { await vzEnsureInfo(items); } catch (e) { /* shown per panel */ }
  if (token !== vzRefreshToken) return;
  for (const g of vz.groups) if (!g.collapsed) vzRefreshGroup(g);
  // sample counts are known now: update the group headers' ranges
  for (const g of vz.groups) {
    const node = document.querySelector(`[data-group="${g.id}"]`);
    if (!node) continue;
    const total = Math.max(0, ...g.panels.filter(p => vzDatasetKey(p) === vzGroupKey(g)).map(vzNumSamples));
    const range = node.querySelector(".vz-ghead input[type=range]:not([title])");
    if (range) range.max = Math.max(0, total - 1);
    const lbl = [...node.querySelectorAll(".vz-ghead .vz-note")].find(s => s.textContent.startsWith("/ "));
    if (lbl) lbl.textContent = `/ ${Math.max(0, total - 1)}`;
  }
}
function vzRefreshGroup(g, reload = true) {
  for (const p of g.panels) vzDrawPanel(g, p, reload);
}
async function vzDrawPanel(g, p, reload = true) {
  const node = document.querySelector(`[data-panel="${p.id}"]`);
  if (!node) return;
  const view = node.querySelector(".vz-view"), canvas = view.querySelector("canvas"), msg = view.querySelector(".msg");
  const foot = node.querySelector(".vz-foot");
  view.classList.toggle("pixelated", !p.smooth);
  node.querySelector(".lg")?.setAttribute("aria-pressed", String(!!p.legend));
  const sample = vzSampleOf(p, g);
  const own = foot.querySelector(".vz-own");
  own.replaceChildren();
  if (!(p.follow && vzDatasetKey(p) === vzGroupKey(g))) {
    const n = el("input", { class: "input", type: "number", min: 0, value: p.sample, style: "width:70px" });
    n.addEventListener("change", () => { p.sample = Math.max(0, Math.min(vzNumSamples(p) - 1, +n.value | 0)); vzSave(); vzDrawPanel(g, p); });
    own.append(el("span", { class: "vz-note", text: `own sample (${vzDatasetKey(p) === vzGroupKey(g) ? "not synced" : "other dataset"}): ` }), n,
      el("span", { class: "vz-note", text: ` / ${Math.max(0, vzNumSamples(p) - 1)}` }));
  }
  const infoErr = p.items.map(it => vz.info[vzItemKey(it)]?.error).find(Boolean);
  if (infoErr) { msg.textContent = infoErr; msg.hidden = false; return; }
  if (!p.items.length) { msg.textContent = "No config"; return; }
  try {
    let data = p._data;
    if (reload || !data || p._sample !== sample || p._needs !== vzNeeds(p).join()) {
      msg.textContent = "Loading…"; msg.hidden = false;
      const needs = vzNeeds(p);
      // compare / multi: the label of the first run only
      data = await Promise.all(p.items.map((it, j) => vzSample(it, sample, j === 0 ? needs : needs.filter(a => a !== "label" && a !== "image"))));
      if (vzSampleOf(p, g) !== sample) return;   // the sample changed meanwhile
      p._data = data; p._sample = sample; p._needs = needs.join();
    }
    const r = vzRender(p, data);
    // transpose: draw the image with rows and columns swapped
    const dw = p.transpose ? r.H : r.W, dh = p.transpose ? r.W : r.H;
    let img = new ImageData(r.rgba, r.W, r.H);
    canvas.width = dw; canvas.height = dh;
    const ctx = canvas.getContext("2d");
    if (p.transpose) {
      const t = new Uint8ClampedArray(r.rgba.length);
      for (let y = 0; y < r.H; y++) for (let x = 0; x < r.W; x++) { const s = (y * r.W + x) * 4, d = (x * r.H + y) * 4; t[d] = r.rgba[s]; t[d + 1] = r.rgba[s + 1]; t[d + 2] = r.rgba[s + 2]; t[d + 3] = r.rgba[s + 3]; }
      img = new ImageData(t, dw, dh);
    }
    ctx.putImageData(img, 0, 0);
    p._render = { dw, dh, W: r.W, H: r.H, data };
    msg.hidden = true; msg.textContent = "";
    const width = view.clientWidth || g.size;
    view.style.height = `${Math.min(Math.round(window.innerHeight * 0.8), Math.max(60, Math.round(width * dh / dw)))}px`;
    vzApplyZoom(g, p);
    vzLegend(foot.querySelector(".vz-legend"), p, r.legend);
    vzMetrics(foot.querySelector(".vz-metrics"), g, p, r.stats);
    vzBadge(node.querySelector(".vz-badge"), p, r.stats);
  } catch (e) {
    msg.hidden = false; msg.textContent = `Error: ${e.message || e}`;
  }
  vzAlignSoon(g);
}
// every panel's image starts at the same height: header + metrics strip padded to the tallest of the group
function vzAlign(g) {
  const tops = [...document.querySelectorAll(`[data-group="${g.id}"] .vz-panel > .vz-top`)];
  for (const t of tops) t.style.minHeight = "";
  const max = Math.max(0, ...tops.map(t => t.offsetHeight));
  for (const t of tops) t.style.minHeight = `${max}px`;
}
function vzAlignSoon(g) {
  cancelAnimationFrame(g._alignRaf);
  g._alignRaf = requestAnimationFrame(() => vzAlign(g));
}
function vzLegend(box, p, lg) {
  box.replaceChildren();
  if (!p.legend || !lg) return;
  if (lg.type === "discrete") {
    lg.colors.forEach((c, i) => box.append(el("span", {}, el("span", { class: "sw", style: `background:${vzRgb(c)}` }), lg.labels[i])));
  } else {
    const c = el("canvas", { width: 128, height: 1 }), ctx = c.getContext("2d"), im = ctx.createImageData(128, 1);
    for (let i = 0; i < 128; i++) { const k = Math.round(i / 127 * 255); im.data.set([lg.lut[k * 3], lg.lut[k * 3 + 1], lg.lut[k * 3 + 2], 255], i * 4); }
    ctx.putImageData(im, 0, 0);
    const view = lg.name || { prob: `p(class ${p.probClass})`, confidence: "max prob", entropy: "entropy (norm.)" }[p.view] || "";
    const f = v => Math.abs(v) >= 100 ? (+v).toFixed(0) : (+v).toPrecision(3);
    box.append(el("span", { text: `${view} ${f(lg.lo)}` }), c, el("span", { text: f(lg.hi) }));
  }
}
const VZ_LEGEND_POS = [["top-center", "top, center"], ["top-left", "top, left"], ["top-right", "top, right"],
  ["bottom-center", "bottom, center"], ["bottom-left", "bottom, left"], ["bottom-right", "bottom, right"], ["right", "right side"]];
const vzPct = (a, b) => (b ? `${(100 * a / b).toFixed(2)}%` : "–");
function vzMetrics(box, g, p, st) {
  box.replaceChildren();
  if (st.underlay) box.append(el("span", { class: "vz-note", text: st.underlay }));
  if (st.compare || st.multi) {
    const table = el("table");
    const rows = [];
    if (st.compare) {
      const c = st.compare, tot = c.both + c.onlyA + c.onlyB + c.none;
      rows.push(["both correct", c.both], ["only A correct", c.onlyA], ["only B correct", c.onlyB], ["both wrong", c.none],
                ["A correct (acc)", c.both + c.onlyA], ["B correct (acc)", c.both + c.onlyB], ["A ≠ B correctness", c.onlyA + c.onlyB]);
      table.append(el("tr", {}, el("th", { text: "pixels" }), el("th", { text: "sample" }), el("th", { text: "% valid" }), el("th", { text: "all samples" })));
      const all = p._allStats;
      for (const [k, v] of rows) {
        const allV = all ? all.map[k] : null;
        table.append(el("tr", {}, el("td", { text: k }), el("td", { text: String(v) }), el("td", { text: vzPct(v, tot) }),
          el("td", { text: all ? vzPct(allV, all.total) : "" })));
      }
    } else {
      const m = st.multi, N = m.length - 1, tot = m.reduce((a, b) => a + b, 0);
      table.append(el("tr", {}, el("th", { text: "runs correct" }), el("th", { text: "sample" }), el("th", { text: "% valid" }), el("th", { text: "all samples" })));
      const all = p._allStats;
      m.forEach((v, k) => table.append(el("tr", {},
        el("td", { text: k === 0 ? `0 (all wrong)` : k === N ? `${N} (all correct)` : `${k}` }), el("td", { text: String(v) }), el("td", { text: vzPct(v, tot) }),
        el("td", { text: all ? vzPct(all.counts[k], all.total) : "" }))));
    }
    // accuracy / mIoU of each run: this sample, all samples (pooled pixels), whole test set (checkpoint's test metric)
    if (st.runs) {
      const rt = el("table");
      rt.append(el("tr", {}, el("th", { text: "run" }), el("th", { text: "acc sample" }), el("th", { text: "mIoU sample" }),
        el("th", { text: "acc all" }), el("th", { text: "mIoU all" }), el("th", { text: "test mIoU", title: "test_miou-macro of the checkpoint (whole test set)" })));
      st.runs.forEach((r, j) => {
        const all = p._allStats?.runs?.[j], mm = vzMainMetric(vzItemKey(p.items[j]));
        rt.append(el("tr", { title: vzRunLabel(p.items[j].run) },
          el("td", { text: p.kind === "compare" ? "AB"[j] : String(j + 1) }),
          el("td", { text: vzPct(r.acc, 1) }), el("td", { text: vzPct(r.miou, 1) }),
          el("td", { text: all ? vzPct(all.acc, 1) : "" }), el("td", { text: all ? vzPct(all.miou, 1) : "" }),
          el("td", { text: mm ? (+mm.value).toFixed(4) : "–", title: mm ? mm.name : "" })));
      });
      box.append(el("h5", { text: "pixel categories" }), table, el("h5", { text: "accuracy / mIoU per run" }), rt);
    } else box.append(table);
    const run = el("button", { class: "btn ghost", type: "button", text: p._allStats ? "Recompute over all samples" : "Compute over all samples" });
    const prog = el("span", { class: "vz-note" });
    run.addEventListener("click", () => vzAllSamples(g, p, run, prog));
    box.append(el("div", { class: "row", style: "gap:6px" }, run, prog));
    if (p._allStats) box.append(el("span", { class: "vz-note", text: `all samples: ${p._allStats.samples} samples, ${p._allStats.total.toLocaleString()} valid pixels (acc / mIoU all: pixels pooled over the samples)` }));
  }
}
// dataset-level comparison: every sample's predictions (+ label of the first run)
async function vzAllSamples(g, p, button, prog) {
  if (p._busy) { p._cancel = true; return; }
  p._busy = true; p._cancel = false; button.textContent = "Cancel";
  const N = vzNumSamples(p);
  const acc = p.kind === "compare" ? { both: 0, onlyA: 0, onlyB: 0, none: 0 } : new Array(p.items.length + 1).fill(0);
  let total = 0, done = 0;
  const C = Math.max(2, vzNumClasses(p) || 0);
  const confs = p.items.map(() => vzConfNew(C));
  try {
    for (let s = 0; s < N && !p._cancel; s++) {
      const data = await Promise.all(p.items.map((it, j) => vzSample(it, s, j === 0 ? ["pred", "label"] : ["pred"])));
      const label = data[0].label.data;
      data.forEach((d, j) => vzConfAdd(confs[j], d.pred.data, label));
      for (let i = 0; i < label.length; i++) {
        const t = label[i]; if (t < 0) continue;
        total++;
        if (p.kind === "compare") {
          const a = data[0].pred.data[i] === t, b = data[1].pred.data[i] === t;
          acc[a && b ? "both" : a ? "onlyA" : b ? "onlyB" : "none"]++;
        } else {
          let k = 0; for (let j = 0; j < data.length; j++) if (data[j].pred.data[i] === t) k++;
          acc[k]++;
        }
      }
      done = s + 1;
      prog.textContent = `${done}/${N}`;
    }
    if (!p._cancel) {
      p._allStats = p.kind === "compare"
        ? { samples: done, total, map: { "both correct": acc.both, "only A correct": acc.onlyA, "only B correct": acc.onlyB, "both wrong": acc.none,
            "A correct (acc)": acc.both + acc.onlyA, "B correct (acc)": acc.both + acc.onlyB, "A ≠ B correctness": acc.onlyA + acc.onlyB } }
        : { samples: done, total, counts: acc };
      p._allStats.runs = confs.map(vzConfStats);
    }
  } catch (e) {
    prog.textContent = `Error: ${e.message || e}`;
  } finally {
    p._busy = false;
    vzDrawPanel(g, p, false);
  }
}

// ---------------------------------------------------------------------- //
// Options popover (panel, or a whole group with `group`)
// ---------------------------------------------------------------------- //
function vzClosePopover() { document.querySelector(".vz-pop")?.remove(); document.removeEventListener("pointerdown", vzPopOutside, true); }
function vzPopOutside(e) { if (!e.target.closest(".vz-pop") && !e.target.closest(".vz-pick")) vzClosePopover(); }
function vzStylePopover(anchor, p, group) {
  vzClosePopover();
  if (!p) return;
  const g = group || vzGroupOf(p);
  const targets = () => group ? group.panels : [p];
  const apply = (k, v) => { for (const t of targets()) t[k] = v; vzSave(); for (const t of targets()) vzDrawPanel(vzGroupOf(t), t, false); };
  const sel = (k, options, label) => {
    const s = el("select", { class: "select" }, ...options.map(([v, t]) => el("option", { value: v, text: t })));
    s.value = String(p[k]); s.addEventListener("change", () => apply(k, s.value));
    return el("label", { class: "row2" }, el("span", { text: label }), s);
  };
  const chk = (k, label) => { const c = el("input", { type: "checkbox", checked: !!p[k] }); c.addEventListener("change", () => apply(k, c.checked)); return el("label", { class: "row2" }, el("span", { text: label }), c); };
  const color = (k, label, obj) => {
    const c = el("input", { type: "color", value: obj ? p.colors[obj] : p[k] });
    c.addEventListener("input", () => {
      if (obj) { for (const t of targets()) t.colors = { ...t.colors, [obj]: c.value }; vzSave(); for (const t of targets()) vzDrawPanel(vzGroupOf(t), t, false); }
      else apply(k, c.value);
    });
    return el("label", { class: "row2" }, el("span", { text: label }), c);
  };
  const num = (k, label) => {
    const i = el("input", { class: "input", type: "number", step: "0.05", value: p[k] ?? "", placeholder: "auto" });
    i.addEventListener("change", () => apply(k, i.value === "" ? null : +i.value));
    return el("label", { class: "row2" }, el("span", { text: label }), i);
  };
  const discreteOpts = [...Object.keys(VZ_DISCRETE), ...Object.keys(VZ_CONTINUOUS)].map(n => [n, VZ_DISCRETE[n] ? n : `${n} (sampled)`]);
  const contOpts = Object.keys(VZ_CONTINUOUS).map(n => [n, n]);
  const pop = el("div", { class: "vz-pop", role: "dialog" });
  pop.append(el("b", { text: group ? `Style of every panel in "${group.name}"` : vzPanelTitle(p) }));
  if (!group) {
    const title = el("input", { class: "input", value: p.title, placeholder: vzPanelTitle({ ...p, title: "" }) });
    title.addEventListener("change", () => { p.title = title.value; vzSave(); vzRenderScreen(); });
    pop.append(el("label", { class: "row2" }, el("span", { text: "Title" }), title));
    if (p.kind === "run") {
      pop.append(sel("view", [["label", "predicted labels"], ["prob", "probability of a class"], ["confidence", "confidence (max prob)"],
                              ["entropy", "entropy"], ["error", "errors vs ground truth"]], "View"));
      const C = vzNumClasses(p) || 2;
      const cls = el("select", { class: "select" }, ...Array.from({ length: C }, (_, c) => el("option", { value: c, text: `class ${c}` })));
      cls.value = p.probClass; cls.addEventListener("change", () => apply("probClass", +cls.value));
      pop.append(el("label", { class: "row2" }, el("span", { text: "Class (prob)" }), cls));
    }
    if (p.kind === "multi") pop.append(sel("multiMode", [["count", "runs correct (0..N)"], ["allwrong", "where all fail"], ["allright", "where all are correct"]], "Show"));
    const follow = el("input", { type: "checkbox", checked: p.follow });
    follow.addEventListener("change", () => { p.follow = follow.checked; p.sample = g.sample; vzSave(); vzDrawPanel(g, p); });
    pop.append(el("label", { class: "row2", title: "Use the group's sample (panels of the group's dataset)" }, el("span", { text: "Follow group sample" }), follow));
    // change configs (searchable, faceted pickers)
    const changed = async () => { p._data = null; p._allStats = null; vzSave(); await vzEnsureInfo(p.items); vzClosePopover(); vzRenderScreen(); };
    if (p.kind === "multi") {
      const pk = vzPicker({ multiple: true, values: p.items.map(vzItemKey), onChange: vals => { if (vals.length >= 2) { p.items = vals.map(vzParseKey); changed(); } } });
      pop.append(el("label", { class: "row2" }, el("span", { text: "Runs" }), pk.node));
    } else p.items.forEach((it, j) => {
      const pk = vzPicker({ value: vzItemKey(it), onChange: v => { if (v) { p.items[j] = vzParseKey(v); changed(); } } });
      pop.append(el("label", { class: "row2" }, el("span", { text: p.kind === "compare" ? `Run ${"AB"[j]}` : "Run" }), pk.node));
    });
  }
  pop.append(el("h4", { text: "Colormaps" }),
    sel("discrete", discreteOpts, "Labels (discrete)"), chk("discreteReverse", "Reverse labels"),
    sel("continuous", contOpts, "Probabilities"), chk("continuousReverse", "Reverse"),
    num("vmin", "Min (prob)"), num("vmax", "Max (prob)"));
  if (p.kind === "compare" || p.kind === "run" || group) pop.append(el("h4", { text: "Comparison colors" }),
    color(null, "Both / correct", "both"), color(null, "Only A", "onlyA"), color(null, "Only B", "onlyB"), color(null, "Both wrong / wrong", "none"));
  pop.append(el("h4", { text: "Seismic (original input)" }));
  if (p.kind !== "seismic") pop.append(chk("underlay", "Overlay on seismic"));
  const oa = el("input", { type: "range", min: 0, max: 1, step: 0.05, value: p.overlayAlpha ?? 0.5 });
  oa.addEventListener("input", () => apply("overlayAlpha", +oa.value));
  if (p.kind !== "seismic") pop.append(el("label", { class: "row2", title: "Opacity of the panel colors over the seismic" }, el("span", { text: "Overlay opacity" }), oa));
  const clip = el("input", { class: "input", type: "number", min: 50, max: 100, step: 0.5, value: p.seisClip ?? 99 });
  clip.addEventListener("change", () => apply("seisClip", +clip.value || 99));
  pop.append(sel("seisCmap", contOpts, "Seismic colormap"), chk("seisReverse", "Reverse"),
    el("label", { class: "row2", title: "Amplitude range: this percentile of |amplitude| (signed data) or of the values" }, el("span", { text: "Clip percentile" }), clip),
    sel("seisSym", [["auto", "auto (signed data)"], ["on", "symmetric"], ["off", "min–max percentiles"]], "Range"));
  pop.append(el("h4", { text: "Rendering" }),
    chk("smooth", "Smooth (no pixels)"), chk("transpose", "Transpose (swap axes)"),
    chk("edges", "Ground-truth boundaries"), color("edgeColor", "Boundary color"),
    color("ignoreColor", "Ignored pixels"), chk("maskIgnored", "Mask ignored (prob views)"), chk("legend", "Legend"),
    sel("legendPos", VZ_LEGEND_POS, "Legend in saved figure"));
  const op = el("input", { type: "range", min: 0.1, max: 1, step: 0.05, value: p.opacity ?? 1 });
  op.addEventListener("input", () => apply("opacity", +op.value));
  pop.append(el("label", { class: "row2" }, el("span", { text: "Opacity" }), op));
  const copyTo = scope => {
    const style = Object.fromEntries(VZ_STYLE_KEYS.map(k => [k, JSON.parse(JSON.stringify(p[k] ?? null))]));
    const panels = scope === "group" ? g.panels : vz.groups.flatMap(x => x.panels);
    for (const t of panels) Object.assign(t, style);
    vzSave(); vzRenderScreen();
  };
  const b = (text, title, fn) => { const x = el("button", { class: "btn ghost", type: "button", title, text }); x.addEventListener("click", fn); return x; };
  pop.append(el("div", { class: "acts" },
    b("Apply style to group", "Copy colormaps and rendering options to every panel of this group", () => copyTo("group")),
    b("Apply style to all", "Copy colormaps and rendering options to every panel", () => copyTo("all")),
    b("Close", "Close", vzClosePopover)));
  document.body.append(pop);
  const r = anchor.getBoundingClientRect();
  pop.style.left = `${Math.max(8, Math.min(window.innerWidth - 345, r.left - 150))}px`;
  pop.style.top = `${Math.max(8, Math.min(window.innerHeight - pop.offsetHeight - 8, r.bottom + 6))}px`;
  setTimeout(() => document.addEventListener("pointerdown", vzPopOutside, true), 0);
}

// ---------------------------------------------------------------------- //
// Save figures: every panel of a group (or one panel) as PDF + metadata .txt,
// written by the server to monitor_images/<folder>/ (/api/save_figure)
// ---------------------------------------------------------------------- //
const VZ_SAVE_DEFAULTS = { folder: "", samples: "", widthIn: 4, fontSize: 9, title: false, legendPos: "panel" };
// "0-4, 10, 12" -> [0,1,2,3,4,10,12]; "" -> null (each panel's current sample)
function vzParseSamples(text) {
  const t = String(text || "").trim();
  if (!t) return null;
  const out = new Set();
  for (const part of t.split(/[\s,;]+/).filter(Boolean)) {
    const m = part.match(/^(\d+)(?:-(\d+))?$/);
    if (!m) throw new Error(`bad sample list item "${part}" (use e.g. 0-4, 10, 12)`);
    const a = +m[1], b = m[2] != null ? +m[2] : a;
    if (b < a || b - a > 5000) throw new Error(`bad range "${part}"`);
    for (let i = a; i <= b; i++) out.add(i);
  }
  return [...out].sort((x, y) => x - y);
}
const vzFileSlug = (t, max = 80) => String(t || "").replace(/\s*·\s*/g, "_").replace(/#/g, "run").replace(/[^\w.+=-]+/g, "_")
  .replace(/_+/g, "_").replace(/^[._-]+|[._-]+$/g, "").slice(0, max);
// p03_compare_A-<run>_vs_B-<run>_s0012: panel number (order in the group), kind/view, runs, sample
function vzFigName(pi, p, sample) {
  const run = j => { const it = p.items[j]; return vzFileSlug(vzRunLabel(it.run), 70) + (it.pred !== "best_val_loss" ? `_${vzFileSlug(it.pred, 20)}` : ""); };
  const kind = (p.kind === "run" ? `run-${p.view}` : p.kind === "multi" ? `multi${p.items.length}` : p.kind) + (p.underlay && p.kind !== "seismic" ? "+seis" : "");
  const what = p.title ? vzFileSlug(p.title, 120)
    : p.kind === "gt" || p.kind === "seismic" ? vzFileSlug(vzDatasetKey(p).replace("/", "_"))
    : p.kind === "compare" ? `A-${run(0)}_vs_B-${run(1)}`
    : p.kind === "multi" ? p.items.map((_, j) => run(j)).join("_").slice(0, 120) : run(0);
  return `p${String(pi + 1).padStart(2, "0")}_${kind}_${what}`.slice(0, 170) + `_s${String(sample).padStart(4, "0")}`;
}
function vzB64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
// rendered panel -> RGB as shown (transpose; opacity over white)
function vzToRGB(r, transpose) {
  const W = transpose ? r.H : r.W, H = transpose ? r.W : r.H, out = new Uint8Array(W * H * 3);
  for (let y = 0; y < r.H; y++) for (let x = 0; x < r.W; x++) {
    const s = (y * r.W + x) * 4, d = (transpose ? x * r.H + y : y * r.W + x) * 3, a = r.rgba[s + 3] / 255;
    for (let c = 0; c < 3; c++) out[d + c] = Math.round(r.rgba[s + c] * a + 255 * (1 - a));
  }
  return { rgb: out, width: W, height: H };
}
function vzLegendSpec(p, lg) {
  if (!p.legend || !lg) return null;
  if (lg.type === "discrete") return { type: "discrete", colors: lg.colors.map(c => [c[0], c[1], c[2]]), labels: lg.labels.map(String) };
  const name = lg.name || { prob: `p(class ${p.probClass})`, confidence: "max prob", entropy: "entropy (norm.)" }[p.view] || "";
  return { type: "continuous", lut: Array.from(lg.lut), lo: lg.lo, hi: lg.hi, name };
}
function vzFigMeta(g, pi, p, sample, r, file, opts) {
  const pc = v => v == null ? "–" : `${(100 * v).toFixed(2)}%`;
  const L = [];
  L.push("DeepRock visualizer figure", `file: ${file}.pdf`, `saved: ${new Date().toISOString()}`,
    `group: ${g.name} (panel ${pi + 1} of ${g.panels.length})`,
    `panel kind: ${p.kind}${p.kind === "run" ? ` (view: ${p.view}${p.view === "prob" ? `, class ${p.probClass}` : ""})` : p.kind === "multi" ? ` (${p.multiMode})` : ""}` +
      (p.underlay && p.kind !== "seismic" ? `, over the seismic (opacity ${p.overlayAlpha})` : ""),
    `panel title: ${vzPanelTitle(p)}`, `dataset (test set): ${vzDatasetKey(p)}`,
    `sample: ${sample} (of ${vzNumSamples(p)}; file <run>/evaluate/<predictions>/predictions/${sample}.npz)`,
    `image: ${r.H} x ${r.W} pixels (rows x cols)${p.transpose ? ", transposed in the figure" : ""}`,
    `legend: ${p.legend ? (opts.legendPos === "panel" ? p.legendPos : opts.legendPos) : "off"}`, "", "Runs:");
  const runs = r.stats.runs || [r.stats];
  p.items.forEach((it, j) => {
    const key = vzItemKey(it), inf = vz.info[key] || {}, tag = p.kind === "compare" ? `[${"AB"[j]}] ` : p.kind === "multi" ? `[${j + 1}] ` : "";
    L.push(`  ${tag}${vzRunLabel(it.run)}`, `    run: ${it.run}`, `    predictions: ${it.pred}`,
      `    checkpoint: ${inf.checkpoint || "?"} (${vzCkptName(inf)})`);
    const m = Object.entries(inf.metrics || {});
    if (m.length) L.push(`    test metrics (whole test set, ${inf.num_samples} samples): ${m.map(([k, v]) => `${k}=${(+v).toFixed(4)}`).join(", ")}`);
    const s = runs[j];
    if (p.kind !== "gt" && p.kind !== "seismic" && s && s.acc != null) L.push(`    this sample: pixel acc ${pc(s.acc)}, mIoU ${pc(s.miou)}`);
  });
  if (r.stats.compare) {
    const c = r.stats.compare, tot = c.both + c.onlyA + c.onlyB + c.none;
    L.push("", "Pixels (this sample, ignored excluded):", ...Object.entries({ "both correct": c.both, "only A correct": c.onlyA, "only B correct": c.onlyB, "both wrong": c.none })
      .map(([k, v]) => `  ${k}: ${v} (${vzPct(v, tot)})`));
  }
  if (r.stats.multi) {
    const m = r.stats.multi, tot = m.reduce((a, b) => a + b, 0);
    L.push("", "Pixels by number of runs correct (this sample):", ...m.map((v, k) => `  ${k}/${m.length - 1}: ${v} (${vzPct(v, tot)})`));
  }
  if (r.legend && r.legend.type === "discrete") L.push("", "Legend colors:", ...r.legend.labels.map((l, i) => `  ${l}: ${vzRgb(r.legend.colors[i])}`));
  if (r.legend && r.legend.type === "continuous") L.push("", `Color range: ${r.legend.lo} .. ${r.legend.hi}`);
  L.push("", "Panel options (JSON):", vzJSON(p, 1));
  return L.join("\n") + "\n";
}
async function vzSaveFigures(g, panels, opts, report) {
  const folder = vzFileSlug(opts.folder || g.name, 120) || "group";
  const sampleList = vzParseSamples(opts.samples);
  await vzEnsureInfo(panels.flatMap(p => p.items));
  const files = [], errors = [];
  let dir = "", done = 0;
  const jobs = [];
  for (const p of panels) {
    const pi = g.panels.indexOf(p), n = vzNumSamples(p);
    for (const s of sampleList ? sampleList.filter(x => x < n) : [vzSampleOf(p, g)]) jobs.push([pi, p, s]);
  }
  if (!jobs.length) throw new Error("nothing to save (no panel, or the samples are beyond the test set)");
  for (const [pi, p, s] of jobs) {
    if (report.cancelled) break;
    const name = vzFigName(pi, p, s);
    try {
      const needs = vzNeeds(p);
      const data = await Promise.all(p.items.map((it, j) => vzSample(it, s, j === 0 ? needs : needs.filter(a => a !== "label" && a !== "image"))));
      const r = vzRender(p, data), img = vzToRGB(r, p.transpose);
      const res = await apiPost("api/save_figure", {
        folder, name, runs: p.items.map(it => it.run), text: vzFigMeta(g, pi, p, s, r, name, opts),
        figure: { width: img.width, height: img.height, rgb: vzB64(img.rgb), legend: vzLegendSpec(p, r.legend),
                  legendPos: opts.legendPos === "panel" ? p.legendPos : opts.legendPos, widthIn: +opts.widthIn || 4,
                  fontSize: +opts.fontSize || 9, title: opts.title ? vzPanelTitle(p) : "" },
      });
      dir = res.dir; files.push(`${name}.pdf`);
    } catch (e) { errors.push(`${name}: ${e.message || e}`); }
    report(++done, jobs.length);
  }
  // the group itself (importable with Import) and an index of the files
  if (files.length) {
    await apiPost("api/save_text", { folder, file: "group.json", text: vzJSON({ type: VZ_FILE_TYPE, version: 1, scope: "groups", exported: new Date().toISOString(), groups: [g] }, 1) });
    const index = [`Visualizer group "${g.name}", saved ${new Date().toISOString()}`,
      `Figures: <name>.pdf, metadata: <name>.txt; names: p<panel no>_<kind>[-<view>][+seis]_<runs | title>_s<sample>`,
      `group.json: the group (Visualizer > Import)`, "", ...files.map(f => `  ${f}`),
      ...(errors.length ? ["", "Not saved:", ...errors.map(e => `  ${e}`)] : [])].join("\n") + "\n";
    await apiPost("api/save_text", { folder, file: panels.length === g.panels.length ? "index.txt" : `index_${vzStamp()}.txt`, text: index });
  }
  return { dir, files, errors };
}
function vzSavePopover(anchor, g, only = null) {
  vzClosePopover();
  const o = { ...VZ_SAVE_DEFAULTS, ...(g.save || {}) };
  const panels = only ? [only] : g.panels;
  const pop = el("div", { class: "vz-pop vz-save", role: "dialog" });
  const inp = (k, attrs = {}) => { const i = el("input", { class: "input", value: o[k] ?? "", ...attrs }); return i; };
  const folder = inp("folder", { placeholder: vzFileSlug(g.name, 120) || "group" });
  const samples = inp("samples", { placeholder: "current sample of each panel" });
  const width = inp("widthIn", { type: "number", min: 0.5, max: 30, step: 0.25 });
  const font = inp("fontSize", { type: "number", min: 4, max: 40, step: 0.5 });
  const title = el("input", { type: "checkbox", checked: !!o.title });
  const lpos = el("select", { class: "select" }, el("option", { value: "panel", text: "each panel's setting (⚙)" }),
    ...VZ_LEGEND_POS.map(([v, t]) => el("option", { value: v, text: t })));
  lpos.value = o.legendPos;
  const row = (label, node, tip = "") => el("label", { class: "row2", title: tip }, el("span", { text: label }), node);
  const status = el("div", { class: "vz-note" }), list = el("div", { class: "files" });
  const go = el("button", { class: "btn primary", type: "button", text: only ? "Save panel" : `Save ${panels.length} panel(s)` });
  let report = null;
  go.addEventListener("click", async () => {
    if (report) { report.cancelled = true; return; }
    const opts = { folder: folder.value.trim(), samples: samples.value.trim(), widthIn: +width.value || 4, fontSize: +font.value || 9,
                   title: title.checked, legendPos: lpos.value };
    try { vzParseSamples(opts.samples); } catch (e) { status.textContent = e.message; return; }
    g.save = opts; vzSave();
    report = (i, n) => { status.textContent = `Saving… ${i}/${n}`; };
    go.textContent = "Cancel"; list.textContent = "";
    try {
      const res = await vzSaveFigures(g, panels, opts, report);
      status.textContent = `${res.files.length} figure(s)${res.errors.length ? `, ${res.errors.length} error(s)` : ""}${report.cancelled ? " (cancelled)" : ""} in ${res.dir || "(nothing saved)"}`;
      list.textContent = [...res.files, ...res.errors.map(e => `ERROR ${e}`)].join("\n");
    } catch (e) { status.textContent = `Save failed: ${e.message || e}`; }
    report = null; go.textContent = only ? "Save panel" : `Save ${panels.length} panel(s)`;
  });
  pop.append(el("b", { text: only ? `Save panel: ${vzPanelTitle(only)}` : `Save figures of "${g.name}"` }),
    el("span", { class: "vz-note", text: "One PDF per panel and sample (image at its own resolution, legend per panel ▤), a .txt with its metadata, group.json and index.txt, in the server's monitor_images/<folder>/. Files with the same name are replaced." }),
    row("Folder", folder, "monitor_images/<folder> (default: the group name)"),
    row("Samples", samples, "e.g. 0-4, 10 (panels of every dataset; samples beyond a test set are skipped). Empty: the sample shown"),
    row("Legend position", lpos), row("Width (inches)", width), row("Font size (pt)", font, "CMU Serif when the server has it, else Computer Modern (cmr10)"),
    row("Panel title on top", title), el("div", { class: "acts" }, go, (() => { const b = el("button", { class: "btn ghost", type: "button", text: "Close" }); b.addEventListener("click", vzClosePopover); return b; })()),
    status, list);
  document.body.append(pop);
  const r = anchor.getBoundingClientRect();
  pop.style.left = `${Math.max(8, Math.min(window.innerWidth - 380, r.left - 150))}px`;
  pop.style.top = `${Math.max(8, Math.min(window.innerHeight - pop.offsetHeight - 8, r.bottom + 6))}px`;
  setTimeout(() => document.addEventListener("pointerdown", vzPopOutside, true), 0);
  folder.focus();
}

// ======================================================================
// Leaderboard hook: ▣ next to runs with predictions -> panel in the target group
// ======================================================================
function vzAddRun(runId, pred, kind = "run") {
  const g = vzTargetGroup();
  g.panels.push(vzNewPanel(kind, [{ run: runId, pred }]));
  vzSave();
  if (state.screen === "viz") vzRenderScreen();
}
function vizIcon(r) {
  const members = r.group ? r.members : [r];
  const avail = members.filter(m => m.run && m.run.predictions && m.run.predictions.length);
  if (!avail.length) return null;
  const title = `Predictions available (${avail.map(m => m.run.predictions.join(", ")).join("; ")}).\n` +
                `Click: add a panel per run to the Visualizer (group "${(vz.groups.find(g => g.id === vz.target) || vz.groups[0] || { name: "Group 1" }).name}").\n` +
                `Shift+click: also add the ground truth. Alt+click: also add the seismic (input). Ctrl/⌘+click: add and open the Visualizer.`;
  const b = el("button", { class: "viz-btn", type: "button", title, "aria-label": "Add to the Visualizer", text: "▣" });
  b.addEventListener("click", e => {
    e.stopPropagation();
    for (const m of avail) vzAddRun(m.id, m.run.predictions.includes("best_val_loss") ? "best_val_loss" : m.run.predictions[0]);
    if (e.shiftKey) vzAddRun(avail[0].id, avail[0].run.predictions[0], "gt");
    if (e.altKey) vzAddRun(avail[0].id, avail[0].run.predictions[0], "seismic");
    b.classList.add("added"); b.textContent = "✓";
    setTimeout(() => { b.classList.remove("added"); b.textContent = "▣"; }, 1200);
    if (e.ctrlKey || e.metaKey) { state.screen = "viz"; save(); applyScreen(); }
  });
  return b;
}

vzLoad();
window.addEventListener("resize", () => { if (state.screen === "viz") { clearTimeout(vz.rt); vz.rt = setTimeout(() => vz.groups.forEach(g => vzRefreshGroup(g, false)), 200); } });
