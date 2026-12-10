// Webview side of the DeepRock NPY/NPZ viewer. Receives decoded arrays from the extension
// host ({name, dtype, shape, fortran, size, data: Uint8Array}) and renders them.
(function () {
  "use strict";
  const vscode = typeof acquireVsCodeApi === "function"
    ? acquireVsCodeApi()
    : { postMessage() {}, getState() { return null; }, setState() {} };

  // ==================================================================
  // Colormaps (same set as the monitor visualizer)
  // ==================================================================
  const DISCRETE = {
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
  const CONTINUOUS = {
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
    Greys: ["#ffffff", "#000000"],
    Blues: ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    Reds: ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
  };
  const hex = h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
  const lutCache = {};
  function lut(name, reverse) {
    const key = `${name}|${reverse}`;
    if (lutCache[key]) return lutCache[key];
    let stops = (CONTINUOUS[name] || CONTINUOUS.viridis).map(hex);
    if (reverse) stops = [...stops].reverse();
    const out = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * (stops.length - 1), j = Math.min(stops.length - 2, Math.floor(t)), f = t - j;
      for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(stops[j][c] * (1 - f) + stops[j + 1][c] * f);
    }
    return (lutCache[key] = out);
  }
  function classColors(name, n, reverse) {
    n = Math.max(1, n || 1);
    if (DISCRETE[name]) {
      const pal = DISCRETE[name].map(hex);
      const out = Array.from({ length: n }, (_, i) => pal[i % pal.length]);
      return reverse ? out.reverse() : out;
    }
    const l = lut(name, reverse);
    return Array.from({ length: n }, (_, i) => {
      const k = n === 1 ? 255 : Math.round((i / (n - 1)) * 255);
      return [l[k * 3], l[k * 3 + 1], l[k * 3 + 2]];
    });
  }

  // ==================================================================
  // Settings (persisted in the webview state and in the extension's globalState)
  // ==================================================================
  const DEFAULTS = {
    panels: null,                 // [{id, array, view, channel, idx: []}]
    discrete: "tab10", discreteRev: false, continuous: "viridis", continuousRev: false,
    vmin: "", vmax: "", threshold: 0.5,
    reference: "auto",            // label array for errors / metrics: auto | none | <name>
    edges: false, edgeColor: "#ffffff", ignoreColor: "#202020",
    okColor: "#4daf4a", badColor: "#e41a1c",
    smooth: false, transpose: false, legend: true,
    size: 460, cols: "auto",
    channelAxis: {},              // array name -> channel axis (0..2 of the last three non-singleton dims)
  };
  const saved = vscode.getState();
  let S = Object.assign({}, DEFAULTS, saved && saved.settings);
  let seq = 1 + Math.max(0, ...((S.panels || []).map(p => p.id || 0)));
  let F = null;                    // current file
  let zoom = { s: 1, x: 0, y: 0 };
  let hover = null;                // {y, x} in data coordinates
  let gotGlobal = !!saved;
  const R = new Map();             // panel id -> rendered result + DOM nodes
  let saveTimer = null;

  function save() {
    vscode.setState({ settings: S });
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => vscode.postMessage({ type: "settings", value: S }), 400);
  }

  // ==================================================================
  // Arrays
  // ==================================================================
  const F16 = (() => {
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
      const v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
      t[h] = s ? -v : v;
    }
    return t;
  })();

  function decode(a) {
    const kind = a.dtype.slice(-2, -1), size = Number(a.dtype.slice(-1)), n = a.size;
    let u8 = a.data instanceof Uint8Array ? a.data : new Uint8Array(a.data);
    if (a.dtype[0] === ">" && size > 1) {
      u8 = u8.slice();
      for (let i = 0; i < u8.length; i += size) u8.subarray(i, i + size).reverse();
    } else if (u8.byteOffset % 8) u8 = u8.slice();
    const buf = u8.buffer, off = u8.byteOffset;
    switch (kind + size) {
      case "b1": case "u1": return new Uint8Array(buf, off, n);
      case "i1": return new Int8Array(buf, off, n);
      case "i2": return new Int16Array(buf, off, n);
      case "u2": return new Uint16Array(buf, off, n);
      case "i4": return new Int32Array(buf, off, n);
      case "u4": return new Uint32Array(buf, off, n);
      case "f4": return new Float32Array(buf, off, n);
      case "f8": return new Float64Array(buf, off, n);
      case "f2": { const r = new Uint16Array(buf, off, n), o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = F16[r[i]]; return o; }
      case "i8": { const r = new BigInt64Array(buf, off, n), o = new Float64Array(n); for (let i = 0; i < n; i++) o[i] = Number(r[i]); return o; }
      case "u8": { const r = new BigUint64Array(buf, off, n), o = new Float64Array(n); for (let i = 0; i < n; i++) o[i] = Number(r[i]); return o; }
    }
    throw new Error(`unsupported dtype ${a.dtype}`);
  }

  // non-singleton dims with their strides
  function dims(A) {
    const shp = A.shape, nd = shp.length, st = new Array(nd);
    let acc = 1;
    if (A.fortran) for (let i = 0; i < nd; i++) { st[i] = acc; acc *= shp[i]; }
    else for (let i = nd - 1; i >= 0; i--) { st[i] = acc; acc *= shp[i]; }
    const out = [];
    for (let i = 0; i < nd; i++) if (shp[i] > 1) out.push({ axis: i, n: shp[i], st: st[i] });
    return out;
  }
  function guessChannel(last) {
    let best = 0;
    for (let i = 1; i < 3; i++) if (last[i].n < last[best].n) best = i;
    return best;
  }
  // {H, W, hs, ws, C, cs, base, extra} or null when not an image
  function layout(A, p) {
    if (!A || !A.values) return null;
    const d = dims(A);
    if (d.length < 2) return null;
    let H, W, C = null, extra = [], ca = null;
    if (d.length === 2) [H, W] = d;
    else {
      const last = d.slice(-3);
      extra = d.slice(0, -3);
      ca = S.channelAxis[A.name];
      if (ca == null || ca < 0 || ca > 2) ca = guessChannel(last);
      C = last[ca];
      [H, W] = last.filter((_, i) => i !== ca);
    }
    let base = 0;
    const idx = (p && p.idx) || [];
    extra.forEach((e, i) => { base += Math.min(e.n - 1, Math.max(0, idx[i] | 0)) * e.st; });
    return { H: H.n, W: W.n, hs: H.st, ws: W.st, C: C ? C.n : 0, cs: C ? C.st : 0, base, extra, ca };
  }
  const isImage = A => !!layout(A, null);

  function viewsFor(A) {
    const L = layout(A, null);
    if (!L) return [];
    if (!L.C) return A.isInt ? ["labels", "values", "errors"] : ["values", "threshold", "errors"];
    const v = ["argmax", "channel", "confidence", "entropy", "errors"];
    if (L.C === 3) v.push("rgb");
    return v;
  }
  function defaultView(A) {
    const L = layout(A, null);
    if (!L) return "values";
    if (!L.C) return A.isInt ? "labels" : "values";
    return A.isInt ? "channel" : "argmax";
  }
  const VIEW_NAMES = {
    labels: "labels (discrete)", values: "values (continuous)", threshold: "threshold → labels",
    argmax: "prediction (argmax)", channel: "channel / probability", confidence: "confidence (max prob)",
    entropy: "entropy", errors: "errors vs reference", rgb: "RGB",
  };

  function refName() {
    if (!F || S.reference === "none") return null;
    if (S.reference !== "auto") return F.arrays.has(S.reference) && isImage(F.arrays.get(S.reference)) ? S.reference : null;
    for (const n of ["label", "labels", "gt", "target", "mask", "y", "y_true", "seg"]) {
      const A = F.arrays.get(n);
      if (A && A.values && A.isInt) { const L = layout(A, null); if (L && !L.C) return n; }
    }
    return null;
  }
  let refCache = null;
  function refMap() {
    const name = refName();
    if (!name) return null;
    if (refCache && refCache.name === name && refCache.F === F) return refCache;
    const A = F.arrays.get(name), L = layout(A, null), v = A.values;
    const m = new Int32Array(L.H * L.W);
    let mx = -1;
    for (let y = 0, i = 0; y < L.H; y++) for (let x = 0; x < L.W; x++, i++) {
      const k = Math.round(v[L.base + y * L.hs + x * L.ws]);
      m[i] = k; if (k > mx) mx = k;
    }
    return (refCache = { name, F, H: L.H, W: L.W, map: m, n: mx + 1 });
  }

  // ==================================================================
  // Compute one panel's image
  // ==================================================================
  const num = s => (s === "" || s == null || isNaN(Number(s))) ? null : Number(s);

  function compute(p) {
    const A = F.arrays.get(p.array);
    if (!A) return { error: `array '${p.array}' not in this file` };
    if (A.error) return { error: A.error };
    const L = layout(A, p);
    if (!L) return { error: `not an image: shape (${A.shape.join(", ")})` };
    const { H, W, hs, ws, C, cs, base } = L, v = A.values, N = H * W;
    const out = { A, L, H, W, view: p.view };
    const at = (y, x) => base + y * hs + x * ws;
    const thr = Number(S.threshold);

    const labelsFrom = () => {     // label map used by labels/threshold/argmax/errors
      const m = new Int32Array(N);
      let n = 0;
      if (!C && A.isInt) for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) { const k = v[at(y, x)]; m[i] = k; if (k + 1 > n) n = k + 1; }
      else if (!C) { for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) m[i] = v[at(y, x)] > thr ? 1 : 0; n = 2; }
      else {
        for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
          const o = at(y, x); let best = 0, bv = -Infinity;
          for (let c = 0; c < C; c++) { const q = v[o + c * cs]; if (q > bv) { bv = q; best = c; } }
          m[i] = best;
        }
        n = C;
      }
      return { m, n };
    };
    const contFrom = (get, autoRange) => {
      const m = new Float32Array(N);
      let lo = Infinity, hi = -Infinity;
      for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
        const q = get(y, x); m[i] = q;
        if (q < lo) lo = q; if (q > hi) hi = q;
      }
      let [a, b] = autoRange || (lo >= 0 && hi <= 1 ? [0, 1] : [lo, hi]);
      if (num(S.vmin) != null) a = num(S.vmin);
      if (num(S.vmax) != null) b = num(S.vmax);
      out.kind = "cont"; out.map = m; out.vmin = a; out.vmax = b; out.dmin = lo; out.dmax = hi;
    };

    switch (p.view) {
      case "labels": case "threshold": case "argmax": {
        const { m, n } = labelsFrom();
        out.kind = "labels"; out.labels = m; out.n = n;
        break;
      }
      case "values": contFrom((y, x) => v[at(y, x)]); break;
      case "channel": {
        const c = Math.min(Math.max(0, p.channel | 0), Math.max(0, C - 1));
        out.channel = c;
        if (A.isInt) {
          const m = new Int32Array(N); let n = 0;
          for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) { const k = v[at(y, x) + c * cs]; m[i] = k; if (k + 1 > n) n = k + 1; }
          out.kind = "labels"; out.labels = m; out.n = n;
        } else contFrom((y, x) => v[at(y, x) + c * cs]);
        break;
      }
      case "confidence": contFrom((y, x) => { const o = at(y, x); let b = -Infinity; for (let c = 0; c < C; c++) b = Math.max(b, v[o + c * cs]); return b; }); break;
      case "entropy": contFrom((y, x) => {
        const o = at(y, x); let e = 0;
        for (let c = 0; c < C; c++) { const q = v[o + c * cs]; if (q > 0) e -= q * Math.log(q); }
        return e;
      }, [0, Math.log(Math.max(2, C))]); break;
      case "rgb": {
        let hi = 0; for (let i = 0; i < v.length; i++) if (v[i] > hi) hi = v[i];
        const k = hi <= 1 ? 255 : (hi <= 255 ? 1 : 255 / hi);
        const m = new Uint8ClampedArray(N * 3);
        for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) { const o = at(y, x); for (let c = 0; c < 3; c++) m[i * 3 + c] = v[o + c * cs] * k; }
        out.kind = "rgb"; out.rgb = m;
        break;
      }
      case "errors": {
        const { m, n } = labelsFrom();
        out.labels = m; out.n = n;
        const ref = refMap();
        if (!ref) return Object.assign(out, { error: "errors view needs a reference label array (choose one in 'reference')" });
        if (ref.H !== H || ref.W !== W) return Object.assign(out, { error: `reference '${ref.name}' is ${ref.H}×${ref.W}, this is ${H}×${W}` });
        const e = new Int8Array(N);
        for (let i = 0; i < N; i++) e[i] = ref.map[i] < 0 ? -1 : (m[i] === ref.map[i] ? 1 : 0);
        out.kind = "errors"; out.err = e;
        break;
      }
      default: return { error: `unknown view ${p.view}` };
    }
    // metrics against the reference for label maps
    const ref = refMap();
    if (out.labels && ref && ref.name !== p.array && ref.H === H && ref.W === W) out.metrics = metrics(out.labels, ref.map, Math.max(out.n, ref.n));
    return out;
  }

  function metrics(pred, ref, n) {
    const inter = new Float64Array(n), ps = new Float64Array(n), rs = new Float64Array(n);
    let ok = 0, valid = 0;
    for (let i = 0; i < pred.length; i++) {
      const r = ref[i]; if (r < 0 || r >= n) continue;
      const q = pred[i]; valid++;
      rs[r]++; if (q >= 0 && q < n) ps[q]++;
      if (q === r) { ok++; inter[r]++; }
    }
    const iou = [];
    for (let c = 0; c < n; c++) { const u = ps[c] + rs[c] - inter[c]; iou.push(u > 0 ? inter[c] / u : null); }
    const vals = iou.filter(x => x != null);
    return { acc: valid ? ok / valid : null, miou: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null, iou, ok, valid, total: pred.length };
  }

  // ==================================================================
  // Painting
  // ==================================================================
  function paint(r, canvas) {
    const { H, W } = r, tr = S.transpose, cw = tr ? H : W, ch = tr ? W : H;
    canvas.width = cw; canvas.height = ch;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(cw, ch), d = img.data;
    const ign = hex(S.ignoreColor);
    let col;
    if (r.kind === "labels") {
      const pal = classColors(S.discrete, r.n, S.discreteRev);
      col = i => { const k = r.labels[i]; return k >= 0 && k < pal.length ? pal[k] : ign; };
    } else if (r.kind === "cont") {
      const l = lut(S.continuous, S.continuousRev), span = (r.vmax - r.vmin) || 1, tmp = [0, 0, 0];
      col = i => {
        const q = r.map[i]; if (!isFinite(q)) return ign;
        const k = Math.max(0, Math.min(255, Math.round(((q - r.vmin) / span) * 255))) * 3;
        tmp[0] = l[k]; tmp[1] = l[k + 1]; tmp[2] = l[k + 2]; return tmp;
      };
    } else if (r.kind === "errors") {
      const ok = hex(S.okColor), bad = hex(S.badColor);
      col = i => r.err[i] < 0 ? ign : (r.err[i] ? ok : bad);
    } else if (r.kind === "rgb") {
      const tmp = [0, 0, 0];
      col = i => { tmp[0] = r.rgb[i * 3]; tmp[1] = r.rgb[i * 3 + 1]; tmp[2] = r.rgb[i * 3 + 2]; return tmp; };
    }
    const ref = S.edges ? refMap() : null;
    const edge = ref && ref.H === H && ref.W === W && ref.name !== r.A.name ? hex(S.edgeColor) : null;
    for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
      let c = col(i);
      if (edge) {
        const k = ref.map[i];
        if ((x + 1 < W && ref.map[i + 1] !== k) || (y + 1 < H && ref.map[i + W] !== k)) c = edge;
      }
      const o = (tr ? x * cw + y : y * cw + x) * 4;
      d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ==================================================================
  // DOM helpers
  // ==================================================================
  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "style") n.style.cssText = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (k === "checked" || k === "value" || k === "disabled") n[k] = v;
      else if (v != null && v !== false) n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids) if (c != null) n.append(c);
    return n;
  }
  function select(options, value, onchange, attrs) {
    const s = el("select", Object.assign({ onchange: e => onchange(e.target.value) }, attrs || {}));
    for (const o of options) {
      const [v, label] = Array.isArray(o) ? o : [o, o];
      s.append(el("option", { value: v, text: label }));
    }
    s.value = value;
    return s;
  }
  const check = (label, value, onchange, title) => el("label", { class: "chk", title },
    el("input", { type: "checkbox", checked: !!value, onchange: e => onchange(e.target.checked) }), label);
  const color = (value, onchange, title) => el("input", { type: "color", value, title, onchange: e => onchange(e.target.value) });
  const fmt = q => q == null ? "–" : (Number.isInteger(q) ? String(q) : (Math.abs(q) >= 1e4 || (Math.abs(q) < 1e-3 && q !== 0) ? q.toExponential(3) : q.toFixed(4)));
  const pct = q => q == null ? "–" : (100 * q).toFixed(2) + "%";
  const shapeStr = A => A.shape.length ? A.shape.join("×") : "scalar";
  const fmtBytes = b => b > 1 << 20 ? (b / (1 << 20)).toFixed(1) + " MB" : (b / 1024).toFixed(1) + " KB";

  function set(k, v, rebuild = true) { S[k] = v; save(); if (rebuild) render(); }

  // ==================================================================
  // Panels
  // ==================================================================
  function defaultPanels() {
    const imgs = [...F.arrays.values()].filter(isImage);
    const has = n => F.arrays.has(n) && isImage(F.arrays.get(n));
    const P = (array, view, extra) => Object.assign({ id: seq++, array, view, channel: 0, idx: [] }, extra || {});
    if (has("pred") && (has("label") || has("prob"))) {
      const ps = [];
      if (has("label")) ps.push(P("label", "labels"));
      ps.push(P("pred", defaultView(F.arrays.get("pred"))));
      if (has("label")) ps.push(P("pred", "errors"));
      if (has("prob")) {
        const L = layout(F.arrays.get("prob"), null);
        ps.push(P("prob", L && L.C ? "confidence" : "values"));
      }
      return ps;
    }
    return imgs.slice(0, 4).map(A => P(A.name, defaultView(A)));
  }
  function fixPanels() {
    let ps = (S.panels || []).filter(p => F.arrays.has(p.array) && isImage(F.arrays.get(p.array)));
    if (!ps.length) ps = defaultPanels();
    for (const p of ps) {
      const views = viewsFor(F.arrays.get(p.array));
      if (!views.includes(p.view)) p.view = defaultView(F.arrays.get(p.array));
      if (!p.id) p.id = seq++;
    }
    S.panels = ps;
  }

  // ==================================================================
  // Rendering
  // ==================================================================
  const app = document.getElementById("app");

  function toolbar() {
    const discreteOpts = [...Object.keys(DISCRETE), ...Object.keys(CONTINUOUS).map(n => [n, `${n} (sampled)`])];
    const ref = refName();
    const refOpts = [["auto", `auto${ref && S.reference === "auto" ? ` (${ref})` : ""}`], ["none", "none"],
      ...[...F.arrays.values()].filter(A => { const L = layout(A, null); return L && !L.C; }).map(A => A.name)];
    const idxInput = el("input", { type: "number", class: "idx", min: 1, max: F.total, value: F.index + 1,
      onchange: e => vscode.postMessage({ type: "nav", index: Math.max(0, (Number(e.target.value) | 0) - 1) }) });
    const nav = el("div", { class: "bar" },
      el("button", { text: "◀", title: "Previous file in folder (←)", onclick: () => vscode.postMessage({ type: "nav", delta: -1 }) }),
      idxInput, el("span", { class: "muted", text: `/ ${F.total}` }),
      el("button", { text: "▶", title: "Next file in folder (→)", onclick: () => vscode.postMessage({ type: "nav", delta: 1 }) }),
      el("b", { class: "fname", text: F.file, title: F.dir }),
      el("span", { class: "muted", text: fmtBytes(F.bytes) }),
      el("button", { text: "⟳", title: "Reload from disk", onclick: () => vscode.postMessage({ type: "reload" }) }),
      el("span", { class: "grow" }),
      el("span", { class: "muted pos", id: "pos", text: "" }),
      el("button", { text: "Reset zoom", title: "Reset zoom (double-click an image, or press 0)", onclick: () => { zoom = { s: 1, x: 0, y: 0 }; applyZoom(); } }),
      el("button", { text: "+ Panel", title: "Add a panel", onclick: addPanel }),
      el("button", { text: "Default layout", title: "Replace the panels by the default ones for this file", onclick: () => { S.panels = defaultPanels(); save(); render(); } }),
    );
    const style = el("div", { class: "bar wrap" },
      el("span", { class: "lbl", text: "Labels" }),
      select(discreteOpts, S.discrete, v => set("discrete", v)),
      check("rev", S.discreteRev, v => set("discreteRev", v), "Reverse discrete colormap"),
      el("span", { class: "lbl", text: "Continuous" }),
      select(Object.keys(CONTINUOUS), S.continuous, v => set("continuous", v)),
      check("rev", S.continuousRev, v => set("continuousRev", v), "Reverse continuous colormap"),
      el("span", { class: "lbl", text: "min" }),
      el("input", { type: "text", class: "num", placeholder: "auto", value: S.vmin, title: "Lower limit of the continuous colormap (empty = auto)", onchange: e => set("vmin", e.target.value.trim()) }),
      el("span", { class: "lbl", text: "max" }),
      el("input", { type: "text", class: "num", placeholder: "auto", value: S.vmax, title: "Upper limit of the continuous colormap (empty = auto)", onchange: e => set("vmax", e.target.value.trim()) }),
      el("span", { class: "lbl", text: "threshold" }),
      el("input", { type: "number", class: "num", step: 0.05, value: S.threshold, title: "Threshold for single-channel (binary) maps", onchange: e => set("threshold", Number(e.target.value)) }),
      el("span", { class: "sep" }),
      el("span", { class: "lbl", text: "reference" }),
      select(refOpts, S.reference, v => set("reference", v), { title: "Ground-truth array for errors / metrics / edges" }),
      check("edges", S.edges, v => set("edges", v), "Draw reference class boundaries on top of every panel"),
      color(S.edgeColor, v => set("edgeColor", v), "Edge color"),
      el("span", { class: "lbl", text: "✓" }), color(S.okColor, v => set("okColor", v), "Correct color (errors view)"),
      el("span", { class: "lbl", text: "✗" }), color(S.badColor, v => set("badColor", v), "Wrong color (errors view)"),
      el("span", { class: "lbl", text: "ignored" }), color(S.ignoreColor, v => set("ignoreColor", v), "Color for ignored (<0) / NaN pixels"),
      el("span", { class: "sep" }),
      check("smooth", S.smooth, v => set("smooth", v), "Smooth (bilinear) image scaling"),
      check("transpose", S.transpose, v => set("transpose", v), "Swap rows and columns (T)"),
      check("legend", S.legend, v => set("legend", v)),
      el("span", { class: "lbl", text: "columns" }),
      select(["auto", "1", "2", "3", "4", "6"], String(S.cols), v => set("cols", v)),
      el("span", { class: "lbl", text: "size" }),
      el("input", { type: "range", min: 160, max: 1600, step: 20, value: S.size, title: "Minimum panel width (auto columns)", onchange: e => set("size", Number(e.target.value)) }),
    );
    const chips = el("div", { class: "bar wrap arrays" }, el("span", { class: "lbl", text: "Arrays" }),
      ...[...F.arrays.values()].map(A => {
        let txt = `${A.name}  ${A.dtype} ${shapeStr(A)}`;
        if (A.values && A.size <= 8) txt += ` = ${A.size === 1 ? fmt(A.values[0]) : "[" + Array.from(A.values, fmt).join(", ") + "]"}`;
        const chip = el("span", { class: "chip" + (A.error ? " bad" : ""), text: txt, title: A.error || (isImage(A) ? "Click to add a panel" : "") });
        if (isImage(A)) chip.addEventListener("click", () => { S.panels.push({ id: seq++, array: A.name, view: defaultView(A), channel: 0, idx: [] }); save(); render(); });
        return chip;
      }));
    return el("div", { class: "top" }, nav, style, chips);
  }

  function addPanel() {
    const imgs = [...F.arrays.values()].filter(isImage);
    if (!imgs.length) return;
    const last = S.panels[S.panels.length - 1];
    S.panels.push(last ? Object.assign({}, last, { id: seq++, idx: [...(last.idx || [])] }) : { id: seq++, array: imgs[0].name, view: defaultView(imgs[0]), channel: 0, idx: [] });
    save(); render();
  }

  function panelNode(p, i) {
    const A = F.arrays.get(p.array);
    const r = compute(p);
    const L = r.L;
    const upd = (k, v) => { p[k] = v; save(); render(); };
    const head = el("div", { class: "phead" },
      select([...F.arrays.values()].filter(isImage).map(a => a.name), p.array, v => { p.array = v; p.view = defaultView(F.arrays.get(v)); p.idx = []; save(); render(); }, { title: "Array" }),
      select(viewsFor(A).map(v => [v, VIEW_NAMES[v]]), p.view, v => upd("view", v), { title: "View" }));
    if (L && L.C && p.view === "channel") {
      head.append(
        el("button", { text: "‹", title: "Previous channel", onclick: () => upd("channel", (Math.max(0, (p.channel | 0) - 1))) }),
        el("input", { type: "number", class: "num s", min: 0, max: L.C - 1, value: Math.min(p.channel | 0, L.C - 1), title: `Channel / class (0..${L.C - 1})`, onchange: e => upd("channel", Number(e.target.value) | 0) }),
        el("button", { text: "›", title: "Next channel", onclick: () => upd("channel", Math.min(L.C - 1, (p.channel | 0) + 1)) }));
    }
    if (L && L.C) {
      const d = dims(A).slice(-3);
      head.append(select(d.map((x, k) => [String(k), `ch axis ${x.axis} (${x.n})`]), String(L.ca),
        v => { S.channelAxis = Object.assign({}, S.channelAxis, { [A.name]: Number(v) }); save(); render(); }, { title: "Which axis holds channels / classes (the other two are rows, cols)" }));
    }
    if (L && L.extra.length) {
      L.extra.forEach((e, k) => head.append(el("span", { class: "lbl", text: `axis ${e.axis}` }),
        el("input", { type: "number", class: "num s", min: 0, max: e.n - 1, value: (p.idx || [])[k] | 0, title: `Index along axis ${e.axis} (0..${e.n - 1})`,
          onchange: ev => { p.idx = [...(p.idx || [])]; p.idx[k] = Number(ev.target.value) | 0; save(); render(); } })));
    }
    head.append(el("span", { class: "grow" }),
      el("button", { text: "◂", title: "Move left", disabled: i === 0, onclick: () => { S.panels.splice(i - 1, 0, S.panels.splice(i, 1)[0]); save(); render(); } }),
      el("button", { text: "▸", title: "Move right", disabled: i === S.panels.length - 1, onclick: () => { S.panels.splice(i + 1, 0, S.panels.splice(i, 1)[0]); save(); render(); } }),
      el("button", { text: "⧉", title: "Duplicate", onclick: () => { S.panels.splice(i + 1, 0, Object.assign({}, p, { id: seq++, idx: [...(p.idx || [])] })); save(); render(); } }),
      el("button", { text: "✕", title: "Remove", onclick: () => { S.panels.splice(i, 1); save(); render(); } }));

    const vp = el("div", { class: "vp" });
    const canvas = el("canvas", { class: S.smooth ? "" : "px" });
    const hl = el("div", { class: "hl" }), vl = el("div", { class: "vl" });
    vp.append(canvas, hl, vl);
    const foot = el("div", { class: "pfoot" });
    const readout = el("div", { class: "readout", text: " " });
    if (r.error && !r.kind) vp.append(el("div", { class: "err", text: r.error }));
    else {
      if (r.error) vp.append(el("div", { class: "err", text: r.error }));
      if (r.kind) {
        paint(r, canvas);
        const tr = S.transpose;
        vp.style.aspectRatio = `${tr ? r.H : r.W} / ${tr ? r.W : r.H}`;
      }
      if (S.legend) foot.append(legend(r));
      if (r.metrics) foot.append(metricsNode(r));
    }
    foot.append(readout);
    attachInteraction(vp, canvas, r);
    R.set(p.id, { r, vp, canvas, hl, vl, readout });
    const sub = r.kind ? `${r.H}×${r.W}${r.kind === "cont" ? ` · data range ${fmt(r.dmin)} … ${fmt(r.dmax)}` : ""}` : "";
    return el("div", { class: "panel" }, head, vp, foot, el("div", { class: "muted tiny", text: sub }));
  }

  function legend(r) {
    const box = el("div", { class: "legend" });
    if (r.kind === "labels") {
      const pal = classColors(S.discrete, r.n, S.discreteRev);
      const n = Math.min(r.n, 64);
      for (let k = 0; k < n; k++) box.append(el("span", { class: "sw" }, el("i", { style: `background:${rgb(pal[k])}` }), String(k)));
      if (r.n > n) box.append(el("span", { class: "muted", text: `… ${r.n} classes` }));
      if (r.labels.some(v => v < 0)) box.append(el("span", { class: "sw" }, el("i", { style: `background:${S.ignoreColor}` }), "ignored"));
    } else if (r.kind === "cont") {
      const l = lut(S.continuous, S.continuousRev), stops = [];
      for (let k = 0; k <= 10; k++) { const j = Math.round(k * 25.5) * 3; stops.push(`rgb(${l[j]},${l[j + 1]},${l[j + 2]}) ${k * 10}%`); }
      box.append(el("span", { text: fmt(r.vmin) }), el("span", { class: "grad", style: `background:linear-gradient(to right, ${stops.join(",")})` }), el("span", { text: fmt(r.vmax) }));
    } else if (r.kind === "errors") {
      let ok = 0, bad = 0, ign = 0;
      for (const e of r.err) e < 0 ? ign++ : (e ? ok++ : bad++);
      const tot = ok + bad;
      box.append(el("span", { class: "sw" }, el("i", { style: `background:${S.okColor}` }), `correct ${ok} (${pct(tot ? ok / tot : null)})`),
        el("span", { class: "sw" }, el("i", { style: `background:${S.badColor}` }), `wrong ${bad} (${pct(tot ? bad / tot : null)})`));
      if (ign) box.append(el("span", { class: "sw" }, el("i", { style: `background:${S.ignoreColor}` }), `ignored ${ign}`));
    }
    return box;
  }

  function metricsNode(r) {
    const m = r.metrics;
    const det = el("details", { class: "metrics" },
      el("summary", { text: `vs ${refName()}: pixel acc ${pct(m.acc)} · mIoU ${pct(m.miou)}` }));
    const t = el("table", {}, el("tr", {}, el("th", { text: "class" }), el("th", { text: "IoU" })));
    m.iou.forEach((v, k) => t.append(el("tr", {}, el("td", { text: String(k) }), el("td", { text: pct(v) }))));
    det.append(t, el("div", { class: "muted tiny", text: `${m.ok} / ${m.valid} valid pixels correct (${m.total - m.valid} ignored)` }));
    return det;
  }

  function render() {
    if (!F) return;
    fixPanels();
    R.clear();
    const grid = el("div", { class: "grid" });
    grid.style.gridTemplateColumns = S.cols === "auto" ? `repeat(auto-fill, minmax(${S.size}px, 1fr))` : `repeat(${S.cols}, minmax(0, 1fr))`;
    S.panels.forEach((p, i) => grid.append(panelNode(p, i)));
    if (!S.panels.length) grid.append(el("div", { class: "empty", text: "No image-like arrays (need ≥ 2 non-singleton dims)." }));
    app.replaceChildren(toolbar(), grid);
    applyZoom();
    applyHover();
  }

  // ==================================================================
  // Zoom / pan / hover (synchronized across panels)
  // ==================================================================
  function applyZoom() {
    for (const { canvas } of R.values()) canvas.style.transform = `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.s})`;
    applyHover();
  }
  let drag = null;
  function attachInteraction(vp, canvas, r) {
    vp.addEventListener("wheel", e => {
      e.preventDefault();
      const b = vp.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
      const ns = Math.min(128, Math.max(1, zoom.s * (e.deltaY < 0 ? 1.25 : 0.8))), f = ns / zoom.s;
      zoom = ns === 1 ? { s: 1, x: 0, y: 0 } : { s: ns, x: px - (px - zoom.x) * f, y: py - (py - zoom.y) * f };
      applyZoom();
    }, { passive: false });
    vp.addEventListener("mousedown", e => { if (e.button === 0) { drag = { x: e.clientX, y: e.clientY, zx: zoom.x, zy: zoom.y }; e.preventDefault(); } });
    vp.addEventListener("dblclick", () => { zoom = { s: 1, x: 0, y: 0 }; applyZoom(); });
    vp.addEventListener("mousemove", e => {
      if (!r.kind) return;
      const b = canvas.getBoundingClientRect();
      const cx = Math.floor((e.clientX - b.left) / b.width * canvas.width), cy = Math.floor((e.clientY - b.top) / b.height * canvas.height);
      if (cx < 0 || cy < 0 || cx >= canvas.width || cy >= canvas.height) { hover = null; applyHover(); return; }
      hover = S.transpose ? { y: cx, x: cy } : { y: cy, x: cx };
      applyHover();
    });
    vp.addEventListener("mouseleave", () => { hover = null; applyHover(); });
  }
  window.addEventListener("mousemove", e => {
    if (!drag) return;
    zoom = { s: zoom.s, x: drag.zx + e.clientX - drag.x, y: drag.zy + e.clientY - drag.y };
    applyZoom();
  });
  window.addEventListener("mouseup", () => { drag = null; });

  function describe(r, y, x) {
    const { A, L } = r, i = y * r.W + x, v = A.values, o = L.base + y * L.hs + x * L.ws;
    let s;
    switch (r.view) {
      case "labels": s = `class ${r.labels[i]}`; break;
      case "values": s = fmt(v[o]); break;
      case "threshold": s = `${fmt(v[o])} → ${r.labels[i]}`; break;
      case "channel": s = `ch ${r.channel}: ${fmt(v[o + r.channel * L.cs])}`; break;
      case "rgb": s = `(${[0, 1, 2].map(c => fmt(v[o + c * L.cs])).join(", ")})`; break;
      case "confidence": case "entropy": s = `${r.view} ${fmt(r.map[i])}`; break;
      default: s = r.labels ? `pred ${r.labels[i]}` : "";
    }
    if (L.C && r.view !== "rgb") {
      const top = Array.from({ length: L.C }, (_, c) => [c, v[o + c * L.cs]]).sort((a, b) => b[1] - a[1]).slice(0, 3);
      s += ` · top ${top.map(([c, q]) => `${c}:${fmt(q)}`).join(" ")}`;
    }
    if (r.kind === "errors") s += r.err[i] < 0 ? " · ignored" : (r.err[i] ? " · ✓" : " · ✗");
    const ref = refMap();
    if (ref && ref.name !== A.name && ref.H === r.H && ref.W === r.W) s += ` · ${ref.name} ${ref.map[i]}`;
    return s;
  }

  function applyHover() {
    const pos = document.getElementById("pos");
    if (pos) pos.textContent = hover ? `row ${hover.y}, col ${hover.x}` : "";
    for (const { r, vp, canvas, hl, vl, readout } of R.values()) {
      const inside = hover && r.kind && hover.y < r.H && hover.x < r.W;
      hl.style.display = vl.style.display = inside ? "block" : "none";
      readout.textContent = inside ? describe(r, hover.y, hover.x) : " ";
      if (!inside) continue;
      const b = canvas.getBoundingClientRect(), vb = vp.getBoundingClientRect();
      const cx = S.transpose ? hover.y : hover.x, cy = S.transpose ? hover.x : hover.y;
      vl.style.left = `${b.left - vb.left + (cx + 0.5) * b.width / canvas.width}px`;
      hl.style.top = `${b.top - vb.top + (cy + 0.5) * b.height / canvas.height}px`;
    }
  }

  window.addEventListener("keydown", e => {
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
    if (e.key === "ArrowLeft") vscode.postMessage({ type: "nav", delta: -1 });
    else if (e.key === "ArrowRight") vscode.postMessage({ type: "nav", delta: 1 });
    else if (e.key === "0") { zoom = { s: 1, x: 0, y: 0 }; applyZoom(); }
    else if (e.key === "t" || e.key === "T") set("transpose", !S.transpose);
    else return;
    e.preventDefault();
  });

  // ==================================================================
  // Messages
  // ==================================================================
  window.addEventListener("message", ev => {
    const msg = ev.data;
    if (msg.type === "error") {
      app.replaceChildren(el("div", { class: "empty err", text: `${msg.file}: ${msg.message}` }));
      return;
    }
    if (msg.type !== "data") return;
    if (!gotGlobal && msg.settings) { S = Object.assign({}, DEFAULTS, msg.settings); seq = 1 + Math.max(0, ...((S.panels || []).map(p => p.id || 0))); }
    gotGlobal = true;
    const prevShape = F && S.panels && S.panels.length ? JSON.stringify([...F.arrays.values()].map(a => a.shape)) : null;
    const arrays = new Map();
    for (const a of msg.arrays) {
      const A = Object.assign({}, a);
      if (!A.error && A.data) {
        try { A.values = decode(A); } catch (err) { A.error = String(err.message || err); }
        A.isInt = /[biu]\d$/.test(A.dtype);
      }
      delete A.data;
      arrays.set(A.name, A);
    }
    F = { file: msg.file, dir: msg.dir, index: msg.index, total: msg.total, bytes: msg.bytes, arrays };
    refCache = null;
    if (msg.reason === "open" || prevShape !== JSON.stringify([...arrays.values()].map(a => a.shape))) zoom = { s: 1, x: 0, y: 0 };
    render();
    save();
  });

  vscode.postMessage({ type: "ready" });
})();
