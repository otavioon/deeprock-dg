// Minimal .npy / .npz reader (no dependencies besides Node's zlib).
//
// parseNpy(bytes)  -> { dtype, shape, fortran, data: Uint8Array }   (raw little/big-endian bytes)
// parseNpz(bytes)  -> [{ name, ...parseNpy }]                       (zip of .npy files, stored or deflated)
// parseFile(name, bytes) -> [{ name, ... }]                          (dispatch on extension)
//
// Arrays whose dtype cannot be shown (objects, strings, structured) are returned with
// `error` set and no data.
"use strict";
const zlib = require("zlib");

const MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]; // \x93NUMPY
const SUPPORTED = /^[<>|=]?(b1|[iu][1248]|f[248])$/;

function parseHeader(text) {
  const descr = /'descr'\s*:\s*'([^']*)'/.exec(text);
  const fortran = /'fortran_order'\s*:\s*(True|False)/.exec(text);
  const shape = /'shape'\s*:\s*\(([^)]*)\)/.exec(text);
  if (!descr || !fortran || !shape) {
    const m = /'descr'\s*:\s*(\[.*?\])/.exec(text);
    if (m) return { dtype: m[1], fortran: false, shape: [], structured: true };
    throw new Error(`cannot parse npy header: ${text.trim()}`);
  }
  const dims = shape[1].split(",").map(s => s.trim()).filter(Boolean).map(Number);
  return { dtype: descr[1], fortran: fortran[1] === "True", shape: dims };
}

function parseNpy(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  for (let i = 0; i < MAGIC.length; i++) if (u8[i] !== MAGIC[i]) throw new Error("not a .npy file (bad magic)");
  const major = u8[6];
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const hstart = major === 1 ? 10 : 12;
  const header = Buffer.from(u8.subarray(hstart, hstart + hlen)).toString(major >= 3 ? "utf8" : "latin1");
  const h = parseHeader(header);
  const size = h.shape.reduce((a, b) => a * b, 1);
  const out = { dtype: h.dtype, shape: h.shape, fortran: h.fortran, size };
  if (h.structured || !SUPPORTED.test(h.dtype)) {
    out.error = `dtype ${h.dtype} is not supported by the viewer`;
    return out;
  }
  const itemsize = Number(h.dtype.slice(-1));
  const start = hstart + hlen;
  const need = size * itemsize;
  if (start + need > u8.byteLength) throw new Error(`truncated .npy: need ${need} bytes, have ${u8.byteLength - start}`);
  // Copy into a fresh, aligned buffer (typed-array views need alignment).
  out.data = new Uint8Array(need);
  out.data.set(u8.subarray(start, start + need));
  return out;
}

// --- zip -------------------------------------------------------------------
function findEocd(dv) {
  const min = Math.max(0, dv.byteLength - 22 - 0xffff);
  for (let i = dv.byteLength - 22; i >= min; i--) if (dv.getUint32(i, true) === 0x06054b50) return i;
  throw new Error("not a zip/npz file (no end-of-central-directory record)");
}

function zipEntries(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const eocd = findEocd(dv);
  let count = dv.getUint16(eocd + 10, true);
  let cdOffset = dv.getUint32(eocd + 16, true);
  if (count === 0xffff || cdOffset === 0xffffffff) {           // zip64
    const loc = eocd - 20;
    if (loc >= 0 && dv.getUint32(loc, true) === 0x07064b50) {
      const z64 = Number(dv.getBigUint64(loc + 8, true));
      count = Number(dv.getBigUint64(z64 + 32, true));
      cdOffset = Number(dv.getBigUint64(z64 + 48, true));
    }
  }
  const entries = [];
  let p = cdOffset;
  for (let k = 0; k < count; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error("corrupt zip central directory");
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true);
    let usize = dv.getUint32(p + 24, true);
    const nlen = dv.getUint16(p + 28, true), xlen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
    let local = dv.getUint32(p + 42, true);
    const name = Buffer.from(u8.subarray(p + 46, p + 46 + nlen)).toString("utf8");
    // zip64 extra field: only the fields that are 0xFFFFFFFF are present, in this order
    let x = p + 46 + nlen;
    const xend = x + xlen;
    while (x + 4 <= xend) {
      const id = dv.getUint16(x, true), len = dv.getUint16(x + 2, true);
      if (id === 0x0001) {
        let q = x + 4;
        if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (local === 0xffffffff) { local = Number(dv.getBigUint64(q, true)); q += 8; }
      }
      x += 4 + len;
    }
    entries.push({ name, method, csize, usize, local });
    p += 46 + nlen + xlen + clen;
  }
  return { dv, entries };
}

function readEntry(u8, dv, e) {
  if (dv.getUint32(e.local, true) !== 0x04034b50) throw new Error(`corrupt local header for ${e.name}`);
  const nlen = dv.getUint16(e.local + 26, true), xlen = dv.getUint16(e.local + 28, true);
  const start = e.local + 30 + nlen + xlen;
  const raw = u8.subarray(start, start + e.csize);
  if (e.method === 0) return raw;
  if (e.method === 8) return new Uint8Array(zlib.inflateRawSync(raw));
  throw new Error(`unsupported zip compression method ${e.method} for ${e.name}`);
}

function parseNpz(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const { dv, entries } = zipEntries(u8);
  const out = [];
  for (const e of entries) {
    if (e.name.endsWith("/")) continue;
    const name = e.name.replace(/\.npy$/, "");
    try {
      out.push({ name, ...parseNpy(readEntry(u8, dv, e)) });
    } catch (err) {
      out.push({ name, dtype: "?", shape: [], size: 0, error: String(err.message || err) });
    }
  }
  return out;
}

function parseFile(fileName, buf) {
  if (/\.npz$/i.test(fileName)) return parseNpz(buf);
  const base = fileName.split(/[\\/]/).pop().replace(/\.npy$/i, "");
  return [{ name: base, ...parseNpy(buf) }];
}

module.exports = { parseNpy, parseNpz, parseFile };
