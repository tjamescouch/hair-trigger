/**
 * Shared helpers for the JS-vs-SEL differential tests (sel_rules_diff.mjs, sel_aim_diff.mjs): a seeded RNG, a minimal
 * .npz reader/writer (stored zip of little-endian float64 .npy), finding the sel2metal binary, and a check that the
 * binary divides exactly.
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateRawSync } from "node:zlib";

const HERE = dirname(fileURLToPath(import.meta.url));

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- minimal .npz (stored zip of little-endian float64 .npy) ---------------------------------------------------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function npyBytes(f64, shape) {
  let header = `{'descr': '<f8', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  header += " ".repeat((64 - ((10 + header.length + 1) % 64)) % 64) + "\n";
  const head = Buffer.alloc(10);
  head.write("\x93NUMPY", 0, "latin1");
  head[6] = 1;
  head[7] = 0;
  head.writeUInt16LE(header.length, 8);
  return Buffer.concat([head, Buffer.from(header, "latin1"), Buffer.from(f64.buffer, f64.byteOffset, f64.byteLength)]);
}
export function writeNpz(path, arrays) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const [name, { data, shape }] of Object.entries(arrays)) {
    const body = npyBytes(data, shape);
    const fname = Buffer.from(`${name}.npy`, "latin1");
    const crc = crc32(body);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(body.length, 18);
    local.writeUInt32LE(body.length, 22);
    local.writeUInt16LE(fname.length, 26);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(body.length, 20);
    central.writeUInt32LE(body.length, 24);
    central.writeUInt16LE(fname.length, 28);
    central.writeUInt32LE(offset, 42);
    locals.push(local, fname, body);
    centrals.push(central, fname);
    offset += 30 + fname.length + body.length;
  }
  const cd = Buffer.concat(centrals);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(centrals.length / 2, 8);
  end.writeUInt16LE(centrals.length / 2, 10);
  end.writeUInt32LE(cd.length, 12);
  end.writeUInt32LE(offset, 16);
  writeFileSync(path, Buffer.concat([...locals, cd, end]));
}
export function readNpz(path) {
  const buf = readFileSync(path);
  let e = buf.length - 22;
  while (e >= 0 && buf.readUInt32LE(e) !== 0x06054b50) e--;
  if (e < 0) throw new Error(`${path}: not a zip file`);
  const count = buf.readUInt16LE(e + 10);
  let p = buf.readUInt32LE(e + 16);
  const out = {};
  for (let i = 0; i < count; i++) {
    if (buf.readUInt32LE(p) !== 0x02014b50) throw new Error(`${path}: bad central directory`);
    const method = buf.readUInt16LE(p + 10);
    const csize = buf.readUInt32LE(p + 20);
    const nlen = buf.readUInt16LE(p + 28);
    const xlen = buf.readUInt16LE(p + 30);
    const clen = buf.readUInt16LE(p + 32);
    const lo = buf.readUInt32LE(p + 42);
    const name = buf.toString("latin1", p + 46, p + 46 + nlen).replace(/\.npy$/, "");
    const dataStart = lo + 30 + buf.readUInt16LE(lo + 26) + buf.readUInt16LE(lo + 28);
    const raw = buf.subarray(dataStart, dataStart + csize);
    const npy = method === 0 ? raw : inflateRawSync(raw);
    const hlen = npy[6] === 1 ? npy.readUInt16LE(8) : npy.readUInt32LE(8);
    const hoff = npy[6] === 1 ? 10 : 12;
    const header = npy.toString("latin1", hoff, hoff + hlen);
    const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
    const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map((q) => q.trim()).filter(Boolean).map(Number);
    const n = shape.reduce((a, b) => a * b, 1);
    const body = npy.subarray(hoff + hlen);
    const data = new Float64Array(n);
    if (descr === "<f8") for (let k = 0; k < n; k++) data[k] = body.readDoubleLE(k * 8);
    else if (descr === "<f4") for (let k = 0; k < n; k++) data[k] = body.readFloatLE(k * 4);
    else throw new Error(`${path}: ${name} has unsupported dtype ${descr}`);
    out[name] = { data, shape };
    p += 46 + nlen + xlen + clen;
  }
  return out;
}

export function findSel2Metal(explicit = null) {
  const candidates = [explicit, process.env.SEL2METAL, join(HERE, "..", "..", "..", "sel2metal", "build", "sel2metal")].filter(Boolean);
  for (const c of candidates) if (existsSync(c)) return c;
  try {
    return execFileSync("which", ["sel2metal"], { encoding: "utf8" }).trim() || null;
  } catch {
    return null;
  }
}

/**
 * Preflight: does this sel2metal build divide exactly (IEEE float64)? Builds before the fix in sel2metal branch
 * `fix/cpu-exact-division` used vDSP_vdivD on the cpu backend, which is 1 ulp off for about a quarter of k / 100
 * (measured), so `toFixed(2)` positions (z, y) cannot match. Returns null if exact, else a message.
 */
export function checkExactDivision(sel2metal, backend = "cpu") {
  const dir = mkdtempSync(join(tmpdir(), "ht-sel-div-"));
  try {
    const rng = mulberry32(12345);
    const k = Float64Array.from({ length: 1000 }, () => Math.round(rng() * 28000 - 14000));
    writeNpz(join(dir, "in.npz"), { k: { data: k, shape: [k.length] } });
    writeFileSync(join(dir, "div.sel"), "q[i] = k[i] / 100\n");
    execFileSync(sel2metal, ["run", join(dir, "div.sel"), "q", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")], { stdio: ["ignore", "pipe", "pipe"] });
    const q = readNpz(join(dir, "out.npz")).q.data;
    let bad = 0;
    // Within float64 rounding (a few ulps) counts as exact enough: the rules diff compares with VALUE_TOL = 1e-9.
    // Anything larger means division is broken, not merely rounded differently.
    for (let i = 0; i < k.length; i++) if (Math.abs(q[i] - k[i] / 100) > 1e-12 * Math.max(1, Math.abs(k[i] / 100))) bad += 1;
    return bad ? `${sel2metal} (backend ${backend}) divides wrongly: k / 100 is off by more than float64 rounding for ${bad} of ${k.length} values.` : null;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

