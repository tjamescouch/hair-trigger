/**
 * Binary framing for sim-net. Works in Node and the browser (no Node APIs).
 *
 * Frame: magic u32 | type u8 | reqId u32 | jsonLen u32 | json | blobLen u32 | blob
 */

import { SIMNET_MAGIC } from "./constants.mjs";

const MAGIC_U32 = 0x4854534e; // 'HTSN'
const te = new TextEncoder();
const td = new TextDecoder();

export function encodeFrame(type, reqId, json = {}, blob = null) {
  const jsonBytes = te.encode(JSON.stringify(json ?? {}));
  const blobBytes = blob
    ? blob instanceof Uint8Array
      ? blob
      : new Uint8Array(blob.buffer, blob.byteOffset, blob.byteLength)
    : new Uint8Array(0);
  const out = new Uint8Array(4 + 1 + 4 + 4 + jsonBytes.length + 4 + blobBytes.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, MAGIC_U32);
  dv.setUint8(4, type);
  dv.setUint32(5, reqId >>> 0);
  dv.setUint32(9, jsonBytes.length);
  out.set(jsonBytes, 13);
  dv.setUint32(13 + jsonBytes.length, blobBytes.length);
  out.set(blobBytes, 17 + jsonBytes.length);
  return out;
}

export function decodeFrame(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (u8.byteLength < 17) throw new Error("sim-net frame too short");
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (dv.getUint32(0) !== MAGIC_U32) throw new Error("sim-net bad magic");
  const type = dv.getUint8(4);
  const reqId = dv.getUint32(5);
  const jsonLen = dv.getUint32(9);
  if (13 + jsonLen + 4 > u8.byteLength) throw new Error("sim-net truncated json");
  const json = JSON.parse(td.decode(u8.subarray(13, 13 + jsonLen)));
  const blobLen = dv.getUint32(13 + jsonLen);
  const blobOff = 17 + jsonLen;
  if (blobOff + blobLen > u8.byteLength) throw new Error("sim-net truncated blob");
  const blob = u8.subarray(blobOff, blobOff + blobLen);
  return { type, reqId, json, blob };
}

export function concatF64(arrays) {
  let n = 0;
  for (const a of arrays) n += a.length;
  const out = new Float64Array(n);
  let o = 0;
  for (const a of arrays) {
    out.set(a, o);
    o += a.length;
  }
  return new Uint8Array(out.buffer);
}

export function splitF64(blob, lengths) {
  const f = new Float64Array(blob.buffer, blob.byteOffset, blob.byteLength / 8);
  const out = [];
  let o = 0;
  for (const n of lengths) {
    out.push(f.slice(o, o + n));
    o += n;
  }
  return out;
}

export function concatF32(arrays) {
  let n = 0;
  for (const a of arrays) n += a.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const a of arrays) {
    out.set(a, o);
    o += a.length;
  }
  return new Uint8Array(out.buffer);
}

export function splitF32(blob, lengths) {
  const f = new Float32Array(blob.buffer, blob.byteOffset, blob.byteLength / 4);
  const out = [];
  let o = 0;
  for (const n of lengths) {
    out.push(f.slice(o, o + n));
    o += n;
  }
  return out;
}

export { SIMNET_MAGIC };
