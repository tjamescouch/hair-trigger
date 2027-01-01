/**
 * Browser client for the Hair Trigger sim-net. Uses the same binary protocol as
 * the Node peers. Auto-tries localhost; accepts ?simnet=ws://host:port.
 * If nothing answers, the game stays on the local aim worker / GPU fluid path.
 */

import { MSG, SIMNET_DEFAULT_URL } from "../engine/sim-net/constants.mjs";
import { decodeFrame, encodeFrame, concatF64, splitF64, concatF32, splitF32 } from "../engine/sim-net/protocol.mjs";

function wsUrlFromPage() {
  if (typeof location === "undefined") return SIMNET_DEFAULT_URL;
  const q = new URLSearchParams(location.search);
  const fromQuery = q.get("simnet");
  if (fromQuery) return fromQuery;
  try {
    const stored = localStorage.getItem("ht_simnet_url");
    if (stored) return stored;
  } catch {}
  return SIMNET_DEFAULT_URL;
}

function sendAndWait(ws, type, reqId, json, blob, expectType, timeoutMs) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => { cleanup(); reject(new Error("sim-net timeout")); }, timeoutMs);
    const onMsg = (ev) => {
      try {
        const raw = ev.data instanceof ArrayBuffer ? new Uint8Array(ev.data) : ev.data;
        const frame = decodeFrame(raw);
        if (frame.reqId !== reqId) return;
        cleanup();
        if (frame.type === MSG.ERR) reject(new Error(frame.json.error || "peer error"));
        else if (frame.type !== expectType) reject(new Error("unexpected reply"));
        else resolve(frame);
      } catch (err) {
        cleanup();
        reject(err);
      }
    };
    const onClose = () => { cleanup(); reject(new Error("peer closed")); };
    const cleanup = () => {
      clearTimeout(t);
      ws.removeEventListener("message", onMsg);
      ws.removeEventListener("close", onClose);
    };
    ws.addEventListener("message", onMsg);
    ws.addEventListener("close", onClose);
    ws.send(encodeFrame(type, reqId, json, blob));
  });
}

export async function connectBrowserSimNet({ url = null, timeoutMs = 600 } = {}) {
  const target = url || wsUrlFromPage();
  let ws;
  try {
    ws = await new Promise((resolve, reject) => {
      const sock = new WebSocket(target);
      sock.binaryType = "arraybuffer";
      const t = setTimeout(() => { try { sock.close(); } catch {} reject(new Error("timeout")); }, timeoutMs);
      sock.addEventListener("open", () => { clearTimeout(t); resolve(sock); });
      sock.addEventListener("error", () => { clearTimeout(t); reject(new Error("connect failed")); });
    });
  } catch {
    return null;
  }
  let req = 1;
  try {
    await sendAndWait(ws, MSG.HELLO, req++, { v: 1 }, null, MSG.HELLO_ACK, timeoutMs);
  } catch {
    try { ws.close(); } catch {}
    return null;
  }
  const session = {
    url: target,
    ready: true,
    ws,
    async solveAim(args) {
      const id = req++;
      const frame = await sendAndWait(ws, MSG.AIM, id, { args }, null, MSG.AIM_OK, 8000);
      return frame.json.aim;
    },
    async solveAimBatch(batch) {
      const id = req++;
      const frame = await sendAndWait(ws, MSG.AIM_BATCH, id, { batch }, null, MSG.AIM_BATCH_OK, 20000);
      return frame.json.aims;
    },
    async stepSwe(s, b, dtDx) {
      const id = req++;
      const n = s.NX * s.NZ;
      const frame = await sendAndWait(
        ws, MSG.SWE_STEP, id,
        { NX: s.NX, NZ: s.NZ, dtDx },
        concatF64([s.h, s.qx, s.qz, b]),
        MSG.SWE_OK, 8000,
      );
      const [h, qx, qz] = splitF64(frame.blob, [n, n, n]);
      return { NX: s.NX, NZ: s.NZ, h, qx, qz };
    },
    async stepCloud(prev, opts) {
      const id = req++;
      const N = opts.N ?? 128;
      const frame = await sendAndWait(ws, MSG.CLOUD_STEP, id, { ...opts, N }, concatF32([prev]), MSG.CLOUD_OK, 8000);
      const [next] = splitF32(frame.blob, [N * N * 4]);
      return next;
    },
    close() {
      session.ready = false;
      try { ws.close(); } catch {}
    },
  };
  ws.addEventListener("close", () => { session.ready = false; });
  return session;
}
