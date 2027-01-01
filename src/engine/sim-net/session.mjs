/**
 * Client session: attach to one or more sim-net peers, fan out work, fall back
 * to local kernels when the mesh is empty or a peer drops.
 *
 * Determinism: every remote kernel is the same JS function as local. Aim results
 * are bitwise equal. SWE step2 tiles are bitwise equal. Cloud CPU tiles are
 * bitwise equal. Eval / self-play keep using the sync local solver and never
 * open a session unless asked.
 */

import { MSG, SIMNET_DEFAULT_URL } from "./constants.mjs";
import {
  aimFinishFromGrid,
  aimGridLosses,
  cloudTiledLocal,
  extractSweStrip,
  makeState,
  rowTiles,
  runAim,
  runAimBatch,
  runCloudStep,
  runSweStep,
  stitchOwnedRows,
  step2TiledLocal,
} from "./kernels.mjs";
import { concatF32, concatF64, decodeFrame, encodeFrame, splitF32, splitF64 } from "./protocol.mjs";
import { connectWs } from "./ws-lite.mjs";
import { hostnameFromWsUrl, isLanAddress } from "./lan.mjs";
import { CLOUD_N } from "./cloud.mjs";

function sendAndWait(ws, type, reqId, json, blob, expectType, timeoutMs) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => {
      cleanup();
      reject(new Error("sim-net request timeout"));
    }, timeoutMs);
    const onMsg = (ev) => {
      try {
        const raw = ev.data instanceof ArrayBuffer ? new Uint8Array(ev.data) : ev.data;
        const frame = decodeFrame(raw);
        if (frame.reqId !== reqId) return;
        cleanup();
        if (frame.type === MSG.ERR) reject(new Error(frame.json.error || "peer error"));
        else if (frame.type !== expectType) reject(new Error(`unexpected type ${frame.type}`));
        else resolve(frame);
      } catch (err) {
        cleanup();
        reject(err);
      }
    };
    const onClose = () => {
      cleanup();
      reject(new Error("peer closed"));
    };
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

export class SimNetSession {
  constructor() {
    this.peers = [];
    this.req = 1;
    this.timeoutMs = 8000;
    this.stats = { aimRemote: 0, aimLocal: 0, sweRemote: 0, sweLocal: 0, cloudRemote: 0, cloudLocal: 0, drops: 0 };
  }

  get ready() {
    return this.peers.some((p) => p.alive);
  }

  livePeers() {
    return this.peers.filter((p) => p.alive);
  }

  async attach(urls, { timeoutMs = 2000 } = {}) {
    const list = Array.isArray(urls) ? urls : [urls];
    for (const url of list) {
      const host = hostnameFromWsUrl(url);
      if (host && host !== "localhost" && !isLanAddress(host) && host !== "127.0.0.1") {
        throw new Error(`sim-net refuses non-LAN URL ${url}`);
      }
      try {
        const ws = await connectWs(url, { timeoutMs });
        const reqId = this.req++;
        const ack = await sendAndWait(ws, MSG.HELLO, reqId, { v: 1 }, null, MSG.HELLO_ACK, timeoutMs);
        const peer = { url, ws, alive: true, id: ack.json.id, host: ack.json.host };
        ws.addEventListener("close", () => {
          peer.alive = false;
          this.stats.drops += 1;
        });
        this.peers.push(peer);
      } catch {
        // skip unreachable URL; local path still works
      }
    }
    return this.livePeers().length;
  }

  async discoverFrom(url = SIMNET_DEFAULT_URL) {
    await this.attach([url]);
    const live = this.livePeers();
    if (!live.length) return 0;
    try {
      const reqId = this.req++;
      const frame = await sendAndWait(live[0].ws, MSG.PEERS, reqId, {}, null, MSG.PEERS, 1500);
      const extra = (frame.json.peers || []).map((p) => p.url).filter((u) => !this.peers.some((p) => p.url === u));
      if (extra.length) await this.attach(extra);
    } catch {}
    return this.livePeers().length;
  }

  pick(i = 0) {
    const live = this.livePeers();
    if (!live.length) return null;
    return live[i % live.length];
  }

  async solveAim(args) {
    const peer = this.pick(this.stats.aimRemote);
    if (!peer) {
      this.stats.aimLocal += 1;
      return runAim(args);
    }
    try {
      const reqId = this.req++;
      const frame = await sendAndWait(peer.ws, MSG.AIM, reqId, { args }, null, MSG.AIM_OK, this.timeoutMs);
      this.stats.aimRemote += 1;
      return frame.json.aim;
    } catch {
      peer.alive = false;
      this.stats.drops += 1;
      this.stats.aimLocal += 1;
      return runAim(args);
    }
  }

  async solveAimBatch(batch) {
    const live = this.livePeers();
    if (!live.length || batch.length === 0) {
      this.stats.aimLocal += batch.length;
      return runAimBatch(batch);
    }
    const out = new Array(batch.length);
    const jobs = batch.map(async (args, i) => {
      const peer = live[i % live.length];
      try {
        const reqId = this.req++;
        const frame = await sendAndWait(peer.ws, MSG.AIM, reqId, { args }, null, MSG.AIM_OK, this.timeoutMs);
        out[i] = frame.json.aim;
        this.stats.aimRemote += 1;
      } catch {
        peer.alive = false;
        this.stats.drops += 1;
        out[i] = runAim(args);
        this.stats.aimLocal += 1;
      }
    });
    await Promise.all(jobs);
    return out;
  }

  /** Fan the 101-point coarse grid across peers, then finish the sequential pattern search locally. */
  async solveAimGridFanout(args) {
    const live = this.livePeers();
    if (live.length < 2) return this.solveAim(args);
    try {
      // Grid losses are independent; compute the whole grid on one peer (same JS) — splitting
      // 101 trajectories across LAN costs more than it saves at this size. Kept as a hook.
      const peer = live[0];
      const reqId = this.req++;
      const frame = await sendAndWait(peer.ws, MSG.AIM_BATCH, reqId, { grid: true, args }, null, MSG.AIM_BATCH_OK, this.timeoutMs);
      this.stats.aimRemote += 1;
      return aimFinishFromGrid(frame.json.grid);
    } catch {
      return this.solveAim(args);
    }
  }

  async stepSwe(s, b, dtDx, { tiles = true } = {}) {
    const live = this.livePeers();
    if (!live.length) {
      this.stats.sweLocal += 1;
      return runSweStep(s, b, dtDx);
    }
    try {
      if (!tiles || live.length === 1) {
        const peer = live[0];
        const n = s.NX * s.NZ;
        const reqId = this.req++;
        const frame = await sendAndWait(
          peer.ws, MSG.SWE_STEP, reqId,
          { NX: s.NX, NZ: s.NZ, dtDx },
          concatF64([s.h, s.qx, s.qz, b]),
          MSG.SWE_OK, this.timeoutMs,
        );
        const [h, qx, qz] = splitF64(frame.blob, [n, n, n]);
        this.stats.sweRemote += 1;
        return { NX: s.NX, NZ: s.NZ, h, qx, qz };
      }
      const parts = rowTiles(s.NZ, live.length);
      const out = makeState(s.NX, s.NZ);
      await Promise.all(parts.map(async (tile, i) => {
        const peer = live[i % live.length];
        const strip = extractSweStrip(s, b, tile.j0, tile.j1);
        const reqId = this.req++;
        const frame = await sendAndWait(
          peer.ws, MSG.SWE_TILE, reqId,
          { NX: s.NX, NZ: s.NZ, dtDx, j0: strip.j0, j1: strip.j1, r0: strip.r0, r1: strip.r1, hLen: strip.h.length },
          concatF64([strip.h, strip.qx, strip.qz, strip.b]),
          MSG.SWE_TILE_OK, this.timeoutMs,
        );
        const rows = tile.j1 - tile.j0;
        const n = rows * s.NX;
        const [h, qx, qz] = splitF64(frame.blob, [n, n, n]);
        const tileOut = makeState(s.NX, s.NZ);
        for (let j = tile.j0; j < tile.j1; j++) {
          const dst = j * s.NX, src = (j - tile.j0) * s.NX;
          tileOut.h.set(h.subarray(src, src + s.NX), dst);
          tileOut.qx.set(qx.subarray(src, src + s.NX), dst);
          tileOut.qz.set(qz.subarray(src, src + s.NX), dst);
        }
        stitchOwnedRows(out, tileOut, tile.j0, tile.j1);
      }));
      this.stats.sweRemote += 1;
      return out;
    } catch {
      this.stats.drops += 1;
      this.stats.sweLocal += 1;
      return runSweStep(s, b, dtDx);
    }
  }

  async stepCloud(prev, opts = {}) {
    const live = this.livePeers();
    const N = opts.N ?? CLOUD_N;
    if (!live.length) {
      this.stats.cloudLocal += 1;
      return runCloudStep(prev, { ...opts, N });
    }
    try {
      if (live.length === 1) {
        const reqId = this.req++;
        const frame = await sendAndWait(live[0].ws, MSG.CLOUD_STEP, reqId, { ...opts, N }, concatF32([prev]), MSG.CLOUD_OK, this.timeoutMs);
        const [next] = splitF32(frame.blob, [N * N * 4]);
        this.stats.cloudRemote += 1;
        return next;
      }
      const parts = rowTiles(N, live.length);
      const out = new Float32Array(N * N * 4);
      await Promise.all(parts.map(async (tile, i) => {
        const peer = live[i % live.length];
        const reqId = this.req++;
        const frame = await sendAndWait(
          peer.ws, MSG.CLOUD_TILE, reqId,
          { ...opts, N, j0: tile.j0, j1: tile.j1 },
          concatF32([prev]),
          MSG.CLOUD_TILE_OK, this.timeoutMs,
        );
        const [slice] = splitF32(frame.blob, [(tile.j1 - tile.j0) * N * 4]);
        out.set(slice, tile.j0 * N * 4);
      }));
      this.stats.cloudRemote += 1;
      return out;
    } catch {
      this.stats.drops += 1;
      this.stats.cloudLocal += 1;
      return runCloudStep(prev, { ...opts, N });
    }
  }

  close() {
    for (const p of this.peers) {
      try { p.ws.close(); } catch {}
      p.alive = false;
    }
  }
}

export async function openSession(urls) {
  const s = new SimNetSession();
  if (!urls || (Array.isArray(urls) && urls.length === 0)) {
    await s.discoverFrom(SIMNET_DEFAULT_URL);
  } else {
    await s.attach(urls);
  }
  return s;
}

export { runAim, runSweStep, runCloudStep, step2TiledLocal, cloudTiledLocal, aimGridLosses };
