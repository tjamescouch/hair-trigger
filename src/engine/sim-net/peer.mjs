#!/usr/bin/env node
/**
 * Hair Trigger sim-net peer. One process per machine. No coordinator.
 *
 *   node src/engine/sim-net/peer.mjs
 *   node src/engine/sim-net/peer.mjs --port 41772 --no-discovery
 *
 * Same command on macOS and Windows (Node 21+).
 */

import { randomBytes } from "node:crypto";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { MSG, SIMNET_VERSION, SIMNET_WS_PORT } from "./constants.mjs";
import { startDiscovery } from "./discovery.mjs";
import {
  aimGridLosses,
  inflateSweStrip,
  runAim,
  runAimBatch,
  runCloudStep,
  runSweStep,
  step2OwnedRows,
} from "./kernels.mjs";
import { concatF32, concatF64, decodeFrame, encodeFrame, splitF32, splitF64 } from "./protocol.mjs";
import { startWsServer } from "./ws-lite.mjs";
import { stepCloudField } from "./cloud.mjs";

function argVal(name, fallback) {
  const i = process.argv.indexOf(name);
  if (i >= 0 && process.argv[i + 1]) return process.argv[i + 1];
  return fallback;
}

export async function startPeer({
  port = SIMNET_WS_PORT,
  discovery = true,
  id = randomBytes(8).toString("hex"),
} = {}) {
  const conns = new Set();
  let disco = null;

  const handle = (conn, raw) => {
    let frame;
    try {
      frame = decodeFrame(raw instanceof Uint8Array ? raw : new Uint8Array(raw));
    } catch (err) {
      conn.send(encodeFrame(MSG.ERR, 0, { error: String(err.message || err) }));
      return;
    }
    const { type, reqId, json, blob } = frame;
    try {
      if (type === MSG.HELLO) {
        conn.send(encodeFrame(MSG.HELLO_ACK, reqId, {
          v: SIMNET_VERSION,
          id,
          host: os.hostname(),
          cpus: os.cpus()?.length ?? 1,
          kernels: ["aim", "swe2", "cloud"],
        }));
        return;
      }
      if (type === MSG.PING) {
        conn.send(encodeFrame(MSG.PONG, reqId, { t: json.t ?? Date.now() }));
        return;
      }
      if (type === MSG.PEERS) {
        conn.send(encodeFrame(MSG.PEERS, reqId, { peers: disco ? disco.list() : [] }));
        return;
      }
      if (type === MSG.AIM) {
        const aim = runAim(json.args);
        conn.send(encodeFrame(MSG.AIM_OK, reqId, { aim }));
        return;
      }
      if (type === MSG.AIM_BATCH) {
        if (json.grid) {
          const grid = aimGridLosses(json.args);
          conn.send(encodeFrame(MSG.AIM_BATCH_OK, reqId, { grid }));
          return;
        }
        const aims = runAimBatch(json.batch);
        conn.send(encodeFrame(MSG.AIM_BATCH_OK, reqId, { aims }));
        return;
      }
      if (type === MSG.SWE_STEP) {
        const NX = json.NX, NZ = json.NZ;
        const n = NX * NZ;
        const [h, qx, qz, b] = splitF64(blob, [n, n, n, n]);
        const next = runSweStep({ NX, NZ, h, qx, qz }, b, json.dtDx);
        conn.send(encodeFrame(MSG.SWE_OK, reqId, { NX, NZ }, concatF64([next.h, next.qx, next.qz])));
        return;
      }
      if (type === MSG.SWE_TILE) {
        const [h, qx, qz, b] = splitF64(blob, [json.hLen, json.hLen, json.hLen, json.hLen]);
        const strip = { NX: json.NX, NZ: json.NZ, j0: json.j0, j1: json.j1, r0: json.r0, r1: json.r1, h, qx, qz, b };
        const { s, b: bed } = inflateSweStrip(strip);
        const next = step2OwnedRows(s, bed, json.dtDx, json.j0, json.j1);
        const NX = json.NX;
        const rows = json.j1 - json.j0;
        const oh = new Float64Array(rows * NX);
        const oqx = new Float64Array(rows * NX);
        const oqz = new Float64Array(rows * NX);
        for (let j = json.j0; j < json.j1; j++) {
          const src = j * NX, dst = (j - json.j0) * NX;
          oh.set(next.h.subarray(src, src + NX), dst);
          oqx.set(next.qx.subarray(src, src + NX), dst);
          oqz.set(next.qz.subarray(src, src + NX), dst);
        }
        conn.send(encodeFrame(MSG.SWE_TILE_OK, reqId, { j0: json.j0, j1: json.j1, NX }, concatF64([oh, oqx, oqz])));
        return;
      }
      if (type === MSG.CLOUD_STEP) {
        const N = json.N;
        const [prev] = splitF32(blob, [N * N * 4]);
        const next = runCloudStep(prev, json);
        conn.send(encodeFrame(MSG.CLOUD_OK, reqId, { N }, concatF32([next])));
        return;
      }
      if (type === MSG.CLOUD_TILE) {
        const N = json.N;
        const [prev] = splitF32(blob, [N * N * 4]);
        const out = new Float32Array(N * N * 4);
        stepCloudField(prev, { ...json, out });
        const rows = json.j1 - json.j0;
        const slice = out.subarray(json.j0 * N * 4, json.j1 * N * 4);
        conn.send(encodeFrame(MSG.CLOUD_TILE_OK, reqId, { j0: json.j0, j1: json.j1, N, rows }, concatF32([slice])));
        return;
      }
      conn.send(encodeFrame(MSG.ERR, reqId, { error: `unknown type ${type}` }));
    } catch (err) {
      conn.send(encodeFrame(MSG.ERR, reqId, { error: String(err?.message || err) }));
    }
  };

  const { server, port: bound } = await startWsServer({
    port,
    onConnection(conn) {
      conns.add(conn);
      conn.onmessage = (data) => handle(conn, data);
      conn.onclose = () => conns.delete(conn);
    },
  });

  if (discovery) {
    try {
      disco = await startDiscovery({ id, wsPort: bound });
    } catch (err) {
      console.warn(`[sim-net] discovery unavailable (${err.message}); peer still accepts direct URLs`);
    }
  }

  const url = `ws://127.0.0.1:${bound}`;
  return {
    id,
    port: bound,
    url,
    discovery: disco,
    async close() {
      if (disco) disco.stop();
      for (const c of conns) c.close();
      await new Promise((r) => server.close(r));
    },
  };
}

const isMain = Boolean(process.argv[1]) && fileURLToPath(import.meta.url).replace(/\\/g, "/") === String(process.argv[1]).replace(/\\/g, "/");
if (isMain) {
  const port = Number(argVal("--port", process.env.HT_SIMNET_PORT || SIMNET_WS_PORT));
  const discovery = !process.argv.includes("--no-discovery");
  const peer = await startPeer({ port, discovery });
  console.log(`[sim-net] peer ${peer.id} listening on ${peer.url} (LAN ws://<this-host>:${peer.port})`);
  console.log("[sim-net] discovery:", discovery ? "UDP multicast/broadcast on 41771" : "off");
  const stop = async () => {
    await peer.close();
    process.exit(0);
  };
  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);
}
