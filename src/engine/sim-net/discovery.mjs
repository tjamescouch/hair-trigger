/**
 * LAN discovery: UDP multicast + broadcast. No coordinator. Each peer announces
 * itself; others record the announcement. Stale peers expire.
 */

import dgram from "node:dgram";
import os from "node:os";
import { SIMNET_DISCOVERY_PORT, SIMNET_MAGIC, SIMNET_MULTICAST, SIMNET_VERSION } from "./constants.mjs";
import { isLanAddress } from "./lan.mjs";

function lanIfaces() {
  const out = [];
  const ifs = os.networkInterfaces();
  for (const list of Object.values(ifs)) {
    for (const a of list || []) {
      if (a.family === "IPv4" && !a.internal && isLanAddress(a.address)) out.push(a);
    }
  }
  return out;
}

export function startDiscovery({ id, wsPort, discoveryPort = SIMNET_DISCOVERY_PORT, onPeer }) {
  const sock = dgram.createSocket({ type: "udp4", reuseAddr: true });
  const peers = new Map();
  let timer = null;

  const announce = () => {
    const msg = Buffer.from(JSON.stringify({
      magic: SIMNET_MAGIC,
      v: SIMNET_VERSION,
      id,
      wsPort,
      t: Date.now(),
    }));
    try { sock.send(msg, discoveryPort, SIMNET_MULTICAST); } catch {}
    try { sock.send(msg, discoveryPort, "255.255.255.255"); } catch {}
    for (const iface of lanIfaces()) {
      if (iface.broadcast) {
        // Node IPv4 cidr broadcast is not always filled; compute from netmask.
      }
      const parts = iface.address.split(".").map(Number);
      const mask = iface.netmask.split(".").map(Number);
      const bcast = parts.map((p, i) => (p & mask[i]) | (~mask[i] & 255)).join(".");
      try { sock.send(msg, discoveryPort, bcast); } catch {}
    }
  };

  sock.on("message", (buf, rinfo) => {
    if (!isLanAddress(rinfo.address)) return;
    let parsed;
    try { parsed = JSON.parse(buf.toString("utf8")); } catch { return; }
    if (parsed?.magic !== SIMNET_MAGIC || parsed.v !== SIMNET_VERSION) return;
    if (!parsed.id || parsed.id === id) return;
    const rec = {
      id: parsed.id,
      host: rinfo.address,
      wsPort: Number(parsed.wsPort),
      url: `ws://${rinfo.address}:${Number(parsed.wsPort)}`,
      seen: Date.now(),
    };
    peers.set(parsed.id, rec);
    if (onPeer) onPeer(rec);
  });

  return new Promise((resolve, reject) => {
    sock.once("error", reject);
    sock.bind(discoveryPort, () => {
      try { sock.setBroadcast(true); } catch {}
      try { sock.addMembership(SIMNET_MULTICAST); } catch {}
      try { sock.setMulticastTTL(1); } catch {}
      announce();
      timer = setInterval(announce, 800);
      resolve({
        peers,
        sock,
        stop() {
          if (timer) clearInterval(timer);
          try { sock.close(); } catch {}
        },
        list() {
          const now = Date.now();
          return [...peers.values()].filter((p) => now - p.seen < 4000);
        },
      });
    });
  });
}
