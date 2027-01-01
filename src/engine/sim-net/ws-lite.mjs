/**
 * Minimal RFC 6455 WebSocket server and Node client. No extra packages.
 * Binary frames only at the sim-net layer; text is accepted and treated as UTF-8.
 */

import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { isLanAddress, parseIp } from "./lan.mjs";

const GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

function acceptKey(key) {
  return createHash("sha1").update(key + GUID).digest("base64");
}

function encodeWsFrame(payload, opcode = 0x2) {
  const data = payload instanceof Uint8Array ? payload : Buffer.from(payload);
  const len = data.length;
  let header;
  if (len < 126) {
    header = Buffer.alloc(2);
    header[0] = 0x80 | opcode;
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x80 | opcode;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x80 | opcode;
    header[1] = 127;
    header.writeUInt32BE(0, 2);
    header.writeUInt32BE(len, 6);
  }
  return Buffer.concat([header, Buffer.from(data)]);
}

class WsConn {
  constructor(socket) {
    this.socket = socket;
    this.buf = Buffer.alloc(0);
    this.onmessage = null;
    this.onclose = null;
    this.closed = false;
    socket.on("data", (chunk) => this._push(chunk));
    socket.on("close", () => this._close());
    socket.on("error", () => this._close());
  }
  send(u8) {
    if (this.closed) return;
    this.socket.write(encodeWsFrame(u8, 0x2));
  }
  close() {
    if (this.closed) return;
    try { this.socket.write(encodeWsFrame(Buffer.alloc(0), 0x8)); } catch {}
    try { this.socket.end(); } catch {}
    this._close();
  }
  _close() {
    if (this.closed) return;
    this.closed = true;
    if (this.onclose) this.onclose();
  }
  _push(chunk) {
    this.buf = Buffer.concat([this.buf, chunk]);
    while (this._takeFrame()) {}
  }
  _takeFrame() {
    const b = this.buf;
    if (b.length < 2) return false;
    const opcode = b[0] & 0x0f;
    const masked = (b[1] & 0x80) !== 0;
    let len = b[1] & 0x7f;
    let off = 2;
    if (len === 126) {
      if (b.length < 4) return false;
      len = b.readUInt16BE(2);
      off = 4;
    } else if (len === 127) {
      if (b.length < 10) return false;
      len = b.readUInt32BE(6);
      off = 10;
    }
    const maskLen = masked ? 4 : 0;
    if (b.length < off + maskLen + len) return false;
    let payload = b.subarray(off + maskLen, off + maskLen + len);
    if (masked) {
      const mask = b.subarray(off, off + 4);
      const copy = Buffer.alloc(len);
      for (let i = 0; i < len; i++) copy[i] = payload[i] ^ mask[i % 4];
      payload = copy;
    }
    this.buf = b.subarray(off + maskLen + len);
    if (opcode === 0x8) {
      this.close();
      return this.buf.length >= 2;
    }
    if (opcode === 0x9) {
      try { this.socket.write(encodeWsFrame(payload, 0xa)); } catch {}
      return this.buf.length >= 2;
    }
    if ((opcode === 0x1 || opcode === 0x2) && this.onmessage) {
      this.onmessage(payload);
    }
    return this.buf.length >= 2;
  }
}

export function startWsServer({ port, host = "0.0.0.0", onConnection }) {
  const server = createServer((req, res) => {
    res.writeHead(200, { "content-type": "text/plain" });
    res.end("hair-trigger sim-net peer\n");
  });
  server.on("upgrade", (req, socket) => {
    const ip = parseIp(socket.remoteAddress);
    if (!isLanAddress(ip)) {
      socket.write("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
      socket.destroy();
      return;
    }
    const key = req.headers["sec-websocket-key"];
    if (!key) {
      socket.destroy();
      return;
    }
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
        "Upgrade: websocket\r\n" +
        "Connection: Upgrade\r\n" +
        `Sec-WebSocket-Accept: ${acceptKey(key)}\r\n` +
        "\r\n",
    );
    const conn = new WsConn(socket);
    conn.remoteAddress = ip;
    onConnection(conn);
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => resolve({ server, port: server.address().port }));
  });
}

/** Node client using the global WebSocket (Node 21+). */
export function connectWs(url, { timeoutMs = 2000 } = {}) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    const t = setTimeout(() => {
      if (settled) return;
      settled = true;
      try { ws.close(); } catch {}
      reject(new Error(`sim-net connect timeout ${url}`));
    }, timeoutMs);
    ws.addEventListener("open", () => {
      if (settled) return;
      settled = true;
      clearTimeout(t);
      resolve(ws);
    });
    ws.addEventListener("error", () => {
      if (settled) return;
      settled = true;
      clearTimeout(t);
      reject(new Error(`sim-net connect failed ${url}`));
    });
  });
}
