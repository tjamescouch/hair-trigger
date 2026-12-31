/** RFC 1918 / loopback / link-local checks. Sim-net refuses other addresses. */

export function parseIp(addr) {
  if (!addr) return "";
  let s = String(addr);
  if (s.startsWith("::ffff:")) s = s.slice(7);
  if (s === "::1") return "127.0.0.1";
  return s;
}

export function isLanAddress(addr) {
  const s = parseIp(addr);
  if (s === "127.0.0.1" || s === "localhost") return true;
  const m = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(s);
  if (!m) return false;
  const a = Number(m[1]), b = Number(m[2]);
  if (a === 10) return true;
  if (a === 127) return true;
  if (a === 192 && b === 168) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 169 && b === 254) return true;
  return false;
}

export function hostnameFromWsUrl(url) {
  try {
    const u = new URL(url);
    return u.hostname;
  } catch {
    return "";
  }
}
