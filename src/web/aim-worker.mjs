/**
 * Dedicated off-thread SEL argmin aim solver (`src/web/aim-worker.mjs`).
 *
 * Runs `solvePureSelArgminAim` (the 30-50 ms multi-start + coordinate-descent search over 440-step 3D wind-field
 * trajectories) on its own worker thread so missile launches never stall the WebGL2 render loop.
 */
import { solvePureSelArgminAim } from "./browser-arena.mjs";

export function handleAimMessage(data, post) {
  const { reqId, args } = data || {};
  try {
    const aim = solvePureSelArgminAim(...(Array.isArray(args) ? args : []));
    post({ reqId, ok: true, aim });
  } catch (err) {
    post({ reqId, ok: false, error: String(err?.message || err) });
  }
}

if (typeof self !== "undefined" && typeof window === "undefined" && typeof self.postMessage === "function") {
  self.onmessage = (ev) => handleAimMessage(ev.data, (msg) => self.postMessage(msg));
}
