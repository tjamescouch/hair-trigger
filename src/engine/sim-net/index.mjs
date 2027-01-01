/** Public engine API for the Hair Trigger simulation network. */

export { SIMNET_DEFAULT_URL, SIMNET_WS_PORT, SIMNET_DISCOVERY_PORT, HALO } from "./constants.mjs";
export { startPeer } from "./peer.mjs";
export { SimNetSession, openSession } from "./session.mjs";
export {
  runAim,
  runAimBatch,
  runSweStep,
  runCloudStep,
  step2TiledLocal,
  cloudTiledLocal,
  sweEqual,
  sweMaxAbs,
  makeState,
  seedCloudField,
} from "./kernels.mjs";
export { isLanAddress } from "./lan.mjs";
