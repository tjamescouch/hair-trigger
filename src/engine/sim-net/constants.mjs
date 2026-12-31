/** Hair Trigger sim-net: LAN ports and protocol constants. No secrets. */

export const SIMNET_MAGIC = "ht-sim-net";
export const SIMNET_VERSION = 1;
export const SIMNET_WS_PORT = 41772;
export const SIMNET_DISCOVERY_PORT = 41771;
export const SIMNET_MULTICAST = "239.77.84.72";
export const SIMNET_DEFAULT_URL = `ws://127.0.0.1:${SIMNET_WS_PORT}`;

export const HALO = 4; // MUSCL needs 2 ghosts; SSP-RK2 of MUSCL needs 4 for a one-shot tile
export const CLOUD_HALO = 4; // semi-Lagrangian + streak, periodic
export const AIM_GRID = 101; // start + 5 x 5 x 4

export const MSG = Object.freeze({
  HELLO: 1,
  HELLO_ACK: 2,
  PEERS: 3,
  AIM: 4,
  AIM_OK: 5,
  AIM_BATCH: 6,
  AIM_BATCH_OK: 7,
  SWE_STEP: 8,
  SWE_OK: 9,
  SWE_TILE: 10,
  SWE_TILE_OK: 11,
  CLOUD_STEP: 12,
  CLOUD_OK: 13,
  CLOUD_TILE: 14,
  CLOUD_TILE_OK: 15,
  PING: 16,
  PONG: 17,
  ERR: 18,
});
