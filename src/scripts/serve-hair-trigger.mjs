#!/usr/bin/env node
/**
 * Standalone Hair Trigger Local Development Worker (`scripts/serve-hair-trigger.mjs`).
 *
 * Serves the 3D Pure-SEL Ballistics, Wave PDE Ocean, C&C Harvesters & Red Hotline
 * theatre (`files/avatar/index.html`) + live Neural CT tensor inspector (`weights.html`).
 */
import { startBodyServer } from "../dist/body-http.js";
import { arenaPlayer } from "../dist/games/arena-player.js";

const port = Number(process.argv[2] || process.env.HAIR_TRIGGER_PORT || 5180);
startBodyServer(port);

setInterval(() => {}, 60_000);

setTimeout(async () => {
  await arenaPlayer.start("hair_trigger", false);
  arenaPlayer.setAutoPlay(true, 2400);
  console.log(`[hair-trigger] Live 3D SEL theatre ready at http://localhost:${port}`);
}, 500);
