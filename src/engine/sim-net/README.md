# Sim-net (engine layer)

Decentralized, low-latency simulation mesh for Hair Trigger. This is an engine
module, not a game add-on: later extraction of the Hair Trigger engine should
keep this API.

- No coordinator. Each machine runs one peer.
- Discovery is UDP multicast/broadcast on the LAN. A peer URL also works.
- Kernels are the same JS the game already uses (`solvePureSelArgminAim`,
  `swe_checks.step2`, CPU cloud stepper). Remote results are checked bitwise
  against local in `test/sim-net.test.ts`.
- If no peer answers, every call runs locally. Eval and self-play never open a
  session.

## Start a peer

macOS and Windows (Node 21+):

```bash
node src/engine/sim-net/peer.mjs
```

Optional: `--port 41772`, `--no-discovery`.

## Client

```js
import { openSession } from "./src/engine/sim-net/index.mjs";
const session = await openSession(); // tries ws://127.0.0.1:41772, then discovered peers
await session.solveAim(args);
await session.stepSwe(state, bed, dtDx);
await session.stepCloud(field, opts);
```

See the top-level README section **Simulation network (sim-net)**.
