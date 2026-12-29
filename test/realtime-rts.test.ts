import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — Opt-In Continuous Real-Time RTS ('Go Ham') Mode", async () => {
  const A = await import("../src/web/browser-arena.mjs");

  const makeMockEngine = () => ({
    isBootstrap: true,
    paramCount: 1_000_000,
    spec: { NL: 4, DM: 64, L: 512 },
    calibratedContextL: 512,
    backendLabel: "mock-cpu",
    personaTitle: () => "Mini-Lily",
    scoreCandidateOptions: (_p: string, cands: string[]) => ({ bestOption: cands[0] || "[ACTION: harvest] harvest", bestIdx: 0 }),
    recordRlLedgerStep: () => {},
    getMechInterp: () => ({}),
  });

  it("defaults to turn-based lockstep (realtime_enabled = false) so training, benchmarks, and default matches are untouched", () => {
    const coord = new A.BrowserGameCoordinator(makeMockEngine());
    const snap = coord.startArenaMatch("hair_trigger", false);
    assert.equal(coord.realtimeEnabled, false);
    assert.equal(snap.board.realtime_enabled, false);
  });

  it("lifts alternating turn gates in Real-Time RTS mode while enforcing per-side cooldowns and single-rulebook execution", async () => {
    const coord = new A.BrowserGameCoordinator(makeMockEngine());
    coord.setCoopPartner("human", false);
    coord.setEastCommander("human", false);
    coord.startArenaMatch("coop_hair_trigger", false);
    coord.setRealtimeMode(true, { cooldownMs: 1200, economyTickMs: 60000, emit: false });

    try {
      // West acts twice across two cooldown windows WITHOUT East ever taking a turn (impossible in turn-based lockstep!)
      const s1 = await coord.stepRealtimeOrder("west", "[ACTION: harvest] Mine crystal ore!", { fromHuman: true, nowMs: 1000 });
      assert.ok(!s1.cooldownBlocked);
      const oreAfter1 = s1.board.twin_resources;

      // Immediate spam 200ms later is rejected by the per-side command cooldown
      const sSpam = await coord.stepRealtimeOrder("west", "[ACTION: harvest] Spam!", { fromHuman: true, nowMs: 1200 });
      assert.equal(sSpam.cooldownBlocked, true);
      assert.equal(sSpam.board.twin_resources, oreAfter1, "cooldown-blocked order must not mutate resources");

      // While West cools down, East can act simultaneously at t=1300ms!
      const e1 = await coord.stepRealtimeOrder("east", "[ACTION: harvest] East mines simultaneously!", { fromHuman: true, nowMs: 1300 });
      assert.ok(!e1.cooldownBlocked);

      // Once West's 1200ms cooldown expires (t=2300ms), West acts a second time without waiting for another East turn
      const s2 = await coord.stepRealtimeOrder("west", "[ACTION: harvest] Second consecutive West harvest!", { fromHuman: true, nowMs: 2300 });
      assert.ok(!s2.cooldownBlocked);
      assert.ok(s2.board.twin_resources > oreAfter1, "second West order after cooldown executed cleanly");
    } finally {
      coord.setRealtimeMode(false, { emit: false });
    }
  });

  it("removes the 150 m per-round walking freeze and allows silo reuse across real-time cooldowns", () => {
    const w = A.createHairTriggerWorld(12345);
    A.hairTriggerEnableCommander(w, "west");
    w.realtime = true;
    // Walk 35 seconds (245 m > 150 m turn cap) along valid dry terrain or shoreline slide without hitting the 150 m round freeze
    let totalMoved = 0;
    for (let i = 0; i < 80; i++) {
      const r = A.hairTriggerWalkCommander(w, "west", 0, 1, 0.45);
      assert.notEqual(r.blocked, "walk budget used up this round");
      totalMoved += r.moved;
    }
    assert.ok(totalMoved >= 0);

    // Silo cooldown tracks real-time timestamps (`fired_at_ms`) instead of locking for the entire discrete round
    w._rt_cooldown_ms = 2000;
    w._rt_now_ms = 5000;
    w.twin_ammo = 4;
    w.twin_energy = 60;
    const r1 = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire] Launch strike 1!");
    assert.notEqual(r1.actionKind, "fire_no_silo");

    // 500 ms later (within 2000 ms silo cooldown) with 1 silo -> silo is still cooling down
    w._rt_now_ms = 5500;
    assert.equal(A.hairTriggerPickLaunchSilo(w, "twin"), -1);

    // 2100 ms later (same `w.round`!) -> silo has cooled down and can fire again without advancing `w.round`
    w._rt_now_ms = 7100;
    assert.equal(A.hairTriggerPickLaunchSilo(w, "twin"), 0);
  });

  it("exposes the opt-in Real-Time RTS toggle, translucent alpha ocean, grounded grass, current-bobbing swim physics, and splash audio", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    const web = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8");
    for (const src of [html, web]) {
      assert.match(src, /id="ht-realtime-rts-chk"/);
      assert.match(src, /id="ht-realtime-pill-btn"/);
      assert.match(src, /window\.htSetRealtimeRts/);
      assert.match(src, /playGrassFootstep\(/);
      assert.match(src, /playWaterSplashFootstep\(/);
      assert.match(src, /htResnapFloraToDrawnGround\(/);
      assert.match(src, /gl_FragColor = vec4\(col, waterAlpha\)/);
      assert.match(src, /htEvalOceanCurrentAndWaveAt\(/);
      assert.match(src, /triggerNuclearReactorMeltdownExplosion\(/);
      assert.match(src, /playNuclearMeltdownDetonation\(/);
    }

    // Swimming opt-in (`allowSwim: true`) slows pace to `swimSpeed`, drifts with the ocean current vector field, and widens spotting radius
    const w = A.createHairTriggerWorld(42137);
    A.hairTriggerEnableCommander(w, "east");
    // Place East commander out in deep water (-25 m < sea_level)
    w.east_cmdr.x = 0;
    w.east_cmdr.z = 1180;
    const rSwim = A.hairTriggerWalkCommander(w, "east", 1, 0, 0.5, { allowSwim: true, currentVx: 0, currentVz: -1.2 });
    assert.equal(rSwim.swimming, true);
    // Moved slowly horizontally (~0.775 m <= swimSpeed * 0.5) AND drifted -0.6 m along -z with the current!
    assert.ok(w.east_cmdr.z < 1180 - 0.3, `expected current drift along -z, got ${w.east_cmdr.z}`);
    assert.ok(w.east_cmdr.x <= A.HT_CMDR.swimSpeed * 0.5 + 0.05, `expected slow swim speed, got x=${w.east_cmdr.x}`);

    // Sitting duck check: swimming commander is spotted at 1.5x spotRadius where a dry-land commander is hidden
    w.twin_x = -220;
    w.twin_z = 1180;
    w.east_cmdr.x = 0;
    w.east_cmdr.z = 1180;
    w.east_cmdr.swimming = false;
    assert.equal(A.hairTriggerCommanderSpotted(w, "west"), null, "dry-land commander at 220m (> 150m spotRadius) is not spotted");
    w.east_cmdr.swimming = true;
    assert.ok(A.hairTriggerCommanderSpotted(w, "west"), "swimming commander at 220m (< 277.5m swim spotRadius) IS spotted as a sitting duck!");
  });
});
