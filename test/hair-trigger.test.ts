import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger v1.0.0 — 3D SEL->WebGL2 Wind-Field Ballistics & Red Hotline Diplomacy", () => {
  it("compiles pure Selection Calculus terrain, 3D wind vector field, and @[u] argmin solver into WebGL2 & Python", () => {
    const selPath = join(repoRoot, "src", "sel", "hair_trigger_ballistics.sel");
    const webglPath = join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js");
    const pyPath = join(repoRoot, "src", "python", "textarena", "sel_ballistics_compiled.py");
    assert.equal(existsSync(selPath), true);
    assert.equal(existsSync(webglPath), true);
    assert.equal(existsSync(pyPath), true);

    const selSrc = readFileSync(selPath, "utf8");
    assert.ok(selSrc.includes("terrain(x, z) ="));
    assert.ok(selSrc.includes("water(x, z, time, w0, wz0) ="));
    assert.ok(selSrc.includes("wx(x, y, z, w0, wz0, swirl) ="));
    assert.ok(selSrc.includes("aim = @[u: [3]]"));

    const webglSrc = readFileSync(webglPath, "utf8");
    assert.ok(webglSrc.includes("#version 300 es"));
    assert.ok(webglSrc.includes("SEL_TRAJECTORY_TF_VERT"));
    assert.ok(webglSrc.includes("SEL_ARGMIN_SOLVER_FRAG"));
  });

  it("boots standalone Hair Trigger into wide 3D island view by default and runs pure-SEL island & lowered ocean physics", () => {
    const indexHtml = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(indexHtml.includes('ht: "hair_trigger"'));
    assert.ok(indexHtml.includes('|| "hair_trigger"'));
    assert.ok(indexHtml.includes('setHairTriggerCameraPreset("wide")'));
    assert.ok(!indexHtml.includes("Mouth Still"));

    const pyDir = join(repoRoot, "src", "python", "textarena");
    const out = execFileSync(
      "python3",
      [
        "-c",
        [
          "import json, math, sys",
          `sys.path.insert(0, ${JSON.stringify(pyDir)})`,
          "from sel_ballistics_compiled import sel_terrain, sel_terrain_seeded, sel_water, sel_wind_vec3, sel_integrate_3d",
          "h_west = sel_terrain(-88.0, 0.0)",
          "h_mid = sel_terrain(0.0, 0.0)",
          "h_seeded_a = sel_terrain_seeded(0.0, 0.0, 12345.0, 1.15, 0.92, 5.0)",
          "h_seeded_b = sel_terrain_seeded(0.0, 0.0, 67890.0, 0.86, 1.22, -6.0)",
          "assert abs(h_seeded_a - h_seeded_b) > 0.5, 'seeded terrain constants must vary procedural topography'",
          "h_ocean = sel_terrain(245.0, 0.0)",
          "w_sea = sel_water(245.0, 0.0, 1.0, 4.0, -2.5)",
          "wx, wy, wz = sel_wind_vec3(0.0, 30.0, 0.0, 4.0, -2.5, 1.8)",
          "pts, hit = sel_integrate_3d(-88.0, h_west + 0.5, 0.0, 28.0, 0.0, 56.0, 4.0, -2.5, 1.8, sel_terrain)",
          "print(json.dumps({'h_west': h_west, 'h_mid': h_mid, 'h_ocean': h_ocean, 'w_sea': w_sea, 'w_norm': math.hypot(wx, wy, wz), 'pts': len(pts), 'hit_x': hit[0]}))",
        ].join("; "),
      ],
      { encoding: "utf8", timeout: 10000 },
    );
    const parsed = JSON.parse(out.trim()) as {
      h_west: number;
      h_mid: number;
      h_ocean: number;
      w_sea: number;
      w_norm: number;
      pts: number;
      hit_x: number;
    };
    assert.ok(parsed.h_mid > 8.0);
    assert.ok(parsed.h_ocean < parsed.w_sea, "Outer ocean shelf must sit below lowered -6.5m SEL sea level");
    assert.ok(parsed.w_norm > 1.0);
    assert.ok(parsed.pts > 10);
    assert.ok(parsed.hit_x > -70.0);
  });

  it("tracks volcanic ore resources, warhead & ABM ammunition magazines, and draggable retina HUD", async () => {
    const indexHtml = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(indexHtml.includes('id="ht-economy-hud"'));
    assert.ok(indexHtml.includes('id="ht-hud-mine-btn"'));
    assert.ok(indexHtml.includes('id="ht-hud-ammo-btn"'));
    assert.ok(indexHtml.includes('ht_retina_hud_pos'));

    const pyDir = join(repoRoot, "src", "python", "textarena");
    const out = execFileSync(
      "python3",
      [
        "-c",
        [
          "import importlib.util, json, os, tempfile",
          "os.environ['KINDERA_MUTE'] = '1'",
          "tf = tempfile.NamedTemporaryFile(suffix='.json', delete=False); tf.close()",
          "os.environ['KINDERA_SKILL_ELO_PATH'] = tf.name",
          `spec = importlib.util.spec_from_file_location('arena_daemon', ${JSON.stringify(join(pyDir, "arena_daemon.py"))})`,
          "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)",
          "sess = mod.LiveArenaSession()",
          "sess.start_match('hair_trigger')",
          "sess.step_match(user_hint='')",
          "r_mine = sess.step_match(lily_utterance='harvest volcanic ore')",
          "b1 = r_mine.get('board_extra') or r_mine.get('board') or sess.custom_env.board_summary()",
          "ore_after_mine = b1['lily_resources']",
          "sess.step_match(user_hint='')",
          "r_ammo = sess.step_match(lily_utterance='craft ammo at foundry')",
          "b2 = r_ammo.get('board_extra') or r_ammo.get('board') or sess.custom_env.board_summary()",
          "ammo_after_craft = b2['lily_ammo']",
          "abm_after_craft = b2['lily_abm_ammo']",
          "print(json.dumps({'ore': ore_after_mine, 'ammo': ammo_after_craft, 'abm': abm_after_craft}))",
        ].join("; "),
      ],
      { encoding: "utf8", timeout: 12000 },
    );
    const econ = JSON.parse(out.trim()) as { ore: number; ammo: number; abm: number };
    assert.ok(econ.ore >= 185, `expected harvested ore >= 185, got ${econ.ore}`);
    assert.equal(econ.ammo, 5, "expected crafting ammo to add +2 ballistic warheads (3 -> 5)");
    assert.equal(econ.abm, 3, "expected crafting ammo to add +1 ABM interceptor (2 -> 3)");
  });
});
