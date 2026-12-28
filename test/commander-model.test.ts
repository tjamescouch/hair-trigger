import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

/** Parse the JSON chunk of a .vrm/.glb file. */
function glbJson(buf: Buffer): any {
  assert.equal(buf.readUInt32LE(0), 0x46546c67, "glTF magic");
  const len = buf.readUInt32LE(12);
  assert.equal(buf.readUInt32LE(16), 0x4e4f534a, "JSON chunk");
  return JSON.parse(buf.subarray(20, 20 + len).toString("utf8"));
}

describe("commander.vrm: the human commander's body model (game budget)", () => {
  const buf = readFileSync(join(repoRoot, "files", "avatar", "models", "commander.vrm"));
  const j = glbJson(buf);

  it("is a VRM 1.0 with the humanoid bones the view poses and an MIT licence pointer", () => {
    const v = j.extensions.VRMC_vrm;
    assert.ok(v, "VRMC_vrm");
    const bones = Object.keys(v.humanoid.humanBones);
    for (const b of ["hips", "spine", "head", "leftUpperArm", "rightUpperArm", "leftLowerArm", "rightLowerArm", "leftHand", "rightHand", "leftUpperLeg", "rightUpperLeg", "leftFoot", "rightFoot"]) {
      assert.ok(bones.includes(b), `humanoid bone ${b}`);
    }
    assert.match(v.meta.otherLicenseUrl, /opensource\.org\/license\/mit/);
  });

  it("stays within the game budget: a few MB, <= 30k triangles, textures <= 1024 px, no morph targets", () => {
    assert.ok(buf.length < 4 * 1024 * 1024, `file ${buf.length} bytes`);
    let tris = 0, morphs = 0;
    for (const m of j.meshes) for (const p of m.primitives) { tris += j.accessors[p.indices].count / 3; morphs += (p.targets || []).length; }
    assert.ok(tris <= 30000, `${tris} triangles`);
    assert.equal(morphs, 0, "no face morphs: the game never drives the commander's face");
    for (const im of j.images) {
      const bv = j.bufferViews[im.bufferView];
      const b = buf.subarray(20 + buf.readUInt32LE(12) + 8 + (bv.byteOffset || 0));
      let w = 0;
      if (im.mimeType === "image/png") w = b.readUInt32BE(16);
      else { // JPEG: find the SOF0/SOF2 marker
        for (let i = 2; i < bv.byteLength - 9; ) {
          const marker = b.readUInt16BE(i);
          if (marker === 0xffc0 || marker === 0xffc2) { w = b.readUInt16BE(i + 7); break; }
          i += 2 + b.readUInt16BE(i + 2);
        }
      }
      assert.ok(w > 0 && w <= 1024, `${im.name} width ${w}`);
    }
  });

  it("carries the side-colour trim material the view recolours", () => {
    assert.ok(j.materials.some((m: any) => m.name === "cmdr_gear_trim"));
  });
});
