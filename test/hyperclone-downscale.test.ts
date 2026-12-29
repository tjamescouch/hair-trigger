import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const hcScript = path.join(repo, "src/training/hyperclone.py");
const zzScript = path.join(repo, "src/training/zigzag.sh");

describe("HyperClone upscale & block-half downscale (zigzag weight surgery)", () => {
  it("roundtrips small -> 2x -> 4x -> 2x -> small to float64 machine precision and resolves canonical targets", () => {
    const py = `
import sys, tempfile, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, ${JSON.stringify(path.join(repo, "src/training"))})
import hyperclone as hc

rng = np.random.default_rng(42)
V, L, DM, NH, DK, DH, NL = 64, 32, 32, 4, 8, 64, 5
small = {
    "embed0.Em": rng.normal(0, 0.05, size=(V, DM)),
    "posenc0.P": rng.normal(0, 0.05, size=(L, DM)),
    "out0.Wo": rng.normal(0, 0.05, size=(V, DM)),
}
for b in range(NL):
    for w in ("Wq", "Wk", "Wv"):
        small[f"attn{b}.{w}"] = rng.normal(0, 0.05, size=(NH, DK, DM))
    small[f"attn{b}.Wo"] = rng.normal(0, 0.05, size=(NH, DM, DK))
    small[f"ffn{b}.W1"] = rng.normal(0, 0.05, size=(DH, DM))
    small[f"ffn{b}.b1"] = rng.normal(0, 0.02, size=(DH,))
    small[f"ffn{b}.W2"] = rng.normal(0, 0.05, size=(DM, DH))
    small[f"ffn{b}.b2"] = rng.normal(0, 0.02, size=(DM,))

mid = hc.hyperclone(small, new_L=L, extra_layers=2, seed=101)
assert hc.spec_of(mid)["NL"] == 7 and hc.spec_of(mid)["DM"] == 64
top = hc.hyperclone(mid, new_L=L, extra_layers=1, seed=202)
assert hc.spec_of(top)["NL"] == 8 and hc.spec_of(top)["DM"] == 128

ids = rng.integers(0, V, size=16)
l_small = hc.forward_f64(small, ids)
l_mid = hc.forward_f64(mid, ids)
l_top = hc.forward_f64(top, ids)
assert float(np.max(np.abs(l_small - l_mid))) < 1e-11
assert float(np.max(np.abs(l_small - l_top))) < 1e-11

down_mid = hc.downclone(top, drop_layers=1)
down_small = hc.downclone(down_mid, drop_layers=2)
max_w = max(float(np.max(np.abs(down_small[k] - small[k]))) for k in small)
max_l = float(np.max(np.abs(hc.forward_f64(down_small, ids) - l_small)))
assert max_w < 1e-13, f"expected exact step-0 weight inverse, got {max_w}"
assert max_l < 1e-12, f"expected exact step-0 logit inverse, got {max_l}"

assert hc.resolve_layer_delta({"NL": 11, "DM": 768}, "up", "382m", None) == 2
assert hc.resolve_layer_delta({"NL": 13, "DM": 1536}, "up", "1610m", None) == 1
assert hc.resolve_layer_delta({"NL": 14, "DM": 3072}, "down", "382m", None) == 1
assert hc.resolve_layer_delta({"NL": 13, "DM": 1536}, "down", "85m", None) == 2

with tempfile.TemporaryDirectory() as td:
    p0, p1, p2 = Path(td)/"s.npz", Path(td)/"m.npz", Path(td)/"d.npz"
    hc.save_npz(p0, small)
    subprocess.run([sys.executable, ${JSON.stringify(hcScript)}, "--in", str(p0), "--out", str(p1), "--dir", "up", "--extra-layers", "2"], check=True)
    subprocess.run([sys.executable, ${JSON.stringify(hcScript)}, "--in", str(p1), "--out", str(p2), "--dir", "down", "--extra-layers", "2"], check=True)
    reloaded = hc.load_npz(str(p2))
    assert hc.spec_of(reloaded) == hc.spec_of(small)
    diff_f32 = max(float(np.max(np.abs(reloaded[k] - small[k].astype(np.float32)))) for k in small)
    assert diff_f32 < 1e-6, f"f32 CLI roundtrip diff too large: {diff_f32}"
print("OK")
`;
    const out = execFileSync("python3", ["-c", py], { encoding: "utf8" });
    assert.match(out, /OK/);
  });

  it("wires hyperclone.py --dir up|down and GPU eval by default in zigzag.sh --dry-run", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "zz-dry-"));
    const res = execFileSync(
      "bash",
      ["-c", `${JSON.stringify(zzScript)} --dry-run --vision-scale-max off --work ${JSON.stringify(tmp)} --base /tmp/fake_85m.npz 2>&1`],
      { encoding: "utf8" },
    );
    assert.doesNotMatch(res, /HYPERCLONE_CMD unset/);
    assert.match(res, /up_382m \(up -> 382m\)/);
    assert.match(res, /up_1610m \(up -> 1610m\)/);
    assert.match(res, /down_382m \(down -> 382m\)/);
    assert.match(res, /down_85m \(down -> 85m\)/);
    assert.match(res, /eval_states_sel_gpu\.py/);
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it("runs colab_zigzag.sh --dry-run cleanly end-to-end", () => {
    const colabScript = path.join(repo, "src/training/colab_zigzag.sh");
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "colab-zz-dry-"));
    const res = execFileSync(
      "bash",
      ["-c", `COLAB_ROOT=${JSON.stringify(tmp)} WORK_DIR=${JSON.stringify(path.join(tmp, "work"))} ${JSON.stringify(colabScript)} --dry-run 2>&1`],
      { encoding: "utf8" },
    );
    assert.match(res, /SEL2METAL binary/);
    assert.match(res, /cuda-tc/);
    assert.match(res, /sft_85m_a/);
    assert.match(res, /up_382m/);
    assert.match(res, /sft_1610m/);
    assert.match(res, /down_382m/);
    assert.match(res, /down_85m/);
    assert.match(res, /ckpt_85m_final\.npz/);
    fs.rmSync(tmp, { recursive: true, force: true });
  });
});
