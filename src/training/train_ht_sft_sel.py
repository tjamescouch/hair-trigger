#!/usr/bin/env python3
"""Hair Trigger SFT through the project's own SEL toolchain.

The model, loss and optimiser are the .sel program `ei-pure-sel/src/models/emergent_game_bpe.sel`
(`net = embed >> posenc >> block ** NL >> out`, `fit via adam(...)`), compiled and run by `sel2metal` on
the Apple GPU (--backend metal-f32). This script only marshals data in and out of the .npz files that
sel2metal reads/writes (via the repo's own `Sel2MetalBpeRunner`); no model math happens in Python.

Loss: the SEL objective's `ALPHA_SFT * SftMask * nll` term; MsgMask/AnsMask/Adv are zero, so this is pure
supervised fine-tuning on the reason + order tokens only (the board prompt is masked out).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Where the SEL toolchain lives (override with env vars):
#   EI_PURE_SEL = checkout of tjamescouch/ei-pure-sel (provides Sel2MetalBpeRunner + src/models/emergent_game_bpe.sel)
#   SEL2METAL   = path to a built sel2metal binary (Metal on a Mac; `make CUDA=1` build on an NVIDIA box)
EI_PURE_SEL = Path(os.environ.get("EI_PURE_SEL", str(Path.home() / "dev" / "ei-pure-sel")))
sys.path.insert(0, str(EI_PURE_SEL))
if "SEL2METAL" not in os.environ:
    print("[sel-sft] set SEL2METAL=/path/to/sel2metal (or put it on PATH)", file=sys.stderr)

from emergent_inference.menagerie import SelBpeSpec, Sel2MetalBpeRunner  # noqa: E402
from emergent_inference.sel_stream import SelGameBatch  # noqa: E402


def load_params(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {(k[3:] if k.startswith("p::") else k): np.asarray(z[k], dtype=np.float32) for k in z.files if "." in k}


def save_params(params: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{f"p::{k}": np.asarray(v, dtype=np.float32) for k, v in params.items()})
    os.replace(tmp, path)


def configure_fast_shm_tempdir(param_count: int) -> None:
    """Use Linux `/dev/shm` RAM disk for Sel2MetalBpeRunner's temporary `.npz` handoff whenever free RAM permits."""
    shm = Path("/dev/shm")
    if not shm.is_dir() or not os.access(shm, os.W_OK):
        return
    try:
        st = os.statvfs(shm)
        free_bytes = st.f_bavail * st.f_frsize
        # Need ~2.2x (params + opt_m + opt_v) in float32 for concurrent in.npz + out.npz
        needed_bytes = int(param_count * 4 * 3 * 2.3) + (512 << 20)
        if free_bytes >= needed_bytes:
            os.environ["TMPDIR"] = str(shm)
            tempfile.tempdir = str(shm)
            print(f"[sel-sft] using RAM disk {shm} for sel2metal chunk handoff ({free_bytes / (1024**3):.1f} GiB free)", flush=True)
    except Exception:
        pass


def make_batch(rows: list[dict], L: int) -> SelGameBatch:
    n = len(rows)
    X = np.zeros((n, L), dtype=np.int32)
    Y = np.zeros((n, L), dtype=np.int32)
    S = np.zeros((n, L), dtype=np.float64)
    for i, r in enumerate(rows):
        ids = r["ids"]
        m = len(ids)
        X[i, :m] = ids
        Y[i, : m - 1] = ids[1:]
        for t in range(max(1, r["loss_from"]), m):
            S[i, t - 1] = 1.0
    z = np.zeros((n, L), dtype=np.float64)
    return SelGameBatch(Xtr=X, Ytr=Y, OldNLL=z, RefNLL=z, Adv=z, MsgMask=z, AnsMask=z, SftMask=S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--chunk-steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--backend", default="metal-f32")
    ap.add_argument("--smoke", action="store_true", help="one tiny chunk to time it")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    rng = np.random.default_rng(11)
    rng.shuffle(rows)
    params = load_params(args.base)
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    nh, dk, dm = params["attn0.Wq"].shape
    spec = SelBpeSpec(name="lily85m_ht", L=params["posenc0.P"].shape[0], DM=dm, NH=nh, DK=dk,
                      DH=params["ffn0.W1"].shape[0], NL=nl, V=params["embed0.Em"].shape[0], batch=args.batch)
    print(f"[sel-sft] spec {spec} params={spec.param_count:,} backend={args.backend} rows={len(rows)}", flush=True)
    configure_fast_shm_tempdir(spec.param_count)
    runner = Sel2MetalBpeRunner(spec, params, backend=args.backend, alpha_sft=1.0)
    # Sel2MetalBpeRunner in emergent-inference only checks `backend == "metal-f32"` for float32 state_dtype;
    # enforce float32 parameter + Adam moment arrays for any `*-f32` / `cuda-tc` backend too so 1.61B chunks
    # serialize at ~19 GB instead of ~39 GB on Colab disks.
    if ("f32" in args.backend or "cuda-tc" in args.backend) and getattr(runner, "state_dtype", None) != np.float32:
        runner.state_dtype = np.float32
        runner.params = {k: np.asarray(v, dtype=np.float32) for k, v in runner.params.items()}
        runner.opt_m = {k: np.asarray(v, dtype=np.float32) for k, v in runner.opt_m.items()}
        runner.opt_v = {k: np.asarray(v, dtype=np.float32) for k, v in runner.opt_v.items()}

    done, t0 = 0, time.time()
    chunk_rows = args.chunk_steps * args.batch
    while done < args.steps:
        steps = min(args.chunk_steps, args.steps - done)
        idx = rng.integers(0, len(rows), size=steps * args.batch)
        batch = make_batch([rows[i] for i in idx], spec.L)
        t1 = time.time()
        m = runner.step_batch(batch, lr=args.lr, steps=steps, minibatch_size=args.batch)
        done += steps
        print(f"[sel-sft] step {done}/{args.steps} tok_loss(first 4 rows)={m['tok_loss']:.4f} game_obj={m['game_obj']:.5f} "
              f"chunk {time.time()-t1:.0f}s total {time.time()-t0:.0f}s", flush=True)
        if args.smoke:
            break
        save_params(runner.params, Path(args.out))
    save_params(runner.params, Path(args.out))
    print(f"[sel-sft] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
