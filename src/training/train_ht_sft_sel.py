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
import subprocess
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

from emergent_inference.menagerie import EMERGENT_GAME_BPE_SEL, SelBpeSpec, Sel2MetalBpeRunner  # noqa: E402
from emergent_inference.sel_stream import SelGameBatch  # noqa: E402


def step_chunk_minibatched(
    runner: Sel2MetalBpeRunner,
    batch: SelGameBatch,
    *,
    lr: float,
    steps: int,
    minibatch_size: int,
) -> dict[str, float]:
    """Run `steps` Adam updates of size `minibatch_size` without evaluating un-batched `game_obj`.

    `Sel2MetalBpeRunner.step_batch` passes `measure {n_rows}` (re-evaluating all `steps` tiles at the end)
    and requests target `game_obj` (an un-minibatched full-`Dtr` forward pass of shape `[steps * batch, L]`,
    which allocates >60 GB VRAM when `steps * batch = 3000`). Running `fit` + `tok_loss` with
    `measure {min(n_rows, max(eff_b, 4))}` keeps peak VRAM strictly at `batch = eff_b` and runs ~2x faster.
    """
    n_rows = int(batch.Xtr.shape[0])
    eff_b = max(1, min(n_rows, int(minibatch_size)))
    meas_rows = min(n_rows, max(eff_b, 4))
    via = f"fit via adam({float(lr):.8g}, {int(steps)}) batch {eff_b} measure {meas_rows}"

    payload = runner.spec.sel_dims_payload()
    payload["EPS"] = np.asarray(runner.eps, dtype=np.float64)
    payload["BETA"] = np.asarray(runner.beta, dtype=np.float64)
    payload["ALPHA_SFT"] = np.asarray(runner.alpha_sft, dtype=np.float64)
    payload["Xtr"] = np.asarray(batch.Xtr, dtype=np.int32)
    payload["Ytr"] = np.asarray(batch.Ytr, dtype=np.int32)
    payload["OldNLL"] = np.asarray(batch.OldNLL, dtype=np.float64)
    payload["RefNLL"] = np.asarray(batch.RefNLL, dtype=np.float64)
    payload["Adv"] = np.asarray(batch.Adv, dtype=np.float64)
    payload["MsgMask"] = np.asarray(batch.MsgMask, dtype=np.float64)
    payload["AnsMask"] = np.asarray(batch.AnsMask, dtype=np.float64)
    payload["SftMask"] = np.asarray(batch.SftMask, dtype=np.float64)
    payload["Xte"] = np.asarray(batch.Xtr[: max(1, min(4, n_rows))], dtype=np.int32)
    payload["Yte"] = np.asarray(batch.Ytr[: max(1, min(4, n_rows))], dtype=np.int32)

    for pname, arr in runner.params.items():
        payload[f"p::{pname}"] = arr
        payload[f"opt_m::{pname}"] = runner.opt_m[pname]
        payload[f"opt_v::{pname}"] = runner.opt_v[pname]
    payload["opt::step"] = np.asarray(float(runner.cur_step), dtype=np.float64)

    first_pname = next(iter(runner.shapes))
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        np.savez(in_npz, **payload)
        proc = subprocess.run(
            [
                str(runner.exe),
                "run",
                str(EMERGENT_GAME_BPE_SEL),
                "fit",
                "tok_loss",
                "--data",
                str(in_npz),
                "--via",
                via,
                "--seed",
                str(runner.seed * 100_003 + runner.cur_step),
                "--backend",
                runner.backend,
                "--out",
                str(out_npz),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"sel2metal bpe run failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}"
            )
        with np.load(out_npz, allow_pickle=False) as z:
            runner.params = {
                pname: np.asarray(z[f"fit.{pname}"], dtype=runner.state_dtype).reshape(pshape)
                for pname, pshape in runner.shapes.items()
            }
            if f"fit.opt_m.{first_pname}" in z.files:
                runner.opt_m = {
                    pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=runner.state_dtype).reshape(pshape)
                    for pname, pshape in runner.shapes.items()
                }
                runner.opt_v = {
                    pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=runner.state_dtype).reshape(pshape)
                    for pname, pshape in runner.shapes.items()
                }
            fit_obj_val = float(np.asarray(z["fit"]).reshape(-1)[0]) if "fit" in z.files else float("nan")
            tok_loss_val = float(np.asarray(z["tok_loss"]).reshape(-1)[0])

    runner.cur_step += int(steps)
    return {"game_obj": fit_obj_val, "tok_loss": tok_loss_val}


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
        m = step_chunk_minibatched(runner, batch, lr=args.lr, steps=steps, minibatch_size=args.batch)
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
