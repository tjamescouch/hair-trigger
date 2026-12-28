#!/usr/bin/env python3
"""HyperClone: function-preserving 2x-width upscale of a Lily `.npz` (e.g. 85M -> ~382M, 382M -> ~1.6B).

Self-contained (numpy only). Copied from the project's original implementation
`ei-pure-sel/emergent_inference/upscale_incontext.py::upscale_kid_bpe_params` (which produced the 382M and 1.6B
Lily checkpoints) so it lives next to the Hair Trigger training pipeline.

What it does (architecture: embed + learned posenc + NL x [pre-LN attention, pre-LN ReLU FFN] + LN + out head,
LayerNorm without affine, as in `emergent_game_bpe.sel`):
  * width x2: every channel is duplicated, every head and FFN neuron becomes an antisymmetric twin pair
    (W +/- d, d ~ N(0, sigma)), so at step 0 the big model computes EXACTLY the small model's logits
    (checked in float64 on a probe; the max |logit diff| is printed and must be ~1e-10 or smaller);
  * depth: `--extra-layers` new blocks are interleaved with zero output projections (identity residual);
  * context: posenc rows beyond the small model's L are a smooth extension (only lengths <= small L are exact);
  * the twin noise breaks symmetry so training can make the halves diverge.
After cloning you still have to TRAIN the big model (through src/training/train_ht_sft_sel.py / sel2metal);
the clone alone is not better than the small model, it is the same function in a bigger body.

Usage:
  python3 src/training/hyperclone.py --in lily_85m.npz --out lily_382m.npz [--extra-layers 2] [--new-L 512]
"""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

import numpy as np


def load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {(k[3:] if k.startswith("p::") else k): np.asarray(z[k]) for k in z.files if "." in k}


def save_npz(path: Path, arrays: dict[str, np.ndarray], dtype=np.float32) -> None:
    tmp = path.with_suffix(".tmp.npz")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k, arr in sorted(arrays.items()):
            with zf.open(f"p::{k}.npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.ascontiguousarray(arr, dtype=dtype))
    os.replace(tmp, path)


def spec_of(p: dict[str, np.ndarray]) -> dict[str, int]:
    nh, dk, dm = p["attn0.Wq"].shape
    return {"NL": sum(1 for k in p if k.startswith("attn") and k.endswith(".Wq")), "NH": nh, "DK": dk, "DM": dm,
            "DH": p["ffn0.W1"].shape[0], "V": p["embed0.Em"].shape[0], "L": p["posenc0.P"].shape[0]}


def _ln(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    d = x - mu
    return d / np.sqrt((d * d).mean(-1, keepdims=True) + eps)


def forward_f64(p: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """Reference float64 forward pass (one sequence) matching emergent_game_bpe.sel's `net`."""
    s = spec_of(p)
    T = len(ids)
    h = p["embed0.Em"][ids].astype(np.float64) + p["posenc0.P"][:T].astype(np.float64)
    mask = np.triu(np.full((T, T), -1e30), 1)
    for b in range(s["NL"]):
        n1 = _ln(h)
        q = np.einsum("hkd,td->htk", p[f"attn{b}.Wq"], n1)
        k = np.einsum("hkd,td->htk", p[f"attn{b}.Wk"], n1)
        v = np.einsum("hkd,td->htk", p[f"attn{b}.Wv"], n1)
        a = np.einsum("htk,hsk->hts", q, k) / np.sqrt(s["DK"]) + mask
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        y = np.einsum("hts,hsk->htk", a, v)
        h = h + np.einsum("hdk,htk->td", p[f"attn{b}.Wo"], y)
        n2 = _ln(h)
        act = np.maximum(0.0, n2 @ p[f"ffn{b}.W1"].T + p[f"ffn{b}.b1"])
        h = h + act @ p[f"ffn{b}.W2"].T + p[f"ffn{b}.b2"]
    return _ln(h) @ p["out0.Wo"].T


def _interp_posenc(P: np.ndarray, new_L: int) -> np.ndarray:
    xs, xn = np.linspace(0, 1, P.shape[0]), np.linspace(0, 1, new_L)
    return np.stack([np.interp(xn, xs, P[:, c]) for c in range(P.shape[1])], axis=1)


def hyperclone(small: dict[str, np.ndarray], *, new_L: int = 512, extra_layers: int = 2, perturb_scale: float = 0.008,
               relative_frac: float = 0.18, new_layer_init_scale: float = 0.015, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = spec_of(small)
    dm, nh, dk, dh, L_s = s["DM"], s["NH"], s["DK"], s["DH"], s["L"]
    nl_big = s["NL"] + extra_layers
    new_layers: list[int] = []
    if extra_layers > 0:
        max_pos = max(1, nl_big - 2) if nl_big - 2 >= extra_layers else nl_big - 1
        stride = max_pos / float(extra_layers + 1)
        for i in range(extra_layers):
            pos = min(max_pos, max(1, int(round((i + 1) * stride))))
            while pos in new_layers and pos < max_pos:
                pos += 1
            while pos in new_layers and pos > 1:
                pos -= 1
            new_layers.append(pos)
    sig = lambda W: max(perturb_scale, relative_frac * float(np.std(W)))  # noqa: E731
    f = lambda k: np.asarray(small[k], dtype=np.float64)  # noqa: E731
    big: dict[str, np.ndarray] = {"embed0.Em": np.concatenate([f("embed0.Em")] * 2, axis=1)}
    P_s = f("posenc0.P")
    P_b = np.zeros((new_L, 2 * dm))
    up = min(L_s, new_L)
    P_b[:up] = np.concatenate([P_s[:up]] * 2, axis=1)
    if new_L > L_s:
        tail = new_L - L_s
        t = min(64, L_s)
        ext = 0.5 * _interp_posenc(P_s, new_L)[L_s:] + 0.5 * np.tile(P_s[-t:], (tail // t + 2, 1))[:tail]
        na = rng.normal(0, perturb_scale * 0.25, size=(tail, dm))
        P_b[L_s:] = np.concatenate([ext + na, ext - na], axis=1)
    big["posenc0.P"] = P_b
    src = 0
    for b in range(nl_big):
        if b in new_layers:
            for w in ("Wq", "Wk", "Wv"):
                big[f"attn{b}.{w}"] = rng.normal(0, new_layer_init_scale, size=(2 * nh, dk, 2 * dm))
            big[f"attn{b}.Wo"] = np.zeros((2 * nh, 2 * dm, dk))
            big[f"ffn{b}.W1"] = rng.normal(0, new_layer_init_scale, size=(2 * dh, 2 * dm))
            big[f"ffn{b}.b1"] = np.zeros(2 * dh)
            big[f"ffn{b}.W2"] = np.zeros((2 * dm, 2 * dh))
            big[f"ffn{b}.b2"] = np.zeros(2 * dm)
            continue
        for w in ("Wq", "Wk", "Wv"):
            W = f(f"attn{src}.{w}")
            da, db = rng.normal(0, sig(W), size=W.shape), rng.normal(0, sig(W), size=W.shape)
            big[f"attn{b}.{w}"] = np.concatenate([0.5 * np.concatenate([W + da, W - da], 2),
                                                  0.5 * np.concatenate([W + db, W - db], 2)], 0)
        Wo = f(f"attn{src}.Wo")
        g, e = rng.normal(0, sig(Wo), size=Wo.shape), rng.normal(0, sig(Wo), size=Wo.shape)
        big[f"attn{b}.Wo"] = np.concatenate([0.5 * np.concatenate([Wo + g, Wo + e], 1),
                                             0.5 * np.concatenate([Wo - g, Wo - e], 1)], 0)
        W1, b1, W2, b2 = f(f"ffn{src}.W1"), f(f"ffn{src}.b1"), f(f"ffn{src}.W2"), f(f"ffn{src}.b2")
        da, db = rng.normal(0, sig(W1), size=W1.shape), rng.normal(0, sig(W1), size=W1.shape)
        big[f"ffn{b}.W1"] = np.concatenate([0.5 * np.concatenate([W1 + da, W1 - da], 1),
                                            0.5 * np.concatenate([W1 + db, W1 - db], 1)], 0)
        big[f"ffn{b}.b1"] = np.concatenate([b1, b1])
        g, e = rng.normal(0, sig(W2), size=W2.shape), rng.normal(0, sig(W2), size=W2.shape)
        big[f"ffn{b}.W2"] = np.concatenate([0.5 * np.concatenate([W2 + g, W2 + e], 0),
                                            0.5 * np.concatenate([W2 - g, W2 - e], 0)], 1)
        big[f"ffn{b}.b2"] = np.concatenate([b2, b2])
        src += 1
    assert src == s["NL"]
    Wout = f("out0.Wo")
    d = rng.normal(0, sig(Wout), size=Wout.shape)
    big["out0.Wo"] = 0.5 * np.concatenate([Wout + d, Wout - d], axis=1)
    return big


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-layers", type=int, default=2)
    ap.add_argument("--new-L", type=int, default=0, help="context length of the clone (default: same as input)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--probe-len", type=int, default=12)
    a = ap.parse_args()
    small = load_npz(a.inp)
    s = spec_of(small)
    big = hyperclone(small, new_L=a.new_L or s["L"], extra_layers=a.extra_layers, seed=a.seed)
    ids = np.random.default_rng(a.seed + 1).integers(0, s["V"], size=min(a.probe_len, s["L"]))
    diff = float(np.max(np.abs(forward_f64(big, ids) - forward_f64({k: np.asarray(v, np.float64) for k, v in small.items()}, ids))))
    n_s, n_b = sum(v.size for v in small.values()), sum(v.size for v in big.values())
    print(f"[hyperclone] {s} -> {spec_of(big)}")
    print(f"[hyperclone] params {n_s:,} -> {n_b:,} (x{n_b / n_s:.2f}); step-0 max |logit diff| (float64) = {diff:.3e}")
    if diff > 1e-6:
        raise SystemExit("[hyperclone] FAILED: clone is not function-preserving")
    save_npz(Path(a.out), big)
    print(f"[hyperclone] wrote {a.out} (float32; float32 rounding adds ~1e-6 logit noise)")


if __name__ == "__main__":
    main()
