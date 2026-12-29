#!/usr/bin/env python3
"""HyperClone: function-preserving 2x-width upscale AND block-half 0.5x-width downscale of a Lily `.npz`
(e.g. 85M <-> ~382M <-> ~1.61B).

Self-contained (numpy only). Upscale copied from the project's original implementation
`ei-pure-sel/emergent_inference/upscale_incontext.py::upscale_kid_bpe_params` (which produced the 382M and 1.61B
Lily checkpoints) so both zigzag directions (`--dir up` and `--dir down`) live next to the Hair Trigger training
pipeline.

What it does (architecture: embed + learned posenc + NL x [pre-LN attention, pre-LN ReLU FFN] + LN + out head,
LayerNorm without affine, as in `emergent_game_bpe.sel`):
  * `--dir up`:
      - width x2: every channel is duplicated, every head and FFN neuron becomes an antisymmetric twin pair
        (W +/- d, d ~ N(0, sigma)), so at step 0 the big model computes EXACTLY the small model's logits
        (checked in float64 on a probe; the max |logit diff| is printed and must be ~1e-10 or smaller);
      - depth: `--extra-layers` new blocks are interleaved strictly in the interior with zero output projections
        (identity residual); when `--target` is passed (`382m` or `1610m`), `--extra-layers` defaults to match the
        canonical Lily ladder (`85m=11L -> 382m=13L -> 1610m=14L`);
      - context: posenc rows beyond the small model's L are a smooth extension (only lengths <= small L are exact);
      - the twin noise breaks symmetry so training can make the halves diverge.
  * `--dir down`:
      - block-half folding (never strided `[::2]`, avoiding the stride-vs-block-half indexing mismatch): averages
        the two contiguous channel halves (`[:dm]` and `[dm:]`) of `embed0.Em` and `posenc0.P`, sums the two
        channel halves of `out0.Wo`, folds the 2x2 head/FFN-neuron x channel blocks of `Wq/Wk/Wv/Wo/W1/W2` by
        summing across the input-halves and averaging across the output-halves (`0.5 * (TL + TR + BL + BR)`), and
        drops the `--drop-layers` interior interleaved blocks (`1610m=14L -> 382m=13L -> 85m=11L`).
      - exact inverse at step 0: `downclone(hyperclone(small))` recovers `small` to machine precision (~1e-16 in
        float64) regardless of twin perturbation noise; after SFT on the big model, folding averages the learned
        twin ensembles back into the smaller body for post-downscale SFT polish.

Usage:
  python3 src/training/hyperclone.py --in lily_85m.npz --out lily_382m.npz [--target 382m] [--dir up]
  python3 src/training/hyperclone.py --in lily_382m.npz --out lily_85m_down.npz --target 85m --dir down
"""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

import numpy as np

# Canonical Lily zigzag layer counts (L=512, V=4096, DK=64):
#   85m:   11L, DM=768,  NH=12, DH=3072   (~85.2M params)
#   382m:  13L, DM=1536, NH=24, DH=6144   (~381.5M params)
#   1610m: 14L, DM=3072, NH=48, DH=12288  (~1.612B params)
TARGET_SPECS: dict[str, dict[str, int]] = {
    "85m": {"NL": 11, "DM": 768, "NH": 12, "DH": 3072},
    "382m": {"NL": 13, "DM": 1536, "NH": 24, "DH": 6144},
    "1610m": {"NL": 14, "DM": 3072, "NH": 48, "DH": 12288},
    "1.61b": {"NL": 14, "DM": 3072, "NH": 48, "DH": 12288},
    "1.6b": {"NL": 14, "DM": 3072, "NH": 48, "DH": 12288},
}


def load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {(k[3:] if k.startswith("p::") else k): np.asarray(z[k]) for k in z.files if "." in k}


def save_npz(path: Path, arrays: dict[str, np.ndarray], dtype=np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def interleaved_layer_positions(nl_big: int, extra_layers: int) -> list[int]:
    """Deterministic interior positions where `hyperclone` inserts identity blocks (and `downclone` drops them)."""
    new_layers: list[int] = []
    if extra_layers > 0:
        if extra_layers >= nl_big:
            raise ValueError(f"extra_layers ({extra_layers}) must be < nl_big ({nl_big})")
        max_pos = max(1, nl_big - 2) if nl_big - 2 >= extra_layers else nl_big - 1
        stride = max_pos / float(extra_layers + 1)
        for i in range(extra_layers):
            pos = min(max_pos, max(1, int(round((i + 1) * stride))))
            while pos in new_layers and pos < max_pos:
                pos += 1
            while pos in new_layers and pos > 1:
                pos -= 1
            new_layers.append(pos)
    return new_layers


def hyperclone(small: dict[str, np.ndarray], *, new_L: int = 512, extra_layers: int = 2, perturb_scale: float = 0.008,
               relative_frac: float = 0.18, new_layer_init_scale: float = 0.015, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = spec_of(small)
    dm, nh, dk, dh, L_s = s["DM"], s["NH"], s["DK"], s["DH"], s["L"]
    nl_big = s["NL"] + extra_layers
    new_layers = interleaved_layer_positions(nl_big, extra_layers)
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


def downclone(big: dict[str, np.ndarray], *, drop_layers: int = 2, new_L: int = 0) -> dict[str, np.ndarray]:
    """Block-half 0.5x-width fold (`1610m -> 382m -> 85m`) paired with `hyperclone`.

    Crucially folds contiguous block halves (`[:dm]` with `[dm:]`, `[:nh]` with `[nh:]`, `[:dh]` with `[dh:]`)
    matching `hyperclone`'s `np.concatenate([half_a, half_b])` layout — never strided `[::2]`.
    At step 0 (on an untrained `hyperclone` output), `downclone` is the exact algebraic left-inverse of
    `hyperclone`: all antisymmetric twin perturbations cancel and every weight and logit matches to ~1e-16.
    """
    sb = spec_of(big)
    dm2, nh2, dh2, L_b = sb["DM"], sb["NH"], sb["DH"], sb["L"]
    if dm2 % 2 != 0 or nh2 % 2 != 0 or dh2 % 2 != 0:
        raise ValueError(f"downclone requires even DM/NH/DH, got {sb}")
    if drop_layers < 0 or drop_layers >= sb["NL"]:
        raise ValueError(f"drop_layers ({drop_layers}) out of range for NL={sb['NL']}")
    dm, nh, dh = dm2 // 2, nh2 // 2, dh2 // 2
    L_out = new_L or L_b
    if L_out > L_b:
        raise ValueError(f"downclone new_L ({L_out}) > input L ({L_b})")
    skip = set(interleaved_layer_positions(sb["NL"], drop_layers))
    f = lambda k: np.asarray(big[k], dtype=np.float64)  # noqa: E731

    Em = f("embed0.Em")
    P = f("posenc0.P")[:L_out]
    Wout = f("out0.Wo")
    small: dict[str, np.ndarray] = {
        "embed0.Em": 0.5 * (Em[:, :dm] + Em[:, dm:]),
        "posenc0.P": 0.5 * (P[:, :dm] + P[:, dm:]),
        "out0.Wo": Wout[:, :dm] + Wout[:, dm:],
    }
    dst = 0
    for b in range(sb["NL"]):
        if b in skip:
            continue
        for w in ("Wq", "Wk", "Wv"):
            W = f(f"attn{b}.{w}")  # [2*nh, dk, 2*dm]
            small[f"attn{dst}.{w}"] = 0.5 * ((W[:nh, :, :dm] + W[:nh, :, dm:]) + (W[nh:, :, :dm] + W[nh:, :, dm:]))
        Wo = f(f"attn{b}.Wo")  # [2*nh, 2*dm, dk]
        small[f"attn{dst}.Wo"] = 0.5 * ((Wo[:nh, :dm, :] + Wo[:nh, dm:, :]) + (Wo[nh:, :dm, :] + Wo[nh:, dm:, :]))
        W1, b1, W2, b2 = f(f"ffn{b}.W1"), f(f"ffn{b}.b1"), f(f"ffn{b}.W2"), f(f"ffn{b}.b2")
        small[f"ffn{dst}.W1"] = 0.5 * ((W1[:dh, :dm] + W1[:dh, dm:]) + (W1[dh:, :dm] + W1[dh:, dm:]))
        small[f"ffn{dst}.b1"] = 0.5 * (b1[:dh] + b1[dh:])
        small[f"ffn{dst}.W2"] = 0.5 * ((W2[:dm, :dh] + W2[dm:, :dh]) + (W2[:dm, dh:] + W2[dm:, dh:]))
        small[f"ffn{dst}.b2"] = 0.5 * (b2[:dm] + b2[dm:])
        dst += 1
    assert dst == sb["NL"] - drop_layers
    return small


def resolve_layer_delta(src_spec: dict[str, int], direction: str, target: str, explicit_extra: int | None) -> int:
    if explicit_extra is not None:
        return explicit_extra
    if target:
        key = target.lower()
        if key not in TARGET_SPECS:
            raise SystemExit(f"[hyperclone] unknown --target {target!r}; known: {', '.join(TARGET_SPECS)}")
        ts = TARGET_SPECS[key]
        expected_dm = src_spec["DM"] * 2 if direction == "up" else src_spec["DM"] // 2
        if ts["DM"] != expected_dm:
            raise SystemExit(
                f"[hyperclone] --dir {direction} from DM={src_spec['DM']} gives DM={expected_dm}, "
                f"which does not match --target {target} (DM={ts['DM']})"
            )
        delta = (ts["NL"] - src_spec["NL"]) if direction == "up" else (src_spec["NL"] - ts["NL"])
        if delta < 0:
            raise SystemExit(
                f"[hyperclone] --dir {direction} from NL={src_spec['NL']} cannot reach --target {target} (NL={ts['NL']})"
            )
        return delta
    return 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", choices=("up", "down"), default="up", help="up = 2x width upscale; down = 0.5x block-half fold")
    ap.add_argument("--target", default="", help="optional target rung (85m | 382m | 1610m) to auto-set layer delta and check shapes")
    ap.add_argument("--extra-layers", type=int, default=None, help="layers added (--dir up) or dropped (--dir down); auto from --target or 2")
    ap.add_argument("--new-L", type=int, default=0, help="context length of output (default: same as input)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--probe-len", type=int, default=12)
    a = ap.parse_args()

    inp = load_npz(a.inp)
    s = spec_of(inp)
    delta = resolve_layer_delta(s, a.dir, a.target, a.extra_layers)
    ids = np.random.default_rng(a.seed + 1).integers(0, s["V"], size=min(a.probe_len, s["L"]))
    inp_f64 = {k: np.asarray(v, np.float64) for k, v in inp.items()}

    if a.dir == "up":
        out = hyperclone(inp, new_L=a.new_L or s["L"], extra_layers=delta, seed=a.seed)
        out_logits = forward_f64(out, ids)
        if not np.all(np.isfinite(out_logits)):
            raise SystemExit("[hyperclone] FAILED: non-finite logits after upscale")
        diff = float(np.max(np.abs(out_logits - forward_f64(inp_f64, ids))))
        n_in, n_out = sum(v.size for v in inp.values()), sum(v.size for v in out.values())
        print(f"[hyperclone] up (+{delta}L): {s} -> {spec_of(out)}")
        print(f"[hyperclone] params {n_in:,} -> {n_out:,} (x{n_out / n_in:.2f}); step-0 max |logit diff| (float64) = {diff:.3e}")
        if diff > 1e-6:
            raise SystemExit("[hyperclone] FAILED: upscale clone is not function-preserving")
    else:
        out = downclone(inp, drop_layers=delta, new_L=a.new_L or s["L"])
        out_logits = forward_f64(out, ids)
        if not np.all(np.isfinite(out_logits)):
            raise SystemExit("[hyperclone] FAILED: non-finite logits after downscale")
        in_logits = forward_f64(inp_f64, ids)
        diff = float(np.max(np.abs(out_logits - in_logits)))
        cos = float(np.sum(out_logits * in_logits) / (np.linalg.norm(out_logits) * np.linalg.norm(in_logits) + 1e-30))
        n_in, n_out = sum(v.size for v in inp.values()), sum(v.size for v in out.values())
        print(f"[hyperclone] down (-{delta}L): {s} -> {spec_of(out)}")
        print(
            f"[hyperclone] params {n_in:,} -> {n_out:,} (x{n_out / n_in:.3f}); "
            f"probe max |logit diff| = {diff:.3e}, logit cosine = {cos:.6f}"
        )

    if a.target:
        ts = TARGET_SPECS[a.target.lower()]
        so = spec_of(out)
        for k, v in ts.items():
            if so[k] != v:
                raise SystemExit(f"[hyperclone] FAILED: output {k}={so[k]} != target {a.target} {k}={v}")

    save_npz(Path(a.out), out)
    print(f"[hyperclone] wrote {a.out} (float32)")


if __name__ == "__main__":
    main()
