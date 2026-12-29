#!/usr/bin/env python3
"""Batched GPU evaluation of a Hair Trigger `.npz` checkpoint through `sel2metal` (`emergent_game_bpe.sel`).

AGENTS.md §3: no PyTorch re-implementations of the model — inference goes through the exact same SEL program
(`emergent_game_bpe.sel` -> `net`) compiled and executed on the GPU by `sel2metal` (`cuda-tc`, `cuda-f32`, or
`metal-f32`), while board generation, prompt formatting (`_formatMessages`), BPE tokenization, and order parsing
(`parseHairTriggerOrder`) run through the single JS rulebook (`src/web/browser-arena.mjs`).

Why this exists:
  `eval_states.mjs` runs 12 Node CPU processes (`KinderaBrowserEngine` pure-JS float32 loop), which on a 382M or
  1.61B checkpoint uses up to 12 x 6.4 GB = 77 GB RSS and takes hours on CPU.
  This script evaluates all 144 normal + 144 shuffled held-out boards in batched GPU passes (`batch_size` boards in
  parallel per step: 28 thought tokens + 24 reply tokens = 52 batched SEL forward calls), finishing in ~15-40 s on an
  A100/H100 with fixed RAM and writing the exact same JSON schema (`{shard, n, rows: [{label, kind, shufKind, ...}]}`).

Usage:
  python3 src/training/eval_states_sel_gpu.py --npz ckpt.npz --n-states 144 --backend cuda-tc --out-prefix logs/sft_85m_a_ev_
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

REPO = Path(__file__).resolve().parents[2]
EI_PURE_SEL = Path(os.environ.get("EI_PURE_SEL", str(Path.home() / "dev" / "ei-pure-sel")))
sys.path.insert(0, str(EI_PURE_SEL))

from emergent_inference.menagerie import EMERGENT_GAME_BPE_SEL, SelBpeSpec  # noqa: E402
from emergent_inference.sel_stream import find_sel2metal_binary  # noqa: E402

# Minimal forward-only SEL wrapper around `emergent_game_bpe.sel`'s exact `net` architecture so `sel2metal` computes
# `logits_out = net(Xte)` directly on the GPU without allocating Adam optimizer moments (`opt_m`, `opt_v`).
EVAL_FORWARD_SEL = """
Dte = data(Xte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \\x. Em[x]
posenc(n, d) ? P[n, d]  = \\xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)

logits_out = map(net)(Xte)
""".strip() + "\n"


def load_params(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {(k[3:] if k.startswith("p::") else k): np.asarray(z[k], dtype=np.float32) for k in z.files if "." in k}


def generate_heldout_boards_via_js(n_shards: int, per_shard: int) -> dict:
    """Use the single JS rulebook + BPE tokenizer to produce the exact same held-out boards as `eval_states.mjs`."""
    js = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [repo, nSArg, perSArg] = [process.argv[1], Number(process.argv[2]), Number(process.argv[3])];
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);

const bpeJson = JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8"));
const tok = new BPETokenizer(bpeJson);
const fmt = KinderaBrowserEngine.prototype._formatMessages.bind({ isBootstrap: false, spec: { L: 512 }, tokenizer: tok });
const kindOf = (t) => { const p = A.parseHairTriggerOrder(t); return p && p.valid ? p.kind : "invalid"; };
const RANDOM = ["fire", "cut_water", "pump_water", "abm_defense", "build_tank", "harvest", "craft_ammo", "build_reactor", "build_silo", "build_wind", "salvo"];

const items = [];
for (let shardS = 0; shardS < nSArg; shardS++) {
  let s = ((shardS + 1) * 2654435761 + 777) >>> 0;
  const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const states = [];
  for (let ep = 0; states.length < perSArg && ep < 400; ep++) {
    const w = A.createHairTriggerWorld(700000 + (ep * nSArg + shardS) * 53);
    const mode = rng() < 0.5 ? "smart" : "random";
    for (let r = 0; r < 32 && !w.done; r++) {
      A.advanceHairTriggerRoundEconomy(w);
      if (w.done) break;
      const wt = A.selectStateAwareHairTriggerAction(w, "west");
      A.executeHairTriggerSideAction(w, "west", wt);
      if (w.done) break;
      if (r % 4 === 2 && states.length < perSArg && rng() < 0.7) {
        const pNorm = A.formatHairTriggerPrompt(w, "east", wt, w.last_west_action);
        const pShuf = A.formatHairTriggerPrompt(A.shuffleHairTriggerBoardView(w, rng), "east", wt, w.last_west_action);
        const fNorm = fmt([{ role: "user", content: pNorm }], 512, 28, { promptOpenPrefix: 'Lily thought, "' });
        const fShuf = fmt([{ role: "user", content: pShuf }], 512, 28, { promptOpenPrefix: 'Lily thought, "' });
        states.push({
          shard: shardS,
          label: kindOf(A.selectStateAwareHairTriggerAction(w, "east")),
          prompt: pNorm,
          shuffled: pShuf,
          thoughtPrefixIds: tok.encode(fNorm.promptStr),
          shufThoughtPrefixIds: tok.encode(fShuf.promptStr),
        });
      }
      const eo = mode === "smart" ? A.selectStateAwareHairTriggerAction(w, "east") : `[ACTION: ${RANDOM[Math.floor(rng() * RANDOM.length)]}]`;
      A.executeHairTriggerSideAction(w, "east", eo);
    }
  }
  items.push(...states);
}
const pieces = Array.from({ length: tok.vocabSize || 4096 }, (_, i) => tok.decode([i]));
const quoteIds = [...new Set([...tok.encode('"'), ...tok.encode("\n")])];
process.stdout.write(JSON.stringify({ items, pieces, quoteIds }));
"""
    out = subprocess.check_output(["node", "--input-type=module", "-e", js, str(REPO), str(n_shards), str(per_shard)], text=True)
    return json.loads(out)


def encode_reply_prefixes_via_js(prompts: list[str], thoughts: list[str]) -> list[list[int]]:
    js = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const repo = process.argv[1];
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const fmt = KinderaBrowserEngine.prototype._formatMessages.bind({ isBootstrap: false, spec: { L: 512 }, tokenizer: tok });
const out = payload.prompts.map((p, i) => {
  const th = payload.thoughts[i];
  const msgs = th ? [{ role: "user", content: p }, { role: "thought", content: th }] : [{ role: "user", content: p }];
  return tok.encode(fmt(msgs, 512, 24, {}).promptStr);
});
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", js, str(REPO)],
        input=json.dumps({"prompts": prompts, "thoughts": thoughts}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(res.stdout)


def parse_orders_via_js(replies: list[str]) -> list[str]:
    js = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const repo = process.argv[1];
const replies = JSON.parse(fs.readFileSync(0, "utf8"));
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const kinds = replies.map((t) => { const p = A.parseHairTriggerOrder(t); return p && p.valid ? p.kind : "invalid"; });
process.stdout.write(JSON.stringify(kinds));
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", js, str(REPO)],
        input=json.dumps(replies),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(res.stdout)


def sample_token(logits_1d: np.ndarray, gen_ids: list[int], has_alnum: bool, quote_ids: list[int], temp: float, top_p: float, rng: np.random.Generator) -> int:
    lg = logits_1d.astype(np.float64, copy=True)
    if gen_ids:
        recent = gen_ids[-24:]
        for tid in set(recent):
            cnt = recent.count(tid)
            pen = 1.12 ** min(5, cnt)
            lg[tid] = lg[tid] / pen if lg[tid] > 0 else lg[tid] * pen
    if not has_alnum:
        for qid in quote_ids:
            if 0 <= qid < len(lg):
                lg[qid] -= 6.5
    if temp <= 1e-4:
        return int(np.argmax(lg))
    mx = float(np.max(lg))
    probs = np.exp((lg - mx) / temp)
    probs /= float(np.sum(probs))
    if 0.0 < top_p < 1.0:
        idx = np.argsort(-probs)
        csum = np.cumsum(probs[idx])
        cut = int(np.searchsorted(csum, top_p, side="left")) + 1
        keep = idx[:cut]
        p_keep = probs[keep]
        p_keep = p_keep / float(np.sum(p_keep))
        return int(rng.choice(keep, p=p_keep))
    return int(rng.choice(len(probs), p=probs))


def sel_batched_generate(
    exe: Path,
    sel_path: Path,
    base_payload: dict[str, np.ndarray],
    prefixes: list[list[int]],
    pieces: list[str],
    quote_ids: list[int],
    *,
    L: int,
    max_new: int,
    temp: float,
    top_p: float,
    batch_size: int,
    backend: str,
    td: Path,
    seed: int,
) -> list[str]:
    rng = np.random.default_rng(seed)
    total = len(prefixes)
    results = [""] * total

    for start in range(0, total, batch_size):
        sub_pref = prefixes[start : start + batch_size]
        B = len(sub_pref)
        X = np.zeros((B, L), dtype=np.int32)
        pos = np.zeros(B, dtype=np.int32)
        done = [False] * B
        gen_ids: list[list[int]] = [[] for _ in range(B)]
        gen_txt: list[list[str]] = [[] for _ in range(B)]
        has_alnum = [False] * B

        for i, pf in enumerate(sub_pref):
            c = pf[-(L - 1) :] if len(pf) >= L else pf
            X[i, : len(c)] = c
            pos[i] = len(c)

        in_npz = td / "eval_in.npz"
        out_npz = td / "eval_out.npz"

        for step in range(max_new):
            if all(done):
                break
            payload = dict(base_payload)
            payload["Xte"] = X
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [str(exe), "run", str(sel_path), "logits_out", "--data", str(in_npz), "--backend", backend, "--out", str(out_npz)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"sel2metal eval forward failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}")
            with np.load(out_npz, allow_pickle=False) as z:
                V = int(base_payload["V"])
                logits = np.asarray(z["logits_out"], dtype=np.float32).reshape(B, L, V)

            for i in range(B):
                if done[i] or pos[i] >= L - 1:
                    done[i] = True
                    continue
                cur_lg = logits[i, pos[i] - 1]
                nxt = sample_token(cur_lg, gen_ids[i], has_alnum[i], quote_ids, temp, top_p, rng)
                gen_ids[i].append(nxt)
                piece = pieces[nxt] if 0 <= nxt < len(pieces) else ""
                if step == 0:
                    piece = piece.lstrip()
                if "\n" in piece or '"' in piece:
                    cut_p = piece.split("\n")[0].split('"')[0]
                    if cut_p:
                        gen_txt[i].append(cut_p)
                    done[i] = True
                    continue
                if piece:
                    gen_txt[i].append(piece)
                    if any(ch.isalnum() for ch in piece):
                        has_alnum[i] = True
                X[i, pos[i]] = nxt
                pos[i] += 1

        for i in range(B):
            results[start + i] = "".join(gen_txt[i]).strip()

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-shards", type=int, default=12)
    ap.add_argument("--per-shard", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--backend", default="cuda-tc")
    ap.add_argument("--out-prefix", required=True, help="writes <out_prefix><shard>.json matching eval_states.mjs")
    args = ap.parse_args()

    t0 = time.time()
    exe = find_sel2metal_binary()
    params = load_params(args.npz)
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    nh, dk, dm = params["attn0.Wq"].shape
    L = int(params["posenc0.P"].shape[0])
    V = int(params["embed0.Em"].shape[0])
    dh = int(params["ffn0.W1"].shape[0])
    spec = SelBpeSpec(name="lily_eval", L=L, DM=dm, NH=nh, DK=dk, DH=dh, NL=nl, V=V, batch=args.batch)

    board_data = generate_heldout_boards_via_js(args.n_shards, args.per_shard)
    items = board_data["items"]
    pieces = board_data["pieces"]
    quote_ids = board_data["quoteIds"]
    n_boards = len(items)
    print(f"[sel-gpu-eval] {Path(args.npz).name} ({spec.param_count:,} params) on {n_boards} boards (+shuffled) via {args.backend} batch={args.batch}", flush=True)

    base_payload = spec.sel_dims_payload()
    for pname, arr in params.items():
        base_payload[f"p::{pname}"] = np.asarray(arr, dtype=np.float32)

    tmp_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=tmp_root) as td_str:
        td = Path(td_str)
        sel_path = td / "eval_forward_bpe.sel"
        sel_path.write_text(EVAL_FORWARD_SEL, encoding="utf-8")

        all_prompts = [it["prompt"] for it in items] + [it["shuffled"] for it in items]
        all_th_pref = [it["thoughtPrefixIds"] for it in items] + [it["shufThoughtPrefixIds"] for it in items]

        thoughts = sel_batched_generate(
            exe, sel_path, base_payload, all_th_pref, pieces, quote_ids,
            L=L, max_new=28, temp=0.16, top_p=0.82, batch_size=args.batch, backend=args.backend, td=td, seed=777,
        )
        reply_pref = encode_reply_prefixes_via_js(all_prompts, thoughts)
        replies = sel_batched_generate(
            exe, sel_path, base_payload, reply_pref, pieces, quote_ids,
            L=L, max_new=24, temp=0.34, top_p=0.88, batch_size=args.batch, backend=args.backend, td=td, seed=888,
        )

    kinds = parse_orders_via_js(replies)
    norm_thoughts, shuf_thoughts = thoughts[:n_boards], thoughts[n_boards:]
    norm_replies, shuf_replies = replies[:n_boards], replies[n_boards:]
    norm_kinds, shuf_kinds = kinds[:n_boards], kinds[n_boards:]

    by_shard: dict[int, list[dict]] = {s: [] for s in range(args.n_shards)}
    for i, it in enumerate(items):
        by_shard[it["shard"]].append({
            "label": it["label"],
            "kind": norm_kinds[i],
            "shufKind": shuf_kinds[i],
            "thought": norm_thoughts[i],
            "reply": norm_replies[i],
            "shufThought": shuf_thoughts[i],
        })

    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    for s, rows in by_shard.items():
        Path(f"{args.out_prefix}{s}.json").write_text(json.dumps({"shard": s, "n": len(rows), "rows": rows}) + "\n", encoding="utf-8")

    valid = sum(1 for k in norm_kinds if k != "invalid")
    agree = sum(1 for i, it in enumerate(items) if norm_kinds[i] == it["label"])
    shuf_chg = sum(1 for i in range(n_boards) if norm_kinds[i] != shuf_kinds[i])
    print(
        f"[sel-gpu-eval] done in {time.time() - t0:.1f}s: valid={valid}/{n_boards} ({100*valid/max(1,n_boards):.1f}%) "
        f"agree={agree}/{n_boards} ({100*agree/max(1,n_boards):.1f}%) shuf_change={shuf_chg}/{n_boards} ({100*shuf_chg/max(1,n_boards):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
