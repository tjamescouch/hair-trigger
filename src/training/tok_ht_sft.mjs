// Tokenize ht_sft.jsonl with the game's own BPE into a packed npz-friendly JSON (ids + loss mask start).
// Pieces are encoded separately at the points where generation starts in-game:
//   P1 = '"<board>" said James.\nLily thought, "'   (context, no loss)
//   P2 = '<thought>"\n"'                            (loss: the reason)
//   P3 = '<order>" said Lily.'                      (loss: the order)
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const [inp, out] = [process.argv[2] || "ht_sft.jsonl", process.argv[3] || "ht_sft_tok.jsonl"];
const fd = fs.openSync(out, "w");
let n = 0, maxLen = 0;
for (const line of fs.readFileSync(inp, "utf8").split("\n")) {
  if (!line.trim()) continue;
  const ex = JSON.parse(line);
  const t = ex.text;
  const a = ex.train_from_char;
  const b = t.indexOf('"\n"', a) + 3;
  const p1 = tok.encode(t.slice(0, a)), p2 = tok.encode(t.slice(a, b)), p3 = tok.encode(t.slice(b));
  const ids = [...p1, ...p2, ...p3];
  maxLen = Math.max(maxLen, ids.length);
  fs.writeSync(fd, JSON.stringify({ ids, loss_from: p1.length, side: ex.side }) + "\n");
  n++;
}
fs.closeSync(fd);
console.log(JSON.stringify({ n, maxLen }));
