/**
 * VoxDay: the user talks (voice or typed) to one or more of the transformer instances that exist in the in-browser
 * runtime, at a chosen role level ("system" or "user"), and sees each instance's REAL reply. Nothing here writes text
 * for a model: a reply is exactly what `engine.generateReply` sampled, even if it is gibberish.
 *
 * Which instances exist (src/web/inbrowser-host.mjs `bootKinderaInBrowser`):
 *   - `engine`        - Lily's KinderaBrowserEngine (the loaded checkpoint, e.g. hair-trigger-lily-85m).
 *   - the "twin"      - NOT a separate model: in Hair Trigger the West "twin" is the same `engine` instance with the
 *                       same weights (browser-arena.mjs `westEngine`). Addressing it calls the same engine; the only
 *                       difference is that VoxDay keeps a separate conversation history for it.
 *   - `nonTwinEngine` - the non-twin co-op partner (`nontwin-partner-1.9m.npz`, bootstrap seed 91827319); while it is
 *                       a bootstrap (untrained) instance its replies are untrained output, and the UI says so.
 *
 * How the roles map onto these models. The BPE models have NO chat roles or special tokens; they were trained on
 * prose. `KinderaBrowserEngine._formatMessages` turns messages into prose (L >= 512 models call the user "James",
 * smaller/bootstrap ones "Sam"):
 *   user:   "<text>" said James.            ("asked" if it ends with "?")
 *   system: "<text>" said James.\n"Okay, I understand." said Lily.
 * i.e. "system" is the same quoted speech plus a FIXED, hand-written acknowledgement line that the engine inserts
 * into the PROMPT (it is never shown as model output), and system text is cut to 480 characters. The models were not
 * trained on this distinction (the Hair Trigger SFT data uses user turns only), so "system" is not an instruction
 * channel the model is known to obey; the UI labels it that way.
 *
 * Prompt budget: the 400-token board-prompt rule (AGENTS.md) is about Hair Trigger board prompts, which VoxDay does
 * not change. VoxDay turns go through `_formatMessages`, which keeps the newest turns that fit in
 * L - reserveNew - 4 tokens and evicts older ones; a single turn is capped here at VOXDAY_MAX_TEXT_CHARS so it can
 * never fill the 512-token context by itself.
 */

export const VOXDAY_ROLES = Object.freeze(["user", "system"]);
export const VOXDAY_MAX_TEXT_CHARS = 600;
export const VOXDAY_HISTORY_TURNS = 6;
export const VOXDAY_MAX_NEW_TOKENS = 44;

/** The addressable instances, from what the runtime actually holds. Missing engines are left out. */
export function voxDayTargets({ engine = null, nonTwinEngine = null } = {}) {
  const out = [];
  if (engine) {
    out.push({ id: "lily", label: "Lily", engine, speaker: "lily", note: engine.isBootstrap ? "bootstrap (untrained) weights" : "" });
    out.push({ id: "twin", label: "Twin (same weights + engine as Lily)", engine, speaker: "sam", note: "same model instance as Lily; separate VoxDay history only" });
  }
  if (nonTwinEngine) {
    out.push({ id: "nontwin", label: "Non-twin partner", engine: nonTwinEngine, speaker: "sam", note: nonTwinEngine.isBootstrap ? "bootstrap (untrained) weights" : "" });
  }
  return out;
}

export function normalizeVoxDayText(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim().slice(0, VOXDAY_MAX_TEXT_CHARS);
}

/** Messages for one target: its recent VoxDay history + the new turn at `role`. */
export function buildVoxDayMessages(history, text, role) {
  if (!VOXDAY_ROLES.includes(role)) throw new Error(`role must be one of ${VOXDAY_ROLES.join(", ")}`);
  const clean = normalizeVoxDayText(text);
  if (!clean) throw new Error("empty utterance");
  const past = (history || []).slice(-2 * VOXDAY_HISTORY_TURNS);
  return [...past, { role, content: clean }];
}

/** Exact prompt text + token count the engine will see (uses the engine's own formatter and tokenizer). */
export function voxDayPromptPreview(engine, messages) {
  const L = Number(engine?.spec?.L || 512);
  if (typeof engine?._formatMessages !== "function") return null;
  const { promptStr } = engine._formatMessages(messages, L, VOXDAY_MAX_NEW_TOKENS);
  const tokens = engine.tokenizer ? engine.tokenizer.encode(promptStr).length : null;
  return { promptStr, tokens, contextLimit: L };
}

/**
 * Send one utterance to the selected targets, one after another (the twin and Lily share an engine, so calls are
 * serialised). Returns per-target { id, label, role, reply, promptTokens, error }. `histories` (a Map id -> messages)
 * is updated with the user turn and the model's actual reply.
 */
export async function voxDaySend({ text, role = "user", targetIds = [], targets = [], histories = new Map(), generate = null }) {
  const results = [];
  for (const id of targetIds) {
    const t = targets.find((x) => x.id === id);
    if (!t) { results.push({ id, error: "no such model instance in this runtime" }); continue; }
    const hist = histories.get(id) || [];
    let messages;
    try { messages = buildVoxDayMessages(hist, text, role); } catch (e) { results.push({ id, label: t.label, error: String(e.message || e) }); continue; }
    const preview = voxDayPromptPreview(t.engine, messages);
    try {
      const reply = generate
        ? await generate(t, messages)
        : await t.engine.generateReply(messages, { maxNewTokens: VOXDAY_MAX_NEW_TOKENS, temperature: 0.42 });
      const replyText = String(reply ?? "");
      histories.set(id, [...messages, { role: "assistant", content: replyText }].slice(-2 * VOXDAY_HISTORY_TURNS));
      results.push({ id, label: t.label, note: t.note, speaker: t.speaker, role, reply: replyText, promptTokens: preview?.tokens ?? null, contextLimit: preview?.contextLimit ?? null });
    } catch (e) {
      results.push({ id, label: t.label, role, error: String(e?.message || e) });
    }
  }
  return results;
}
