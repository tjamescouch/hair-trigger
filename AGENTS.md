# Notes for agents working in this repository

This project is honest, scientific work. The owner would rather find out that something **doesn't work** than present
something that is pretending to be something it isn't. Read this before you change code, run experiments, write docs,
or tell the owner what is true.

## 1. Say only what you have verified

* **Read the code before describing it.** Do not explain how a subsystem works from memory or from the README. Open the
  file, trace the data flow, and name the file and function. (Example of what went wrong: the eye feed was described as
  "injected into the model" when, in the browser engine, the vector was computed but never read. It is only added to the
  input in the Python server path.)
* **"Done", "pushed", "merged", "loaded", "opened" are claims about the world.** Check them (`git status`, `gh pr view`,
  a test run, the actual page) before saying them. If a command only started, say it started.
* **State sample sizes.** One match is not a win rate. A few board states are not an evaluation. Say what was measured,
  on how many cases, and what it does **not** show.
* If you are unsure, say so, or go and measure. Never fill a gap with a plausible answer.
* Corrections are welcome and cheap. If you said something wrong, say so plainly and fix the record (README, model card, PR).

## 2. No fakes, no hacks

* No canned or pre-written fallback text standing in for model output. If the model outputs gibberish, show gibberish.
* No hand-patched logit masks or sampler penalties that make the model look better than it is.
* The 3D view shows **only what the rules resolved**. No random, visual-only outcomes (for example intercepts the rules did not make).
* Labels in the UI and docs must match behaviour. If a feature is untrained, unwired, or experimental, the label says so.
* Scripted/hand-written play must be labelled as such whenever it can be mistaken for the model.
* Report negative results. A failed experiment goes in the README or model card, not in the bin.

## 3. How the project is built (keep it this way)

* **One rulebook:** `src/web/browser-arena.mjs`. The browser game, the localhost player, the probes and the training data all
  use it. Do not create a second copy of the rules (no Python port). Costs and damage live in the constant tables at the top.
  The one planned exception is the SEL port for GPU self-play (`src/sel/hair_trigger_rules.sel`, plan in
  `src/sel/SEL_PORT_PLAN.md`): the JS stays the reference, the SEL takes its constants from the JS tables, and
  `src/training/sel_rules_diff.mjs` must show 0 differences for whatever is ported. Today that is the economy tick, the basic orders, harden_silo and single missiles including strike_silo (stages 0-4a).
* **Prompt budget:** the board prompt must stay at or under **400 BPE tokens** in the worst case (a test enforces it).
  The model's context is 512 tokens and it also has to write a reason and an order.
* **Training goes through the SEL toolchain:** the network, loss and optimiser are `ei-pure-sel/src/models/emergent_game_bpe.sel`
  compiled and run by `sel2metal` (Metal on a Mac, CUDA on NVIDIA). See `src/training/README.md`. Do not add ad-hoc PyTorch
  re-implementations of the model.
* **After any change to the rules or the prompt, regenerate the training data and retrain.** A model trained on an old prompt
  does not play the current game. Say so on the model card.
* Hand-written reference policies are labels and baselines, not the product. The goal is a model that plays from the board
  (and, eventually, from match outcomes), and the baselines must be re-run after rule changes.

## 4. Known truths (update these when they change)

* **Terminology.** **Simulation agent**: a model running inside the game harness together with what the harness gives it (its board prompt and eye input, its memory/KV context, and the order parser/rules pipeline that turns its text into moves). Lily, the twin and the non-twin partner are simulation agents; "model" means the weights alone (e.g. `hair-trigger-lily-85m`). Hand-written reference players are not simulation agents.

* **Vision is not trained and, in the browser engine, not wired in.** The 96x96 eye image is pooled to a 384-number vector and
  meant to enter layer 0 through `vision0.Wv`. The Python server (`kindera_server.py`) adds it to the input embedding; the
  browser engine (`webgpu-bpe-engine.mjs`) computes `liveRetinalVec` but never reads it, and updates a main-thread copy of the
  engine rather than the worker. The Hair Trigger model was fine-tuned on text only. Until a live-vs-blank-eyes ablation shows an
  effect, call it a text model. Plan: wire it into the worker, generate synthetic (frame, board text, order) data where the image
  carries information the text does not, train, then ablate.
* **Avatar motion has three sources:** a learned 14-gesture readout from the model's layers (`motor0.Wm`, partly hand-initialised and
  read from the finished order text), keyword matching on text for some gestures, and procedural blinks, breathing, gaze and lip sync.
  Do not describe it as only one of these.
* **First-mover order matters a lot** (second mover answers inside the round). Fair comparisons alternate who moves first.
* The default hosted model is `tjamescouch/hair-trigger-lily-85m`. It imitates the hand-written reference player (88.9% agreement
  on 144 held-out boards); no win rate against any opponent has been measured.

## 5. Working agreements

* **Branches and PRs:** branch from the latest `origin/main` (`git fetch` first; fetching and pushing need network access).
  One PR per change. Never push to a branch whose PR has already been merged (check `gh pr view N --json state`). The owner merges.
* **Generated files:** `files/web/*.html` are built from source (`cd src && npm run build:web`). If they conflict, take either side and
  rebuild. Run the full test suite before pushing (`cd src && npm test`); one test has been flaky before, so rerun once and investigate.
* **Performance:** frame hitches of ~100 ms are acceptable for this watch-the-AI game; multi-second freezes are not. Profile before guessing
  (the CPU profile of a real Chrome run found the 10-second freezes: the TTS voice was running on the render thread).
* **Hugging Face:** model cards state limits and what was and was not measured. Never delete or overwrite public models without being asked;
  archive or add a new repo instead. Keep the repos untouched while training and ablations are still running unless asked.
* **Cloud GPUs:** stop any Colab session as soon as the job is done and verify with `colab sessions`.
* **Keep the repo lean:** no screenshot bloat, no model weights or generated datasets in git, and keep the repo root small.
* Settings the owner rarely changes belong in the Settings popup, not the main screen.
