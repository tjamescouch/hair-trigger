// Speech must stop with the page. On a Mac, Web Speech is the system speech
// service, which reads out what it was handed after the tab is hidden or closed,
// so the page cancels its speech on pagehide / beforeunload / hidden, and queues
// nothing while hidden. This is a wiring check on the source; it does not play audio.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const read = (p: string) => readFileSync(join(root, p), "utf-8");

describe("speech stops with the page", () => {
  for (const page of ["files/avatar/index.html", "files/web/index.html"]) {
    it(`${page}: cancels all speech when the page is hidden or unloaded`, () => {
      const s = read(page);
      assert.match(s, /function silenceSpeechWithPage\(\) \{ clearSpeechQueue\(\); \}/);
      assert.match(s, /addEventListener\("pagehide", silenceSpeechWithPage\)/);
      assert.match(s, /addEventListener\("beforeunload", silenceSpeechWithPage\)/);
      assert.match(s, /visibilitychange", \(\) => \{ if \(document\.hidden\) silenceSpeechWithPage\(\); \}/);
      // clearSpeechQueue is what stops every voice path: the queue, the Kokoro WAV, and Web Speech
      const clear = s.slice(s.indexOf("function clearSpeechQueue()"), s.indexOf("function silenceSpeechWithPage"));
      assert.match(clear, /speechQueue\.length = 0/);
      assert.match(clear, /activeWavSource\.stop\(\)/);
      assert.match(clear, /speechSynthesis\.cancel\(\)/);
    });
    it(`${page}: queues no speech while hidden`, () => {
      const s = read(page);
      assert.match(s, /function speak\(text, speaker = "lily"\) \{\n  if \(document\.hidden\) return;/);
    });
  }
  it("the in-browser host's own Web Speech path says nothing while hidden", () => {
    const s = read("src/web/inbrowser-host.mjs");
    const fn = s.slice(s.indexOf("function speakInBrowser("), s.indexOf("function jsonResponse("));
    assert.ok(fn.indexOf("document.hidden") >= 0 && fn.indexOf("document.hidden") < fn.indexOf("speechSynthesis.speak("));
  });
});
