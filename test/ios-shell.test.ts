import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const webUrl = (f: string) => pathToFileURL(join(repoRoot, "src", "web", f)).href;

describe("native iOS shell", () => {
  it("ships a WKWebView project that copies the web build and does not bundle the 338 MB checkpoint", () => {
    assert.ok(existsSync(join(repoRoot, "ios", "HairTrigger.xcodeproj", "project.pbxproj")));
    assert.ok(existsSync(join(repoRoot, "ios", "HairTrigger", "GameView.swift")));
    assert.ok(existsSync(join(repoRoot, "ios", "HairTrigger", "CheckpointStore.swift")));
    const copy = readFileSync(join(repoRoot, "ios", "scripts", "copy-web.sh"), "utf8");
    assert.ok(copy.includes("*.npz"));
    assert.ok(copy.includes("-delete"));
    const store = readFileSync(join(repoRoot, "ios", "HairTrigger", "CheckpointStore.swift"), "utf8");
    assert.ok(store.includes("338_357_786"));
    assert.ok(store.includes("Range"));
    const game = readFileSync(join(repoRoot, "ios", "HairTrigger", "GameView.swift"), "utf8");
    assert.ok(game.includes("hair-trigger://app/index.html?model=ht"));
    assert.ok(game.includes("didReceiveMemoryWarningNotification"));
    const pbx = readFileSync(join(repoRoot, "ios", "HairTrigger.xcodeproj", "project.pbxproj"), "utf8");
    assert.ok(pbx.includes("IPHONEOS_DEPLOYMENT_TARGET = 26.0"));
    const workflow = readFileSync(join(repoRoot, ".github", "workflows", "ios.yml"), "utf8");
    assert.ok(workflow.includes("iphonesimulator"));
    assert.ok(workflow.includes("CODE_SIGNING_ALLOWED=NO"));
    assert.ok(workflow.includes("macos-26"), "iOS 26 SDK needs the macos-26 runner, not macos-15 / Xcode 16.4");
  });

  it("treats a native 8 GB iPhone as enough RAM, and still flags an iPhone with no native memory report", async () => {
    const host = await import(webUrl("inbrowser-host.mjs"));
    const phone = host.assessBrowserMemory({
      nav: { userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X)" },
    });
    assert.equal(phone.lowMemory, true, "Safari on iPhone exposes no deviceMemory, so the browser path stays cautious");
    const native = host.assessBrowserMemory({
      nav: { userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X)" },
      nativePhysicalMemoryBytes: 8 * 1024 ** 3,
    });
    assert.equal(native.lowMemory, false);
    assert.ok(native.summary.includes("native"));
    assert.ok(Math.abs(native.deviceRamGb - 8) < 0.01);
  });

  it("iOS boot waits for the real checkpoint and does not invent orders if it is missing", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(host.includes("loadHairTriggerLilyFromIosApp"));
    assert.ok(host.includes("No placeholder orders are played"));
    assert.ok(host.includes("releaseMainThreadWeightCopies"));
    assert.ok(host.includes("if (!(nativeShellApp() && engine.isBootstrap && !quickGameChosen)) releaseBootGate"));
    const html = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8");
    assert.ok(html.includes("loadHairTriggerLilyFromIosApp"), "files/web rebuilt with the iOS boot path");
  });
});
