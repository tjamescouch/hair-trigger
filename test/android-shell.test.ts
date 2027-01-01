import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const webUrl = (f: string) => pathToFileURL(join(repoRoot, "src", "web", f)).href;

describe("native Android shell", () => {
  it("ships a WebView project that copies the web build and does not bundle the 338 MB checkpoint", () => {
    assert.ok(existsSync(join(repoRoot, "android", "app", "src", "main", "java", "com", "tjamescouch", "hairtrigger", "MainActivity.kt")));
    assert.ok(existsSync(join(repoRoot, "android", "app", "src", "main", "java", "com", "tjamescouch", "hairtrigger", "CheckpointStore.kt")));
    const gradle = readFileSync(join(repoRoot, "android", "app", "build.gradle.kts"), "utf8");
    assert.ok(gradle.includes("**/*.npz"));
    assert.ok(gradle.includes("minSdk = 31"));
    const store = readFileSync(join(repoRoot, "android", "app", "src", "main", "java", "com", "tjamescouch", "hairtrigger", "CheckpointStore.kt"), "utf8");
    assert.ok(store.includes("338_357_786"));
    assert.ok(store.includes("Range"));
    const activity = readFileSync(join(repoRoot, "android", "app", "src", "main", "java", "com", "tjamescouch", "hairtrigger", "MainActivity.kt"), "utf8");
    assert.ok(activity.includes("index.html?model=ht"));
    assert.ok(activity.includes("onTrimMemory"));
    assert.ok(activity.includes("__HT_ANDROID_APP__"));
    assert.ok(activity.includes("HairTriggerNative"));
    const workflow = readFileSync(join(repoRoot, ".github", "workflows", "android.yml"), "utf8");
    assert.ok(workflow.includes("assembleDebug"));
    assert.ok(workflow.includes("upload-artifact"));
    assert.ok(workflow.includes("hair-trigger-debug-apk"));
  });

  it("treats a native 8 GB Android phone as enough RAM", async () => {
    const host = await import(webUrl("inbrowser-host.mjs"));
    const native = host.assessBrowserMemory({
      nav: { userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36" },
      nativePhysicalMemoryBytes: 8 * 1024 ** 3,
    });
    assert.equal(native.lowMemory, false);
    assert.ok(native.summary.includes("native"));
  });

  it("Android boot waits for the real checkpoint and does not invent orders if it is missing", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(host.includes("loadHairTriggerLilyFromNativeApp"));
    assert.ok(host.includes("__HT_ANDROID_APP__"));
    assert.ok(host.includes("HairTriggerNative.ensureCheckpoint"));
    assert.ok(host.includes("ht-android-memory-warning"));
    assert.ok(host.includes("No placeholder orders are played"));
    const html = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8");
    assert.ok(html.includes("loadHairTriggerLilyFromNativeApp"), "files/web rebuilt with the Android boot path");
  });
});
