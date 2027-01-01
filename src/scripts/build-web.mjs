#!/usr/bin/env node
/**
 * Build Self-Contained Static Pure-Browser Bundle (`scripts/build-web.mjs` -> `web/`).
 *
 * Produces `web/index.html`, `web/inbrowser-bundle.js`, `web/favicon.svg`,
 * `web/favicon.ico`, and stages `web/models/kaldera.vrm` + `web/models/commander.vrm` so Kindera runs 100% client-side in any
 * browser tab (GitHub Pages, `:5174/web/`, `npx serve web`, AND `file:///.../web/index.html`!).
 */

import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = join(__dirname, "..", "..");
const avatarDir = join(root, "files", "avatar");
const webSrcDir = join(root, "src", "web");
const webDir = join(root, "files", "web");

mkdirSync(join(webDir, "models"), { recursive: true });
mkdirSync(join(webDir, "checkpoints"), { recursive: true });
if (existsSync(join(webSrcDir, "default-bpe.json"))) copyFileSync(join(webSrcDir, "default-bpe.json"), join(webDir, "default-bpe.json"));

for (const asset of ["favicon.svg", "favicon.ico", "logo.png", "social-preview.png", "sel_ballistics_webgl.js", "progressive_heightmap.js", "strataweave_buildings.js"]) {
  const src = join(avatarDir, asset);
  if (existsSync(src)) copyFileSync(src, join(webDir, asset));
}

const texSrcDir = join(avatarDir, "textures");
if (existsSync(texSrcDir)) {
  const texDstDir = join(webDir, "textures");
  mkdirSync(texDstDir, { recursive: true });
  for (const f of readdirSync(texSrcDir)) {
    if (/\.(png|jpe?g|webp)$/i.test(f)) copyFileSync(join(texSrcDir, f), join(texDstDir, f));
  }
}

const musicSrcDir = join(avatarDir, "music");
if (existsSync(musicSrcDir)) {
  const musicDstDir = join(webDir, "music");
  mkdirSync(musicDstDir, { recursive: true });
  const tracks = [];
  const seen = new Set();
  const srcManifest = join(musicSrcDir, "tracks.json");
  if (existsSync(srcManifest)) {
    try {
      const parsed = JSON.parse(readFileSync(srcManifest, "utf-8"));
      if (Array.isArray(parsed?.tracks)) {
        for (const rt of parsed.tracks) {
          if (rt?.url && rt?.title && !seen.has(String(rt.title).toLowerCase())) {
            seen.add(String(rt.title).toLowerCase());
            tracks.push({ url: String(rt.url), title: String(rt.title) });
          }
        }
      }
    } catch {}
  }
  const mp3s = readdirSync(musicSrcDir).filter((f) => /^[A-Za-z0-9._-]+\.mp3$/i.test(f)).sort();
  for (const f of mp3s) {
    copyFileSync(join(musicSrcDir, f), join(musicDstDir, f));
    const title = f.replace(/\.mp3$/i, "").replace(/^\d+[_-]+/, "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
    if (!seen.has(title.toLowerCase())) {
      seen.add(title.toLowerCase());
      tracks.push({ url: `./music/${f}`, title });
    }
  }
  writeFileSync(join(musicDstDir, "tracks.json"), JSON.stringify({ ok: true, tracks }, null, 2), "utf-8");
}

// kaldera.vrm: the generals / talking avatar. commander.vrm: the human commander's body (HT_COMMANDER_MODEL_URL).
for (const name of ["kaldera.vrm", "commander.vrm"]) {
  const vrmSrc = join(avatarDir, "models", name);
  const vrmDst = join(webDir, "models", name);
  if (existsSync(vrmSrc) && (!existsSync(vrmDst) || statSync(vrmDst).size !== statSync(vrmSrc).size)) {
    copyFileSync(vrmSrc, vrmDst);
  }
}

// remnants.glb: modelled wrecks and fallen figures for the opt-in "Keep destroyed units" setting
// (made by src/blender/remnants.py). Always copied: it is small and changes when the meshes are remade.
const remnantsSrc = join(avatarDir, "models", "remnants.glb");
if (existsSync(remnantsSrc)) copyFileSync(remnantsSrc, join(webDir, "models", "remnants.glb"));

// Create self-contained inlineable ESM bundles for BOTH the Dedicated LLM Web Worker (`llm-worker.mjs`)
// and the main host runtime (`inbrowser-host.mjs`), marking `node:zlib` external for browser builds!
const workerEntryPath = join(webSrcDir, "llm-worker.mjs");
const workerBundlePath = join(webDir, "llm-worker-bundle.mjs");
const entryPath = join(webSrcDir, "inbrowser-host.mjs");
const bundlePath = join(webDir, "inbrowser-bundle.mjs");

function bundleBrowserEsm(inFile, outFile) {
  const esbuildBin = join(root, "src", "node_modules", ".bin", "esbuild");
  try {
    execFileSync(
      esbuildBin,
      [inFile, "--bundle", `--outfile=${outFile}`, "--format=esm", "--platform=browser", "--target=es2022", "--external:node:zlib"],
      { cwd: join(root, "src"), stdio: "pipe" },
    );
    const code = readFileSync(outFile, "utf-8");
    unlinkSync(outFile);
    return code;
  } catch {
    try {
      const bunBin = existsSync("/Users/jamescouch/.bun/bin/bun") ? "/Users/jamescouch/.bun/bin/bun" : "bun";
      execFileSync(bunBin, ["build", inFile, "--outfile", outFile, "--format", "esm", "--target", "browser", "--external", "node:zlib"], {
        cwd: join(root, "src"),
        stdio: "pipe",
      });
      const code = readFileSync(outFile, "utf-8");
      unlinkSync(outFile);
      return code;
    } catch {
      if (existsSync(outFile)) return readFileSync(outFile, "utf-8");
      return "";
    }
  }
}

const inlineWorkerCode = bundleBrowserEsm(workerEntryPath, workerBundlePath);
const inlineAimWorkerCode = bundleBrowserEsm(join(webSrcDir, "aim-worker.mjs"), join(webDir, "aim-worker-bundle.mjs"));
const inlineBundleCode = bundleBrowserEsm(entryPath, bundlePath);

// Escape `</script` inside string literals (e.g. BPE vocab tokens or WGSL comments) so inline `<script>` never terminates early!
const safeInlineJs = inlineBundleCode
  ? inlineBundleCode.replace(/<\/script/gi, "<\\/script").replace(/\bexport\s*\{[^}]*\}\s*;?/g, "")
  : "";
const safeWorkerJson = inlineWorkerCode
  ? JSON.stringify(inlineWorkerCode).replace(/<\/script/gi, "<\\/script")
  : '""';
const safeAimWorkerJson = inlineAimWorkerCode
  ? JSON.stringify(inlineAimWorkerCode).replace(/<\/script/gi, "<\\/script")
  : '""';

const BOOT_SNIPPET = safeInlineJs
  ? `<script type="module">\nwindow.__HT_LLM_WORKER_CODE__ = ${safeWorkerJson};\nwindow.__HT_AIM_WORKER_CODE__ = ${safeAimWorkerJson};\n${safeInlineJs}\nwindow.__KINDERA_BOOT_PROMISE__ = bootKinderaInBrowser();\nawait window.__KINDERA_BOOT_PROMISE__;\n</script>`
  : `<script type="module">\nimport { bootKinderaInBrowser } from "./inbrowser-host.mjs";\nwindow.__KINDERA_BOOT_PROMISE__ = bootKinderaInBrowser();\nawait window.__KINDERA_BOOT_PROMISE__;\n</script>`;

function transformHtmlForStaticWeb(rawHtml, isIndex) {
  let out = rawHtml;
  // Relative favicon & weights iframe paths so sub-path static hosting (GitHub Pages `/kindera/`, `:5174/web/`, `file://`) works!
  out = out.replace(/href="\/favicon\.(svg|ico)"/g, 'href="./favicon.$1"');
  out = out.replace(/href="\/logo\.png"/g, 'href="./logo.png"');
  out = out.replace(/src="\/logo\.png"/g, 'src="./logo.png"');
  out = out.replace(/href="\/"/g, 'href="./index.html"');
  out = out.replace(/"\/\?v="/g, '"./?v="');
  if (isIndex) {
    out = out.replace(/from "\/sel_ballistics_webgl\.js"/g, 'from "./sel_ballistics_webgl.js"');
    out = out.replace(/from "\/progressive_heightmap\.js"/g, 'from "./progressive_heightmap.js"');
    out = out.replace(/from "\/strataweave_buildings\.js"/g, 'from "./strataweave_buildings.js"');
    out = out.replace(/<title>([^<]*)<\/title>/, "<title>$1 · Pure-Browser WebGPU</title>");
    // Ensure main module script awaits `window.__KINDERA_BOOT_PROMISE__` before firing `/config`, `/events`, or `/game`!
    out = out.replace(
      "const _bootSearch = new URLSearchParams(window.location.search);",
      "if (window.__KINDERA_BOOT_PROMISE__) await window.__KINDERA_BOOT_PROMISE__;\nconst _bootSearch = new URLSearchParams(window.location.search);",
    );
  } else {
    // (Non-index pages only; Hair Trigger now ships just index.html.) Convert classic `<script>` to a module that awaits `window.__KINDERA_BOOT_PROMISE__`.
    out = out.replace("<script>\n(() => {", '<script type="module">\nif (window.__KINDERA_BOOT_PROMISE__) await window.__KINDERA_BOOT_PROMISE__;\n(() => {');
  }

  // CRITICAL HTML SPEC RULE: `<script type="importmap">` MUST appear BEFORE any `<script type="module">`!
  const importMapEndIdx = out.indexOf("</script>", out.indexOf('<script type="importmap"'));
  if (out.includes('<script type="importmap"') && importMapEndIdx >= 0) {
    const afterImportMap = importMapEndIdx + "</script>".length;
    out = out.slice(0, afterImportMap) + "\n" + BOOT_SNIPPET + out.slice(afterImportMap);
  } else {
    const firstScriptIdx = out.indexOf("<script");
    if (firstScriptIdx >= 0) {
      out = out.slice(0, firstScriptIdx) + BOOT_SNIPPET + "\n" + out.slice(firstScriptIdx);
    }
  }
  return out;
}

const indexHtml = readFileSync(join(avatarDir, "index.html"), "utf-8");

writeFileSync(join(webDir, "index.html"), transformHtmlForStaticWeb(indexHtml, true), "utf-8");

console.log("[build-web] Built self-contained pure-browser Hair Trigger WebGPU bundle in web/ (index.html, importmap-first, file:// & HTTP ready).");
