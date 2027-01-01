import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

// A name used outside the scope that declares it is a ReferenceError that stops the whole page at startup
// (the sim-net switch did that: declared inside the water solver, read by the settings panel).
const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const ts = createRequire(join(root, "src", "package.json"))("typescript");
// Older ones that do not run at startup. Fix them and take them off this list; add nothing to it.
const KNOWN = ["smoothstep", "renderGame", "hmWindUniforms"];
const WEBGPU = ["GPUBufferUsage", "GPUMapMode"];   // browser globals that TypeScript's DOM types lack
const CANNOT_FIND_NAME = new Set([2304, 2552, 18004]);

function undeclaredNames(code: string): string[] {
  const file = "/page.js";
  const options = { allowJs: true, checkJs: true, noEmit: true, types: [], target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext, lib: ["lib.esnext.d.ts", "lib.dom.d.ts"] };
  const host = ts.createCompilerHost(options);
  const readLib = host.getSourceFile.bind(host);
  host.getSourceFile = (name: string, version: unknown) => (name === file ? ts.createSourceFile(file, code, version, true, ts.ScriptKind.JS) : readLib(name, version));
  const fileExists = host.fileExists.bind(host);
  host.fileExists = (name: string) => name === file || fileExists(name);
  const program = ts.createProgram([file], options, host);
  return program.getSemanticDiagnostics(program.getSourceFile(file))
    .filter((d: { code: number }) => CANNOT_FIND_NAME.has(d.code))
    .map((d: { messageText: unknown }) => ts.flattenDiagnosticMessageText(d.messageText, " "))
    .filter((text: string) => ![...KNOWN, ...WEBGPU].some((name) => text.includes(`'${name}'`)));
}

for (const page of ["files/avatar/index.html", "files/web/index.html"]) {
  const path = join(root, page);
  test(`${page}: every name its script uses is declared where it is used`, { skip: !existsSync(path) && "page not built" }, () => {
    const scripts = [...readFileSync(path, "utf8").matchAll(/<script type="module"[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]!);
    assert.ok(scripts.length > 0, "no module script found");
    for (const code of scripts) assert.deepEqual(undeclaredNames(code), []);
  });
}
