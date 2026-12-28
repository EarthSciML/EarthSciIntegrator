// Replays the runs of a plan under WebAssembly (Node) and times each one
// with the host's clock: the Rust runtime compiled to wasm32-unknown-unknown
// as the module of rust/earthsci-integrator/examples/wasm_replay.rs, which
// holds the plan in memory and runs it once per request, as
// `run_plan --serve` does natively (D218). Build the module and run this
// with `tools/wasm-replay/run.sh`, which says what the arguments are.
//
//   node replay.mjs <module.wasm> <plan dir> <requests.jsonl> <out dir> [n] [options JSON]
//
// Each line of <requests.jsonl> is a request of `run_plan --serve`; the
// first [n] lines are run (default: all). Each run's states at every
// output time go to <out dir>/<the basename of the request's "json">, or
// <out dir>/out_<line>.json, as `run_plan --serve` writes them. Output names
// must be unique among the selected requests, ignoring case, and any casing
// of times.json is reserved.
// Standard error gets the load time and, per request, "initial state <s> s, run
// <s> s" in run_plan's words; <out dir>/times.json gets the same numbers.
// [options JSON] is the module's load options, for example
// '{"array_parameters": ["M.a"], "lanes": 8, "min_lockstep_lanes": 8}'
// (default '{}', run_plan's defaults): `array_parameters` names the array
// parameters the requests set, as `run_plan --serve --array-parameters`.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename, isAbsolute } from "node:path";
import { performance } from "node:perf_hooks";

const [wasmPath, planDir, requestsPath, outDir, nArg, optionsArg] = process.argv.slice(2);
if (!outDir) {
  console.error("usage: node replay.mjs <module.wasm> <plan dir> <requests.jsonl> <out dir> [n] [options JSON]");
  process.exit(2);
}
const lines = readFileSync(requestsPath, "utf8").split("\n").filter((l) => l.trim() !== "");
const n = nArg ? Math.min(Number(nArg), lines.length) : lines.length;
const timingName = "times.json";
const usedNames = new Set([timingName.toLowerCase()]);
const outputNames = [];
for (let i = 0; i < n; i++) {
  const req = JSON.parse(lines[i]);
  const name = req.json ? basename(req.json) : `out_${i}.json`;
  const key = name.toLowerCase();
  if (usedNames.has(key)) {
    console.error(`request ${i}: output name ${JSON.stringify(name)} is already used or reserved`);
    process.exit(1);
  }
  usedNames.add(key);
  outputNames.push(name);
}
mkdirSync(outDir, { recursive: true });

const decoder = new TextDecoder();
const encoder = new TextEncoder();
let wasm;
// The module's addresses and lengths arrive as signed 32-bit integers, and
// its memory grows past 2 GiB on the chem column: read them unsigned.
const u32 = (x) => x >>> 0;
const bytesAt = (ptr, len) => new Uint8Array(wasm.memory.buffer, u32(ptr), u32(len));
const text = (ptr, len) => decoder.decode(bytesAt(ptr, len));
const module = await WebAssembly.compile(readFileSync(wasmPath));
// The module's other imports come from dependencies built for JavaScript
// hosts through wasm-bindgen, which this host does not run. One is called:
// getrandom's `wasm_js` backend fills bytes at (pointer, length) with
// `crypto.getRandomValues` (EarthSciAST's schema validator seeds its hash
// tables with it). A call of any other is an error that names it.
const imports = { env: { esi_log: (ptr, len) => console.error(text(ptr, len)) } };
for (const { module: m, name, kind } of WebAssembly.Module.imports(module)) {
  if (kind !== "function" || imports[m]?.[name]) continue;
  (imports[m] ??= {})[name] =
    m === "__wbindgen_placeholder__" && name.startsWith("__wbg_getRandomValues_")
      ? (ptr, len) => globalThis.crypto.getRandomValues(bytesAt(ptr, len))
      : () => {
          throw new Error(`the module called its import ${m}.${name}, which this host does not provide`);
        };
}
const instance = await WebAssembly.instantiate(module, imports);
wasm = instance.exports;
wasm.esi_init();

// Copies `bytes` into memory the module allocates (and takes over).
function put(bytes) {
  const ptr = wasm.esi_alloc(bytes.length);
  bytesAt(ptr, bytes.length).set(bytes);
  return [ptr, bytes.length];
}
const answer = () => text(wasm.esi_answer_ptr(), wasm.esi_answer_len());
function check(code, what) {
  if (code !== 0) {
    console.error(`${what}: ${answer()}`);
    process.exit(1);
  }
}

const times = { load: null, runs: [] };
const t0 = performance.now();
const manifest = readFileSync(join(planDir, "plan.json"));
const derived = Object.keys(JSON.parse(manifest).derived ?? {});
for (const rel of ["plan.json", ...derived]) {
  if (isAbsolute(rel) || rel.split(/[/\\]/).includes("..")) {
    throw new Error(`invalid plan file path ${JSON.stringify(rel)}`);
  }
  const bytes = rel === "plan.json" ? manifest : readFileSync(join(planDir, rel));
  check(wasm.esi_add_file(...put(encoder.encode(rel)), ...put(bytes)), rel);
}
check(wasm.esi_load(...put(encoder.encode(optionsArg ?? "{}"))), "load");
times.load = (performance.now() - t0) / 1e3;
times.memory_bytes_loaded = wasm.memory.buffer.byteLength;
console.error(`load ${times.load.toFixed(2)} s, module memory ${(times.memory_bytes_loaded / 2 ** 20).toFixed(0)} MiB`);

for (const [i, name] of outputNames.entries()) {
  const ta = performance.now();
  check(wasm.esi_prepare(...put(encoder.encode(lines[i]))), `request ${i}: initial state`);
  const tb = performance.now();
  check(wasm.esi_run(), `request ${i}: run`);
  const tc = performance.now();
  writeFileSync(join(outDir, name), answer());
  const initial = (tb - ta) / 1e3, run = (tc - tb) / 1e3;
  times.runs.push({ out: name, initial, run });
  console.error(`initial state ${initial.toFixed(2)} s, run ${run.toFixed(2)} s`);
}
times.threads_started = u32(wasm.esi_threads_started());
times.memory_bytes = wasm.memory.buffer.byteLength;
writeFileSync(join(outDir, timingName), JSON.stringify(times, null, 1) + "\n");
console.error(`module memory ${(times.memory_bytes / 2 ** 20).toFixed(0)} MiB`);
