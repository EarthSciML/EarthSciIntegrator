// Prints how far the states of two replays are apart (tests/wasm/check.sh):
// per output file, "same bits" or the largest relative difference
// |a - b| / max(|a|, |b|) over every state at every output time.
//
//   node difference.mjs <dir a> <dir b>
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

const [a, b] = process.argv.slice(2);
const flat = (x) => (Array.isArray(x) ? x.flatMap(flat) : [x]);
for (const name of readdirSync(a).filter((f) => /^out_.*\.json$/.test(f)).sort()) {
  const x = JSON.parse(readFileSync(join(a, name), "utf8"));
  const y = JSON.parse(readFileSync(join(b, name), "utf8"));
  let worst = 0;
  let where = "";
  for (const v of Object.keys(x.states)) {
    const p = flat(x.states[v]);
    const q = flat(y.states[v]);
    p.forEach((u, i) => {
      const w = q[i];
      const d = u === w ? 0 : Math.abs(u - w) / Math.max(Math.abs(u), Math.abs(w));
      if (d > worst) [worst, where] = [d, v];
    });
  }
  const same = readFileSync(join(a, name), "utf8") === readFileSync(join(b, name), "utf8");
  console.log(`${name}: ${same ? "same bits" : `largest relative difference ${worst.toExponential(3)} in ${where}`}`);
}
