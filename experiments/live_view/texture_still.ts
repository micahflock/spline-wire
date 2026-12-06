// The still's detector (pipeline/detect.ts, detectFiducials) on 12 MP stills of
// the snap-fit chain on a flat and two wooden tables (make_texture_frames.py
// --still): its time (fastest and median of runs), the fiducials it finds, and
// how many lie on a pin. For before and after a change, run it on each
// revision (see README.md).
//
//   uv run python experiments/live_view/make_texture_frames.py out/live_view/texture-still --still
//   cd web && npx esbuild ../experiments/live_view/texture_still.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture_still.mjs
//   node ../out/live_view/texture_still.mjs ../out/live_view/texture-still [--runs N]
import { readFileSync } from "node:fs";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import { detectFiducials } from "../../web/src/pipeline/detect.ts";
import { med } from "./texture_frames.ts";

const args = process.argv.slice(2);
const D = args[0]!;
const runs = args.includes("--runs") ? Number(args[args.indexOf("--runs") + 1]) : 5;
const meta = JSON.parse(readFileSync(D + "/meta.json", "utf8"));
const spec = specFromDict(meta.chain);
const [W, H] = meta.size as [number, number];
console.log("frame             fastest  median (ms)  fiducials  on a pin  centres (sum, for comparing revisions)");
for (const f of meta.frames as { table: string; span: number; noise: number; file: string }[]) {
  const image = { width: W, height: H, data: new Uint8Array(readFileSync(`${D}/${f.file}`)) };
  const t: number[] = [];
  let found = detectFiducials(image, spec);
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    found = detectFiducials(image, spec);
    t.push(performance.now() - t0);
  }
  const pins = meta.pins[String(f.span)] as [number, number][];
  const on = pins.filter(([x, y]) => found.some((d) => Math.hypot(d.center_px[0] - x, d.center_px[1] - y) < 3)).length;
  const sum = found.reduce((s, d) => s + d.center_px[0] + d.center_px[1], 0);
  console.log(`${`${f.table} s${f.span}`.padEnd(16)} ${Math.min(...t).toFixed(0).padStart(8)} ${med(t).toFixed(0).padStart(8)}  ${String(found.length).padStart(13)}  ${String(on).padStart(5)}/${pins.length}  ${sum.toFixed(6)}`);
}
