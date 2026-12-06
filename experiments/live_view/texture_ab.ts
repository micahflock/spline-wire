// texture.ts's frames and regions, timed with today's detectBlobs and with an
// earlier revision's, run by turns in one process (so a busy machine slows
// both alike), and every region's blobs compared digit for digit. The earlier
// blobs.ts is copied to out/live_view/blobs-baseline.ts first (its imports
// pointed back at web/src, `components` exported):
//
//   git show REV:web/src/overlay/blobs.ts | sed -e 's#"\.\./pipeline/#"../../web/src/pipeline/#; s#"\./types"#"../../web/src/overlay/types"#' > out/live_view/blobs-baseline.ts
//   cd web && npx esbuild ../experiments/live_view/texture_ab.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture_ab.mjs
//   node ../out/live_view/texture_ab.mjs ../out/live_view/texture [--runs N] [--track]
//
// Times are the fastest of N runs (default 15) and the median, in ms; --track:
// the tracked regions alone.
import { detectBlobs, shapeOf } from "../../web/src/overlay/blobs.ts";
import { detectBlobs as detectBefore } from "../../out/live_view/blobs-baseline.ts";
import { cases, draw, med } from "./texture_frames.ts";

const args = process.argv.slice(2);
const D = args[0]!;
const runs = args.includes("--runs") ? Number(args[args.indexOf("--runs") + 1]) : 15;
const trackOnly = args.includes("--track");
const { cases: all, meta } = cases(D, [1, 3, 6], "../experiments/live_view/data/wood-table-iphone.png", [0, 3, 6], !trackOnly);
const shape = shapeOf(meta.chain);

interface Row { name: string; kind: string; px: number; before: number[]; after: number[]; blobs: number; same: boolean }
const rows: Row[] = [];
for (const { name, video, regions } of all) {
  for (const r of regions) {
    const work = draw(video, r);
    const a = detectBefore(work, r, shape), b = detectBlobs(work, r, shape);
    const row: Row = { name, kind: r.kind, px: r.workWidth * r.workHeight, before: [], after: [], blobs: b.length, same: JSON.stringify(a) === JSON.stringify(b) };
    for (let i = 0; i < runs; i++) {
      let t0 = performance.now();
      detectBefore(work, r, shape);
      row.before.push(performance.now() - t0);
      t0 = performance.now();
      detectBlobs(work, r, shape);
      row.after.push(performance.now() - t0);
    }
    rows.push(row);
  }
}

const min = (a: number[]) => Math.min(...a);
console.log("frame                region   work px   before (min, median)   after (min, median)   ratio (min)  blobs  identical");
for (const r of rows) {
  if (r.kind === "tile") continue;
  console.log(`${r.name.padEnd(20)} ${r.kind.padEnd(6)} ${String(r.px).padStart(9)}  ${min(r.before).toFixed(1).padStart(8)} ${med(r.before).toFixed(1).padStart(8)}      ${min(r.after).toFixed(1).padStart(8)} ${med(r.after).toFixed(1).padStart(8)}  ${(min(r.before) / min(r.after)).toFixed(2).padStart(10)}  ${String(r.blobs).padStart(5)}  ${r.same ? "yes" : "NO"}`);
}
const tables = [...new Set(rows.map((r) => r.name.split(" ")[0]!))];
for (const [label, pick] of [["tracked region", (r: Row) => r.kind === "track"], ["scan (full frame and quarters)", (r: Row) => r.kind !== "track"]] as const) {
  const any = rows.filter(pick);
  if (!any.length) continue;
  console.log(`\n${label}, by table: median over frames of the fastest run, before -> after ms`);
  for (const t of tables) {
    const sel = any.filter((r) => r.name.startsWith(t + " "));
    console.log(`  ${t.padEnd(12)} ${med(sel.map((r) => min(r.before))).toFixed(1).padStart(6)} -> ${med(sel.map((r) => min(r.after))).toFixed(1).padStart(5)}  (${(med(sel.map((r) => min(r.before) / min(r.after)))).toFixed(2)}x)`);
  }
}
console.log(`\n${rows.filter((r) => r.same).length} of ${rows.length} regions give identical blobs`);
