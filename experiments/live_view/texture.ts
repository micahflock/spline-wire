// The live detector's cost on textured tables (docs/web-build.md Log,
// 2026-12-05: on an Android phone, on a grained wooden table, 329-585 ms a
// frame against the iPhone's 3 ms). make_texture_frames.py's frames (the
// snap-fit chain on scene.py's tables, 1440×1920 like that phone's video, spans
// 0.40 and 0.25, sensor noise σ 1, 3 and 6) and the real iPhone frame of
// real_frame.ts, read as its own video with noise added, are drawn into the
// regions the camera view reads (overlay/region.ts): the tracked region round
// the chain (rims REGIONS.target.ring work px across), and the scan's full
// frame and four quarters. For each: detectBlobs' time (median of runs), the
// pins found, and where the time goes: the thresholds, the components of both
// masks, and the ring tests on the candidates (how many, how many pass).
//
//   cd web && npx esbuild ../experiments/live_view/texture.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture.mjs
//   node ../out/live_view/texture.mjs ../out/live_view/texture [--json FILE] [--compare FILE] [--quick] [--real PNG]
//
// --json writes every region's blobs; --compare reads such a file (made by an
// earlier revision) and lists every region whose blobs differ in any digit.
// --quick: the tracked region alone, noise σ 3, fewer runs. --real: the real
// frame (default data/wood-table-iphone.png, from web/).
import { readFileSync, writeFileSync } from "node:fs";
import { BLOBS, components, detectBlobs, largest, ringAt, shapeOf, thresholds } from "../../web/src/overlay/blobs.ts";
import { analyse } from "../../web/src/pipeline/live.ts";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import type { Blob, GrayFrame } from "../../web/src/overlay/types.ts";
import { cases, draw, med } from "./texture_frames.ts";

const args = process.argv.slice(2);
const D = args[0]!;
const opt = (name: string) => (args.includes(name) ? args[args.indexOf(name) + 1]! : null);
const quick = args.includes("--quick");
const { cases: all, meta } = cases(D, quick ? [3] : [1, 3, 6], opt("--real") ?? "../experiments/live_view/data/wood-table-iphone.png",
  quick ? [3] : [0, 3, 6], !quick);
const spec = specFromDict(meta.chain);
const shape = shapeOf(meta.chain);

function timed<T>(fn: () => T, n: number): { ms: number; r: T } {
  let r = fn();
  const t: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    r = fn();
    t.push(performance.now() - t0);
  }
  return { ms: med(t), r };
}

/** detectBlobs' stages, one at a time (as detectBlobs runs them; rings only). */
function profile(work: GrayFrame, n: number) {
  const { width: w, height: h } = work;
  const minAspect = shape.inner >= 0.6 ? BLOBS.minRimAspect : 0;
  const thr = timed(() => thresholds(work, true), n).ms;
  let dark: ReturnType<typeof components> = [], bright: typeof dark = [];
  const comp = timed(() => {
    const m = thresholds(work, true);
    dark = components(m.dark!, w, h, minAspect);
    bright = components(m.bright, w, h, minAspect);
  }, n).ms - thr;
  let passed = 0;
  const tests = timed(() => {
    passed = 0;
    for (const c of largest(dark)) if (ringAt(work, c.cx, c.cy, c.rx / shape.inner, c.ry / shape.inner, shape.inner)) passed++;
    for (const c of largest(bright)) if (ringAt(work, c.cx, c.cy, c.rx, c.ry, shape.inner)) passed++;
  }, n).ms;
  return { thr, comp, tests, dark: dark.length, bright: bright.length, passed };
}

interface Row { name: string; kind: string; at: string; px: number; ms: number; found: number | null; blobs: Blob[]; prof: ReturnType<typeof profile> | null }

const rows: Row[] = [];
const runs = quick ? 5 : 9;

for (const { name, video, truth, regions } of all) {
  const VW = video.width, VH = video.height;
  for (const r of regions) {
    const work = draw(video, r);
    const { ms, r: blobs } = timed(() => detectBlobs(work, r, shape), runs);
    const found = truth ? truth.filter(([x, y]) => blobs.some((b) => Math.hypot(b.x - x, b.y - y) < 0.3 * b.d)).length : null;
    const chain = truth ? null : analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [VW, VH], spec, null).order.length;
    const prof = r.kind === "track" || r.kind === "full" ? profile(work, runs) : null;
    rows.push({ name, kind: r.kind, at: `${r.x},${r.y} ${r.workWidth}x${r.workHeight}`, px: r.workWidth * r.workHeight, ms, found: found ?? chain, blobs, prof });
  }
}

console.log("frame                region      work px   detectBlobs  found  blobs | thresholds  components  ring tests (dark+bright candidates -> passed)");
for (const r of rows) {
  const p = r.prof;
  const tail = p ? `| ${p.thr.toFixed(1).padStart(10)}  ${p.comp.toFixed(1).padStart(10)}  ${p.tests.toFixed(1).padStart(10)} (${p.dark}+${p.bright} -> ${p.passed})` : "|";
  console.log(`${r.name.padEnd(20)} ${r.kind.padEnd(6)} ${String(r.px).padStart(12)}  ${r.ms.toFixed(1).padStart(11)}  ${String(r.found ?? "-").padStart(5)}  ${String(r.blobs.length).padStart(5)} ${tail}`);
}
// Summary: the tracked region's detector by table, median over spans and noise.
const tables = [...new Set(rows.map((r) => r.name.split(" ")[0]!))];
console.log("\ntracked region, median ms by table (all spans and noise): " + tables.map((t) => {
  const ms = rows.filter((r) => r.kind === "track" && r.name.startsWith(t + " ")).map((r) => r.ms);
  return `${t} ${med(ms).toFixed(1)}`;
}).join(", "));
if (!quick) {
  console.log("scan (full + 4 quarters), median ms a region by table: " + tables.map((t) => {
    const ms = rows.filter((r) => r.kind !== "track" && r.name.startsWith(t + " ")).map((r) => r.ms);
    return `${t} ${med(ms).toFixed(1)}`;
  }).join(", "));
}

const key = (r: Row) => `${r.name} ${r.kind} ${r.at}`;
const out = opt("--json");
if (out) writeFileSync(out, JSON.stringify(Object.fromEntries(rows.map((r) => [key(r), r.blobs]))));
const cmp = opt("--compare");
if (cmp) {
  const before = JSON.parse(readFileSync(cmp, "utf8")) as Record<string, Blob[]>;
  let differ = 0, same = 0;
  rows.forEach((r) => {
    const b = before[key(r)];
    if (!b) return;
    if (JSON.stringify(b) === JSON.stringify(r.blobs)) same++;
    else {
      differ++;
      console.log(`differs: ${key(r)}: ${b.length} -> ${r.blobs.length} blobs`);
    }
  });
  console.log(`compared with ${cmp}: ${same} regions identical, ${differ} differ`);
}
