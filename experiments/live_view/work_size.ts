// The live view's work size: how many work pixels the camera view reads, against
// the pins it finds (docs/web-build.md Log, 2026-12-06; the Android phone's
// detector took 329-585 ms a frame on a grained wooden table). Each candidate
// scales the regions of overlay/region.ts by k (RegionTracker.workScale, as
// debug mode's Live work size does, overlay/work-size.ts): the tracked region's
// rim size (REGIONS.target) and the scan's full frame and quarters
// (fullLongSide, tileLongSide); "+finest" shrinks the finest scale a tracked
// region is drawn at (finestLongSide) too, which the setting does not. The frames are texture_frames.ts's:
// make_texture_frames.py's renders (1440×1920, the Android phone's fast stream;
// spans 0.40 and 0.25, the coach's ~25 and ~45 cm) on 9 tables, and the real
// iPhone frame on wood (data/wood-table-iphone.png) as its own video, each with
// fresh sensor noise several times over (seeds), so that a pin lost now and
// then shows as a share of draws, not as one frame's luck.
//
// For each candidate and frame: the tracked region's work pixels, detectBlobs'
// time (the fastest of runs) and pins found (renders: within 0.3 of a rim of a true
// pin; the real frame: pins the analysis orders); the scan's five regions (the
// full frame and four quarters): their time, and the most pins one of them
// lets the analysis order (whether the scan finds the chain to track).
//
//   cd web && npx esbuild ../experiments/live_view/work_size.ts --bundle --platform=node --format=esm --outfile=../out/live_view/work_size.mjs
//   node ../out/live_view/work_size.mjs ../out/live_view/texture [--seeds N] [--runs N] [--only NAME,NAME]
import { readFileSync } from "node:fs";
import { detectBlobs, shapeOf } from "../../web/src/overlay/blobs.ts";
import { REGIONS, RegionTracker, type Region } from "../../web/src/overlay/region.ts";
import { analyse } from "../../web/src/pipeline/live.ts";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import type { Blob, GrayFrame } from "../../web/src/overlay/types.ts";
import { draw, med, noisy, readPng } from "./texture_frames.ts";

const args = process.argv.slice(2);
const D = args[0]!;
const opt = (name: string) => (args.includes(name) ? args[args.indexOf(name) + 1]! : null);
const SEEDS = Number(opt("--seeds") ?? 3);
const RUNS = Number(opt("--runs") ?? 7);
const meta = JSON.parse(readFileSync(D + "/meta.json", "utf8"));
const spec = specFromDict(meta.chain), shape = shapeOf(meta.chain);
const [VW, VH] = meta.size as [number, number];

/** The candidates: a work scale k (RegionTracker.workScale: the tracked rims'
 * size and the scan's), and with `finest`, the finest scale too. */
interface Candidate { name: string; k: number; finest?: boolean }
const candidates: Candidate[] = [
  { name: "k 1 (today)", k: 1 },
  { name: "k 0.85", k: 0.85 },
  { name: "k 0.75", k: 0.75 },
  { name: "k 0.6", k: 0.6 },
  { name: "k 0.5", k: 0.5 },
  // The finest scale shrunk too (REGIONS.finestLongSide × k): far chains drawn coarser than the video.
  { name: "k 0.75 +finest", k: 0.75, finest: true },
  { name: "k 0.6 +finest", k: 0.6, finest: true },
];
const only = opt("--only")?.split(",");

interface Frame { name: string; table: string; span: string; video: GrayFrame; truth: [number, number][] | null; rimPx: number }
const frames: Frame[] = [];
for (const f of meta.frames as { table: string; span: number; noise: number; file: string }[]) {
  if (f.noise !== 1) continue;                     // fresh noise is added below
  const base = { width: VW, height: VH, data: new Uint8Array(readFileSync(`${D}/${f.file}`)) };
  for (const sigma of [3, 6]) {
    for (let s = 0; s < SEEDS; s++) {
      frames.push({ name: `${f.table} s${f.span} n${sigma}`, table: f.table, span: String(f.span),
        video: noisy(base, sigma, 1000 * sigma + 17 * s + f.span * 100), truth: meta.pins[String(f.span)], rimPx: meta.rim_px[String(f.span)] });
    }
  }
}
const real = readPng(opt("--real") ?? "../experiments/live_view/data/wood-table-iphone.png");
// Its own chain, as the analysis orders it on the whole frame (texture_frames.ts).
const realPins = (() => {
  const blobs = detectBlobs(real, 1, shape);
  const a = analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [real.width, real.height], spec, null);
  return a.order.map((i) => [blobs[i]!.x, blobs[i]!.y] as [number, number]);
})();
for (const sigma of [0, 3, 6]) {
  for (let s = 0; s < (sigma ? SEEDS : 1); s++) {
    frames.push({ name: `real-wood n${sigma}`, table: "real-wood", span: "real", video: noisy(real, sigma, 7 + sigma + 31 * s), truth: null, rimPx: 33 });
  }
}

function timed(work: GrayFrame, r: Region, n: number): { ms: number; blobs: Blob[] } {
  let blobs = detectBlobs(work, r, shape);
  const t: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    blobs = detectBlobs(work, r, shape);
    t.push(performance.now() - t0);
  }
  return { ms: Math.min(...t), blobs };
}

/** Pins found: true pins with a blob on them (renders), or the pins the analysis orders (the real frame). */
function pins(f: Frame, blobs: Blob[]): number {
  if (f.truth) return f.truth.filter(([x, y]) => blobs.some((b) => Math.hypot(b.x - x, b.y - y) < 0.3 * b.d)).length;
  return analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [f.video.width, f.video.height], spec, null).order.length;
}
const ordered = (f: Frame, blobs: Blob[]) =>
  analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [f.video.width, f.video.height], spec, null).order.length;

// Warm up (the JIT): the first frames' times are otherwise several times too long.
for (const f of frames.slice(0, 6)) detectBlobs(f.video, 2, shape);

const saved = JSON.parse(JSON.stringify(REGIONS));
interface Result { c: Candidate; f: Frame; px: number; rim: number; ms: number; found: number; scanMs: number[]; scanBest: number; scanPx: number }
const results: Result[] = [];
for (const c of candidates) {
  if (only && !only.includes(c.name)) continue;
  Object.assign(REGIONS, JSON.parse(JSON.stringify(saved)));
  if (c.finest) REGIONS.finestLongSide = saved.finestLongSide * c.k;
  const scanned = new Set<string>();
  for (const f of frames) {
    const { width: W, height: H } = f.video;
    const tracker = new RegionTracker(shape, spec.n_pins);
    tracker.workScale = c.k;
    tracker.next(W, H);
    const truth = f.truth ?? realPins;
    tracker.chainFound(truth, truth.map(() => f.rimPx), 0);
    const r = tracker.next(W, H);
    const { ms, blobs } = timed(draw(f.video, r), r, RUNS);
    // The scan: once per table, span and noise level (its cost hardly varies with the seed).
    let scanMs: number[] = [], scanBest = -1, scanPx = 0;
    if (!scanned.has(f.name)) {
      scanned.add(f.name);
      const scanner = new RegionTracker(shape, spec.n_pins);
      scanner.workScale = c.k;
      for (let k = 0; k < 5; k++) {
        const s = scanner.next(W, H);
        const t = timed(draw(f.video, s), s, 3);
        scanMs.push(t.ms);
        scanPx = Math.max(scanPx, s.workWidth * s.workHeight);
        scanBest = Math.max(scanBest, ordered(f, t.blobs));
      }
    }
    results.push({ c, f, px: r.workWidth * r.workHeight, rim: f.rimPx / r.scaleX, ms, found: pins(f, blobs), scanMs, scanBest, scanPx });
  }
  process.stderr.write(`${c.name} done\n`);
}

const groups: [string, (f: Frame) => boolean][] = [
  ["renders, span 0.40", (f) => f.span === "0.4"],
  ["renders, span 0.25", (f) => f.span === "0.25"],
  ["wood renders, 0.40", (f) => f.span === "0.4" && f.table.startsWith("wood")],
  ["wood renders, 0.25", (f) => f.span === "0.25" && f.table.startsWith("wood")],
  ["real wood frame", (f) => f.span === "real"],
];
console.log(`${frames.length} frames (${SEEDS} noise draws each at σ 3 and 6; the real frame also at σ 0); detectBlobs the fastest of ${RUNS} runs`);
console.log("candidate      | frames              | rim px | tracked px | tracked ms | all pins found | pins (min) | scan ms (median region) | scan starts tracking (≥ 3 ordered) | scan orders all 13");
for (const c of candidates) {
  for (const [g, pick] of groups) {
    const rs = results.filter((r) => r.c === c && pick(r.f));
    if (!rs.length) continue;
    const want = (r: Result) => (r.f.truth ? r.f.truth.length : realPins.length);
    const all = rs.filter((r) => r.found >= want(r)).length;
    const scans = rs.filter((r) => r.scanBest >= 0);
    console.log(`${c.name.padEnd(14)} | ${g.padEnd(19)} | ${med(rs.map((r) => r.rim)).toFixed(1).padStart(6)} | ${String(med(rs.map((r) => r.px))).padStart(10)} | ${med(rs.map((r) => r.ms)).toFixed(1).padStart(10)} | ${`${all}/${rs.length}`.padStart(14)} | ${String(Math.min(...rs.map((r) => r.found))).padStart(10)} | ${med(scans.flatMap((r) => r.scanMs)).toFixed(1).padStart(23)} | ${`${scans.filter((r) => r.scanBest >= 3).length}/${scans.length}`.padStart(34)} | ${scans.filter((r) => r.scanBest >= want(r)).length}/${scans.length} (largest ${med(scans.map((r) => r.scanPx))} px)`);
  }
}
// Per table, the tracked region's time and how often every pin was found.
console.log("\nper table (tracked region): ms, all pins found / draws");
const tables = [...new Set(frames.map((f) => f.table))];
console.log("candidate      | span | " + tables.map((t) => t.padEnd(14)).join(" | "));
for (const c of candidates) {
  for (const span of ["0.4", "0.25", "real"]) {
    const cells = tables.map((t) => {
      const rs = results.filter((r) => r.c === c && r.f.table === t && r.f.span === span);
      if (!rs.length) return "".padEnd(14);
      const want = rs[0]!.f.truth ? rs[0]!.f.truth.length : realPins.length;
      return `${med(rs.map((r) => r.ms)).toFixed(1)} ${rs.filter((r) => r.found >= want).length}/${rs.length}`.padEnd(14);
    });
    if (cells.every((x) => !x.trim())) continue;
    console.log(`${c.name.padEnd(14)} | ${span.padEnd(4)} | ${cells.join(" | ")}`);
  }
}
console.log(`\nthe real frame's chain: ${realPins.length} pins ordered on the whole frame`);
