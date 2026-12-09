// The live view in dim light: the camera view's tracker (overlay/region.ts),
// detector (overlay/blobs.ts) and analysis (pipeline/live.ts) on make_frames.py's
// clean frames at several light levels.
//
// A light level (LEVELS) is what a phone's video does as the light falls: the
// gain goes up (noise, with a little spatial correlation once the phone's
// denoising smears it), a hand's movement during the long exposure smears the
// picture (motion blur, as a share of a rim's diameter, at 30 degrees), and
// past the longest exposure and the highest gain the picture darkens.
// Noise is signal-dependent: sigma at gray v is noise * sqrt((v + 16) / 144)
// (sigma = noise at mid gray). Every video frame is a fresh draw.
//
// For each frame, table and span:
//   cold: the tracker from a cold start, 16 frames, the analysis every third
//         (as experiments/colour_channel/live.ts): the frame where the
//         analysis first ordered all 13 pins, and the most rims found at once;
//   tracked: the tracker seeded with the true pins, 6 draws: rims found and
//         pins ordered (mean).
// And the work frame's noise as blobs.ts's noiseSigma reads it, on the scan's
// first whole frame and on the tracked region, and what the light meter
// (camera/light.ts frameLight) reads from that whole frame: level and noise.
//
//   cd web && npx esbuild ../experiments/low_light/live.ts --bundle --platform=node --format=esm --outfile=../out/low_light/live.mjs
//   node ../out/low_light/live.mjs ../out/low_light [--only LEVEL] [--json FILE]
import { readFileSync, writeFileSync } from "node:fs";
import { BLOBS, detectBlobs, noiseSigma, shapeOf } from "../../web/src/overlay/blobs.ts";
import { frameLight } from "../../web/src/camera/light.ts";
import { RegionTracker, type Region } from "../../web/src/overlay/region.ts";
import { analyse } from "../../web/src/pipeline/live.ts";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import type { GrayFrame } from "../../web/src/overlay/types.ts";

const D = process.argv[2]!;
const arg = (name: string) => {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : undefined;
};
const only = arg("--only");
const jsonOut = arg("--json");
const meta = JSON.parse(readFileSync(D + "/meta.json", "utf8"));
const [W, H] = meta.size as [number, number];

interface Level { name: string; noise: number; blur: number; level: number; corr: boolean }
/** From daylight to a room the phone gives up on. */
const LEVELS: Level[] = [
  { name: "bright", noise: 1, blur: 0, level: 1, corr: false },
  { name: "indoor", noise: 3, blur: 0, level: 1, corr: false },
  { name: "dim", noise: 6, blur: 0, level: 1, corr: true },
  { name: "dim+blur", noise: 6, blur: 0.25, level: 1, corr: true },
  { name: "dimmer", noise: 9, blur: 0, level: 0.8, corr: true },
  { name: "dimmer+blur", noise: 9, blur: 0.25, level: 0.8, corr: true },
  { name: "dark", noise: 12, blur: 0, level: 0.6, corr: true },
  { name: "dark+blur", noise: 12, blur: 0.35, level: 0.6, corr: true },
];

/** A seeded normal generator (mulberry32 + Box-Muller). */
function rng(seed: number): () => number {
  let a = seed >>> 0, spare: number | null = null;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    const r = Math.sqrt(-2 * Math.log(u() + 1e-12)), th = 2 * Math.PI * u();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

/** Motion blur: the mean along a line `len` px long at 30 degrees (bilinear samples 1 px apart). */
function motionBlur(src: Float32Array, len: number): Float32Array {
  if (len < 1) return src;
  const n = Math.max(2, Math.round(len) + 1), dx = Math.cos(Math.PI / 6), dy = Math.sin(Math.PI / 6);
  const out = new Float32Array(src.length);
  const offs = Array.from({ length: n }, (_, i) => (i / (n - 1) - 0.5) * len);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (const t of offs) {
        const fx = Math.min(W - 1.001, Math.max(0, x + t * dx)), fy = Math.min(H - 1.001, Math.max(0, y + t * dy));
        const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0, i = y0 * W + x0;
        s += (src[i]! * (1 - ax) + src[i + 1]! * ax) * (1 - ay) + (src[i + W]! * (1 - ax) + src[i + W + 1]! * ax) * ay;
      }
      out[y * W + x] = s / n;
    }
  }
  return out;
}

/** One video frame at this light level: darkened, noise added, rounded. */
function draw(base: Float32Array, lv: Level, seed: number): GrayFrame {
  const g = rng(seed);
  const z = new Float32Array(W * H);
  for (let i = 0; i < z.length; i++) z[i] = g();
  if (lv.corr) {
    // [1 2 1]/4 each way, rescaled to unit variance: noise ~2 px across, as denoised video's.
    const t = new Float32Array(z.length);
    for (let y = 0; y < H; y++) for (let x = 1; x < W - 1; x++) t[y * W + x] = (z[y * W + x - 1]! + 2 * z[y * W + x]! + z[y * W + x + 1]!) / 4;
    for (let y = 1; y < H - 1; y++) for (let x = 0; x < W; x++) z[y * W + x] = (t[(y - 1) * W + x]! + 2 * t[y * W + x]! + t[(y + 1) * W + x]!) / 4 / 0.375;
  }
  const data = new Uint8Array(W * H);
  for (let i = 0; i < data.length; i++) {
    const v = base[i]! * lv.level;
    data[i] = Math.max(0, Math.min(255, Math.round(v + lv.noise * Math.sqrt((v + 16) / 144) * z[i]!)));
  }
  return { width: W, height: H, data };
}

/** Area-average the region's source rectangle into its work size (as the canvas's "high" smoothing, roughly). */
function regionOf(src: GrayFrame, r: Region): GrayFrame {
  const { workWidth: dw, workHeight: dh } = r;
  // An empty region: what the tracker gave before its 2026-12-09 fix (a NaN box); kept harmless here.
  if (!(dw >= 1 && dh >= 1)) return { width: Math.max(0, dw), height: Math.max(0, dh), data: new Uint8Array(0) };
  const weights = (start: number, len: number, n: number, limit: number) => {
    const s = len / n, out: { i0: number; w: number[] }[] = [];
    for (let k = 0; k < n; k++) {
      const a = start + k * s, b = a + s, i0 = Math.max(0, Math.floor(a)), i1 = Math.min(limit, Math.ceil(b));
      const w: number[] = [];
      for (let i = i0; i < i1; i++) w.push((Math.min(b, i + 1) - Math.max(a, i)) / s);
      out.push({ i0, w });
    }
    return out;
  };
  const wx = weights(r.x, r.width, dw, src.width), wy = weights(r.y, r.height, dh, src.height);
  const rows = new Float32Array(src.height * dw);
  for (let y = wy[0]!.i0; y < wy[dh - 1]!.i0 + wy[dh - 1]!.w.length; y++) {
    for (let k = 0; k < dw; k++) {
      const { i0, w } = wx[k]!;
      let s = 0;
      for (let i = 0; i < w.length; i++) s += w[i]! * src.data[y * src.width + i0 + i]!;
      rows[y * dw + k] = s;
    }
  }
  const data = new Uint8Array(dw * dh);
  for (let k = 0; k < dh; k++) {
    const { i0, w } = wy[k]!;
    for (let x = 0; x < dw; x++) {
      let s = 0;
      for (let i = 0; i < w.length; i++) s += w[i]! * rows[(i0 + i) * dw + x]!;
      data[k * dw + x] = Math.round(s);
    }
  }
  return { width: dw, height: dh, data };
}

// Settings to try, e.g. BLOBS='{"maxCandidates": 2000}'.
if (process.env.BLOBS) Object.assign(BLOBS, JSON.parse(process.env.BLOBS));
const tables = arg("--tables")?.split(",");
const spans = arg("--spans")?.split(",").map(Number);
const chain = meta.chain;
const spec = specFromDict(chain), shape = shapeOf(chain);
const rows: Record<string, unknown>[] = [];
console.log(`BLOBS ${JSON.stringify(BLOBS)}`);
console.log("level        table span  | cold: 13 ordered at, best rims | tracked: rims, ordered (mean of 6) | noise read: full, track | ms: track, scan | the light meter on the scan's first whole frame");
for (const lv of LEVELS) {
  if (only && lv.name !== only) continue;
  for (const f of meta.frames) {
    if ((tables && !tables.includes(f.table)) || (spans && !spans.includes(f.span))) continue;
    const clean = new Float32Array(readFileSync(`${D}/${f.file}`).buffer.slice(0));
    const base = motionBlur(clean, lv.blur * f.rim_px);
    const truth = f.pins as [number, number][];
    const found = (blobs: { x: number; y: number; d: number }[]) =>
      truth.filter(([x, y]) => blobs.some((b) => Math.hypot(b.x - x, b.y - y) < 0.3 * b.d)).length;
    const ordered = (blobs: { x: number; y: number; d: number }[], order: number[]) =>
      order.filter((i) => truth.some(([x, y]) => Math.hypot(blobs[i]!.x - x, blobs[i]!.y - y) < 0.3 * blobs[i]!.d)).length;
    const seed0 = Math.round(f.span * 1000) * 7919 + f.table.length * 131 + LEVELS.indexOf(lv) * 104729;
    // Cold start.
    const tracker = new RegionTracker(shape, spec.n_pins);
    let first = -1, best = 0, noiseFull = 0, meter = { level: 0, noise: 0 }, scanMs = 0, scans = 0;
    for (let k = 0; k < 16; k++) {
      const frame = draw(base, lv, seed0 + k);
      const r = tracker.next(W, H);
      const work = regionOf(frame, r);
      if (k === 0) {
        noiseFull = noiseSigma(work);
        meter = frameLight(work, (r.scaleX + r.scaleY) / 2);      // what the light meter reads (camera/light.ts)
      }
      const ts = performance.now();
      const blobs = detectBlobs(work, r, shape);
      if (r.kind !== "track") {
        scanMs += performance.now() - ts;
        scans++;
      }
      tracker.observe(blobs);
      best = Math.max(best, found(blobs));
      if (k % 3 === 0) {
        const a = analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [W, H], spec, meta.focal_px);
        tracker.chainFound(a.order.map((i) => [blobs[i]!.x, blobs[i]!.y]), a.order.map((i) => blobs[i]!.d), a.gaps.length);
        if (first < 0 && ordered(blobs, a.order) === truth.length) first = k;
      }
    }
    // Tracked, seeded with the truth.
    let rims = 0, ord = 0, noiseTrack = 0, ms = 0;
    const DRAWS = 6;
    for (let k = 0; k < DRAWS; k++) {
      const t2 = new RegionTracker(shape, spec.n_pins);
      t2.next(W, H);
      t2.chainFound(truth, truth.map(() => f.rim_px), 0);
      const r = t2.next(W, H);
      const work = regionOf(draw(base, lv, seed0 + 1000 + k), r);
      noiseTrack += noiseSigma(work) / DRAWS;
      const t0 = performance.now();
      const blobs = detectBlobs(work, r, shape);
      ms += (performance.now() - t0) / DRAWS;
      const a = analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [W, H], spec, meta.focal_px);
      rims += found(blobs) / DRAWS;
      ord += ordered(blobs, a.order) / DRAWS;
    }
    const scanMean = scans ? scanMs / scans : 0;
    rows.push({ level: lv.name, table: f.table, span: f.span, first, best, rims, ordered: ord, noiseFull, noiseTrack, ms, scanMs: scanMean, meter });
    console.log(`${lv.name.padEnd(12)} ${f.table.padEnd(5)} ${String(f.span).padEnd(4)}  | ${(first >= 0 ? String(first) : "never").padStart(5)}, ${String(best).padStart(2)}`
      + `              | ${rims.toFixed(1).padStart(4)}, ${ord.toFixed(1).padStart(4)}                     | ${noiseFull.toFixed(2).padStart(5)}, ${noiseTrack.toFixed(2).padStart(5)} | ${ms.toFixed(1)}, scan ${scanMean.toFixed(1)} | meter: level ${meter.level}, noise ${meter.noise.toFixed(2)}`);
  }
}
if (jsonOut) writeFileSync(jsonOut, JSON.stringify(rows, null, 1));
