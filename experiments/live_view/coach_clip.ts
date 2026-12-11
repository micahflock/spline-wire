// The camera view's tracker, analysis and coach on a real clip, frame by frame:
// a phone video of the snap-fit chain (the owner's, from the Camera app, read
// as gray frames by ffmpeg on stdin). Each frame the tracker's region
// (region.ts) is cut from the frame and drawn at its work size, searched
// (blobs.ts), and the analysis (pipeline/live.ts) answers `--latency` frames
// later (default 3, ~100 ms; the camera view analyses one frame at a time).
// Prints a line per frame: region, pins tracked, how many pins the whole frame
// at full resolution orders (the most any region could find), the reading
// (pins, tilt, span, motion, sharpness) and what the coach says; any reading
// with more pins than the chain has, with each blob's size and contrast; and a
// summary per second. autoCapture is off, so "capture" marks where the still
// would be taken and the coach carries on.
//
// The focal length is the video's own, estimated from the chain (median over
// frames with every pin, `--focal estimate`) or given in video pixels.
//
//   cd web && npx esbuild ../experiments/live_view/coach_clip.ts --bundle --platform=node --format=esm --outfile=../out/live_view/coach_clip.mjs
//   ffmpeg -v error -i CLIP.mov -f rawvideo -pix_fmt gray - | node ../out/live_view/coach_clip.mjs 1080 1920 30 [--focal estimate|PX] [--pitch 12.94] [--pins 14] [--torch]
// --torch: taken with the torch on; the coach then reads the glare (FrameReading.glare).
import { detectBlobs, shapeOf } from "../../web/src/overlay/blobs.ts";
import { COACH } from "../../web/src/overlay/coach.ts";
import { FAINT, OverlaySession, withoutFaint } from "../../web/src/overlay/session.ts";
import { REGIONS } from "../../web/src/overlay/region.ts";
import { analyse } from "../../web/src/pipeline/live.ts";
import { rectifyChain } from "../../web/src/pipeline/rectify.ts";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import type { CoachState, FrameReading, GrayFrame, Point } from "../../web/src/overlay/types.ts";

const [W, H, FPS] = process.argv.slice(2, 5).map(Number) as [number, number, number];
const opt = (k: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : undefined; };
const pitch = Number(opt("--pitch") ?? 12.94);
const SNAP = { pitch_mm: pitch, half_width_mm: 4.44, fiducial: "ring", fiducial_mm: 8.79, ring_inner_mm: 7.07, n_pins: Number(opt("--pins") ?? 13), max_bend_deg: 110, contact: "round" };
const spec = specFromDict(SNAP);

/** The rectangle (sx, sy, sw, sh) of `src` drawn at dw × dh: by area when smaller, bilinear when larger. */
function draw(src: GrayFrame, sx: number, sy: number, sw: number, sh: number, dw: number, dh: number): GrayFrame {
  const out = new Uint8Array(dw * dh), kx = sw / dw, ky = sh / dh;
  const px = (i: number, j: number) => src.data[Math.max(0, Math.min(src.height - 1, j)) * src.width + Math.max(0, Math.min(src.width - 1, i))]!;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      if (kx >= 1 && ky >= 1) {
        const x0 = sx + x * kx, x1 = x0 + kx, y0 = sy + y * ky, y1 = y0 + ky;
        let s = 0, wsum = 0;
        for (let j = Math.floor(y0); j < Math.ceil(y1); j++) {
          const wy = Math.min(y1, j + 1) - Math.max(y0, j);
          for (let i = Math.floor(x0); i < Math.ceil(x1); i++) {
            const w = wy * (Math.min(x1, i + 1) - Math.max(x0, i));
            s += w * px(i, j);
            wsum += w;
          }
        }
        out[y * dw + x] = Math.round(s / wsum);
      } else {
        const fx = sx + (x + 0.5) * kx - 0.5, fy = sy + (y + 0.5) * ky - 0.5;
        const i = Math.floor(fx), j = Math.floor(fy), u = fx - i, v = fy - j;
        out[y * dw + x] = Math.round((px(i, j) * (1 - u) + px(i + 1, j) * u) * (1 - v) + (px(i, j + 1) * (1 - u) + px(i + 1, j + 1) * u) * v);
      }
    }
  }
  return { width: dw, height: dh, data: out };
}

async function* frames(): AsyncGenerator<GrayFrame> {
  const size = W * H;
  let buf = Buffer.alloc(0);
  for await (const chunk of process.stdin) {
    buf = Buffer.concat([buf, chunk as Buffer]);
    while (buf.length >= size) {
      yield { width: W, height: H, data: new Uint8Array(buf.subarray(0, size)) };
      buf = buf.subarray(size);
    }
  }
}

const all: GrayFrame[] = [];
for await (const f of frames()) all.push(f);

// The focal length: given, or the median of the chain's own over frames with every pin.
let focal: number | null = null;
const fArg = opt("--focal") ?? "estimate";
if (fArg === "estimate") {
  const est: number[] = [];
  for (let k = 0; k < all.length; k += 3) {
    const f = all[k]!, long = 2016, s = Math.max(W, H) / long;
    const work = draw(f, 0, 0, W, H, Math.round(W / s), Math.round(H / s));
    const blobs = detectBlobs(work, s, shapeOf(SNAP));
    const a = analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [W, H], spec, null);
    if (a.order.length !== spec.n_pins || a.gaps.length) continue;
    try {
      const pts = a.order.map((i) => [blobs[i]!.x, blobs[i]!.y] as [number, number]);
      const links = pts.slice(1).map((_, i) => [i, i + 1] as [number, number]);
      const r = rectifyChain(pts, links, spec.pitch_mm, [W, H], null);
      if (r.residual_max_mm < 0.5) est.push(r.focal_px);
    } catch { /* no plane */ }
  }
  est.sort((a, b) => a - b);
  focal = est[est.length >> 1] ?? null;
  console.log(`focal estimated from ${est.length} frames: median ${focal?.toFixed(0)} px ` +
    `(quartiles ${est[est.length >> 2]?.toFixed(0)}–${est[(3 * est.length) >> 2]?.toFixed(0)}), ` +
    `${focal ? ((focal / Math.hypot(W, H)) * Math.hypot(36, 24)).toFixed(1) : "?"} mm equivalent on the diagonal`);
} else focal = Number(fArg);

const latency = Number(opt("--latency") ?? 3);
if (opt("--faint") !== undefined) FAINT.ratio = Number(opt("--faint"));
if (opt("--target") !== undefined) REGIONS.target.ring = Number(opt("--target"));
console.log(`tracked rims drawn ${REGIONS.target.ring} work px across`);
console.log(`faint blobs left out below ${FAINT.ratio} of the pins' contrast`);
let frameNo = 0;
const asked: { k: number; p: import("../../web/src/core/protocol.ts").FramePoints; a: ReturnType<typeof analyse> }[] = [];
const shown: import("../../web/src/overlay/types.ts").Blob[][] = [];
const pending: { due: number; done: () => void }[] = [];
const readings: (FrameReading | null)[] = [];
const oracle: number[] = [];
const stray: number[] = [];
let wrongReadings = 0;
let trackPx = 0, trackN = 0, trackMax = 0;
let lastState: CoachState | null = null;
const session = new OverlaySession({
  chain: spec, focalPx: () => focal,
  // --torch: the clip was taken with the torch on (the coach keeps the pins off its glare, reading.ts glareOf).
  torch: () => process.argv.includes("--torch"),
  // The answer arrives `--latency` frames later (the phone's worker takes tens of ms a frame).
  analyse: (p) => {
    const a = analyse(p.points, p.diameters, [p.width, p.height], p.chain, p.focal_px);
    asked.push({ k: frameNo, p, a });
    if (asked.length > 6) asked.shift();
    return new Promise((ok) => pending.push({ due: frameNo + latency, done: () => ok(a) }));
  },
  show: (v) => { shown.push(v.blobs); if (shown.length > 8) shown.shift(); },
  capture: async () => {},
  autoCapture: false,
});
const update = session.coach.update.bind(session.coach);
let reading: FrameReading | null = null;
session.coach.update = (r: FrameReading) => { reading = r; const s = update(r); lastState = { ...s, problems: [...s.problems] }; return s; };

const spanOf = (chain: Point[]) => {
  if (chain.length < 2) return null;
  const xs = chain.map((p) => p[0]), ys = chain.map((p) => p[1]);
  return Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / Math.min(W, H);
};
const fmt = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "  -" : v.toFixed(d));
console.log("  t s  region tracked full stray | pins tilt  span  motion sharp | coach");
const rows: { full: number; t: number; tracked: number; pins: number; phase: string; problems: string[]; capture: boolean }[] = [];
let captures = 0;
for (let k = 0; k < all.length; k++) {
  const t = (k * 1000) / FPS;
  const r = session.region(W, H);
  const work = draw(all[k]!, r.x, r.y, r.width, r.height, r.workWidth, r.workHeight);
  if (r.kind === "track") { trackPx += r.workWidth * r.workHeight; trackN++; trackMax = Math.max(trackMax, r.workWidth * r.workHeight); }
  reading = null;
  frameNo = k;
  for (const p of pending.filter((q) => q.due <= k)) p.done();
  pending.splice(0, pending.length, ...pending.filter((q) => q.due > k));
  await new Promise((ok) => setImmediate(ok));
  session.frame(work, W, H, t, r);
  await new Promise((ok) => setImmediate(ok));
  const s = lastState as CoachState | null;
  const rd = reading as FrameReading | null;
  readings.push(rd);
  // What the whole frame read at full resolution holds: the most any region could find.
  // Strictly: only blobs at least half as contrasted as the strongest pins'.
  const full = withoutFaint(detectBlobs(all[k]!, 1, shapeOf(SNAP)), spec.n_pins, 0.5);
  const fa = analyse(full.map((b) => [b.x, b.y]), full.map((b) => b.d), [W, H], spec, focal);
  oracle.push(fa.order.length);
  // Look-alikes: this frame's blobs away from the chain's pins (as the full-resolution frame orders them,
  // when it orders the whole chain), and pins of the reading that are not the chain's.
  const truth = fa.order.length >= spec.n_pins ? fa.order.map((i) => full[i]!) : null;
  const linkPx = truth ? Math.hypot(truth[1]!.x - truth[0]!.x, truth[1]!.y - truth[0]!.y) : 0;
  const off = (x: number, y: number) => !!truth && Math.min(...truth.map((b) => Math.hypot(b.x - x, b.y - y))) > 0.4 * linkPx;
  const frameBlobs = shown.at(-1) ?? [];
  stray.push(truth ? frameBlobs.filter((b) => off(b.x, b.y)).length : -1);
  const capture = rd !== null && s?.phase === "capture";
  const wrong = rd ? (rd as FrameReading).chain.filter(([x, y]) => off(x, y)).length : 0;
  if (wrong) wrongReadings++;
  if (process.env.DUMP_WRONG && (wrong || (truth && (rd as FrameReading | null)?.chain.length === spec.n_pins - 1))) {
    const r2 = rd as FrameReading;
    console.log(`  frame ${k}: reading ${r2.chain.map(([x, y]) => `${x.toFixed(0)},${y.toFixed(0)}${off(x, y) ? "*" : ""}`).join(" ")}`);
    console.log(`  frame ${k}: truth ${truth!.map((b) => `${b.x.toFixed(0)},${b.y.toFixed(0)}`).join(" ")}`);
    const notRead = truth!.filter((b) => !r2.chain.some(([x, y]) => Math.hypot(b.x - x, b.y - y) < 0.4 * linkPx));
    console.log(`  frame ${k}: not read ${notRead.map((b) => { const near = [...frameBlobs].sort((p, q) => Math.hypot(p.x - b.x, p.y - b.y) - Math.hypot(q.x - b.x, q.y - b.y))[0]; return `${b.x.toFixed(0)},${b.y.toFixed(0)} (full res d${b.d.toFixed(0)} c${b.contrast.toFixed(0)}; nearest blob this frame ${near ? `${Math.hypot(near.x - b.x, near.y - b.y).toFixed(0)} px away, d${near.d.toFixed(0)} c${near.contrast.toFixed(0)}` : "none"})`; }).join(" | ")}`);
    if (process.env.DUMP_ASK) for (const q of asked.filter((q) => q.k >= k - latency)) console.log(`  frame ${k}: asked at ${q.k}: ${JSON.stringify({ points: q.p.points.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]), d: q.p.diameters.map((d) => Math.round(d * 10) / 10), order: q.a.order, gaps: q.a.gaps })}`);
    console.log(`  frame ${k}: stray ${frameBlobs.filter((b) => off(b.x, b.y)).map((b) => `${b.x.toFixed(0)},${b.y.toFixed(0)} d${b.d.toFixed(0)} c${b.contrast.toFixed(0)}`).join(" | ")}`);
  }
  if (rd && rd.chain.length > spec.n_pins) {
    const of = (x: number, y: number) => shown.flat().find((b) => b.x === x && b.y === y);
    console.log(`  ${rd.chain.length} pins: ${rd.chain.map(([x, y]) => { const b = of(x, y); return `${x.toFixed(0)},${y.toFixed(0)}${b ? ` d${b.d.toFixed(0)} c${(b.contrast ?? 0).toFixed(0)}` : ""}`; }).join(" | ")}`);
  }
  if (capture) captures++;
  rows.push({ full: oracle[k]!, t, tracked: session.trackedPins, pins: rd ? rd.chain.length : -1, phase: s?.phase ?? "-", problems: s?.problems ?? [], capture });
  console.log(`${(t / 1000).toFixed(2).padStart(5)}  ${r.kind.padEnd(5)} ${String(session.trackedPins).padStart(4)} ${String(oracle[k]).padStart(3)} ${String(stray[k]).padStart(3)}${wrong ? ` WRONG ${wrong}` : ""} | ` +
    (rd ? `${String(rd.chain.length).padStart(4)} ${fmt(rd.tiltDeg).padStart(4)} ${fmt(spanOf(rd.chain), 2).padStart(5)} ${fmt(rd.motion, 2).padStart(6)} ${fmt(rd.sharpness, 2).padStart(5)}` : "   (no reading)                  ") +
    ` | ${s ? `${s.phase}${s.problems.length ? " " + s.problems.join(",") : ""}${s.phase === "steady" ? ` hold ${s.hold.toFixed(2)}` : ""}${s.arrow ? ` ${s.arrow.glare ? "glare arrow" : "arrow"} ${s.arrow.tiltDeg.toFixed(0)}°` : ""}${rd?.glare ? ` glare ${rd.glare.deg.toFixed(0)}°` : ""}${s.straighter ? " straighter" : ""}` : "-"}`);
}
console.log(`\nper second: frames whose whole frame at full resolution orders every pin, frames tracking every pin, readings with every pin, phases (frames), shots it would take (autoCapture)`);
for (let sec = 0; sec * 1000 < (all.length * 1000) / FPS; sec++) {
  const rs = rows.filter((r) => r.t >= sec * 1000 && r.t < (sec + 1) * 1000);
  const count = (p: (r: typeof rs[number]) => boolean) => rs.filter(p).length;
  const phases = new Map<string, number>();
  for (const r of rs) { const key = r.phase + (r.problems.length ? `(${r.problems[0]})` : ""); phases.set(key, (phases.get(key) ?? 0) + 1); }
  console.log(`${sec}-${sec + 1} s  full frame all: ${count((r) => r.full >= spec.n_pins)}  tracked all: ${count((r) => r.tracked === spec.n_pins)}/${rs.length}  read all: ${count((r) => r.pins === spec.n_pins)}  ` +
    [...phases].map(([k, v]) => `${k} ${v}`).join(", ") + `  shots ${count((r) => r.capture)}`);
}
const st = stray.filter((v) => v >= 0);
console.log(`\nlook-alikes (blobs off the chain) per frame, frames where the chain is known: median ${[...st].sort((a, b) => a - b)[st.length >> 1] ?? "-"}, max ${Math.max(...st)}; readings with a pin off the chain: ${wrongReadings}`);
console.log(`tracked regions: mean ${(trackPx / Math.max(1, trackN) / 1e6).toFixed(2)} MP, max ${(trackMax / 1e6).toFixed(2)} MP of work pixels`);
console.log(`\nshots (hold of ${COACH.HOLD_MS} ms completed): ${captures}`);
