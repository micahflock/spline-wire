// splinelink/rectify.py: place the pins on the chain plane from the pitch
// alone. Each pin's viewing ray meets the plane {X : m . X = 1} at
// X = ray / (m . ray); m (tilt and distance) is chosen so linked pins are one
// pitch apart, by least squares (lm.ts, as SciPy's least_squares "lm").
// Without a focal length it is a fourth unknown. Radial distortion
// (estimate_distortion) is not ported: the pipeline never asks for it.
//
// The link lengths alone can fit two planes (rectify.py says how), so the
// fiducials' outlines (`shapes`) help choose among the fits the solver finds,
// and rimsDisagree says when even the best is at odds with them.

import { PipelineError } from "./errors";
import { leastSquaresLM, NotFinite } from "./lm";
import { clip, median, norm2, type Vec2 } from "./numeric";
import { decide, key, stage, tracing } from "./trace";
import type { Rectification } from "./types";

/** A fiducial's outline: an ellipse's (major, minor, major axis's angle in
 * degrees, image y down); null for a pin without one of its own (added by hand). */
export type Shape = readonly [number, number, number];

// What the outlines are worth, as ln(major / minor), and the links as a share
// of the pitch; rectify.py has the measurements behind these.
const RELIEF = 0.5;
const SHAPE_SIGMA = 0.07;
const LINK_SIGMA = 0.008;
const LINK_FLOOR = 0.0015;
const MIN_SHAPES = 3;
// rimsDisagree: outlines this far from the plane's, and a curve moved by this share of the pitch.
const SHAPE_LIMIT = 0.12;
const MOVED = 0.06;

/** Fewest links rectifyChain accepts: two more than its unknowns. */
export function minLinks(focalKnown = true): number {
  return 3 + (focalKnown ? 0 : 1) + 2;
}

export function rectifyChain(
  pointsPx: readonly Vec2[],
  links: readonly (readonly [number, number])[],
  pitchMm: number,
  imageSize: readonly [number, number],
  focalPx: number | null = null,
  shapes: readonly (Shape | null)[] | null = null,
  fitShapes = false,          // fit the plane to the outlines as well as to the links (rimsDisagree)
): Rectification {
  const solveF = focalPx === null;
  const need = minLinks(!solveF);
  if (links.length < need) throw new PipelineError(`need at least ${need} links to rectify, got ${links.length}`, { code: "few_links", pins: pointsPx.length });
  if (focalPx !== null && !(Number.isFinite(focalPx) && focalPx > 0)) {
    throw new PipelineError(`the focal length must be a positive number of pixels, got ${focalPx}`);
  }
  const [w, h] = imageSize;
  const diag = Math.hypot(w, h);
  const guesses = focalPx !== null ? [focalPx] : [0.6 * diag, 0.85 * diag, 1.2 * diag];
  const cx = (w - 1) / 2, cy = (h - 1) / 2;
  const pxPitch = median(links.map(([a, b]) =>
    norm2(pointsPx[b]![0] - pointsPx[a]![0], pointsPx[b]![1] - pointsPx[a]![1])));

  const focalOf = (p: readonly number[], f0: number) => (solveF ? focal(f0, p[3]!) : f0);
  const lift = (m: readonly number[], f: number): [number, number, number][] =>
    pointsPx.map(([u, v]) => {
      const x = (u - cx) / f, y = (v - cy) / f;
      const s = x * m[0]! + y * m[1]! + m[2]!;
      return [x / s, y / s, 1 / s];
    });

  // The pins with an outline of their own; too few of them are ignored.
  const outlined = (shapes ?? []).flatMap((shape, k) => (shape && shape[0] > 0 && shape[1] > 0 ? [{ px: pointsPx[k]!, stretch: stretchOf(shape) }] : []));
  const shaped = outlined.length >= MIN_SHAPES;
  const misfit = (x: readonly number[], f0: number): Vec2 => {
    const f = focalOf(x, f0);
    return shapeMisfit(x, outlined.map((o) => [(o.px[0] - cx) / f, (o.px[1] - cy) / f] as const), outlined.map((o) => o.stretch));
  };
  const score = (sol: { x: readonly number[]; cost: number }, f0: number) =>
    planeScore(sol.cost, links.length, pitchMm, norm2(...misfit(sol.x, f0)));

  type Fit = { x: number[]; cost: number; f0: number; d0: number };
  let best: Fit | null = null;                  // the cheapest fit
  let suited: { fit: Fit; score: number } | null = null;      // the one that suits the outlines best too
  // Every solve, for the trace: the guess and start it came from (their
  // numbers, the key of its decision), its cost and solution.
  const solves: { guess: number; start: number; cost: number | null; x: number[] | null; f0: number; d0: number }[] = [];
  for (const [guess, f0] of guesses.entries()) {
    const d0 = (f0 * pitchMm) / pxPitch;        // the distance if the photo were straight on
    const residuals = (p: readonly number[]): number[] => {
      const X = lift([p[0]! / d0, p[1]! / d0, p[2]! / d0], focalOf(p, f0));
      const off = links.map(([a, b]) => dist3(X[b]!, X[a]!) - pitchMm);
      if (!shaped || !fitShapes) return off;
      return [...off.map((r) => r / (LINK_SIGMA * pitchMm)), ...misfit(p, f0).map((e) => e / SHAPE_SIGMA)];
    };
    for (const [start, q0] of planeStarts().entries()) {
      const p0 = solveF ? [...q0, 0] : [...q0];
      let sol;
      try {
        sol = leastSquaresLM(residuals, p0, { maxNfev: 400 });
      } catch (err) {
        if (err instanceof NotFinite) {
          if (tracing()) solves.push({ guess, start, cost: null, x: null, f0, d0 });
          continue;
        }
        throw err;
      }
      // Every pin on one side of the camera: m and -m fit alike, a plane through the camera never.
      const m0 = [sol.x[0]! / d0, sol.x[1]! / d0, sol.x[2]! / d0], f1 = focalOf(sol.x, f0);
      let front = 0, behind = 0;
      for (const [u, v] of pointsPx) {
        const t = ((u - cx) / f1) * m0[0]! + ((v - cy) / f1) * m0[1]! + m0[2]!;
        if (t > 0) front++;
        else if (t < 0) behind++;
      }
      if (decide("rectify", "one_side", key(guess, start), Math.max(front, behind), "<", pointsPx.length, "count")) {
        if (tracing()) solves.push({ guess, start, cost: null, x: null, f0, d0 });
        continue;
      }
      if (tracing()) solves.push({ guess, start, cost: sol.cost, x: sol.x, f0, d0 });
      if (best === null || decide("rectify", "best_cost", key(guess, start), sol.cost, "<", best.cost, "cost")) best = { x: sol.x, cost: sol.cost, f0, d0 };
      if (shaped && !fitShapes) {
        const sc = score(sol, f0);
        if (suited === null || decide("rectify", "best_suited", key(guess, start), sc, "<", suited.score, "ratio")) {
          suited = { fit: { x: sol.x, cost: sol.cost, f0, d0 }, score: sc };
        }
      }
    }
  }
  if (best === null) {
    throw new PipelineError("could not fit a plane through the pins; check the detections and the focal length", { code: "no_plane" });
  }
  if (suited !== null && decide("rectify", "suited_wins", [], suited.score, "<", score(best, best.f0) - 1.0, "ratio")) best = suited.fit;
  const off = shaped ? norm2(...misfit(best.x, best.f0)) : null;
  let m = [best.x[0]! / best.d0, best.x[1]! / best.d0, best.x[2]! / best.d0];
  const f = focalOf(best.x, best.f0);
  let X = lift(m, f);
  const flip = X.some((p, k) => decide("rectify", "behind_camera", key(k), p[2], "<=", 0, "mm"));
  if (flip) {           // m and -m fit alike: keep the plane in front of the camera
    m = m.map((v) => -v);
    X = X.map(([a, b, c]) => [-a, -b, -c]);
  }
  const mn = Math.sqrt(m[0]! * m[0]! + m[1]! * m[1]! + m[2]! * m[2]!);
  const n = m.map((v) => v / mn);           // plane normal, away from the camera
  // Image +x projected into the plane, and image "up" (-n x e1).
  let e1 = [1 - n[0]! * n[0]!, -n[0]! * n[1]!, -n[0]! * n[2]!];
  // The plane's normal along x: image +y instead.
  if (Math.hypot(e1[0]!, e1[1]!, e1[2]!) < 1e-9) e1 = [-n[1]! * n[0]!, 1 - n[1]! * n[1]!, -n[1]! * n[2]!];
  const e1n = Math.sqrt(e1[0]! ** 2 + e1[1]! ** 2 + e1[2]! ** 2);
  e1 = e1.map((v) => v / e1n);
  const e2 = cross([-n[0]!, -n[1]!, -n[2]!], e1);
  const raw = X.map((p) => [dot(p, e1), dot(p, e2)] as const);
  const pins: Vec2[] = raw.map(([a, b]) => [a - raw[0]![0], b - raw[0]![1]]);
  const res = links.map(([a, b]) => norm2(pins[b]![0] - pins[a]![0], pins[b]![1] - pins[a]![1]) - pitchMm);
  let sq = 0, worst = 0;
  for (const r of res) {
    sq += r * r;
    worst = Math.max(worst, Math.abs(r));
  }
  const chosen = best;
  stage("rectify", () => ({
    focal_px: f, focal_estimated: focalPx === null, guess: chosen.f0, cost: chosen.cost, x: chosen.x, flipped: flip,
    normal: n, tilt_deg: (Math.acos(Math.min(1, Math.abs(n[2]!))) * 180) / Math.PI, pins_mm: pins, link_residuals_mm: res,
    shape_misfit: off, fit_shapes: fitShapes,
    costs: solves.map((s) => [s.guess, s.start, s.cost]),
    runner_up: runnerUp(solves, n, f, (s) => planeOf(s.x!, s.d0, focalOf(s.x!, s.f0))),
  }));
  return {
    pins_mm: pins,
    focal_px: f,
    focal_estimated: focalPx === null,
    tilt_deg: (Math.acos(Math.min(1, Math.abs(n[2]!))) * 180) / Math.PI,
    residual_rms_mm: Math.sqrt(sq / res.length),
    residual_max_mm: worst,
    link_residuals_mm: res,
    depth_mm: X.map((p) => p[2]),
    normal: [n[0]!, n[1]!, n[2]!],
    shape_misfit: off,
  };
}

/** How far (mm) the pins would move on the plane that suits the links and the
 * fiducials' outlines together, if that is enough to matter and the outlines
 * are clearly at odds with rect's plane; else null (rectify.rims_disagree). */
export function rimsDisagree(
  rect: Rectification, pointsPx: readonly Vec2[], links: readonly (readonly [number, number])[], pitchMm: number,
  imageSize: readonly [number, number], shapes: readonly (Shape | null)[],
): number | null {
  if (rect.shape_misfit === null || decide("rectify", "shape_limit", [], rect.shape_misfit, "<=", SHAPE_LIMIT, "ratio")) return null;
  let both: Rectification;
  try {
    both = rectifyChain(pointsPx, links, pitchMm, imageSize, rect.focal_px, shapes, true);
  } catch (err) {
    if (!(err instanceof PipelineError)) throw err;
    return null;
  }
  const by = moved(rect.pins_mm, both.pins_mm);
  return decide("rectify", "moved", [], by, ">", MOVED * pitchMm, "mm") ? by : null;
}

/** Minus twice the log likelihood of a plane, but for a constant (rectify._score). */
function planeScore(cost: number, nLinks: number, pitchMm: number, misfit: number): number {
  return nLinks * Math.log((2.0 * cost) / nLinks / (pitchMm * pitchMm) + LINK_FLOOR * LINK_FLOOR) + (misfit / SHAPE_SIGMA) ** 2;
}

/** The furthest any point of a is from b's after the best rigid fit (not mirrored). */
function moved(a: readonly Vec2[], b: readonly Vec2[]): number {
  const centred = (p: readonly Vec2[]): Vec2[] => {
    const mx = p.reduce((s, q) => s + q[0], 0) / p.length, my = p.reduce((s, q) => s + q[1], 0) / p.length;
    return p.map((q) => [q[0] - mx, q[1] - my]);
  };
  const p = centred(a), q = centred(b);
  let sin = 0, cos = 0;
  p.forEach(([x, y], k) => {
    sin += x * q[k]![1] - y * q[k]![0];
    cos += x * q[k]![0] + y * q[k]![1];
  });
  const turn = Math.atan2(sin, cos), c = Math.cos(turn), s = Math.sin(turn);
  return Math.max(...p.map(([x, y], k) => norm2(x * c - y * s - q[k]![0], x * s + y * c - q[k]![1])));
}

/** An outline as a vector: ln(major / minor) long, at twice the major axis's
 * angle, so that outlines can be averaged where angles can't. */
function stretchOf([major, minor, angle]: Shape): Vec2 {
  const size = Math.log(major / minor), twice = (2.0 * angle * Math.PI) / 180;
  return [size * Math.cos(twice), size * Math.sin(twice)];
}

/** What the outlines have beyond those of circles on the plane of normal m seen
 * at the pins' normalised image points: the median over the pins. A fiducial has
 * relief (a rim's inner wall, or a recess, covers its far side), so an outline
 * narrower than its circle, by anything up to RELIEF's, is no misfit (rectify._shape_misfit). */
function shapeMisfit(m: readonly number[], points: readonly Vec2[], stretch: readonly Vec2[]): Vec2 {
  const [flat, deep] = [0, RELIEF].map((relief): Vec2 => {
    const seen = seenCircles(m, points, relief);
    return [median(stretch.map((s, k) => s[0] - seen[k]![0])), median(stretch.map((s, k) => s[1] - seen[k]![1]))];
  }) as [Vec2, Vec2];
  const step: Vec2 = [flat[0] - deep[0], flat[1] - deep[1]];
  const part = Math.min(1, Math.max(0, (flat[0] * step[0] + flat[1] * step[1]) / Math.max(step[0] * step[0] + step[1] * step[1], 1e-12)));
  return [flat[0] - part * step[0], flat[1] - part * step[1]];
}

/** How small circles on the plane of normal m look at each point, as stretchOf's
 * vectors, their far side covered by `relief` (a depth as a share of the
 * diameter) times the tangent of the viewing angle (rectify._seen_circles). */
function seenCircles(m: readonly number[], points: readonly Vec2[], relief: number): Vec2[] {
  const mn = Math.sqrt(m[0]! * m[0]! + m[1]! * m[1]! + m[2]! * m[2]!);
  const nx = m[0]! / mn, ny = m[1]! / mn, nz = m[2]! / mn;
  return points.map(([x, y]) => {
    const cos = Math.min(Math.abs(nx * x + ny * y + nz) / Math.sqrt(1.0 + x * x + y * y), 1.0);
    const tan = Math.max(Math.sqrt(1.0 - cos * cos) / Math.max(cos, 1e-9), 1e-9);
    const left = Math.max(1.0 - relief * tan, 0.25);
    const k = 1.0 + (1.0 - left * left) / (tan * tan);
    const ax = nx - x * nz, ay = ny - y * nz;
    const xx = 1.0 + x * x - k * ax * ax, yy = 1.0 + y * y - k * ay * ay, xy = x * y - k * ax * ay;
    const half = (xx - yy) / 2, mean = (xx + yy) / 2;
    const spread = Math.max(Math.hypot(half, xy), 1e-12);
    const size = 0.5 * Math.log((mean + spread) / Math.max(mean - spread, 1e-12));
    return [(size * half) / spread, (size * xy) / spread];
  });
}

/** A solve's plane normal (either sign) and focal length. */
function planeOf(x: readonly number[], d0: number, f: number): { n: number[]; f: number } {
  const m = [x[0]! / d0, x[1]! / d0, x[2]! / d0];
  const mn = Math.sqrt(m[0]! ** 2 + m[1]! ** 2 + m[2]! ** 2);
  return { n: m.map((v) => v / mn), f };
}

/** The cheapest solve that found another minimum than the chosen one: its
 * plane more than 0.01 degrees off, or its focal length 1e-4 apart. For the trace. */
function runnerUp<S extends { cost: number | null; x: number[] | null; guess: number; start: number }>(
  solves: readonly S[], n: readonly number[], f: number, plane: (s: S) => { n: number[]; f: number },
): { guess: number; start: number; cost: number; x: number[]; normal: number[]; focal_px: number } | null {
  let best: S | null = null, bestPlane: { n: number[]; f: number } | null = null;
  for (const s of solves) {
    if (s.cost === null || (best !== null && s.cost >= best.cost!)) continue;
    const p = plane(s);
    const cos = Math.abs(p.n[0]! * n[0]! + p.n[1]! * n[1]! + p.n[2]! * n[2]!);
    if (cos > Math.cos((0.01 * Math.PI) / 180) && Math.abs(p.f / f - 1) <= 1e-4) continue;
    best = s;
    bestPlane = p;
  }
  return best && bestPlane
    ? { guess: best.guess, start: best.start, cost: best.cost!, x: best.x!, normal: bestPlane.n, focal_px: bestPlane.f }
    : null;
}

// Keep the focal-length search within a plausible range for phone cameras.
function focal(f0: number, logRatio: number): number {
  return f0 * Math.exp(clip(logRatio, -1, 1));
}

/** Straight on, then tilts of 20, 40 and 60 degrees in 8 directions: from a
 * single start the solver can settle in a wrong minimum for arcs. */
function planeStarts(): number[][] {
  const starts = [[0, 0, 1]];
  for (const tilt of [20, 40, 60]) {
    const t = (tilt * Math.PI) / 180;
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4;
      starts.push([Math.sin(t) * Math.cos(a), Math.sin(t) * Math.sin(a), Math.cos(t)]);
    }
  }
  return starts;
}

function dist3(a: readonly number[], b: readonly number[]): number {
  const dx = a[0]! - b[0]!, dy = a[1]! - b[1]!, dz = a[2]! - b[2]!;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function cross(a: readonly number[], b: readonly number[]): number[] {
  return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}
