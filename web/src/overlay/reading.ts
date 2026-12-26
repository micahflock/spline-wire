// From one frame's blobs and their analysis to the FrameReading the coach reads.

import type { FrameAnalysis } from "../core/protocol";
import { median } from "./blobs";
import type { Blob, FrameReading, Point } from "./types";

export function makeReading(
  t: number,
  size: { width: number; height: number },
  blobs: readonly Blob[],
  analysis: FrameAnalysis,
  pinsExpected: number,
  previous: FrameReading | null,
  /** With the torch on: the focal length in frame pixels (null: not known) and the angle that clears the glare. */
  torch: { focalPx: number | null; clearDeg: number } | null = null,
  /** What lies past the chain's ends (pin-count.ts): more pins, and anything at all. */
  past: { extra: number; any: boolean } = { extra: 0, any: false },
): FrameReading {
  const on = analysis.order.map((i) => blobs[i]).filter((b): b is Blob => b !== undefined);
  const chain: Point[] = on.map((b) => [b.x, b.y]);
  return {
    t, width: size.width, height: size.height, chain, pinsExpected,
    missing: analysis.gaps.length,
    extra: past.extra, pastEnd: past.any,
    tiltDeg: analysis.tilt_deg,
    tiltDir: analysis.tilt_dir,
    sharpness: on.length ? median(on.map((b) => b.sharpness)) : 0,
    motion: previous ? motion(previous, chain, t) : null,
    glare: torch ? glareOf(chain, analysis.tilt_deg, analysis.tilt_dir, size, torch.focalPx, torch.clearDeg) : null,
  };
}

/** How far the chain moved since `previous`, in pitches per second: the median
 * over pins of the distance to the nearest pin of the previous chain. Nearest
 * rather than same-index, because the ordering may start from either end and
 * a pin may come and go. null if either frame has no chain. */
export function motion(previous: FrameReading, chain: readonly Point[], t: number): number | null {
  const dt = (t - previous.t) / 1000;
  if (previous.chain.length < 3 || chain.length < 3 || dt <= 0) return null;
  const pitch = median(chain.slice(1).map((p, k) => Math.hypot(p[0] - chain[k]![0], p[1] - chain[k]![1])));
  if (!(pitch > 0)) return null;
  const moved = chain.map(([x, y]) => Math.min(...previous.chain.map(([px, py]) => Math.hypot(x - px, y - py))));
  return median(moved) / pitch / dt;
}

/** Where the torch shines back (2026-12-10, the owner's 14-pin chain on a wooden
 * table under the iPhone's torch, experiments/low_light/README.md): the torch
 * sits beside the lens, so a head's printed top returns its light where the
 * pin's line of sight is near the table's normal, below the phone. Its hole
 * then reads gray and striped, and the rim is lost. Over 3,300 pins of the
 * owner's clip, the hole's gray over the rim's by that angle: 0.11-0.14 past
 * 24 degrees, 0.19-0.27 at 18-22 (all found), 0.32 at 16-18 (99%), 0.34 at
 * 14-16 (95%), 0.49-0.62 at 10-14 (72-83%). */
export const GLARE = {
  /** The focal length to assume when the camera's is not known, as a share of
   * the frame's diagonal: a 24 mm equivalent, a phone's main camera. */
  focalPerDiagonal: 24 / Math.hypot(36, 24),
  /** Directions tried for the way off the glare, and the step, a share of the focal length. */
  directions: 32,
  step: 0.02,
};

/** glare for a reading (FrameReading.glare), with the torch on: the pins'
 * smallest angle from the table's normal, and the way to move the phone that
 * clears `clearDeg` soonest. The point below the phone, where the normal meets
 * the frame, lies against the tilt's arrow (tiltDir points to the plane's far
 * side, the phone's foot is on the near side): the frame's centre less
 * f tan(tilt) along tiltDir. Moving the phone over the table moves that point
 * with it, the chain staying put. null with no tilt read. */
export function glareOf(
  chain: readonly Point[], tiltDeg: number | null, tiltDir: Point | null, size: { width: number; height: number },
  focalPx: number | null, clearDeg: number,
): { deg: number; dir: Point | null } | null {
  if (chain.length < 3 || tiltDeg === null) return null;
  const f = focalPx ?? GLARE.focalPerDiagonal * Math.hypot(size.width, size.height);
  const cx = size.width / 2, cy = size.height / 2;
  const off = tiltDir ? f * Math.tan((tiltDeg * Math.PI) / 180) : 0;
  const foot: Point = tiltDir ? [cx - off * tiltDir[0], cy - off * tiltDir[1]] : [cx, cy];
  const smallest = (p: Point) => Math.min(...chain.map((q) => angleBetween(q, p, cx, cy, f)));
  const deg = smallest(foot);
  if (deg >= clearDeg) return { deg, dir: null };
  // The way out: of GLARE.directions, the one that clears soonest, stepping the foot out.
  let best: { s: number; dir: Point } | null = null;
  for (let k = 0; k < GLARE.directions; k++) {
    const a = (2 * Math.PI * k) / GLARE.directions, dir: Point = [Math.cos(a), Math.sin(a)];
    for (let s = GLARE.step; s <= 2 && (!best || s < best.s); s += GLARE.step) {
      if (smallest([foot[0] + s * f * dir[0], foot[1] + s * f * dir[1]]) >= clearDeg) {
        best = { s, dir };
        break;
      }
    }
  }
  return { deg, dir: best ? best.dir : null };
}

/** The angle, degrees, at the camera between the lines of sight to `p` and `q` (frame pixels). */
function angleBetween(p: Point, q: Point, cx: number, cy: number, f: number): number {
  const ax = (p[0] - cx) / f, ay = (p[1] - cy) / f, bx = (q[0] - cx) / f, by = (q[1] - cy) / f;
  const cos = (ax * bx + ay * by + 1) / Math.sqrt((ax * ax + ay * ay + 1) * (bx * bx + by * by + 1));
  return (Math.acos(Math.min(1, cos)) * 180) / Math.PI;
}
