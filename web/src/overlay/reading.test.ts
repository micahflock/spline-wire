import { describe, expect, it } from "vitest";
import { specFromDict } from "../pipeline/chain";
import { analyse } from "../pipeline/live";
import { GLARE, glareOf, motion, MOTION } from "./reading";
import { SNAP_SPEC } from "./snap-frames";
import type { FrameReading, Point } from "./types";

const SPEC = specFromDict(SNAP_SPEC);
const SIZE = { width: 1080, height: 1920 };
const F = 1500;

type V3 = [number, number, number];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const deg = (r: number) => (r * 180) / Math.PI;

/** A chain of SPEC.n_pins on a gentle arc, laid on a table `distance` mm from the
 * camera along its axis, the table's normal tilted `tilt` degrees from the axis
 * toward `toward` (an image direction), the chain moved `shift` mm across the table. */
function scene(tilt: number, toward: Point, distance = 300, shift: Point = [0, 0]) {
  const t = (tilt * Math.PI) / 180;
  const n: V3 = unit([Math.sin(t) * toward[0], Math.sin(t) * toward[1], -Math.cos(t)]);   // toward the camera
  const e1 = unit([1 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2]]);
  const e2: V3 = [n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]];
  // A gentle arc, its pins' mean on the camera's axis, then moved by `shift`.
  const uv: Point[] = [[0, 0]];
  for (let k = 1, turn = 0; k < SPEC.n_pins; k++, turn += 0.12) {
    const [u, v] = uv[k - 1]!;
    uv.push([u + SPEC.pitch_mm * Math.cos(turn), v + SPEC.pitch_mm * Math.sin(turn)]);
  }
  const mean = [0, 1].map((i) => uv.reduce((sum, q) => sum + q[i]!, 0) / uv.length);
  const pins = uv.map(([u, v]) => {
    const du = u - mean[0]! + shift[0], dv = v - mean[1]! + shift[1];
    return [0, 1, 2].map((i) => [0, 0, distance][i]! + du * e1[i]! + dv * e2[i]!) as V3;
  });
  const image = pins.map((p): Point => [SIZE.width / 2 + (F * p[0]) / p[2], SIZE.height / 2 + (F * p[1]) / p[2]]);
  // The torch's angle for each pin: between the line of sight and the table's normal.
  const truth = pins.map((p) => deg(Math.acos(Math.abs(dot(unit(p), n)))));
  // Each ring's size, from its distance to the next pin: what the detector would see.
  const sizes = image.map((p, k) => {
    const q = image[k === image.length - 1 ? k - 1 : k + 1]!;
    return (Math.hypot(q[0] - p[0], q[1] - p[1]) * SPEC.fiducial_mm) / SPEC.pitch_mm;
  });
  const a = analyse(image, sizes, [SIZE.width, SIZE.height], SPEC, F);
  return { image, truth, a, chain: a.order.map((i) => image[i]!) };
}

describe("the chain's motion between readings", () => {
  const at = (t: number, chain: Point[]) => ({ t, chain } as FrameReading);
  /** An S of 13 pins a pitch (50 px) apart, moved by (dx, dy) px. */
  const s = (dx = 0, dy = 0): Point[] => {
    const out: Point[] = [[100 + dx, 300 + dy]];
    for (let k = 1; k < 13; k++) {
      const a = 0.9 * Math.sin((2 * Math.PI * (k - 0.5)) / 12);
      out.push([out[k - 1]![0] + 50 * Math.cos(a), out[k - 1]![1] + 50 * Math.sin(a)]);
    }
    return out;
  };

  it("compares each pin with itself, so a whole pitch along the chain is a pitch, whichever end the order starts from", () => {
    expect(motion(at(0, s()), s(50), 500, true)).toBeCloseTo(2);
    expect(motion(at(0, s()), s(150).reverse(), 500, true)).toBeCloseTo(6);
    expect(motion(at(0, s()), s(5).reverse(), 500, true)).toBeCloseTo(0.2);
    // A pin come or gone: to the nearest pin, over a time short enough for that to mean something.
    expect(motion(at(0, s()), s(5).slice(1), 500)).toBeCloseTo(0.2);
    expect(motion(at(0, s()), s(5).slice(1), MOTION.spanMs + 1)).toBeNull();
  });

  it("counts a move between readings far apart as made in MOTION.spanMs", () => {
    expect(motion(at(0, s()), s(35), 700, true)).toBeCloseTo(1);
    expect(motion(at(0, s()), s(35), 2000, true)).toBeCloseTo(1);
    expect(motion(at(0, s()), s(5), 2000, true)).toBeCloseTo(0.1 / 0.7);
  });

  it("does not take the order's freedom for motion: a pin past an end, or a closed loop begun anywhere", () => {
    const all = [...s(), [s()[12]![0] + 50, s()[12]![1]] as Point];
    expect(motion(at(0, all.slice(0, 13)), all.slice(1), 1000, true, true)).toBeCloseTo(0);
    expect(motion(at(0, all.slice(0, 13)), all.slice(1), 1000, true)!).toBeGreaterThan(1);
    const loop = Array.from({ length: 13 }, (_, k): Point => [104 * Math.cos((2 * Math.PI * k) / 13), 104 * Math.sin((2 * Math.PI * k) / 13)]);
    expect(motion(at(0, loop), [...loop.slice(5), ...loop.slice(0, 5)].reverse(), 1000, true)).toBeCloseTo(0);
  });
});

describe("the torch's glare", () => {
  it("is the smallest angle between a pin's line of sight and the table's normal, the tilt read from the chain", () => {
    for (const [tilt, toward] of [[0, [1, 0]], [12, [0, 1]], [20, [0, -1]], [25, [0.6, 0.8]], [35, [-1, 0]]] as [number, Point][]) {
      for (const shift of [[0, 0], [60, -40], [20, 40]] as Point[]) {
        const { truth, a, chain } = scene(tilt, toward, 300, shift);
        expect(a.order).toHaveLength(SPEC.n_pins);
        expect(a.gaps).toEqual([]);
        const g = glareOf(chain, a.tilt_deg, a.tilt_dir, SIZE, F, 16)!;
        // The tilt is rounded to 0.1 degree and its way to 0.001: well within 0.3 degree.
        expect(Math.abs(g.deg - Math.min(...truth)), `tilt ${tilt} shift ${shift}`).toBeLessThan(0.3);
      }
    }
  });

  it("points a way to move the phone that clears every pin, off the chain's side, and none once clear", () => {
    const run = (tilt: number, toward: Point, shift: Point = [0, 0]) => {
      const { a, chain } = scene(tilt, toward, 300, shift);
      return { chain, g: glareOf(chain, a.tilt_deg, a.tilt_dir, SIZE, F, 16)! };
    };
    const along = (chain: Point[]): Point => {
      const [a, b] = [chain[0]!, chain[chain.length - 1]!], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      return [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
    };
    // Nearly straight over the chain: across it, not along it, clears soonest.
    const over = run(5, [0, 1]);
    expect(over.g.deg).toBeLessThan(16);
    expect(Math.hypot(...over.g.dir!)).toBeCloseTo(1);
    const [ux, uy] = along(over.chain);
    expect(Math.abs(over.g.dir![0] * ux + over.g.dir![1] * uy)).toBeLessThan(0.4);
    // Tilted 10 degrees the way of +y, the point under the phone is above the chain
    // (-y), the chain 30 mm below the middle of the view: the way out is on up, away
    // from the chain (aside, round its curl, as soon clears it), not back across it.
    const side = run(10, [0, 1], [0, 30]);
    expect(side.g.deg).toBeLessThan(16);
    expect(side.g.dir![1]).toBeLessThan(0);
    // Tilted 25 degrees that way, it is clear: no way to point.
    const clear = run(25, [0, 1]);
    expect(clear.g.deg).toBeGreaterThan(16);
    expect(clear.g.dir).toBeNull();
  });

  it("assumes a 24 mm equivalent lens when the focal length is not known, and needs the tilt", () => {
    const chain: Point[] = [[500, 900], [540, 900], [580, 900]];
    const known = glareOf(chain, 0, null, SIZE, GLARE.focalPerDiagonal * Math.hypot(SIZE.width, SIZE.height), 16);
    expect(glareOf(chain, 0, null, SIZE, null, 16)).toEqual(known);
    expect(glareOf(chain, null, null, SIZE, F, 16)).toBeNull();
    expect(glareOf(chain.slice(0, 2), 0, null, SIZE, F, 16)).toBeNull();
  });
});
