// The demo's motion (opening.ts), which drawn.ts draws: one shot of 9.9 s in which the chain is wrapped on a thing,
// lifted off to a table, photographed, and its curve becomes a sketch and a part.
//
// Millimetres, x right, y up, z towards the camera. The thing lies above its edge (larger y) and the chain below it; a
// thing whose top is measured is stored turned half round, and the view is too (`over`). The things are shaped in
// experiments/demo_video/ (subjects.py, motion.py), whose export_web.py writes scenes/ and refuses a thing that the
// chain, keeping its shape, could not be put on or lifted off. Pure.

import type { Point } from "../core/types";
import type { ChainLook } from "../drawing/chain-art";

/** The snap-fit chain (data/chain-snap.yaml), written here so the demo is drawn before the presets are in. */
export const HERO_CHAIN = { pitch_mm: 13, half_width_mm: 4.39, contact: "round", fiducial: "ring", fiducial_mm: 8.79, ring_inner_mm: 7.07 } as const satisfies ChainLook;
export const HERO_PINS = 13;

/** A thing and its shot: scenes/NAME.json, and how the drawing looks at it (things.ts). */
export interface Scene {
  /** The chain on the thing, the point of its edge under each pin, and the curve through those. */
  pins: Point[];
  touch: Point[];
  curve: Point[];
  /** The whole of its edge, and the part's outline with its holes. */
  edge: Point[];
  part: Point[][];
  /** The part's height. */
  height: number;
  /** Stored turned half round. */
  over: boolean;
  /** The wrap: how far open the chain starts (radians), and the pin that is laid on first. */
  away: number;
  pivot: number;
  /** The way it leaves the thing. */
  slide: number[];
  /** The view at first: the millimetres it sees across, and where it looks from the chain's middle. */
  width: number;
  look: Point;
}

/** When each stretch of the shot ends, seconds. */
export const T = { wrap: 1.9, hold: 2.3, slide: 3.7, photo: 5.7, sketch: 6.2, extrude: 7.8, fit: 8.3, end: 9.9 } as const;
/** The four steps named under the picture, and when each ends. */
export const STEPS = [["Wrap", T.hold], ["Lift off", T.slide], ["Photograph", T.photo], ["Into CAD", T.end]] as const;
/** The moment shown when nothing moves: the part on the thing. */
export const STILL = 9;

export const clamp = (x: number) => Math.min(1, Math.max(0, x));
export const ease = (v: number) => {
  const x = clamp(v);
  return x * x * x * (x * (6 * x - 15) + 10);
};
export const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const between = (a: Point, b: Point, k: number): Point => [mix(a[0], b[0], k), mix(a[1], b[1], k)];
const span = (t: number, from: number, to: number) => ease((t - from) / (to - from));

/** The chain at wrap progress k: pin `pivot` comes up to the edge first, then it closes along it link by link. */
export function wrap(s: Scene, k: number): Point[] {
  const { pins, pivot, away } = s, n = pins.length - 1, th: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.atan2(pins[i + 1]![1] - pins[i]![1], pins[i + 1]![0] - pins[i]![0]);
    th.push(i ? a + 2 * Math.PI * Math.round((th[i - 1]! - a) / (2 * Math.PI)) : a);
  }
  const mean = th.reduce((a, b) => a + b) / n, start = pivot ? (th[pivot - 1]! + th[pivot]!) / 2 : 0;
  const line: Point[] = [[0, 0]];
  for (let i = 0; i < n; i++) {
    const lag = pivot ? Math.abs(i + 0.5 - pivot) / Math.max(pivot, n - pivot) : i / n;
    const loose = pivot ? start + away * (i < pivot ? 1 : -1) * (0.35 + 0.65 * lag) : th[0]! * 0.55 + mean * 0.45 - away;
    const a = loose + (th[i]! - loose) * ease((k * 1.75 - 0.25 - lag * 0.75) / 0.75);
    line.push([line[i]![0] + HERO_CHAIN.pitch_mm * Math.cos(a), line[i]![1] + HERO_CHAIN.pitch_mm * Math.sin(a)]);
  }
  const o = line[pivot]!, x = pins[pivot]![0] - o[0], y = pins[pivot]![1] - 26 * (1 - ease(k / 0.35)) - o[1];
  return line.map((p) => [p[0] + x, p[1] + y]);
}

/** Where everything is at second t. Nothing in it jumps, but for `by`, which goes back to nothing where the sketch
 * begins, and the view with it: what is on the screen then moves with `by` too. */
export interface Moment {
  pins: Point[];
  /** How far the chain has been moved from the thing, and how high it is carried over the table. */
  by: Point;
  z: number;
  /** The view: its middle, and the millimetres it sees across. */
  centre: Point;
  width: number;
  /** The phone's part: its frame coming in, the shutter's flash, each pin found and the curve drawn. */
  frame: number;
  flash: number;
  ring(i: number): number;
  curve: number;
  /** How far the outline is filled in, and then extruded; how far the photo has become the sketch, that the part on the
   * thing, and that the next shot. */
  fill: number;
  up: number;
  sketch: number;
  fit: number;
  out: number;
}

export function moment(s: Scene, t: number): Moment {
  const xs = s.pins.map((p) => p[0]), ys = s.pins.map((p) => p[1]);
  const lo: Point = [Math.min(...xs), Math.min(...ys)], hi: Point = [Math.max(...xs), Math.max(...ys)];
  const mid = between(lo, hi, 0.5), near: Point = [mid[0] + s.look[0], mid[1] + s.look[1]];
  // Over the table the chain is a little above the middle, and small enough for the phone's frame round it to be clear of
  // the caption.
  const seen = Math.max(hi[0] - lo[0] + 34, (hi[1] - lo[1]) * 3.1);
  const flat: Point = [mid[0], mid[1] + (s.over ? 0.03 : -0.03) * seen];
  // g: from the thing to straight over the chain on the table; in the sketch, k goes back to the thing's own view, far
  // enough for the whole outline to be in the picture as it is filled in.
  const g = span(t, T.hold, T.slide), late = t >= T.sketch, k = late ? 1 - span(t, T.sketch, T.sketch + 1.1) : g, u = t - T.slide;
  const by: Point = late ? [0, 0] : [s.slide[0]! * g, s.slide[1]! * g];
  return {
    pins: wrap(s, clamp(t / T.wrap)).map((p) => [p[0] + by[0], p[1] + by[1]]), by, z: late ? 0 : 16 * Math.sin(Math.PI * g),
    centre: late ? between(near, flat, k) : between(near, [flat[0] + s.slide[0]!, flat[1] + s.slide[1]!], g), width: mix(s.width, seen, k),
    frame: ease(u / 0.3), flash: Math.max(0, 1 - Math.abs(u - 0.5) / 0.09) * 0.55, ring: (i) => ease((u - 0.6 - i * 0.04) / 0.24), curve: ease((u - 1.1) / 0.55),
    fill: ease((t - T.sketch - 0.6) / 0.35), up: ease((t - T.sketch - 0.85) / 0.75), sketch: span(t, T.photo, T.sketch), fit: span(t, T.extrude, T.fit), out: span(t, T.end - 0.45, T.end),
  };
}
