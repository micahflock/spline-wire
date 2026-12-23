// The demo's motion (opening.ts), the same for the live one (live.ts) and the drawn one (drawn.ts): one shot of 9.6 s in
// which the chain is wrapped on a thing, lifted off to a table, photographed, and its curve becomes a sketch and a part.
//
// Millimetres, x right, y up, z towards the camera. The thing lies above its edge (larger y) and the chain below it; a
// thing whose top is measured is stored turned half round, and the camera is too (`over`). The things are modeled in
// experiments/demo_video/ (subjects.py, motion.py), whose export_web.py writes scenes/ and refuses a thing that the
// chain, keeping its shape, could not be put on or lifted off. Pure.

import type { Point } from "../core/types";
import type { ChainLook } from "../drawing/chain-art";

/** The snap-fit chain (data/chain-snap.yaml), written here so the demo is drawn before the presets are in. */
export const HERO_CHAIN = { pitch_mm: 13, half_width_mm: 4.39, contact: "round", fiducial: "ring", fiducial_mm: 8.79, ring_inner_mm: 7.07 } as const satisfies ChainLook;
export const HERO_PINS = 13;
/** How high the rims' top is over what the chain lies on. */
export const RIM_Z = 13.05;

/** One part of a thing, in its NAME.mesh (export_web.py): where its positions and indices are, and what it's made of. */
export interface MeshEntry {
  kind: string;
  name: string;
  at: number;
  verts: number;
  indices: number;
  index: number;
  scale: number;
  colour: number[];
  rough: number;
  metal: number;
  /** A wood's two colours; and with `ring`, solid timber along z, its growth rings that far apart. */
  light?: number[];
  dark?: number[];
  ring?: number;
}

/** A thing and its shot (scenes/NAME.json). */
export interface Scene {
  label: string;
  makes: string;
  /** The chain on the thing, the point of its edge under each pin, and the curve through those. */
  pins: Point[];
  touch: Point[];
  curve: Point[];
  over: boolean;
  /** What stands behind the thing: 0 for the table it lies on; else far below, and the chain comes to a table of its own. */
  depth: number;
  ground?: string;
  /** Its outline on the table, for the shadow under it. */
  foot?: Point[];
  /** A soundhole: x, y, radius, z. */
  hole?: number[];
  /** For drawing it: the whole of its edge, and the part's outline with its holes. */
  edge: Point[];
  part: Point[][];
  /** The part's height. */
  height: number;
  /** The camera at first: the millimetres it sees across, its tilt and turn in degrees, and where it looks from the chain's middle. */
  width: number;
  tilt: number;
  yaw: number;
  look: number[];
  /** The wrap: how far open the chain starts (radians), and the pin that is laid on first. */
  away: number;
  pivot: number;
  /** The way it leaves the thing. */
  slide: number[];
  meshes: MeshEntry[];
}

/** When each stretch of the shot ends, seconds. */
export const T = { wrap: 1.9, hold: 2.3, slide: 3.7, photo: 5.7, sketch: 6.2, extrude: 7.5, fit: 8, end: 9.6 } as const;
/** The four steps named under the picture, and when each ends. */
export const STEPS = [["Wrap", T.hold], ["Lift off", T.slide], ["Photograph", T.photo], ["Into CAD", T.end]] as const;
/** The moment shown when nothing moves: the part on the thing. */
export const STILL = 8.8;

/** A picture that takes longer than this is too slow for the live demo. An iPhone in Low Power Mode is held to 30 a
 * second, which is fine. */
export const SLOW_MS = 1000 / 24;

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

/** Where everything is at second t. */
export interface Moment {
  pins: Point[];
  /** How far the chain has been moved from the thing, and how high it is carried over the table. */
  by: Point;
  z: number;
  /** The camera: what it looks at, the millimetres it sees across, tilt and turn in degrees. */
  centre: Point;
  width: number;
  tilt: number;
  yaw: number;
  /** The phone's part: its frame coming in, the shutter's flash, each pin found and the curve drawn. */
  frame: number;
  flash: number;
  ring(i: number): number;
  curve: number;
  /** How far the part is extruded; how far the photo has become the sketch, that the part on the thing, and that the next shot. */
  up: number;
  sketch: number;
  fit: number;
  out: number;
}

export function moment(s: Scene, t: number): Moment {
  const xs = s.pins.map((p) => p[0]), ys = s.pins.map((p) => p[1]);
  const lo: Point = [Math.min(...xs), Math.min(...ys)], hi: Point = [Math.max(...xs), Math.max(...ys)];
  const mid = between(lo, hi, 0.5), near: Point = [mid[0] + s.look[0]!, mid[1] + s.look[1]!];
  const seen = Math.max(hi[0] - lo[0] + 34, (hi[1] - lo[1] + 34) * 16 / 9);
  // Over the table the chain is a little above the middle, clear of the caption.
  const flat: Point = [mid[0], mid[1] + (s.over ? 0.03 : -0.03) * seen];
  // g: from the thing to straight over the chain on the table; in the sketch, k goes back to the thing's own view.
  const g = span(t, T.hold, T.slide), late = t >= T.sketch, k = late ? 1 - span(t, T.sketch, T.extrude) : g, u = t - T.slide;
  const by: Point = late ? [0, 0] : [s.slide[0]! * g, s.slide[1]! * g];
  return {
    pins: wrap(s, clamp(t / T.wrap)).map((p) => [p[0] + by[0], p[1] + by[1]]), by, z: late ? 0 : 16 * Math.sin(Math.PI * g),
    centre: late ? between(near, flat, k) : between(near, [flat[0] + s.slide[0]!, flat[1] + s.slide[1]!], g), width: mix(s.width, seen, k), tilt: s.tilt * (1 - k), yaw: s.yaw * (1 - k),
    frame: ease(u / 0.3), flash: Math.max(0, 1 - Math.abs(u - 0.5) / 0.09) * 0.55, ring: (i) => ease((u - 0.62 - i * 0.04) / 0.16), curve: ease((u - 1.1) / 0.55),
    up: ease((t - T.sketch - 0.35) / 0.9), sketch: span(t, T.photo, T.sketch), fit: span(t, T.extrude, T.fit), out: span(t, T.end - 0.45, T.end),
  };
}

/** What is in the picture: the chain on the thing, the chain on the table, the sketch, the part in it, the part on the thing. */
export type View = "real" | "bare" | "sketch" | "cad" | "fit";
export interface Layer { scene: Scene; view: View; t: number }

/** The picture at second t as one view, or one turning into another (`k` of the way); the last turns into `next`'s first. */
export function layers(scene: Scene, next: Scene, t: number): { from: Layer; to?: Layer; k: number } {
  const at = (view: View, when = t): Layer => ({ scene, view, t: when });
  const turn = (from: Layer, to: Layer, k: number) => k <= 0 ? { from, k: 0 } : k >= 1 ? { from: to, k: 0 } : { from, to, k };
  // A thing with no table of its own fades out from under the chain as that leaves it; one on the table, once out of sight.
  if (t < T.slide) return scene.depth ? turn(at("real"), at("bare"), ease((t - T.hold - 0.35) / 0.55)) : { from: at("real"), k: 0 };
  if (t < T.photo) return scene.depth ? { from: at("bare"), k: 0 } : turn(at("real"), at("bare"), clamp((t - T.slide) / 0.25));
  if (t < T.sketch) return turn(at("bare"), at("sketch"), span(t, T.photo, T.sketch));
  if (t < T.fit) return turn(at("cad"), at("fit"), span(t, T.extrude, T.fit));
  return turn(at("fit"), { scene: next, view: "real", t: 0 }, span(t, T.end - 0.45, T.end));
}
