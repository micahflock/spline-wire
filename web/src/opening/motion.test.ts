import { describe, expect, it } from "vitest";
import type { Point } from "../core/types";
import { SNAP } from "../drawing/test-looks";
import { HERO_CHAIN, HERO_PINS, STEPS, T, layers, moment, wrap, type Scene } from "./motion";
import banister from "./scenes/banister.json";
import dashboard from "./scenes/dashboard.json";
import molding from "./scenes/molding.json";
import ukulele from "./scenes/ukulele.json";

const SCENES = Object.entries({ ukulele, dashboard, banister, molding }).map(([k, s]) => [k, s as unknown as Scene] as const);
const HALF = HERO_CHAIN.half_width_mm;

/** How far a point is outside the thing: from the nearest stretch of its measured edge, which runs left to right (as
 * stored) with the thing above it. Null past the edge's ends, where the edge says nothing. */
function outside(p: Point, edge: readonly Point[]): number | null {
  let best = Infinity, sign = 1, end = false;
  for (let i = 0; i < edge.length - 1; i++) {
    const a = edge[i]!, b = edge[i + 1]!, dx = b[0] - a[0], dy = b[1] - a[1], raw = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
    const k = Math.min(1, Math.max(0, raw)), d = Math.hypot(p[0] - a[0] - k * dx, p[1] - a[1] - k * dy);
    if (d >= best) continue;
    [best, sign, end] = [d, dx * (p[1] - a[1]) - dy * (p[0] - a[0]) < 0 ? 1 : -1, (i === 0 && raw < 0) || (i === edge.length - 2 && raw > 1)];
  }
  return end ? null : best * sign;
}
const nearest = (pins: readonly Point[], edge: readonly Point[]) => Math.min(...pins.map((p) => outside(p, edge) ?? Infinity));

it("the demo's chain is the snap-fit chain", () => {
  expect(HERO_CHAIN).toEqual(SNAP);
});

describe.each(SCENES)("%s", (_name, s) => {
  it("has the whole chain on it, a pitch a link, half a width off its edge", () => {
    expect(s.pins).toHaveLength(HERO_PINS);
    s.pins.slice(1).forEach((p, i) => expect(Math.hypot(p[0] - s.pins[i]![0], p[1] - s.pins[i]![1])).toBeCloseTo(HERO_CHAIN.pitch_mm, 1));
    s.pins.forEach((p, i) => expect(Math.hypot(p[0] - s.touch[i]![0], p[1] - s.touch[i]![1])).toBeCloseTo(HALF, 1));
  });

  it("lets the chain on and off without passing through it", () => {
    expect(nearest(s.pins, s.curve)).toBeCloseTo(HALF, 0);
    for (let t = 0; t <= T.slide; t += 0.05) expect(nearest(moment(s, t).pins, s.curve), `at ${t.toFixed(2)} s`).toBeGreaterThan(HALF - 0.6);
  });

  it("is let go in the shape it was given: nothing bends once the chain is on", () => {
    const on = wrap(s, 1);
    on.forEach((p, i) => expect(Math.hypot(p[0] - s.pins[i]![0], p[1] - s.pins[i]![1])).toBeLessThan(0.1));
    for (const t of [T.hold, 3, T.slide, 5]) {
      const m = moment(s, t);
      m.pins.forEach((p, i) => {
        expect(p[0] - m.by[0]).toBeCloseTo(on[i]![0], 6);
        expect(p[1] - m.by[1]).toBeCloseTo(on[i]![1], 6);
      });
    }
  });

  it("keeps the links a pitch long while it is put on", () => {
    for (const k of [0, 0.3, 0.6, 1]) wrap(s, k).reduce((a, b) => {
      expect(Math.hypot(b[0] - a[0], b[1] - a[1])).toBeGreaterThan(HERO_CHAIN.pitch_mm - 0.05);
      return b;
    });
  });
});

describe.each(SCENES)("the part for the %s", (_name, s) => {
  it("lies against the edge and never over the thing", () => {
    // Half a millimetre off it, for a printed part to go on.
    const far = s.part[0]!.map((p) => outside(p, s.edge)).filter((d) => d !== null);
    expect(Math.min(...far)).toBeGreaterThan(0.2);
    expect(far.filter((d) => d < 0.8).length).toBeGreaterThan(10);
  });
});

it("a rail that closes in under its widest part would be caught", () => {
  // The first banister: its sides came in by 3 mm below the widest part, and the chain was lifted through them.
  const half: Point[] = [[0, 0], [13, 1], [25, 6], [32.5, 15], [34, 26], [31.5, 37], [31, 47]];
  const edge: Point[] = [...half.slice(1).reverse().map(([x, y]): Point => [-x, y]), ...half];
  expect(nearest([[-31 - HALF, 44]], edge)).toBeGreaterThan(HALF - 0.6);
  expect(nearest([[-31 - HALF, 24]], edge)).toBeLessThan(HALF - 0.6);
});

describe("the shot", () => {
  const uke = SCENES[0]![1], rail = SCENES[2]![1];
  const at = (s: Scene, t: number) => {
    const { from, to } = layers(s, uke, t);
    return to ? `${from.view} > ${to.view}` : from.view;
  };

  it("goes through its pictures in order, a thing without a table fading as the chain leaves it", () => {
    expect([0, 2, 3, 3.8, 5, 6, 7, 7.7, 8.8, 9.4].map((t) => at(uke, t))).toEqual(
      ["real", "real", "real", "real > bare", "bare", "bare > sketch", "cad", "cad > fit", "fit", "fit > real"]);
    expect([2, 2.9, 3.4, 5].map((t) => at(rail, t))).toEqual(["real", "real > bare", "bare", "bare"]);
  });

  it("ends turning into the next thing's first picture", () => {
    expect(layers(rail, uke, 9.4).to).toEqual({ scene: uke, view: "real", t: 0 });
  });

  it("is straight over the chain when it is photographed, and its steps end in turn", () => {
    expect([moment(rail, 4).tilt, moment(rail, 4).yaw]).toEqual([0, -0]);
    expect(STEPS.map(([, end]) => end)).toEqual([T.hold, T.slide, T.photo, T.end]);
  });
});
