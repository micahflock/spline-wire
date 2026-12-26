// rectify.ts's choice among its multi-start solves (the audit's H12); the
// geometry itself is held to Python's by golden.test.ts.

import { afterEach, describe, expect, it, vi } from "vitest";
import type { Vec2 } from "./numeric";

const lm = vi.hoisted(() => ({ rewrite: null as null | ((call: number, x: number[]) => { x: number[]; cost: number } | null), calls: 0 }));

vi.mock("./lm", async (importOriginal) => {
  const real = await importOriginal<typeof import("./lm")>();
  return {
    ...real,
    leastSquaresLM: (...args: Parameters<typeof real.leastSquaresLM>) => {
      const sol = real.leastSquaresLM(...args);
      const swap = lm.rewrite?.(lm.calls++, sol.x);
      return swap ? { ...sol, ...swap } : sol;
    },
  };
});

const { rectifyChain, rimsDisagree } = await import("./rectify");

const SIZE: [number, number] = [2000, 1500];
const F = 1500;

/** A pipe-like arc of 12 pins, 10 mm apart, seen straight on from 180 mm, centred. */
function arc(): Vec2[] {
  const mm: Vec2[] = [[0, 0]];
  let a = 0;
  for (let k = 1; k < 12; k++) {
    a += 0.4;
    mm.push([mm[k - 1]![0] + 10 * Math.cos(a), mm[k - 1]![1] + 10 * Math.sin(a)]);
  }
  const mx = mm.reduce((s, p) => s + p[0], 0) / mm.length, my = mm.reduce((s, p) => s + p[1], 0) / mm.length;
  return mm.map(([x, y]) => [(SIZE[0] - 1) / 2 + (F * (x - mx)) / 180, (SIZE[1] - 1) / 2 + (F * (y - my)) / 180]);
}
const links = Array.from({ length: 11 }, (_, k) => [k, k + 1] as const);

afterEach(() => {
  lm.rewrite = null;
  lm.calls = 0;
});

describe("rectifyChain's multi-start", () => {
  it("never keeps a plane through the camera, however low its cost", () => {
    const want = rectifyChain(arc(), links, 10, SIZE, F);
    lm.rewrite = (call, x) => (call === 0 ? { x: [50, 0, 0, ...x.slice(3)], cost: 0 } : null);
    const got = rectifyChain(arc(), links, 10, SIZE, F);
    expect(got.depth_mm.every((z) => z > 0)).toBe(true);
    got.pins_mm.forEach((p, k) => expect(Math.hypot(p[0] - want.pins_mm[k]![0], p[1] - want.pins_mm[k]![1])).toBeLessThan(1e-9));
  });

  it("has a basis when the plane's normal lies along the image's x axis", () => {
    const px: Vec2[] = Array.from({ length: 12 }, (_, k) => [1500 + 10 * k, 700 + 25 * k]);
    lm.rewrite = (_, x) => ({ x: [1, 0, 0, ...x.slice(3)], cost: 0 });
    const r = rectifyChain(px, links, 10, SIZE, F);
    expect(r.pins_mm.flat().every(Number.isFinite)).toBe(true);
    expect(r.tilt_deg).toBeCloseTo(90, 6);
  });
});

describe("a gentle arc whose links fit two planes", () => {
  // The snap-fit chain round a 100 mm radius, 5 degrees of tilt, its pins 0.05 mm off (tests/test_snap_chain.py, seed 46):
  // each pin's centre, then its rim's outline (major, minor, angle).
  const seen: [number, number, number, number, number][] = [
    [1832.58, 902.23, 78.26, 76.82, 225.35], [1809.9, 1013.24, 78.17, 76.98, 223.33], [1801.23, 1128.08, 78.02, 77.1, 221.16],
    [1807.25, 1242.95, 77.82, 77.17, 218.76], [1827.02, 1355.45, 77.57, 77.19, 215.54], [1861.19, 1464.17, 77.28, 77.16, 206.17],
    [1908.31, 1569.35, 77.1, 76.92, 132.35], [1967.14, 1664.99, 76.98, 76.55, 126.13], [2038.19, 1753.92, 76.83, 76.12, 123.22],
    [2118.25, 1831.41, 76.64, 75.68, 120.93], [2207.92, 1899.08, 76.42, 75.21, 118.84], [2303.46, 1953.14, 76.18, 74.73, 116.86],
    [2406.3, 1995.77, 75.92, 74.23, 114.92]];
  const px = seen.map(([x, y]): Vec2 => [x, y]);
  const shapes = seen.map(([, , major, minor, angle]) => [major, minor, angle] as const);
  const chain = Array.from({ length: 12 }, (_, k) => [k, k + 1] as const);
  const size: [number, number] = [4032, 3024], focal = 2795.6889889751546;

  it("is read on the one the rims' outlines show", () => {
    const alone = rectifyChain(px, chain, 13, size, focal);
    expect(alone.tilt_deg).toBeGreaterThan(40);
    expect(alone.residual_max_mm).toBeLessThan(0.2);         // and nothing in the links says so
    expect(alone.shape_misfit).toBeNull();
    const got = rectifyChain(px, chain, 13, size, focal, shapes);
    expect(got.tilt_deg).toBeCloseTo(4.7976, 2);
    expect(got.shape_misfit!).toBeLessThan(0.001);
    expect(rimsDisagree(got, px, chain, 13, size, shapes)).toBeNull();
  });

  it("goes by the links alone with fewer than three outlines", () => {
    const got = rectifyChain(px, chain, 13, size, focal, shapes.map((s, k) => (k < 2 ? s : null)));
    expect(got.shape_misfit).toBeNull();
    expect(got.tilt_deg).toBeGreaterThan(40);
  });

  it("is doubted when the plane given is the other one", () => {
    const wrong = { ...rectifyChain(px, chain, 13, size, focal), shape_misfit: 0.3 };
    expect(rimsDisagree(wrong, px, chain, 13, size, shapes)).toBeGreaterThan(5);
    expect(rimsDisagree({ ...wrong, shape_misfit: 0.1 }, px, chain, 13, size, shapes)).toBeNull();
  });
});
