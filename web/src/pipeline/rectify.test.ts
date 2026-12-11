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

const { rectifyChain } = await import("./rectify");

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
