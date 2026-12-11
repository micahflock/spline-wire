// drawing.ts: a homography that cannot be refined is none (the audit's item 5);
// what it draws is held to Python's by session.test.ts.

import { describe, expect, it, vi } from "vitest";
import type { Vec2 } from "./numeric";

const lm = vi.hoisted(() => ({ fail: false }));

vi.mock("./lm", async (importOriginal) => {
  const real = await importOriginal<typeof import("./lm")>();
  return {
    ...real,
    leastSquaresLM: (...args: Parameters<typeof real.leastSquaresLM>) => {
      if (lm.fail) throw new real.NotFinite();
      return real.leastSquaresLM(...args);
    },
  };
});

const { fitHomography, toPhotoPx } = await import("./drawing");

const mm: Vec2[] = Array.from({ length: 8 }, (_, k) => [10 * k, 30 * Math.sin(k)]);
const px: Vec2[] = mm.map(([x, y]) => [100 + 4 * x + 0.5 * y, 200 - 0.3 * x + 4 * y]);

describe("fitHomography", () => {
  it("fits an affine map exactly", () => {
    const H = fitHomography(mm, px)!;
    expect(H).not.toBeNull();
    const got = toPhotoPx([[15, 1]], mm, px)[0]!;
    expect(got[0]).toBeCloseTo(100 + 60 + 0.5, 6);
    expect(got[1]).toBeCloseTo(200 - 4.5 + 4, 6);
  });

  it("is null when the refinement cannot start, and the drawing falls back to link by link", () => {
    lm.fail = true;
    try {
      expect(fitHomography(mm, px)).toBeNull();
      const got = toPhotoPx([[15, 1], [42, -2]], mm, px);
      expect(got.flat().every(Number.isFinite)).toBe(true);
    } finally {
      lm.fail = false;
    }
  });
});
