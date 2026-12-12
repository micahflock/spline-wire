// Curves off the network can say anything LIMITS allows (relay/messages.ts): coordinates up to 1e5 mm, two
// points. The drawing, Copy as and the file names must stay small and whole (the audit's items 7 and 11).
import { describe, expect, it } from "vitest";
import { MAX_SCAD_SAMPLES, curveScad, curveSvg } from "./copy-as";
import { downloadName } from "./names";
import { MAX_GRID_LINES, plotGeometry } from "./plot";
import type { Point } from "../relay/messages";

describe("a curve metres across", () => {
  const far: Point[] = [[-1e5, -1e5], [0, 1e5], [1e5, -1e5]];

  it("draws a bounded grid", () => {
    const g = plotGeometry(far, far, far);
    expect(g.xs.length + g.ys.length).toBeLessThanOrEqual(MAX_GRID_LINES + 2);
    const wide = plotGeometry([[0, 0], [100, 10]], [], [], 1000);
    expect(wide.xs.length + wide.ys.length).toBeLessThanOrEqual(MAX_GRID_LINES + 2);
  });

  it("copies as OpenSCAD with a bounded number of samples", () => {
    const scad = curveScad(far);
    const samples = scad.split("\n").find((l) => l.startsWith("splinelink_curve = "))!.split("], [").length;
    expect(samples).toBeLessThanOrEqual(MAX_SCAD_SAMPLES + 10);
  });
});

describe("fewer than two points", () => {
  it("copy as SVG and OpenSCAD without failing", () => {
    for (const pts of [[], [[3, 4]]] as Point[][]) {
      expect(curveSvg(pts)).toMatch(/^<svg /);
      expect(curveScad(pts)).toContain("splinelink_points = [");
    }
  });
});

describe("file names", () => {
  it("take a person's name as written, $ patterns included", () => {
    expect(downloadName("dxf", "IMG_1.jpg", "a $& b $$")).toBe("a $& b $$-curve.dxf");
  });
});
