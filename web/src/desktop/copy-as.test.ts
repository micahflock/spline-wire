import { describe, expect, it } from "vitest";
import type { Point } from "../relay/messages";
import { curveScad, curveSvg, PX_PER_MM, SCAD_STEP_MM } from "./copy-as";
import { splineBeziers, splineSamples } from "./spline";

const bez = ([a, b, c, d]: Point[], u: number): Point => {
  const v = 1 - u;
  const w = [v * v * v, 3 * v * v * u, 3 * v * u * u, u * u * u];
  return [w[0]! * a![0] + w[1]! * b![0] + w[2]! * c![0] + w[3]! * d![0], w[0]! * a![1] + w[1]! * b![1] + w[2]! * c![1] + w[3]! * d![1]];
};

/** The Béziers evaluated where splineSamples samples the spline (uniform in the chord length). */
function bezierSamples(points: Point[], perSegment: number): Point[] {
  const s = [0];
  for (let i = 1; i < points.length; i++) s.push(s[i - 1]! + Math.hypot(points[i]![0] - points[i - 1]![0], points[i]![1] - points[i - 1]![1]));
  const segs = splineBeziers(points);
  const count = perSegment * (points.length - 1) + 1;
  const end = s[s.length - 1]!;
  return Array.from({ length: count }, (_, k) => {
    const t = k === count - 1 ? end : (k * end) / (count - 1);
    let i = 0;
    while (i < segs.length - 1 && s[i + 1]! <= t) i++;
    return bez(segs[i]!, (t - s[i]!) / (s[i + 1]! - s[i]!));
  });
}

const maxDiff = (a: Point[], b: Point[]) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i]![0], p[1] - b[i]![1])));

describe("splineBeziers is the drawn spline exactly", () => {
  const cases: Point[][] = [
    [[0, 0], [10, 5], [18, -2]],                                   // three points: SciPy's parabola
    [[0, 0], [9.5, 3], [17, 10], [21, 19.5]],
    [[0, 0], [13, 0.4], [25.8, 3.1], [37.6, 8.5], [47.9, 16.4], [55.6, 26.8], [60, 39]],
  ];
  for (const pts of cases) {
    it(`${pts.length} points`, () => {
      expect(maxDiff(bezierSamples(pts, 9), splineSamples(pts, 9))).toBeLessThan(1e-9);
    });
  }
  it("two points, or two at one place: straight", () => {
    expect(splineBeziers([[0, 0], [3, 6]])[0]).toEqual([[0, 0], [1, 2], [2, 4], [3, 6]]);
    expect(splineBeziers([[0, 0], [1, 1], [1, 1], [2, 0]])).toHaveLength(3);
  });
});

describe("Copy as SVG", () => {
  const pts: Point[] = [[0, 0], [10, 5], [20, 3], [30, 3], [40, 10], [50, 0]];

  it("is one path of cubic Béziers, sized 1:1 in mm with a 1 mm margin, in px user units, y up", () => {
    const svg = curveSvg(pts);
    const d = /\sd="([^"]+)"/.exec(svg)![1]!;
    expect(d.match(/C /g)).toHaveLength(pts.length - 1);
    expect(d).not.toMatch(/L /);
    const width = Number(/width="([\d.]+)mm"/.exec(svg)![1]);
    const height = Number(/height="([\d.]+)mm"/.exec(svg)![1]);
    const [vw, vh] = /viewBox="0 0 ([\d.]+) ([\d.]+)"/.exec(svg)!.slice(1).map(Number);
    expect(vw! / width).toBeCloseTo(PX_PER_MM, 3);       // the viewBox in px: 96 per inch
    expect(vh! / height).toBeCloseTo(PX_PER_MM, 3);
    const xs = splineBeziers(pts).flat().map((p) => p[0]);
    expect(width).toBeCloseTo(Math.max(...xs) - Math.min(...xs) + 2, 3);
    // The first point is the lowest-left: 1 mm in from the left; y measured down from the top.
    const [x0, y0] = /^M ([\d.]+) ([\d.]+)/.exec(d)!.slice(1).map(Number);
    const ys = splineBeziers(pts).flat().map((p) => p[1]);
    expect(x0! / PX_PER_MM).toBeCloseTo(1, 4);
    expect(y0! / PX_PER_MM).toBeCloseTo(Math.max(...ys) + 1, 3);
    // The first gap, 0,0 to 10,5, is as long in px as it is in mm times 96/25.4: what Inkscape pastes as mm.
    const end = /C [\d.]+ [\d.]+ [\d.]+ [\d.]+ ([\d.]+) ([\d.]+)/.exec(d)!.slice(1).map(Number);
    expect(Math.hypot(end[0]! - x0!, end[1]! - y0!) / PX_PER_MM).toBeCloseTo(Math.hypot(10, 5), 3);
  });

  it("breaks at sharp corners: a line where a stretch is two points", () => {
    const d = /\sd="([^"]+)"/.exec(curveSvg(pts, [2, 3]))![1]!;
    expect(d.split(/ (?=[CL] )/).map((s) => s[0])).toEqual(["M", "C", "C", "L", "C", "C"]);
  });

  it("carries the curve's name, escaped", () => {
    expect(curveSvg(pts, [], `Pipe <1.5"> & co`)).toContain("<title>Pipe &lt;1.5&quot;&gt; &amp; co</title>");
  });
});

describe("Copy as OpenSCAD", () => {
  const pts: Point[] = [[0, 0], [13, 0.4], [25.8, 3.1], [37.6, 8.5], [47.9, 16.4]];
  const lists = (scad: string) => Object.fromEntries([...scad.matchAll(/^(\w+) = (\[\[.*\]\]);$/gm)]
    .map((m) => [m[1]!, JSON.parse(m[2]!) as Point[]]));

  it("lists the points and the curve sampled every 0.5 mm or less, through every point", () => {
    const { splinelink_points: points, splinelink_curve: curve } = lists(curveScad(pts));
    expect(points).toEqual(pts);
    const gaps = curve!.slice(1).map((p, i) => Math.hypot(p[0] - curve![i]![0], p[1] - curve![i]![1]));
    expect(Math.max(...gaps)).toBeLessThanOrEqual(SCAD_STEP_MM + 1e-3);
    for (const p of pts) expect(Math.min(...curve!.map((q) => Math.hypot(q[0] - p[0], q[1] - p[1])))).toBeLessThan(1e-4);
  });

  it("keeps sharp corners sharp: the corner is a sample, the stretch of two straight", () => {
    const scad = curveScad(pts, [1, 2]);
    expect(scad).toContain("sharp corners at points 1, 2");
    const curve = lists(scad).splinelink_curve!;
    const i = curve.findIndex((p) => p[0] === 13 && p[1] === 0.4);
    const j = curve.findIndex((p) => p[0] === 25.8 && p[1] === 3.1);
    expect(j).toBeGreaterThan(i + 1);
    const [a, b] = [pts[1]!, pts[2]!];
    const off = (p: Point) => Math.abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (const p of curve.slice(i, j + 1)) expect(off(p)).toBeLessThan(1e-4);
  });

  it("draws the curve when pasted", () => {
    expect(curveScad(pts)).toMatch(/^splinelink_line\(\);$/m);
  });
});
