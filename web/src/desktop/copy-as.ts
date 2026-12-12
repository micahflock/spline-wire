// The curve as text for other programs, for the desktop page's Copy as buttons (docs/cad-targets.md):
// SVG for Inkscape and anything else that pastes SVG, and OpenSCAD lists. Both draw the spline the
// page draws (spline.ts, SciPy's not-a-knot spline over the chord length), one per stretch between
// sharp corners, in mm. Copy points (relay/messages.ts pointsTsv) stays the points themselves.

import type { Point } from "../relay/messages";
import { pieces } from "./corners";
import { splineBeziers } from "./spline";

/** The curve as one SVG path: a cubic Bézier per gap between points (the page's spline exactly), a
 * line for a stretch of two points between corners, y up as in the drawing. The document's size is
 * in mm (the path's with a 1 mm margin), its user units are CSS px (PX_PER_MM): a file viewer scales
 * by the size and viewBox, and Inkscape, which pastes a path by its coordinates read as px and
 * ignores the size, gets it 1:1 too (Inkscape 1.2, 2026-12-11: with mm user units a paste came in
 * 3.78 times too small). */
export function curveSvg(points: readonly Point[], corners: readonly number[] = [], title = ""): string {
  const segments = points.length < 2 ? [] : pieces({ points: [...points], corners: [...corners] }).flatMap((piece) =>
    piece.length === 2 ? [[piece[0]!, piece[1]!] as Point[]] : splineBeziers(piece));
  // Fewer than two points (never from a measurement): the point alone, or an empty drawing.
  const all = segments.length ? segments.flat() : points.length ? [...points] : [[0, 0] as Point];
  const margin = 1;
  const minX = Math.min(...all.map((p) => p[0])) - margin;
  const maxY = Math.max(...all.map((p) => p[1])) + margin;
  const w = Math.max(...all.map((p) => p[0])) + margin - minX;
  const h = maxY - (Math.min(...all.map((p) => p[1])) - margin);
  const xy = (p: Point) => `${num((p[0] - minX) * PX_PER_MM)} ${num((maxY - p[1]) * PX_PER_MM)}`;
  const d = [`M ${xy(segments[0]?.[0] ?? all[0]!)}`, ...segments.map((seg) =>
    seg.length === 2 ? `L ${xy(seg[1]!)}` : `C ${xy(seg[1]!)} ${xy(seg[2]!)} ${xy(seg[3]!)}`)].join(" ");
  const name = title ? `<title>${escapeXml(title)}</title>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${num(w)}mm" height="${num(h)}mm" viewBox="0 0 ${num(w * PX_PER_MM)} ${num(h * PX_PER_MM)}">`
    + `${name}<path id="splinelink-curve" d="${d}" fill="none" stroke="#000" stroke-width="${num(0.1 * PX_PER_MM)}"/></svg>\n`;
}

/** CSS px per mm: 96 per inch. */
export const PX_PER_MM = 96 / 25.4;

/** Samples of the curve at most this far apart, mm, for OpenSCAD. */
export const SCAD_STEP_MM = 0.5;
/** At most about this many samples (with one more per piece of the curve). */
export const MAX_SCAD_SAMPLES = 20_000;

/** The curve as OpenSCAD: the measured points, the curve sampled every SCAD_STEP_MM or less, and a
 * module that draws it as a thin 2D line, called once so a paste shows it. */
export function curveScad(points: readonly Point[], corners: readonly number[] = [], title = ""): string {
  const curve: Point[] = points.slice(0, 1).map(([x, y]): Point => [x, y]);
  const segs = points.length < 2 ? [] : pieces({ points: [...points], corners: [...corners] }).flatMap((piece) => splineBeziers(piece));
  // The control polygon is never shorter than the curve, so steps of this length keep the samples short enough.
  const polygons = segs.map((seg) => seg.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - seg[i]![0], p[1] - seg[i]![1]), 0));
  // A curve metres long (never measured, but a curve off the network may say so) is sampled more coarsely.
  const step = Math.max(SCAD_STEP_MM, polygons.reduce((a, b) => a + b, 0) / MAX_SCAD_SAMPLES);
  segs.forEach((seg, i) => {
    const steps = Math.max(1, Math.ceil(polygons[i]! / step));
    for (let k = 1; k <= steps; k++) curve.push(k === steps ? seg[3]! : bezierAt(seg, k / steps));
  });
  const list = (ps: readonly Point[]) => `[${ps.map((p) => `[${num(p[0])}, ${num(p[1])}]`).join(", ")}]`;
  const sharp = corners.length ? `, sharp corners at points ${corners.join(", ")} (counting from 0)` : "";
  const name = title ? ` "${title.replace(/[\r\n]+/g, " ")}"` : "";
  return [
    `// splinelink curve${name}: ${points.length} points in mm${sharp}.`,
    `// splinelink_points: the measured points. splinelink_curve: the smooth curve through them,`,
    `// sampled every ${num(step)} mm or less, as the splinelink page draws it.`,
    `splinelink_points = ${list(points)};`,
    `splinelink_curve = ${list(curve)};`,
    `// The curve as a thin 2D line. Delete the call below, or use the lists in your own model.`,
    `module splinelink_line(points = splinelink_curve, width = 0.4) {`,
    `    for (i = [0 : len(points) - 2])`,
    `        hull() { translate(points[i]) circle(d = width, $fn = 12); translate(points[i + 1]) circle(d = width, $fn = 12); }`,
    `}`,
    `splinelink_line();`,
    ``,
  ].join("\n");
}

function bezierAt([a, b, c, d]: readonly Point[], u: number): Point {
  const v = 1 - u;
  const w0 = v * v * v, w1 = 3 * v * v * u, w2 = 3 * v * u * u, w3 = u * u * u;
  return [w0 * a![0] + w1 * b![0] + w2 * c![0] + w3 * d![0], w0 * a![1] + w1 * b![1] + w2 * c![1] + w3 * d![1]];
}

/** A coordinate to 4 decimals (0.1 µm), trailing zeros dropped, never "-0". */
function num(v: number): string {
  const s = v.toFixed(4).replace(/\.?0+$/, "");
  return s === "-0" ? "0" : s;
}

function escapeXml(s: string): string {
  return s.replace(/[<>&"]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" })[c]!);
}
