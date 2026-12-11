// splinewire/dxf.py: the curve as a DXF, byte for byte as Python writes it
// (dxf.test.ts, session.test.ts): one cubic spline through the curve points on
// layer CURVE, the points on CURVE_POINTS, in mm. DXF R2000: everything but the
// entities is ezdxf's R2000 document, made once with fixed metadata
// (dxf-template.ts, web/scripts/dxf_template.py), which Fusion's Insert DXF takes;
// our own minimal file before it was refused (the Fusion run, 2026-12-03). Nothing
// depends on the time (decision D19). The spline passes through every point:
// global cubic interpolation, chord-length knots, zero second derivative at both
// ends, as CAD programs build one from fit points.

import { PipelineError } from "./errors";
import { fixed, type Vec2 } from "./numeric";
import { FIRST_HANDLE, HEAD_1, HEAD_2, MODEL_RECORD, TAIL } from "./dxf-template";

type Tag = [number, string];

/** The DXF file's text for a curve through the points (mm). `corners`
 * (indices of points, desktop/corners.ts) break it into one spline per piece,
 * neighbours sharing the corner point; without them it is Python's file. */
export function dxfText(points: readonly Vec2[], corners: readonly number[] = []): string {
  const pieces: Vec2[][] = [];
  let start = 0;
  for (const c of [...corners, points.length - 1]) {
    pieces.push(points.slice(start, c + 1));
    start = c;
  }
  const splines = points.length >= 2 ? pieces.filter((p) => distinctPoints(p).length >= 2) : [];
  const tags: Tag[] = [];
  const add = (code: number, value: string) => tags.push([code, value]);
  const many = (list: Tag[]) => list.forEach(([c, v]) => add(c, v));

  let handle = FIRST_HANDLE;
  for (const piece of splines) {
    const { knots, control } = cadSpline(piece);
    many([[0, "SPLINE"], [5, hex(handle)], [330, MODEL_RECORD], [100, "AcDbEntity"], [8, "CURVE"], [100, "AcDbSpline"],
      [210, "0.0"], [220, "0.0"], [230, "1.0"], [70, "8"], [71, "3"], [72, String(knots.length)],
      [73, String(control.length)], [74, "0"]]);
    for (const k of knots) add(40, num(k, 9));
    for (const [x, y] of control) many([[10, num(x, 6)], [20, num(y, 6)], [30, "0.0"]]);
    handle++;
  }
  for (const [x, y] of points) {
    many([[0, "POINT"], [5, hex(handle)], [330, MODEL_RECORD], [100, "AcDbEntity"], [8, "CURVE_POINTS"],
      [100, "AcDbPoint"], [10, num(x, 6)], [20, num(y, 6)], [30, "0.0"]]);
    handle++;
  }
  const entities = tags.map(([c, v]) => `${String(c).padStart(3, " ")}\n${v}\n`).join("");
  return `${HEAD_1}${hex(handle)}${HEAD_2}${entities}${TAIL}`;
}

function hex(h: number): string {
  return h.toString(16).toUpperCase();
}

/** f"{x:.{digits}f}", with no "-0.000000". */
function num(x: number, digits: number): string {
  const s = fixed(x, digits);
  return s.startsWith("-") && /^-[0.]*$/.test(s) ? s.slice(1) : s;
}

export const SAME_POINT_MM = 1e-9;

/** The points without any that repeats the one before it (within 1 pm;
 * dxf.distinct_points): a repeated point gives two equal parameters, and the
 * spline's system no solution (NaN in the file). */
export function distinctPoints(points: readonly Vec2[]): Vec2[] {
  return points.filter((q, i) => i === 0 || Math.hypot(q[0] - points[i - 1]![0], q[1] - points[i - 1]![1]) > SAME_POINT_MM);
}

/** Knots and control points of the cubic B-spline through the points
 * (dxf.cad_spline), a repeated point left out; fewer than two distinct points
 * have no spline. */
export function cadSpline(all: readonly Vec2[]): { knots: number[]; control: Vec2[] } {
  const points = distinctPoints(all);
  if (points.length < 2) throw new PipelineError("a spline needs at least 2 distinct points");
  const n = points.length - 1;
  const p = 3;
  // Chord-length parameters.
  const d = points.slice(1).map((q, i) => Math.hypot(q[0] - points[i]![0], q[1] - points[i]![1]));
  const total = d.reduce((a, b) => a + b, 0);
  const t = [0];
  let s = 0;
  for (const v of d.slice(0, -1)) {
    s += v;
    t.push(s / total);
  }
  t.push(1);
  // Natural knots, constrained: the interior parameters.
  const knots = [0, 0, 0, 0, ...t.slice(1, n), 1, 1, 1, 1];
  const count = n + 3;
  const rows = t.map((u) => basisVector(knots, count, u));
  // Second derivative zero at both ends (Piegl & Tiller 3.9, 3.10).
  const up1 = knots[p + 1]!, up2 = knots[p + 2]!;
  const f1 = (p * (p - 1)) / up1;
  const c1 = [f1 / up1, (-f1 * (up1 + up2)) / (up1 * up2), f1 / up2, ...new Array<number>(n).fill(0)];
  const m = knots.length - 1;
  const ump1 = knots[m - p - 1]!, ump2 = knots[m - p - 2]!;
  const f2 = (p * (p - 1)) / (1.0 - ump1);
  const c2 = [...new Array<number>(n).fill(0), f2 / (1.0 - ump2), (-f2 * (2.0 - ump1 - ump2)) / (1.0 - ump1) / (1.0 - ump2), f2 / (1.0 - ump1)];
  rows.splice(1, 0, c1);
  rows.splice(rows.length - 1, 0, c2);
  const rhs: Vec2[] = points.map((q) => [q[0], q[1]]);
  rhs.splice(1, 0, [0, 0]);
  rhs.splice(rhs.length - 1, 0, [0, 0]);
  return { knots, control: solve(rows, rhs) };
}

/** The values of the count basis functions at u (Cox–de Boor, Piegl & Tiller A2.2). */
function basisVector(knots: readonly number[], count: number, u: number): number[] {
  const p = 3;
  // The span: knots[span] <= u < knots[span + 1], the last one for u = 1.
  let span = count - 1;
  if (u < knots[count]!) {
    let lo = p, hi = count;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (u < knots[mid]!) hi = mid;
      else lo = mid;
    }
    span = lo;
  }
  const N = [1, 0, 0, 0];
  const left = [0, 0, 0, 0], right = [0, 0, 0, 0];
  for (let j = 1; j <= p; j++) {
    left[j] = u - knots[span + 1 - j]!;
    right[j] = knots[span + j]! - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const temp = N[r]! / (right[r + 1]! + left[j - r]!);
      N[r] = saved + right[r + 1]! * temp;
      saved = left[j - r]! * temp;
    }
    N[j] = saved;
  }
  const row = new Array<number>(count).fill(0);
  for (let k = 0; k <= p; k++) row[span - p + k] = N[k]!;
  return row;
}

/** Solve A X = B for two right-hand columns (Gaussian elimination, partial pivoting). */
function solve(A: number[][], B: Vec2[]): Vec2[] {
  const n = A.length;
  const a = A.map((r) => r.slice());
  const b = B.map((r) => [r[0], r[1]]);
  for (let k = 0; k < n; k++) {
    let piv = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(a[i]![k]!) > Math.abs(a[piv]![k]!)) piv = i;
    [a[k], a[piv]] = [a[piv]!, a[k]!];
    [b[k], b[piv]] = [b[piv]!, b[k]!];
    for (let i = k + 1; i < n; i++) {
      const f = a[i]![k]! / a[k]![k]!;
      if (f === 0) continue;
      for (let j = k; j < n; j++) a[i]![j] = a[i]![j]! - f * a[k]![j]!;
      b[i]![0] = b[i]![0]! - f * b[k]![0]!;
      b[i]![1] = b[i]![1]! - f * b[k]![1]!;
    }
  }
  const x: Vec2[] = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sx = b[i]![0]!, sy = b[i]![1]!;
    for (let j = i + 1; j < n; j++) {
      sx -= a[i]![j]! * x[j]![0];
      sy -= a[i]![j]! * x[j]![1];
    }
    x[i] = [sx / a[i]![i]!, sy / a[i]![i]!];
  }
  return x;
}
