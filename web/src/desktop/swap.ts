// Swap side on the desktop page: the curve on the other side of the chain,
// worked out here from what the curve carries (its pins in mm, the chain's
// half width), with the pipeline's own contact geometry (pipeline/contact.ts),
// as the phone does when Swap side is tapped there. No photo is needed, so it
// works for curves from a phone that is off or has deleted the photo.
//
// The curve does not say two things the contact points depend on: whether the
// chain touches with round sleeves at its pins (the snap-fit chain) or with
// its link edges, and where pins went undetected (the curve bridges those
// gaps without a midpoint). Both are found by rebuilding the side the curve
// has: a gap is a step of more than 1.5 links between pins (order.py's rule,
// there in pixels), and the contact is the one whose points match the curve's.
// A curve whose points this does not reproduce (to SAME_MM: the pins are sent
// rounded to 0.1 µm) is not swapped here at all.
//
// Only the points and the side change: the pins, the warnings and the
// diagnostics are the measurement's, whichever side the object is on.

import { contactPoints } from "../pipeline/contact";
import { median } from "../pipeline/numeric";
import { csvText, fusionCsvText, svgOf } from "../pipeline/output";
import { dxfText } from "../pipeline/dxf";
import type { Curve, Point } from "../relay/messages";
import type { FileKind } from "../relay/files";

/** How close the rebuilt points must come to the curve's own, in mm. */
export const SAME_MM = 0.002;

/** Where the chain bridges an undetected pin: k for each step pins[k] → pins[k+1] longer than 1.5 links,
 * a link being order.py's local one: the median of the steps up to 3 either side, but no more than
 * 1.3 times the median nearest-neighbour spacing of the pins. Like order.py it compares with the
 * spacing found, not the chain's pitch (a curve measured with the wrong pitch has its steps at the
 * photo's spacing), and like it finds gaps however many there are (a median over the whole curve
 * is a gap's length once half its steps are gaps). */
export function gapsOf(pins: readonly Point[]): number[] {
  const steps = pins.slice(1).map((q, k) => Math.hypot(q[0] - pins[k]![0], q[1] - pins[k]![1]));
  const nearest = pins.map((p, i) => Math.min(...pins.map((q, j) => (i === j ? Infinity : Math.hypot(q[0] - p[0], q[1] - p[1])))));
  const nn = median(nearest);
  return steps.flatMap((s, k) => {
    const local = Math.min(median(steps.slice(Math.max(0, k - 3), k + 4)), nn * 1.3);
    return s > 1.5 * local ? [k] : [];
  });
}

/** How a curve's points were made from its pins; null when no way reproduces them. */
export interface Contact { sign: number; round: boolean; gaps: number[] }

export function contactOf(c: Pick<Curve, "pins_mm" | "points_mm" | "chain">): Contact | null {
  if (c.pins_mm.length < 2) return null;
  const gaps = gapsOf(c.pins_mm);
  for (const round of [true, false]) {
    for (const sign of [1, -1]) {
      const pts = contactPoints(c.pins_mm, c.chain.half_width_mm, sign, round, gaps);
      if (pts.length === c.points_mm.length
        && pts.every((p, i) => Math.hypot(p[0] - c.points_mm[i]![0], p[1] - c.points_mm[i]![1]) <= SAME_MM)) {
        return { sign, round, gaps };
      }
    }
  }
  return null;
}

/** The curve with the object on the other side of the chain; null when it cannot be worked out here. */
export function swapped(c: Curve): Curve | null {
  const how = contactOf(c);
  if (!how) return null;
  const points = contactPoints(c.pins_mm, c.chain.half_width_mm, -how.sign, how.round, how.gaps)
    .map(([x, y]): Point => [x, y]);
  return { ...c, points_mm: points, object_side: c.object_side === "inside" ? "outside" : "inside" };
}

/** The files of a swapped curve, made here as the phone makes them, from its points and pins. The JSON
 * file is the phone's whole measurement document, which this page cannot remake: it is left out. */
export function swappedFiles(c: Pick<Curve, "points_mm" | "pins_mm">): Partial<Record<FileKind, string>> {
  return {
    csv: csvText(c.points_mm),
    svg: svgOf(c.points_mm, c.pins_mm),
    dxf: dxfText(c.points_mm),
    fusion_csv: fusionCsvText(c.points_mm),
  };
}
