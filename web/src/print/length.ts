// How many pins to print, and how long a chain they make (/print/'s picker, main.ts). Pure.
//
// A chain of N pins is N parts: a start link, N - 2 links and an end pin, with a rim on each. Laid
// straight it is N - 1 pitches from the first pin to the last, which is all the curve it measures,
// and a rim more from end to end, which is the length a person sees.

import type { Design } from "./calibrate";

/** The fewest pins that measure without the phone's focal length (pipeline/rectify.ts minLinks), and the most
 * tried: 100 pins in one 12 MP photo, all found, the worst 0.06 mm off (simulated; docs/web-build.md, Log, 2026-12-22). */
export const PINS = { min: 7, max: 100 };

/** The typed pin count, or null when it isn't a whole number in range. */
export function readPins(text: string): number | null {
  const n = /^\s*[0-9]+\s*$/.test(text) ? Number(text) : NaN;
  return n >= PINS.min && n <= PINS.max ? n : null;
}

/** The nearest count in range to what was typed; null when it isn't a number. */
export function nearestPins(text: string): number | null {
  const n = text.trim() === "" ? NaN : Math.round(Number(text));
  return Number.isFinite(n) ? Math.max(PINS.min, Math.min(PINS.max, n)) : null;
}

/** The chain laid straight, in mm: end to end, and the curve it measures (first pin to last). */
export function chainLength(pins: number, d: Pick<Design, "pitch_mm" | "rim_mm">): { overall: number; measures: number } {
  const measures = (pins - 1) * d.pitch_mm;
  return { overall: measures + d.rim_mm, measures };
}

/** How many of each part. */
export const partCounts = (pins: number): { start: number; link: number; end: number } => ({ start: 1, link: pins - 2, end: 1 });

/** "16.5 cm" */
export const cm = (mm: number): string => `${(mm / 10).toFixed(1)} cm`;
