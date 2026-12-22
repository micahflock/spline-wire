// A chain's colours, as detection reads them: the fiducials lighter or darker than the links
// (ChainSpec fiducial_shade, "Rims") and the part of the photo's colour it reads (gray_channel,
// "Channel"). Three ways to set them without knowing what a channel is (docs/web-build.md Log, 2026-12-11):
//
//   - NAMED: the combinations a person picks by name, on the phone, the desktop and a photo's
//     expanded view; any other is "Other", which shows the two raw settings;
//   - coloursFor: from the filament colours a person printed with (the print page's card), by
//     which reading tells the rims from the links best, on nominal colours (a guess: a photo
//     checks it);
//   - findColours: from a photo, by measuring it with each reading in turn and keeping the first
//     that finds the whole chain (a photo that found no chain, or one picked to set a chain up).
//
// Pure, apart from the measure callback findColours is given.

import type { MeasurementDocument } from "../core/types";
import type { GrayChannel, Shade } from "./settings";

export interface Colours {
  shade: Shade;
  channel: GrayChannel;
}

export interface Named extends Colours {
  key: string;
  label: string;
}

/** The combinations offered by name. Orange on white through blue is the case measured in
 * experiments/colour_channel (the only reading that found the chain on all six tables). */
export const NAMED: readonly Named[] = [
  { key: "light", label: "Light rims on dark links", shade: "light", channel: "luma" },
  { key: "dark", label: "Dark rims on light links", shade: "dark", channel: "luma" },
  { key: "orange", label: "Orange rims on white links", shade: "dark", channel: "b" },
];

/** The menu's value for anything else: it shows Rims and Channel themselves. */
export const OTHER = "other";
export const OTHER_LABEL = "Other (set the reading)";

/** The named combination these colours are, or OTHER. */
export function namedKey(c: Colours): string {
  return NAMED.find((n) => n.shade === c.shade && n.channel === c.channel)?.key ?? OTHER;
}

export function named(key: string): Named | null {
  return NAMED.find((n) => n.key === key) ?? null;
}

/** How colours are called in a toast or a card: the name, else the two settings in words. */
export function coloursText(c: Colours): string {
  const n = NAMED.find((x) => x.shade === c.shade && x.channel === c.channel);
  if (n) return n.label.toLowerCase();
  const shade = c.shade === "dark" ? "dark rims on light links" : "light rims on dark links";
  return c.channel === "luma" ? shade : `${shade}, read through ${({ r: "red", g: "green", b: "blue" } as const)[c.channel]}`;
}

// ---- from filament colours ----

/** Filament colours, as a print of them looks in a photo under indoor light (nominal sRGB). */
export const FILAMENTS: Readonly<Record<string, { label: string; rgb: readonly [number, number, number] }>> = {
  white: { label: "White", rgb: [240, 240, 240] },
  natural: { label: "Off-white or natural", rgb: [235, 230, 214] },   // experiments/colour_channel's links
  black: { label: "Black", rgb: [35, 35, 35] },
  gray: { label: "Gray", rgb: [128, 128, 128] },
  red: { label: "Red", rgb: [200, 30, 35] },
  orange: { label: "Orange", rgb: [240, 122, 35] },                 // experiments/colour_channel's rims
  yellow: { label: "Yellow", rgb: [245, 215, 40] },
  green: { label: "Green", rgb: [40, 150, 70] },
  blue: { label: "Blue", rgb: [30, 80, 190] },
};

/** Below this many gray levels between rim and link in the best reading, the colours are too close to trust. */
export const MIN_CONTRAST = 60;
/** Gray is kept unless another reading is clearly better: it is the least noisy (blue the most, experiments/colour_channel). */
export const PREFER_GRAY = 0.75;

const reading = (rgb: readonly [number, number, number], ch: GrayChannel): number =>
  ch === "luma" ? 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] : rgb[{ r: 0, g: 1, b: 2 }[ch]]!;

/** The colours for rims of one filament on links of another; `contrast` is the gray levels between
 * them in that reading, and `weak` says they are too close to rely on. */
export function coloursFor(rim: string, link: string): Colours & { contrast: number; weak: boolean } {
  const a = FILAMENTS[rim]?.rgb, b = FILAMENTS[link]?.rgb;
  if (!a || !b) throw new Error(`unknown filament colour: ${FILAMENTS[rim] ? link : rim}`);
  const diff = (ch: GrayChannel) => reading(a, ch) - reading(b, ch);
  let best: GrayChannel = "luma";
  for (const ch of ["r", "g", "b"] as const) if (Math.abs(diff(ch)) > Math.abs(diff(best))) best = ch;
  const channel = Math.abs(diff("luma")) >= PREFER_GRAY * Math.abs(diff(best)) ? "luma" : best;
  const d = diff(channel);
  return { shade: d >= 0 ? "light" : "dark", channel, contrast: Math.round(Math.abs(d)), weak: Math.abs(d) < MIN_CONTRAST };
}

// ---- from a photo ----

/** Every reading, gray first (the least noisy), each channel's two shades together (the photo is
 * decoded once a channel). */
export const TRIALS: readonly Colours[] = (["luma", "b", "g", "r"] as const).flatMap((channel) =>
  (["light", "dark"] as const).map((shade) => ({ shade, channel })));

export interface Found {
  colours: Colours;
  doc: MeasurementDocument;
}

/** Whether a measurement found the whole chain of `nPins` pins: every one, none missing between
 * them. A gap-free run of 6 (half the chain, or clutter read as rims) is not the whole chain. */
export function whole(doc: MeasurementDocument, nPins: number): boolean {
  return doc.ok && !!doc.result && doc.result.missing_pins === 0 && doc.result.pins >= nPins;
}

/** Measure with each reading but `current` in turn and return the first that finds the whole chain
 * of `nPins` pins, else the one that found most pins, else null. `measure` measures the photo with
 * those colours. */
export async function findColours(measure: (c: Colours) => Promise<MeasurementDocument>, current: Colours,
  nPins: number, progress?: (done: number, of: number) => void): Promise<Found | null> {
  const trials = TRIALS.filter((t) => t.shade !== current.shade || t.channel !== current.channel);
  let best: Found | null = null;
  for (const [i, colours] of trials.entries()) {
    progress?.(i, trials.length);
    const doc = await measure(colours);
    if (whole(doc, nPins)) return { colours, doc };
    if (doc.ok && doc.result && (!best || doc.result.pins > best.doc.result!.pins)) best = { colours, doc };
  }
  return best;
}
