// The calibration calculator: a chain's pitch and half width from calipers, and
// the chain-card link they make (docs/chain-link.md). The method is the one in
// docs/snap-chain.md (The owner's print, measured):
//
//   - Over N rims, the outside span (outer edge of the first rim to the outer
//     edge of the last) is N - 1 pitches plus one rim across; the inside span
//     (between the facing edges of the same two rims) is N - 1 pitches less one
//     rim. So pitch = (outside + inside) / (2 (N - 1)), and the rim's diameter,
//     (outside - inside) / 2, comes out as a check on where the jaws were.
//   - Outside span alone: pitch = (outside - rim) / (N - 1), with the design's
//     rim, so each 0.1 mm the printed rim is off moves the pitch 0.1 / (N - 1).
//   - Half width: the chain measured across at several joints, mean halved.
//
// Pure functions, for /print/ (src/print/main.ts) and later the phone page.
// Errors for people are returned, not thrown: the form shows them beside the
// field they name.

import { typedErrorText } from "../phone/card-error";
import { ChainLinkError, fmtMm, linkUrl, PHONE_PAGE, type PresetNumbers } from "../pipeline/chainlink";

/** What the calculator needs of the chain's design: its preset's numbers. */
export interface Design {
  base: string;
  pitch_mm: number;
  half_width_mm: number;
  /** The rim's outside diameter (the preset's fiducial_mm). */
  rim_mm: number;
}

/** What the person typed, as typed. */
export interface CalipersText {
  rims: string;
  outside: string;
  inside: string;
  /** Widths across the chain at several joints, separated by spaces, new lines or ";". */
  widths: string;
}

export type Field = keyof CalipersText;

export interface Calibrated {
  ok: true;
  /** Rounded to 0.01 mm, as a card shows and carries it. */
  pitch_mm: number;
  /** Before rounding. */
  pitch_raw_mm: number;
  method: "spans" | "outside";
  /** The rim's diameter worked out from the two spans (spans only). */
  rim_mm?: number;
  /** Rounded to 0.01 mm; absent when no widths were given (the preset's is used). */
  half_width_mm?: number;
  widths?: { n: number; mean_mm: number; spread_mm: number };
  /** Things worth a second look, in words; none stops the card. */
  notes: string[];
}

export interface Refused {
  ok: false;
  field: Field;
  error: string;
}

/** The rim may be this far from the design's before the jaws are suspected (starting guess:
 * the owner's print came out 0.08 mm under). */
export const RIM_TOLERANCE_MM = 0.5;
/** A pitch further than this from the design's is worth measuring again (starting guess:
 * the owner's print is 0.46% under), though the card takes up to the link's ±2%. */
export const PITCH_NOTE = 0.01;
/** Widths that differ by more than this are worth measuring again. */
export const WIDTH_SPREAD_MM = 0.3;
export const MAX_RIMS = 200;

/** Rounded to 0.01 mm, half up. */
export const hundredths = (x: number): number => Math.floor(x * 100 + 0.5) / 100;

const fmt = (x: number, places = 2): string => x.toFixed(places);

/** A typed number of mm ("12.94", "12,94"), null when blank, NaN when not a number. */
export function readMm(text: string): number | null {
  const t = text.trim().replace(",", ".");
  if (t === "") return null;
  return /^[0-9]+(\.[0-9]*)?$|^\.[0-9]+$/.test(t) ? Number(t) : NaN;
}

/** The widths, one number each; a word that isn't a number of mm is returned as `bad`. */
export function readWidths(text: string): { values: number[]; bad?: string } {
  const values: number[] = [];
  for (const word of text.split(/[\s;]+/).filter((w) => w !== "")) {
    const x = readMm(word);
    if (x === null || !Number.isFinite(x) || x <= 0) return { values, bad: word };
    values.push(x);
  }
  return { values };
}

/** The chain's numbers from what was typed, or the first problem and the field it is in. */
export function calibrate(typed: CalipersText, design: Design): Calibrated | Refused {
  const refuse = (field: Field, error: string): Refused => ({ ok: false, field, error });

  const rimsText = typed.rims.trim();
  const rims = /^[0-9]+$/.test(rimsText) ? Number(rimsText) : NaN;
  if (!(Number.isInteger(rims) && rims >= 2 && rims <= MAX_RIMS)) {
    return refuse("rims", "Count the rims between the jaws. Enter a whole number, 2 or more. A span of 10 rims works well.");
  }
  const outside = readMm(typed.outside);
  if (outside === null) return refuse("outside", "Enter the outside span in millimeters, measured from the outer edge of the first rim to the outer edge of the last rim.");
  if (!Number.isFinite(outside) || outside <= 0) return refuse("outside", `The outside span (${typed.outside.trim()}) isn't a number of millimeters, such as 125.16.`);
  const inside = readMm(typed.inside);
  if (inside !== null && (!Number.isFinite(inside) || inside <= 0)) {
    return refuse("inside", `The inside span (${typed.inside.trim()}) isn't a number of millimeters, such as 107.74.`);
  }
  if (inside !== null && inside >= outside) {
    return refuse("inside", "The inside span must be shorter than the outside span, because it runs between the facing edges of the same two rims.");
  }

  const gaps = rims - 1;
  const notes: string[] = [];
  let pitchRaw: number, rim: number | undefined;
  if (inside !== null) {
    pitchRaw = (outside + inside) / (2 * gaps);
    rim = (outside - inside) / 2;
    if (Math.abs(rim - design.rim_mm) > RIM_TOLERANCE_MM) {
      notes.push(`The rims measure ${fmt(rim)} mm across, but the design's rims are ${fmt(design.rim_mm)} mm. Make sure the large jaws were on `
        + "the outer edges of the two rims, and the small jaws on their facing edges.");
    }
  } else {
    pitchRaw = (outside - design.rim_mm) / gaps;
    notes.push(`Without the inside span, splinelink assumes that the rims are ${fmt(design.rim_mm)} mm across, as designed. Each 0.1 mm of error `
      + `in a printed rim changes the pitch by ${fmt(0.1 / gaps, 3)} mm. Measure the inside span too to remove this error.`);
  }
  const fromInches = (inside !== null ? (outside + inside) * 25.4 / 2 : outside * 25.4 - design.rim_mm) / gaps;
  if (Math.abs(fromInches - design.pitch_mm) <= 0.02 * design.pitch_mm) {
    return refuse("outside", `${inside === null ? "This reading looks" : "These readings look"} like inches. Set the calipers to millimeters and measure again.`);
  }
  if (!(pitchRaw > 0)) return refuse("outside", `The outside span is too short for ${rims} rims.`);

  const off = (pitchRaw - design.pitch_mm) / design.pitch_mm;
  if (Math.abs(off) > 0.02) {
    // Most likely the rims were miscounted: say what a count one either side gives.
    const counts = [rims - 1, rims + 1].filter((n) => n >= 2).filter((n) => {
      const p = inside !== null ? (outside + inside) / (2 * (n - 1)) : (outside - design.rim_mm) / (n - 1);
      return Math.abs(p - design.pitch_mm) <= 0.02 * design.pitch_mm;
    });
    const one = inside === null;
    const hint = counts.length > 0 ? `Count the rims again, because ${counts[0]} rims would fit ${one ? "this reading" : "these readings"}.`
      : one ? "Check the reading and the number of rims." : "Check both readings and the number of rims.";
    return refuse(counts.length > 0 ? "rims" : "outside", `${one ? "This reading gives" : "These readings give"} a pitch of ${fmtMm(pitchRaw)} mm, `
      + `which is more than 2% off the design pitch of ${fmtMm(design.pitch_mm)} mm. ${hint}`);
  }
  if (Math.abs(off) > PITCH_NOTE) {
    notes.push(`The pitch is ${fmt(Math.abs(off) * 100, 1)}% ${off < 0 ? "under" : "over"} the design pitch of ${fmtMm(design.pitch_mm)} mm, `
      + "which is more than usual for a good print. Measure the chain again to make sure.");
  }

  const result: Calibrated = { ok: true, pitch_mm: hundredths(pitchRaw), pitch_raw_mm: pitchRaw, method: inside !== null ? "spans" : "outside", notes };
  if (rim !== undefined) result.rim_mm = rim;

  const widths = readWidths(typed.widths);
  if (widths.bad !== undefined) return refuse("widths", `"${widths.bad}" isn't a number of millimeters. Enter each width, such as 8.89, on its own line.`);
  if (widths.values.length > 0) {
    const n = widths.values.length;
    const mean = widths.values.reduce((a, b) => a + b, 0) / n;
    const spread = Math.max(...widths.values) - Math.min(...widths.values);
    const half = mean / 2;
    if (Math.abs(half - design.half_width_mm) > 0.1 * design.half_width_mm) {
      return refuse("widths", `The widths average ${fmt(mean)} mm, which gives a half width of ${fmt(half)} mm. That is more than 10% off the design's `
        + `${fmt(design.half_width_mm)} mm. Measure across the chain at its widest point with the large jaws.`);
    }
    if (n > 1 && spread > WIDTH_SPREAD_MM) {
      notes.push(`The widths differ by ${fmt(spread)} mm. Measure each joint again at its widest point, or leave the widths out.`);
    }
    result.half_width_mm = hundredths(half);
    result.widths = { n, mean_mm: mean, spread_mm: spread };
  }
  return result;
}

/** The chain-card link for a result (the address a card's QR code carries), or why there is none.
 * `colours`, when not the design's own (light rims read in gray), go in it too, so the card sets them. */
export function cardLink(c: Calibrated, design: Design, presets: PresetNumbers, page = PHONE_PAGE,
  colours: { shade: "light" | "dark"; channel: "luma" | "r" | "g" | "b" } = { shade: "light", channel: "luma" }): { url: string } | { error: string } {
  try {
    return {
      url: linkUrl({
        base: design.base, pitch_mm: c.pitch_mm, ...(c.half_width_mm !== undefined ? { half_width_mm: c.half_width_mm } : {}),
        ...(colours.shade !== "light" || colours.channel !== "luma" ? { fiducial_shade: colours.shade, gray_channel: colours.channel } : {}),
      }, presets, page),
    };
  } catch (e) {
    if (e instanceof ChainLinkError) return { error: typedErrorText(e, design.base, presets) };
    throw e;
  }
}
