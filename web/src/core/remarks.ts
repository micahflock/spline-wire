// What a measurement reports, by code: its remarks (warnings and notes) and the problem behind an error for a
// person. The TypeScript side of splinelink/remarks.py; both are checked against remarks-vectors.json. Each page
// words a code its own way (phone/wording.ts, desktop/wording.ts); no page reads a sentence.

import { fixed } from "../pipeline/numeric";

/** Each remark's code and what it carries. Whether it is a warning or a note is said by the list it is in. */
export const REMARKS = {
  look_alikes: { count: "number" },
  pins_left_out: { count: "number" },
  pins_by_hand: { count: "number" },
  pins_missing: { count: "number" },
  chain_goes_on: { more: "number", expected: "number" },
  pin_count: { found: "number", expected: "number", missing: "number" },
  focal_estimated: {},
  link_lengths: { off_mm: "number" },
  tilt_uncertain: { off_mm: "number" },
  busy_background: { spots: "number" },
  truth_pins: { name: "string", expected: "number", found: "number" },
  truth_shape: { name: "string", off_mm: "number" },
} as const;

/** Each problem's code and what it carries. */
export const PROBLEMS = {
  few_rims: { found: "number" },
  few_links: { pins: "number" },
  unreadable_photo: {},
  no_plane: {},
} as const;

type Coded<T> = { [C in keyof T]: { code: C } & { -readonly [P in keyof T[C]]: T[C][P] extends "number" ? number : string } }[keyof T];
export type Remark = Coded<typeof REMARKS>;
/** Why a photo could not be measured, where the pages have words of their own for it. */
export type Problem = Coded<typeof PROBLEMS>;

/** Remarks off the network or out of the store, checked; null if one isn't of this build's. */
export function parseRemarks(v: unknown, limits: { remarks: number; textChars: number }): Remark[] | null {
  if (!Array.isArray(v) || v.length > limits.remarks) return null;
  const out: Remark[] = [];
  for (const r of v as unknown[]) {
    const code: unknown = (r as { code?: unknown } | null)?.code;
    if (typeof code !== "string" || !Object.hasOwn(REMARKS, code)) return null;
    const remark: Record<string, unknown> = { code };
    for (const [name, type] of Object.entries(REMARKS[code as Remark["code"]])) {
      const value = (r as Record<string, unknown>)[name];
      if (type === "number" ? !Number.isFinite(value) : typeof value !== "string" || value.length > limits.textChars) return null;
      remark[name] = value;
    }
    out.push(remark as Remark);
  }
  return out;
}

/** The sentence Python writes for a remark: what the JSON file holds. */
export function sentence(r: Remark): string {
  switch (r.code) {
    case "look_alikes":
      return `ignored ${r.count} look-alike detection(s) not on the chain`;
    case "pins_left_out":
      return `${r.count} pin(s) you added were left out: each must be about one pitch from the pins next to it, in line with the chain`;
    case "pins_by_hand":
      return `${r.count} pin(s) you added have no fiducial to snap to: placed by your click, then fitted to the link lengths around them`;
    case "pins_missing":
      return `${r.count} pin(s) not detected; the curve bridges those gaps`;
    case "chain_goes_on":
      return `the chain seems to go on past its end (${r.more} more pin(s) about one pitch on); is the pin count (${r.expected}) right?`;
    case "pin_count":
      return `found ${r.found} pins on the chain, which is set to have ${r.expected}`
        + (r.missing ? ` (${r.missing} more missed in between)` : "")
        + "; is the whole chain in the photo, free of glare (a lamp's reflection on the links), and is the pin count right?";
    case "focal_estimated":
      return "no focal length (none in the photo's EXIF, and none set); estimating it from the chain, which is unreliable for nearly "
        + "straight chains";
    case "link_lengths":
      return `link lengths deviate from the pitch by up to ${fixed(r.off_mm, 2)} mm; check the detections in the preview image`;
    case "tilt_uncertain":
      return `the camera's tilt is uncertain: the links and the shapes of the fiducials disagree, by about ${fixed(r.off_mm, 1)} mm on the `
        + "curve; take the photo again with the camera about 15 degrees from straight down";
    case "busy_background":
      return `the background has ${r.spots} dot-like spots (fabric, terrazzo, print?) that can pass for pins: lay the chain on a plain surface`;
    case "truth_pins":
      return `not compared to ${r.name}: it has ${r.expected} pins and this chain ${r.found}`;
    case "truth_shape":
      return `not compared to ${r.name}: a different shape (pins up to ${fixed(r.off_mm, 1)} mm apart), so not the test part`;
  }
}
