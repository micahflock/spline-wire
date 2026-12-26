// Plain words for what the measurement reports, where the photo can be fixed
// by hand: on the phone by touch, and on the desktop page with the mouse (a
// photo dropped there, D9), hence `input`. The wording follows the retired
// Windows app's. Warnings are shown in orange, notes in grey; a person's error
// (a Python ValueError) is shown as is, under a plain heading. The words are picked by code (core/remarks.ts), never from
// a sentence, and a code without words here does not compile.

import type { Failure } from "../core/protocol";
import type { Problem, Remark } from "../core/remarks";
import type { FocalSource, MeasurementResult } from "../core/types";

export interface Reading {
  title: string;
  text: string;
}

/** Where a person can write to for help (/support/). */
export const CONTACT = "support@splinelink.com";

export const plural = (n: number, one: string, many = one + "s") => `${n} ${n === 1 ? one : many}`;

/** How the photo is edited: a tap on the phone, a click on the desktop page. */
export type Input = "touch" | "mouse";
const tap = (input: Input) => (input === "mouse" ? "click" : "tap");
const Tap = (input: Input) => (input === "mouse" ? "Click" : "Tap");

/** A warning or a note in the page's words. */
export function readRemark(r: Remark, input: Input = "touch"): Reading {
  switch (r.code) {
    case "look_alikes":
      return { title: `${plural(r.count, "round mark")} ignored`,
        text: `${r.count === 1 ? "This mark doesn't" : "These marks don't"} look like part of the chain. ${r.count === 1 ? "If the mark" : "If one of them"} is a pin, ${tap(input)} the mark to add it.` };
    case "pins_left_out":
      return { title: `${plural(r.count, "pin")} you added ${r.count === 1 ? "doesn't" : "don't"} fit the chain`,
        text: `Each pin must be about one link away from the next pin and in line with the chain. ${Tap(input)} the pin to delete it.` };
    case "pins_by_hand":
      return { title: `${plural(r.count, "pin")} placed where you ${input === "mouse" ? "clicked" : "tapped"}`,
        text: `There was no rim at that spot, so splinelink fitted the pin to the links around it. If you can see the rim, zoom in and ${tap(input)} the middle of the rim.` };
    case "pins_missing":
      return { title: `${plural(r.count, "pin")} ${r.count === 1 ? "wasn't" : "weren't"} found, so the curve is estimated across the gap`,
        text: `To add a pin, ${tap(input)} the missing rim on the photo.` };
    case "chain_goes_on":
      return { title: "Your chain may have more pins than the pin count",
        text: `splinelink found ${plural(r.more, "more rim")} past the last pin. Check the pin count.` };
    case "pin_count":
      return { title: `Found ${plural(r.found, "pin")}, but expected ${r.expected}`,
        text: "Make sure the whole chain is in the photo and the links have no glare. If your chain has a different number of pins, change the pin count below." };
    case "focal_estimated":
      return { title: "Focal length estimated",
        text: "The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is nearly straight. "
          + (input === "mouse" ? "For a better result, enter the camera's focal length." : "For a better result, set your phone's lens in Settings.") };
    case "link_lengths":
      return { title: `One link measures ${r.off_mm.toFixed(2)} mm off its expected length`,
        text: "A pin on the wrong rim or a badly printed rim can cause this. Check the pins on the photo." };
    case "tilt_uncertain":
      return { title: "The camera's tilt is uncertain",
        text: `The curve could be about ${r.off_mm.toFixed(1)} mm off. Take the photo again with the camera about 15 degrees from straight down.` };
    case "busy_background":
      return { title: "The background has many round marks",
        text: `splinelink found ${r.spots} round marks in the photo, and some of them can be mistaken for rims. Lay the chain on a plain surface, then take the photo again.` };
    case "truth_pins":
      return { title: `Not compared with ${r.name}`, text: `The file has ${plural(r.expected, "pin")}, but ${r.found} were found on this chain.` };
    case "truth_shape":
      return { title: `Not compared with ${r.name}`, text: `The pins are up to ${r.off_mm.toFixed(1)} mm from the ones in the file, so this isn't the test part.` };
  }
}

/** A heading for a person's error; the message itself is shown as is beneath it. No problem: one the pages have no
 * words of their own for. */
export function errorTitle(problem: Problem | null | undefined): string {
  switch (problem?.code) {
    case "few_rims": return problem.found < 3 ? "No chain found in this photo." : `Only ${problem.found} rims found.`;
    case "few_links": return `Only ${problem.pins} pins in a row.`;
    case "unreadable_photo": return "Couldn't read this photo.";
    case "no_plane": return "Couldn't work out the camera angle.";
    case undefined: return "Couldn't measure this photo.";
  }
}

/** What to do about it. */
export function errorAdvice(problem: Problem | null | undefined, fixable: boolean, input: Input = "touch"): string {
  const byHand = fixable ? ` You can also ${tap(input)} each pin on this photo.` : "";
  switch (problem?.code) {
    case "unreadable_photo":
      return input === "mouse" ? "Use the photo as the phone saved it, which is a JPEG or HEIC file."
        : "Take the photo again with the camera, or choose a JPEG from the photo library.";
    case "few_rims":
      return "Take the photo again with the whole chain in view, in focus and without glare. Make sure the rims face up." + byHand
        + ` If the rims are darker than the links, choose Dark rims on light links under Colors${input === "mouse" ? "" : " in the expanded photo, and in Settings for new photos"}.`;
    case "few_links":
      return "Some rims can't be read, usually because of glare. Shade the chain with your hand, then take the photo again." + byHand;
    case "no_plane":
      return `Check the pins on the photo and the ${input === "mouse" ? "focal length" : "lens in Settings"}.`;
    case undefined:
      return fixable ? "Check the pins on the photo." : "";
  }
}

/** A failure with no document: a person's error as is, a bug with its type. */
export function failureText(f: Failure): { title: string; text: string; bug: boolean } {
  if (f.kind === "person") return { title: errorTitle(f.problem), text: f.message, bug: false };
  return {
    title: "Something went wrong in splinelink.",
    text: `${f.type ?? "Error"}: ${f.message}`,
    bug: true,
  };
}

export const FOCAL_SOURCE: Record<FocalSource, string> = {
  exif: "from the photo",
  override: "the focal override (Settings, debug)",
  default: "the focal length in Settings",
  estimated: "estimated from the chain",
};

/** Where a photo's focal length came from when the page supplied it (library.ts,
 * PhotoRecord.focal): the core only sees an override. */
export function photoFocalText(f: { why: "lens" | "frame"; lens: string | null }): string {
  if (f.why === "lens") return `remembered for ${f.lens ?? "this lens"} (the photo had no 35 mm focal length)`;
  return f.lens ? `this camera's last photo (a video frame has no camera data)` : "the focal length in Settings (a video frame has no camera data)";
}

/** The numbers under the photo, as [label, value, detail, warn]. `focalDetail`
 * replaces the focal length's source when the page supplied it. */
export function numbers(r: MeasurementResult, expectedPins: number, focalDetail?: string): [string, string, string, boolean][] {
  const found = r.pins;
  return [
    ["Pins", `${found} of ${expectedPins}`, r.missing_pins ? `${r.missing_pins} missing, estimated` : "found on the chain",
      found + r.missing_pins !== expectedPins || r.missing_pins > 0],
    ["Tilt", `${r.tilt_deg.toFixed(1)}°`, "camera to table", false],
    ["Focal length", `${r.focal_35mm.toFixed(1)} mm`, focalDetail ?? FOCAL_SOURCE[r.focal_source], r.focal_source === "estimated"],
    ["Links", `${r.link_residual_rms_mm.toFixed(3)} mm`, `rms off the pitch, worst ${r.link_residual_max_mm.toFixed(3)} mm`,
      r.warnings.some((w) => w.code === "link_lengths")],
    ["Curve", `${r.curve_points} points`, `object on the ${r.object_side}`, false],
  ];
}

/** The phone's Measurement table (for UI review/phone/BRIEF.md), as [label, value, detail, warn]: the same figures as
 * `numbers` in the brief's rows and words; no object side (Swap side shows it on the photo)
 * and no curve points (the chain style and its pins are set above the table). */
export function measurementRows(r: MeasurementResult, expectedPins: number, focalDetail?: string): [string, string, string, boolean][] {
  const found = r.pins;
  return [
    ["Pins found", `${found} / ${expectedPins}`, r.missing_pins ? `${r.missing_pins} missing, estimated` : "",
      found + r.missing_pins !== expectedPins || r.missing_pins > 0],
    ["Camera tilt", `${r.tilt_deg.toFixed(1)}°`, "camera to table", false],
    ["Link length error", `${r.link_residual_rms_mm.toFixed(3)} mm`, `rms · max ${r.link_residual_max_mm.toFixed(3)}`,
      r.warnings.some((w) => w.code === "link_lengths")],
    ["Focal length", `${r.focal_35mm.toFixed(1)} mm`, focalDetail ?? FOCAL_SOURCE[r.focal_source], r.focal_source === "estimated"],
  ];
}

/** What the phone keeps (the list of photos): photos with their size, curves whose photo is gone, and the limit. */
export function spaceText(photos: number, bytes: number, curvesOnly: number): string {
  const mb = bytes / 1e6;
  const size = mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
  const kept = [photos ? `${photos === 1 ? "1 photo" : `${photos} photos`} (${size})` : "",
    curvesOnly ? `${curvesOnly === 1 ? "1 curve" : `${curvesOnly} curves`} without ${curvesOnly === 1 ? "its photo" : "their photos"}` : ""]
    .filter(Boolean).join(" and ");
  return kept || "Nothing yet";
}

/** What a focal length field takes. */
export const FOCAL_ERROR = "Enter a focal length between 5 and 500 millimeters (35 mm equivalent), or leave the field empty.";

/** Why the phone keeps its photos for this visit only. */
export type VisitOnly = "private" | "stalled" | "unavailable";

const SENT = "Curves already sent to the computer are kept.";
const PRIVATE = `This looks like a private tab. When you close the tab, the phone loses its photos, curves and pairing. ${SENT}`;

/** Settings, Photos, Stored: the value, and the sentence under it (null when photos are kept across visits). */
export function keptText(why: VisitOnly | null): { value: string; note: string | null } {
  if (why === null) return { value: "On this phone only", note: null };
  const note = why === "private"
    ? PRIVATE
    : why === "stalled"
      ? `The phone's storage stopped responding, which can happen in a private tab. New photos are kept only until you close or reload the page. ${SENT}`
      : `This browser doesn't let the page store photos. Photos are kept only until you close or reload the page. ${SENT}`;
  return { value: "This visit only", note };
}

/** The line over the history when it lasts for this visit only. */
export function visitNote(why: VisitOnly): string {
  return why === "private" ? `This is a private tab, so these photos are lost when you close the tab. ${SENT}`
    : `These photos are kept for this visit only. ${SENT}`;
}

/** Said once a tab, when the page finds its photos can't be kept past the visit. */
export function visitToast(why: VisitOnly): string {
  return why === "private" ? PRIVATE
    : why === "stalled"
      ? `The phone's storage stopped responding, which can happen in a private tab. Photos are kept for this visit only. ${SENT}`
      : `This browser doesn't let the page store photos. Photos are kept for this visit only. ${SENT}`;
}

/** Settings, Lens: where the value for photos without camera data comes from. */
export function focalStatus(saved: { focal35: number; lens: { name: string } | null } | null, learned: { name: string; focal35: number } | null): string {
  const use = "splinelink uses the focal length for photos without camera data. iPhones often remove that data.";
  if (saved?.lens) return `The focal length comes from the detected camera. ${use} To override the focal length, enter another value.`;
  if (saved) return `You entered the focal length. ${use} ${learned ? `To use the detected camera's ${learned.focal35} mm instead, clear the value.` : "To set it from a photo instead, clear the value and choose a photo."}`;
  return "The focal length isn't set yet. iPhones often remove the camera data from photos. Without that data, splinelink estimates the focal length "
    + "from the chain, which is less accurate. Choose a photo from your camera app, or enter the focal length: 24 mm on iPhone 14 Pro and later "
    + "Pro models, or 26 mm on other models.";
}
