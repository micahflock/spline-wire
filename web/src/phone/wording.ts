// Plain words for what the measurement reports, where the photo can be fixed
// by hand: on the phone by touch, and on the desktop page with the mouse (a
// photo dropped there, D9), hence `input`. The wording follows the retired
// Windows app's readWarning and readError. Warnings are shown in orange, notes in grey; a person's error
// (a Python ValueError) is shown as is, under a plain heading.

import type { Failure } from "../core/protocol";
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

export function readNote(n: string, input: Input = "touch"): Reading {
  const m = n.match(/^ignored (\d+) look-alike/);
  if (m) {
    const k = +m[1]!;
    return { title: `${plural(k, "round mark")} ignored`,
      text: `${k === 1 ? "This mark doesn't" : "These marks don't"} look like part of the chain. ${k === 1 ? "If the mark" : "If one of them"} is a pin, ${tap(input)} the mark to add it.` };
  }
  return { title: "Note", text: n };
}

export function readWarning(w: string, input: Input = "touch"): Reading {
  let m: RegExpMatchArray | null;
  if ((m = w.match(/^(\d+) pin\(s\) you added were left out/))) {
    const k = +m[1]!;
    return { title: `${plural(k, "pin")} you added ${k === 1 ? "doesn't" : "don't"} fit the chain`,
      text: `Each pin must be about one link away from the next pin and in line with the chain. ${Tap(input)} the pin to delete it.` };
  }
  if ((m = w.match(/^(\d+) pin\(s\) you added have no fiducial/))) {
    return { title: `${plural(+m[1]!, "pin")} placed where you ${input === "mouse" ? "clicked" : "tapped"}`,
      text: `There was no rim at that spot, so splinelink fitted the pin to the links around it. If you can see the rim, zoom in and ${tap(input)} the middle of the rim.` };
  }
  if ((m = w.match(/^(\d+) pin\(s\) not detected/))) {
    const k = +m[1]!;
    return { title: `${plural(k, "pin")} ${k === 1 ? "wasn't" : "weren't"} found, so the curve is estimated across the gap`,
      text: `To add a pin, ${tap(input)} the missing rim on the photo.` };
  }
  if ((m = w.match(/^the chain seems to go on past its end \((\d+) more/))) {
    return { title: "Your chain may have more pins than the pin count",
      text: `splinelink found ${plural(+m[1]!, "more rim")} past the last pin. Check the pin count.` };
  }
  if ((m = w.match(/^found (\d+) pins on the chain(?:,| but)[^\d]*(\d+)/))) {
    return { title: `Found ${plural(+m[1]!, "pin")}, but expected ${m[2]}`,
      text: "Make sure the whole chain is in the photo and the links have no glare. If your chain has a different number of pins, change the pin count below." };
  }
  if (/^no focal length/.test(w)) {
    return { title: "Focal length estimated",
      text: "The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is nearly straight. "
        + (input === "mouse" ? "For a better result, enter the camera's focal length." : "For a better result, set your phone's lens in Settings.") };
  }
  if ((m = w.match(/^link lengths deviate from the pitch by up to ([\d.]+) mm/))) {
    return { title: `One link measures ${m[1]} mm off its expected length`,
      text: "A pin on the wrong rim or a badly printed rim can cause this. Check the pins on the photo." };
  }
  if ((m = w.match(/^the camera's tilt is uncertain: .* by about ([\d.]+) mm/))) {
    return { title: "The camera's tilt is uncertain",
      text: `The curve could be about ${m[1]} mm off. Take the photo again with the camera about 15 degrees from straight down.` };
  }
  return { title: "Check this measurement", text: w };
}

/** A heading for a person's error; the message itself is shown as is beneath it. */
export function errorTitle(message: string): string {
  let m: RegExpMatchArray | null;
  if ((m = message.match(/found (\d+) fiducials/)) || (m = message.match(/need at least 3 detections to find a chain, got (\d+)/))) {
    return +m[1]! < 3 ? "No chain found in this photo." : `Only ${m[1]} rims found.`;
  }
  if ((m = message.match(/found (\d+) pins in a row, joined by/))) return `Only ${m[1]} pins in a row.`;
  if ((m = message.match(/need at least \d+ links to rectify, got (\d+)/))) return `Only ${+m[1]! + 1} pins in a row.`;
  if (/is not a photo|could not read the photo/.test(message)) return "Couldn't read this photo.";
  if (/could not fit a plane/.test(message)) return "Couldn't work out the camera angle.";
  return "Couldn't measure this photo.";
}

/** What to do about it, for the commonest person's errors. */
export function errorAdvice(message: string, fixable: boolean, input: Input = "touch"): string {
  if (/is not a photo|could not read the photo/.test(message)) {
    return input === "mouse" ? "Use the photo as the phone saved it, which is a JPEG or HEIC file."
      : "Take the photo again with the camera, or choose a JPEG from the photo library.";
  }
  const byHand = fixable ? ` You can also ${tap(input)} each pin on this photo.` : "";
  if (/fiducials|detections to find a chain/.test(message)) {
    return "Take the photo again with the whole chain in view, in focus and without glare. Make sure the rims face up." + byHand
      + ` If the rims are darker than the links, choose Dark rims on light links under Colors${input === "mouse" ? "" : " in the expanded photo, and in Settings for new photos"}.`;
  }
  if (/pins in a row|links to rectify/.test(message)) {
    return "Some rims can't be read, usually because of glare. Shade the chain with your hand, then take the photo again." + byHand;
  }
  if (/could not fit a plane/.test(message)) return `Check the pins on the photo and the ${input === "mouse" ? "focal length" : "lens in Settings"}.`;
  return fixable ? "Check the pins on the photo." : "";
}

/** A failure with no document: a person's error as is, a bug with its type. */
export function failureText(f: Failure): { title: string; text: string; bug: boolean } {
  if (f.kind === "person") return { title: errorTitle(f.message), text: f.message, bug: false };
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
      r.warnings.some((w) => w.startsWith("link lengths deviate"))],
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
      r.warnings.some((w) => w.startsWith("link lengths deviate"))],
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
