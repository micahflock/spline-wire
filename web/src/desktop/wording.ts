// Plain words for what the measurement reports. For a curve
// from the phone the photo is on the phone, so the advice points there; for
// one measured here (`here`, a photo dropped on this page) it points back to
// measuring the photo again, since the page does not keep it.
//
// Warnings are shown in orange and notes in grey: notes are
// information (stray round marks on a busy table are normal, pipeline.py says why).
// The words are picked by code (core/remarks.ts); a code without words here does not compile.

import type { Remark } from "../core/remarks";

export interface Reading {
  title: string;
  text: string;
}

export const plural = (n: number, one: string, many = one + "s") => `${n} ${n === 1 ? one : many}`;

/** What the list let go of to take another curve (relay/inbox.ts), or "". */
export function droppedText(names: readonly string[]): string {
  if (!names.length) return "";
  return `The list is full, so ${names.length === 1 ? `${names[0]} was` : `${names.length} older curves were`} removed from this computer. Star the curves you want to keep.`;
}

/** A warning or a note in the page's words. `here`: the curve was measured on this computer. */
export function readRemark(r: Remark, here = false): Reading {
  /** The advice: on the phone, or here by dropping the photo again. */
  const fix = (onPhone: string, onHere: string) => (here ? onHere : onPhone);
  switch (r.code) {
    case "look_alikes":
      return { title: `${plural(r.count, "round mark")} ignored`,
        text: `${r.count === 1 ? "This mark doesn't" : "These marks don't"} look like part of the chain. ${r.count === 1 ? "If the mark" : "If one of them"} is a pin, ${
          fix("tap the mark on the phone to add it.", "drop the photo again and click the mark to add it.")}` };
    case "pins_left_out":
      return { title: `${plural(r.count, "pin")} added by hand ${r.count === 1 ? "doesn't" : "don't"} fit the chain`,
        text: `Each pin must be about one link away from the next pin and in line with the chain. ${fix("Tap the pin on the phone to delete it.", "Drop the photo again and click the pin to delete it.")}` };
    case "pins_by_hand":
      return { title: `${plural(r.count, "pin")} placed by hand`, text: "There was no rim at that spot, so splinelink fitted the pin to the links around it." };
    case "pins_missing":
      return { title: `${plural(r.count, "pin")} ${r.count === 1 ? "wasn't" : "weren't"} found, so the curve is estimated across the gap`,
        text: `To add a pin, ${fix("tap the missing rim on the phone.", "drop the photo again and click the missing rim.")}` };
    case "chain_goes_on":
      return { title: "Your chain may have more pins than the pin count", text: `splinelink found ${plural(r.more, "more rim")} past the last pin. Check the pin count.` };
    case "pin_count":
      return { title: `Found ${plural(r.found, "pin")}, but expected ${r.expected}`,
        text: `Make sure the whole chain is in the photo and the links have no glare. If your chain has a different number of pins, ${fix("change the pin count on the phone.", "drop the photo again and change the pin count.")}` };
    case "focal_estimated":
      return { title: "Focal length estimated",
        text: `The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is nearly straight. For a better result, ${fix("set your phone's lens in Settings on the phone.", "enter the camera's focal length and measure the photo again.")}` };
    case "link_lengths":
      return { title: `One link measures ${r.off_mm.toFixed(2)} mm off its expected length`,
        text: `A pin on the wrong rim or a badly printed rim can cause this. ${fix("Check the pins on the phone.", "Drop the photo again to check the pins.")}` };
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

export const FOCAL_SOURCE: Record<string, string> = {
  exif: "from the photo",
  override: "set on the phone",
  default: "the phone's saved setting",
  estimated: "estimated from the chain",
};

/** The same for a curve measured on this computer. */
export const FOCAL_SOURCE_HERE: Record<string, string> = {
  ...FOCAL_SOURCE,
  default: "the focal length you entered",
};
