// Plain words for what the measurement reports. For a curve
// from the phone the photo is on the phone, so the advice points there; for
// one measured here (`here`, a photo dropped on this page) it points back to
// measuring the photo again, since the page does not keep it.
//
// Python's warnings are shown in orange and its notes in grey: notes are
// information (stray round marks on a busy table are normal, pipeline.py says why).

export interface Reading {
  level: "warn" | "info";
  title: string;
  text: string;
}

export const plural = (n: number, one: string, many = one + "s") => `${n} ${n === 1 ? one : many}`;

/** What the list let go of to take another curve (relay/inbox.ts), or "". */
export function droppedText(names: readonly string[]): string {
  if (!names.length) return "";
  return `The list is full, so ${names.length === 1 ? `${names[0]} was` : `${names.length} older curves were`} removed from this computer. Star the curves you want to keep.`;
}

export function readNote(n: string, here = false): Reading {
  const m = n.match(/^ignored (\d+) look-alike/);
  if (m) {
    const k = +m[1]!;
    return { level: "info", title: `${plural(k, "round mark")} ignored`,
      text: `${k === 1 ? "This mark doesn't" : "These marks don't"} look like part of the chain. ${k === 1 ? "If the mark" : "If one of them"} is a pin, ${here
        ? "drop the photo again and click" : "tap"} the mark${here ? "" : " on the phone"} to add it.` };
  }
  return { level: "info", title: "Note", text: n };
}

export function readWarning(w: string, here = false): Reading {
  const warn = (title: string, text: string): Reading => ({ level: "warn", title, text });
  /** The advice: on the phone, or here by dropping the photo again. */
  const fix = (onPhone: string, onHere: string) => (here ? onHere : onPhone);
  let m: RegExpMatchArray | null;
  if ((m = w.match(/^(\d+) pin\(s\) you added were left out/))) {
    const k = +m[1]!;
    return warn(`${plural(k, "pin")} added by hand ${k === 1 ? "doesn't" : "don't"} fit the chain`,
      `Each pin must be about one link away from the next pin and in line with the chain. ${fix("Tap the pin on the phone to delete it.", "Drop the photo again and click the pin to delete it.")}`);
  }
  if ((m = w.match(/^(\d+) pin\(s\) you added have no fiducial/))) {
    return warn(`${plural(+m[1]!, "pin")} placed by hand`,
      "There was no rim at that spot, so splinelink fitted the pin to the links around it.");
  }
  if ((m = w.match(/^(\d+) pin\(s\) not detected/))) {
    const k = +m[1]!;
    return warn(`${plural(k, "pin")} ${k === 1 ? "wasn't" : "weren't"} found, so the curve is estimated across the gap`,
      `To add a pin, ${fix("tap the missing rim on the phone.", "drop the photo again and click the missing rim.")}`);
  }
  if ((m = w.match(/^the chain seems to go on past its end \((\d+) more/))) {
    return warn("Your chain may have more pins than the pin count", `splinelink found ${plural(+m[1]!, "more rim")} past the last pin. Check the pin count.`);
  }
  if ((m = w.match(/^found (\d+) pins on the chain(?:,| but)[^\d]*(\d+)/))) {
    return warn(`Found ${plural(+m[1]!, "pin")}, but expected ${m[2]}`,
      `Make sure the whole chain is in the photo and the links have no glare. If your chain has a different number of pins, ${fix("change the pin count on the phone.", "drop the photo again and change the pin count.")}`);
  }
  if (/^no focal length/.test(w)) {
    return warn("Focal length estimated",
      `The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is nearly straight. For a better result, ${fix("set your phone's lens in Settings on the phone.", "enter the camera's focal length and measure the photo again.")}`);
  }
  if ((m = w.match(/^link lengths deviate from the pitch by up to ([\d.]+) mm/))) {
    return warn(`One link measures ${m[1]} mm off its expected length`,
      `A pin on the wrong rim or a badly printed rim can cause this. ${fix("Check the pins on the phone.", "Drop the photo again to check the pins.")}`);
  }
  if ((m = w.match(/^the camera's tilt is uncertain: .* by about ([\d.]+) mm/))) {
    return warn("The camera's tilt is uncertain",
      `The curve could be about ${m[1]} mm off. Take the photo again with the camera about 15 degrees from straight down.`);
  }
  return warn("Check this measurement", w);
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
