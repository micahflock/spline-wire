import { describe, expect, it } from "vitest";
import type { MeasurementResult } from "../core/types";
import { errorAdvice, errorTitle, failureText, focalStatus, measurementRows, numbers, photoFocalText, keptText, readNote, readWarning, spaceText, visitNote, visitToast } from "./wording";

describe("wording", () => {
  it("puts the core's warnings in plain words", () => {
    const all = (w: string) => { const r = readWarning(w); return `${r.title}. ${r.text}`; };
    expect(all("2 pin(s) not detected; the curve bridges those gaps")).toBe(
      "2 pins weren't found, so the curve is estimated across the gap. To add a pin, tap the missing rim on the photo.");
    expect(readWarning("1 pin(s) not detected; the curve bridges those gaps").title).toMatch(/^1 pin wasn't found/);
    expect(all("found 11 pins on the chain, which is set to have 13; is the whole...")).toBe("Found 11 pins, but expected 13. Make sure the whole "
      + "chain is in the photo and the links have no glare. If your chain has a different number of pins, change the pin count below.");
    expect(all("the chain seems to go on past its end (2 more detections)")).toBe(
      "Your chain may have more pins than the pin count. splinelink found 2 more rims past the last pin. Check the pin count.");
    expect(readWarning("no focal length (none in the photo's EXIF, and none set); estimating it")).toEqual({ title: "Focal length estimated",
      text: "The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is "
        + "nearly straight. For a better result, set your phone's lens in Settings." });
    expect(all("link lengths deviate from the pitch by up to 0.4 mm; check")).toBe("One link measures 0.4 mm off its expected length. "
      + "A pin on the wrong rim or a badly printed rim can cause this. Check the pins on the photo.");
    expect(all("the camera's tilt is uncertain: the links and the shapes of the fiducials disagree, by about 1.9 mm on the curve; take")).toBe(
      "The camera's tilt is uncertain. The curve could be about 1.9 mm off. Take the photo again with the camera about 15 degrees from "
      + "straight down.");
    expect(readWarning("1 pin(s) you added were left out: not on the chain").text).toBe(
      "Each pin must be about one link away from the next pin and in line with the chain. Tap the pin to delete it.");
    expect(readWarning("something new")).toEqual({ title: "Check this measurement", text: "something new" });
    expect(readNote("ignored 3 look-alike detection(s) not on the chain")).toEqual({ title: "3 round marks ignored",
      text: "These marks don't look like part of the chain. If one of them is a pin, tap the mark to add it." });
  });

  it("speaks of clicks where the photo is edited with a mouse", () => {
    expect(readWarning("1 pin(s) not detected; the curve bridges those gaps").text).toMatch(/, tap the missing rim/);
    expect(readWarning("1 pin(s) not detected; the curve bridges those gaps", "mouse").text).toMatch(/, click the missing rim/);
    expect(readWarning("2 pin(s) you added have no fiducial under them", "mouse").text).not.toMatch(/tap/i);
    expect(readWarning("2 pin(s) you added have no fiducial under them", "mouse").title).toBe("2 pins placed where you clicked");
    expect(readWarning("2 pin(s) you added have no fiducial under them").title).toBe("2 pins placed where you tapped");
    expect(readNote("ignored 3 look-alike detection(s) not on the chain", "mouse").text).toMatch(/click the mark/);
    expect(errorAdvice("found 4 pins in a row, joined by 3 links", true, "mouse")).toMatch(/click each pin/);
    expect(errorAdvice("x.txt is not a photo this program can read", false, "mouse")).not.toMatch(/with the camera/);
  });

  it("heads a person's error and keeps the message itself", () => {
    expect(errorTitle("found 5 fiducials; need the whole chain in view")).toBe("Only 5 rims found.");
    expect(errorTitle("found 2 fiducials; need the whole chain in view")).toBe("No chain found in this photo.");
    expect(errorTitle("found 4 pins in a row, joined by 3 links")).toBe("Only 4 pins in a row.");
    expect(errorAdvice("found 4 pins in a row, joined by 3 links", true)).toMatch(/tap each pin/);
    expect(errorAdvice("found 4 pins in a row, joined by 3 links", false)).not.toMatch(/tap each pin/);
    const person = failureText({ kind: "person", message: "notes.txt is not a photo this program can read" });
    expect(person).toEqual({ title: "Couldn't read this photo.", text: "notes.txt is not a photo this program can read", bug: false });
    expect(failureText({ kind: "bug", type: "KeyError", message: "'pins'" }).text).toBe("KeyError: 'pins'");
  });

  it("flags an estimated focal length and missing pins in the numbers", () => {
    const r = {
      pins: 12, missing_pins: 1, rejected: 0, curve_points: 25, tilt_deg: 12.34, focal_35mm: 27.1, focal_source: "estimated",
      link_residual_rms_mm: 0.02, link_residual_max_mm: 0.05, object_side: "inside", warnings: [], notes: [], truth: null, truth_status: null,
    } as MeasurementResult;
    const rows = Object.fromEntries(numbers(r, 13).map(([k, v, s, w]) => [k, { v, s, w }]));
    expect(rows.Pins).toEqual({ v: "12 of 13", s: "1 missing, estimated", w: true });
    expect(rows["Focal length"]).toEqual({ v: "27.1 mm", s: "estimated from the chain", w: true });
    expect(rows.Tilt!.v).toBe("12.3°");
    expect(numbers({ ...r, pins: 13, missing_pins: 0, focal_source: "exif" }, 13).filter(([, , , w]) => w)).toEqual([]);
    // The phone's Measurement table: the same figures and flags, in the brief's rows.
    const spec = Object.fromEntries(measurementRows(r, 13).map(([k, v, s, w]) => [k, { v, s, w }]));
    expect(Object.keys(spec)).toEqual(["Pins found", "Camera tilt", "Link length error", "Focal length"]);
    expect(spec["Pins found"]).toEqual({ v: "12 / 13", s: "1 missing, estimated", w: true });
    expect(spec["Focal length"]).toEqual({ v: "27.1 mm", s: "estimated from the chain", w: true });
    expect(spec["Link length error"]!.s).toBe("rms · max 0.050");
    expect(measurementRows({ ...r, pins: 13, missing_pins: 0, focal_source: "exif" }, 13).filter(([, , , w]) => w)).toEqual([]);
  });
});

describe("a focal length the page supplied", () => {
  it("says where it came from", () => {
    expect(photoFocalText({ why: "lens", lens: "Pixel 7 Pro back camera 6.81mm f/1.85" })).toMatch(/^remembered for Pixel 7 Pro/);
    expect(photoFocalText({ why: "frame", lens: null })).toMatch(/focal length in Settings.*video frame/);
    expect(photoFocalText({ why: "frame", lens: "Back Camera" })).toMatch(/camera's last photo/);
  });
});

describe("what the phone keeps", () => {
  it("says whether photos outlast the visit, and why not", () => {
    expect(keptText(null)).toEqual({ value: "On this phone only", note: null });
    for (const why of ["private", "stalled", "unavailable"] as const) {
      expect(keptText(why).value).toBe("This visit only");
      expect(keptText(why).note).toMatch(/Curves already sent to the computer are kept\.$/);
      expect(visitNote(why)).toMatch(/Curves already sent to the computer are kept\.$/);
      expect(visitToast(why)).toMatch(/Curves already sent to the computer are kept\.$/);
    }
    expect(keptText("private").note).toMatch(/^This looks like a private tab\. When you close the tab, the phone loses its photos, curves and pairing\./);
    expect(visitNote("private")).toMatch(/^This is a private tab/);
  });

  it("counts photos with their size and curves without their photo", () => {
    expect(spaceText(3, 12_400_000, 2)).toBe("3 photos (12 MB) and 2 curves without their photos");
    expect(spaceText(1, 3_210_000, 0)).toBe("1 photo (3.2 MB)");
    expect(spaceText(0, 0, 1)).toBe("1 curve without its photo");
    expect(spaceText(0, 0, 0)).toBe("Nothing yet");
  });

  it("says where the focal length for photos without camera data comes from", () => {
    const lens = { name: "Pixel 7 Pro back camera 6.81mm f/1.85", focal35: 24 };
    expect(focalStatus({ focal35: 24, lens }, lens)).toBe(
      "The focal length comes from the detected camera. splinelink uses the focal length for photos without camera data. iPhones often remove that data. "
        + "To override the focal length, enter another value.");
    expect(focalStatus({ focal35: 26, lens: null }, lens)).toMatch(/^You entered the focal length\. .* To use the detected camera's 24 mm instead, clear the value\.$/);
    expect(focalStatus({ focal35: 26, lens: null }, null)).toMatch(/To set it from a photo instead, clear the value and choose a photo\.$/);
    expect(focalStatus(null, null)).toMatch(/^The focal length isn't set yet\. .* estimates the focal length from the chain/);
  });
});
