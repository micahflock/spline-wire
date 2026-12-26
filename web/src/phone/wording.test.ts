import { describe, expect, it } from "vitest";
import type { Remark } from "../core/remarks";
import type { MeasurementResult } from "../core/types";
import { errorAdvice, errorTitle, failureText, focalStatus, measurementRows, numbers, photoFocalText, keptText, readRemark, spaceText, visitNote, visitToast } from "./wording";

describe("wording", () => {
  it("puts the core's warnings in plain words", () => {
    const all = (r: Remark) => { const { title, text } = readRemark(r); return `${title}. ${text}`; };
    expect(all({ code: "pins_missing", count: 2 })).toBe(
      "2 pins weren't found, so the curve is estimated across the gap. To add a pin, tap the missing rim on the photo.");
    expect(readRemark({ code: "pins_missing", count: 1 }).title).toMatch(/^1 pin wasn't found/);
    expect(all({ code: "pin_count", found: 11, expected: 13, missing: 0 })).toBe("Found 11 pins, but expected 13. Make sure the whole "
      + "chain is in the photo and the links have no glare. If your chain has a different number of pins, change the pin count below.");
    expect(all({ code: "chain_goes_on", more: 2, expected: 11 })).toBe(
      "Your chain may have more pins than the pin count. splinelink found 2 more rims past the last pin. Check the pin count.");
    expect(readRemark({ code: "focal_estimated" })).toEqual({ title: "Focal length estimated",
      text: "The photo had no camera data, so splinelink estimated the focal length from the chain. The estimate is unreliable when the chain is "
        + "nearly straight. For a better result, set your phone's lens in Settings." });
    expect(all({ code: "link_lengths", off_mm: 0.4 })).toBe("One link measures 0.40 mm off its expected length. "
      + "A pin on the wrong rim or a badly printed rim can cause this. Check the pins on the photo.");
    expect(all({ code: "tilt_uncertain", off_mm: 1.9 })).toBe(
      "The camera's tilt is uncertain. The curve could be about 1.9 mm off. Take the photo again with the camera about 15 degrees from "
      + "straight down.");
    expect(readRemark({ code: "pins_left_out", count: 1 }).text).toBe(
      "Each pin must be about one link away from the next pin and in line with the chain. Tap the pin to delete it.");
    expect(all({ code: "busy_background", spots: 900 })).toBe("The background has many round marks. splinelink found 900 round marks in the photo, "
      + "and some of them can be mistaken for rims. Lay the chain on a plain surface, then take the photo again.");
    expect(readRemark({ code: "look_alikes", count: 3 })).toEqual({ title: "3 round marks ignored",
      text: "These marks don't look like part of the chain. If one of them is a pin, tap the mark to add it." });
  });

  it("speaks of clicks where the photo is edited with a mouse", () => {
    expect(readRemark({ code: "pins_missing", count: 1 }).text).toMatch(/, tap the missing rim/);
    expect(readRemark({ code: "pins_missing", count: 1 }, "mouse").text).toMatch(/, click the missing rim/);
    expect(readRemark({ code: "pins_by_hand", count: 2 }, "mouse").text).not.toMatch(/tap/i);
    expect(readRemark({ code: "pins_by_hand", count: 2 }, "mouse").title).toBe("2 pins placed where you clicked");
    expect(readRemark({ code: "pins_by_hand", count: 2 }).title).toBe("2 pins placed where you tapped");
    expect(readRemark({ code: "look_alikes", count: 3 }, "mouse").text).toMatch(/click the mark/);
    expect(errorAdvice({ code: "few_links", pins: 4 }, true, "mouse")).toMatch(/click each pin/);
    expect(errorAdvice({ code: "unreadable_photo" }, false, "mouse")).not.toMatch(/with the camera/);
  });

  it("heads a person's error and keeps the message itself", () => {
    expect(errorTitle({ code: "few_rims", found: 5 })).toBe("Only 5 rims found.");
    expect(errorTitle({ code: "few_rims", found: 2 })).toBe("No chain found in this photo.");
    expect(errorTitle({ code: "few_links", pins: 4 })).toBe("Only 4 pins in a row.");
    expect(errorAdvice({ code: "few_links", pins: 4 }, true)).toMatch(/tap each pin/);
    expect(errorAdvice({ code: "few_links", pins: 4 }, false)).not.toMatch(/tap each pin/);
    expect([errorTitle(null), errorAdvice(null, true), errorAdvice(null, false)]).toEqual(["Couldn't measure this photo.", "Check the pins on the photo.", ""]);
    const person = failureText({ kind: "person", message: "notes.txt is not a photo this program can read", problem: { code: "unreadable_photo" } });
    expect(person).toEqual({ title: "Couldn't read this photo.", text: "notes.txt is not a photo this program can read", bug: false });
    expect(failureText({ kind: "person", message: "this photo is no longer on the phone" }).title).toBe("Couldn't measure this photo.");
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
    const off = { ...r, pins: 13, missing_pins: 0, focal_source: "exif", warnings: [{ code: "link_lengths", off_mm: 0.7 }] } as MeasurementResult;
    expect([...numbers(off, 13), ...measurementRows(off, 13)].filter(([, , , w]) => w).map(([k]) => k)).toEqual(["Links", "Link length error"]);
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
