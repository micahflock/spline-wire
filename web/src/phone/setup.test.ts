import { describe, expect, it } from "vitest";
import type { LensMemory } from "./lenses";
import { CALIBRATE_HREF, focalReporter, focalSaid, setupRows, showSetup, type SetupInput } from "./setup";

const base: SetupInput = { cal: null, computer: null, focal: null };
const row = (i: Partial<SetupInput>, key: string) => setupRows({ ...base, ...i }).find((r) => r.key === key)!;
const lens: LensMemory = {
  key: "Apple iPhone 16 Pro @ 6.77 mm", name: "iPhone 16 Pro back triple camera 6.765mm f/1.78", focal35: 24, focalMm: 6.765,
  width: 4032, height: 3024, ultraWide: false, at: 1,
};

describe("setup card", () => {
  it("shows only before the first photo", () => {
    expect(showSetup(0)).toBe(true);
    expect(showSetup(1)).toBe(false);
  });

  it("has the computer, the chain and the focal length, in that order", () => {
    expect(setupRows(base).map((r) => r.key)).toEqual(["computer", "chain", "focal"]);
  });

  it("offers the computer as optional, and names it once paired", () => {
    expect(row({}, "computer")).toMatchObject({ done: false, optional: true,
      text: "Open splinelink.com on a computer and point Scan at its code. Curves then appear there." });
    expect(row({ computer: { name: "Chrome on Mac", linked: true } }, "computer")).toMatchObject({ done: true, text: "Linked · Chrome on Mac" });
    expect(row({ computer: { name: "", linked: false } }, "computer")).toMatchObject({ done: true, text: "Paired" });
  });

  it("asks for the chain's card or Measure my chain, with a hint to its colours, while no chain is calibrated", () => {
    expect(row({}, "chain")).toMatchObject({
      done: false, optional: false, text: "Scan your chain's card, or measure a printed chain with calipers.",
      action: { id: "measure-chain", label: "Measure my chain", href: "calibrate/" },
      hint: { id: "colours", label: "Not white rims on black links? Set its colours." },
    });
    expect(CALIBRATE_HREF).toBe("calibrate/");
  });

  it("ticks the chain from a card, a typed pitch or the phone", () => {
    expect(row({ cal: { via: "card", pitch_mm: 12.94 } }, "chain")).toMatchObject({ done: true, text: "Set from its card · pitch 12.94 mm" });
    expect(row({ cal: { via: "typed", pitch_mm: 12.987 } }, "chain")).toMatchObject({ done: true, text: "Typed in · pitch 12.987 mm" });
    expect(row({ cal: { via: "phone", pitch_mm: 13 } }, "chain")).toMatchObject({ done: true, text: "From the phone · pitch 13 mm" });
    const done = row({ cal: { via: "card", pitch_mm: 12.94 } }, "chain");
    expect(done.action).toBeUndefined();
    expect(done.hint).toBeUndefined();
  });

  it("asks for a photo from the camera app while no focal length is known; not optional", () => {
    expect(row({}, "focal")).toMatchObject({
      label: "Focal length", done: false, optional: false,
      text: "Take one photo with your phone's own camera app, then choose it here. It tells splinelink your camera's focal length.",
      action: { id: "teach", label: "Choose photo" },
    });
  });

  it("ticks the focal length as Teach from a photo says it, or just the number when typed", () => {
    const learned = row({ focal: { focal35: 24, lens } }, "focal");
    expect(learned).toMatchObject({ done: true, text: "24mm (6.765mm f/1.78) · iPhone 16 Pro back camera" });
    expect(learned.action).toBeUndefined();
    expect(row({ focal: { focal35: 26, lens: null } }, "focal")).toMatchObject({ done: true, text: "26mm" });
  });
});

describe("the focal report", () => {
  const settings = (more: { savedFocal35?: number | null; lenses?: LensMemory[] }) => ({ lenses: [], cameras: {}, savedFocal35: null, ...more });

  it("is known from a lens learned or a focal length typed", () => {
    expect(focalSaid(settings({}))).toBeNull();
    expect(focalSaid(settings({ lenses: [lens] }))).toBe(lens.focal35);
    expect(focalSaid(settings({ savedFocal35: 26 }))).toBe(26);
    // An ultra-wide alone is not the main camera: still not known.
    expect(focalSaid(settings({ lenses: [{ ...lens, focal35: 13, ultraWide: true }] }))).toBeNull();
  });

  it("is news only when it changes", () => {
    const news = focalReporter(null);
    expect(news(null)).toBe(false);
    expect(news(26)).toBe(true);
    expect(news(26)).toBe(false);
    expect(news(24)).toBe(true);                 // another length is news too
    expect(news(null)).toBe(true);
    expect(focalReporter(26)(26)).toBe(false);
  });
});
