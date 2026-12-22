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

  it("has the chain, the computer and the lens, in that order, the first not done marked as next", () => {
    expect(setupRows(base).map((r) => r.key)).toEqual(["chain", "computer", "focal"]);
    const next = (i: Partial<SetupInput>) => setupRows({ ...base, ...i }).filter((r) => r.next).map((r) => r.key);
    const cal = { via: "card", pitch_mm: 13 } as const, computer = { name: "", linked: true };
    expect(next({})).toEqual(["chain"]);
    expect(next({ computer })).toEqual(["chain"]);
    expect(next({ cal })).toEqual(["computer"]);
    expect(next({ cal, computer })).toEqual(["focal"]);
    expect(next({ cal, computer, focal: { focal35: 24, lens } })).toEqual([]);
  });

  it("says how to pair, more once it is next, and names the computer once paired", () => {
    expect(row({}, "computer")).toMatchObject({ done: false, text: "Open splinelink.com on your computer and scan its code." });
    expect(row({ cal: { via: "card", pitch_mm: 13 } }, "computer")).toMatchObject({ title: "Open splinelink.com on your computer",
      text: "Scan the code it shows, with Scan below or your camera app." });
    expect(row({ computer: { name: "Chrome on Mac", linked: true } }, "computer")).toMatchObject({ done: true, text: "Linked · Chrome on Mac" });
    expect(row({ computer: { name: "", linked: false } }, "computer")).toMatchObject({ done: true, text: "Paired" });
  });

  it("asks for the chain's card, with the ways to a chain, to calibrate one and to its colours", () => {
    const chain = row({}, "chain");
    expect(chain).toMatchObject({ done: false, title: "Scan your chain's card", text: "With Scan below, or your camera app." });
    expect(chain.asks!.flatMap((q) => q.links.map((l) => [q.ask, l.label, l.href]))).toEqual([
      ["No chain yet?", "Buy one", "../buy/"], ["No chain yet?", "Print one", "../print/"],
      ["Printed one?", "Calibrate it", CALIBRATE_HREF], ["Not white on black?", "Set its colours", "#s-colours"],
    ]);
  });

  it("ticks the chain from a card, a typed pitch or the phone", () => {
    expect(row({ cal: { via: "card", pitch_mm: 12.94 } }, "chain")).toMatchObject({ done: true, text: "Set from its card · pitch 12.94 mm" });
    expect(row({ cal: { via: "typed", pitch_mm: 12.987 } }, "chain")).toMatchObject({ done: true, text: "Typed in · pitch 12.987 mm" });
    expect(row({ cal: { via: "phone", pitch_mm: 13 } }, "chain")).toMatchObject({ done: true, text: "From the phone · pitch 13 mm" });
    const done = row({ cal: { via: "card", pitch_mm: 12.94 } }, "chain");
    expect(done.asks).toBeUndefined();
  });

  it("asks for a photo from the camera app while the lens is not known", () => {
    expect(row({}, "focal")).toMatchObject({
      label: "Lens", done: false, text: "Take any photo with your camera app, then choose it here.", action: { id: "teach", label: "Choose photo" },
    });
  });

  it("ticks the lens as its toast says it, or just the number when typed", () => {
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
