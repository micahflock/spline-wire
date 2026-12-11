import { describe, expect, it } from "vitest";
import { setupRows, showSetup } from "./setup";

const base = { cal: null, presetPitch: 13, computer: null };

describe("setup card", () => {
  it("shows only in debug mode, and only before the first photo", () => {
    expect(showSetup(true, 0)).toBe(true);
    expect(showSetup(true, 1)).toBe(false);
    expect(showSetup(false, 0)).toBe(false);
  });

  it("asks for the chain's card or pitch while the design's numbers are in use", () => {
    const chain = setupRows(base)[0]!;
    expect(chain).toMatchObject({ key: "chain", done: false, optional: false, action: { id: "type-pitch" } });
    expect(chain.text).toContain("design's 13 mm pitch");
  });

  it("ticks the chain from a card or a typed pitch", () => {
    expect(setupRows({ ...base, cal: { via: "card", pitch_mm: 12.94 } })[0]).toMatchObject({ done: true, text: "Set from its card · pitch 12.94 mm" });
    expect(setupRows({ ...base, cal: { via: "typed", pitch_mm: 12.987 } })[0]).toMatchObject({ done: true, text: "Typed in · pitch 12.987 mm" });
    expect(setupRows({ ...base, cal: { via: "card", pitch_mm: 12.94 } })[0]!.action).toBeUndefined();
  });

  it("offers the computer as optional, and names it once paired", () => {
    expect(setupRows(base)[1]).toMatchObject({ key: "computer", done: false, optional: true });
    expect(setupRows({ ...base, computer: { name: "Chrome on Mac", linked: true } })[1]).toMatchObject({ done: true, text: "Linked · Chrome on Mac" });
    expect(setupRows({ ...base, computer: { name: "", linked: false } })[1]).toMatchObject({ done: true, text: "Paired" });
  });
});
