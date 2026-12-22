import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { minLinks } from "../pipeline/rectify";
import { chainLength, cm, nearestPins, partCounts, PINS, readPins } from "./length";

// data/chain-snap.yaml's numbers.
const SNAP = { pitch_mm: 13, rim_mm: 8.79 };
const DEFAULT = 13;

describe("the print page's chain length", () => {
  it("13 pins: 16.5 cm end to end, as /buy/ says, measuring 15.6 cm", () => {
    const l = chainLength(DEFAULT, SNAP);
    expect(l.overall).toBeCloseTo(164.79, 6);
    expect(l.measures).toBe(156);
    expect([cm(l.overall), cm(l.measures)]).toEqual(["16.5 cm", "15.6 cm"]);
    expect(readFileSync(new URL("../../buy/index.html", import.meta.url), "utf8")).toContain("13 pins, about 16.5 cm long");
  });
  it("each pin more adds a pitch, and is one link more", () => {
    expect(chainLength(20, SNAP).overall - chainLength(19, SNAP).overall).toBeCloseTo(13, 6);
    expect(partCounts(DEFAULT)).toEqual({ start: 1, link: 11, end: 1 });
    expect(partCounts(20)).toEqual({ start: 1, link: 18, end: 1 });
    for (const n of [PINS.min, DEFAULT, PINS.max]) {
      const c = partCounts(n);
      expect(c.start + c.link + c.end).toBe(n);
    }
  });
  it("starts at the fewest pins that measure without a focal length", () => {
    expect(PINS.min).toBe(minLinks(false) + 1);
  });
  it("reads a count in range, and puts any other number at the nearest end", () => {
    expect([readPins("20"), readPins(" 7 "), readPins("100")]).toEqual([20, 7, 100]);
    for (const t of ["", "6", "101", "12.5", "-13", "1e1", "abc"]) expect(readPins(t), t).toBeNull();
    expect([nearestPins("2"), nearestPins("-5"), nearestPins("500"), nearestPins("12.6")]).toEqual([PINS.min, PINS.min, PINS.max, 13]);
    expect([nearestPins(""), nearestPins("abc")]).toEqual([null, null]);
  });
  it("the page as written, before its script runs, shows the default chain's numbers", () => {
    const page = readFileSync(new URL("../../print/index.html", import.meta.url), "utf8");
    const spec = readFileSync(new URL("../../../data/chain-snap.yaml", import.meta.url), "utf8");
    expect(spec).toMatch(new RegExp(`^n_pins: ${DEFAULT}$`, "m"));
    expect(spec).toMatch(/^pitch_mm: 13\.0$/m);
    expect(spec).toMatch(/^fiducial_mm: 8\.79$/m);
    const l = chainLength(DEFAULT, SNAP);
    expect(page).toContain(`value="${DEFAULT}"`);
    expect(page).toContain(`min="${PINS.min}" max="${PINS.max}"`);
    expect(page).toContain(`id="length">${cm(l.overall)}<`);
    expect(page).toContain(`id="measures">${cm(l.measures)}<`);
  });
});
