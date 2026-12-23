import { describe, expect, it } from "vitest";
import { MAX_RIMS, type Design } from "../print/calibrate";
import { jawsAt, jawsSvg } from "./jaws";
import { STEPS, back, countRims, halfSoFar, next, pitchSoFar, rimsOf, skip, startWizard, stepOf, typeIn } from "./wizard";

/** The snap-fit preset's numbers, as calibrate.test.ts has them. */
const SNAP: Design = { base: "snap", pitch_mm: 13, half_width_mm: 4.39, rim_mm: 8.79 };

describe("the calibration wizard", () => {
  it("has three readings, in order, the last two skippable; the rims are counted on the first", () => {
    expect(STEPS.map((s) => s.field)).toEqual(["outside", "inside", "widths"]);
    expect(STEPS.map((s) => s.skippable)).toEqual([false, true, true]);
    expect(rimsOf(startWizard(13))).toBe(10);
    expect(stepOf("rims")).toBe(0);
    expect(stepOf("widths")).toBe(2);
  });

  it("goes step by step to the owner's numbers (calibrate.test.ts)", () => {
    let w = next(typeIn(startWizard(13), "125.16"), SNAP);
    expect(w.step).toBe(1);
    w = next(typeIn(w, "107.74"), SNAP);
    w = next(typeIn(w, "8.89\n8.91\n8.87"), SNAP);
    expect(w.step).toBe(3);
    expect(w.result).toMatchObject({ ok: true, pitch_mm: 12.94, method: "spans", half_width_mm: 4.45 });
    expect(back(w)).toMatchObject({ step: 2, result: null });
  });

  it("stops on a step with its problem, and goes back to the step a problem is about", () => {
    let w = next(startWizard(13), SNAP);                          // no outside span yet
    expect(w.step).toBe(0);
    expect(w.error).toMatch(/^Enter the outside span/);
    // Eleven rims' span typed for ten: the count is on the same step.
    w = next(typeIn(w, "138.16"), SNAP);
    expect(w.step).toBe(0);
    expect(w.error).toMatch(/Count the rims again, because 11 rims would fit this reading\./);
    w = next(countRims(w, 1), SNAP);
    expect(w).toMatchObject({ step: 1, error: null });
    // An inside span that makes no sense is the inside step's problem; one that gives away a miscount goes back.
    expect(next(typeIn(w, "abc"), SNAP)).toMatchObject({ step: 1 });
    expect(next(typeIn({ ...w, typed: { ...w.typed, rims: "10" } }, "120.74"), SNAP)).toMatchObject({ step: 0 });
  });

  it("counts rims from two up", () => {
    let w = startWizard(13);
    for (let i = 0; i < 12; i++) w = countRims(w, -1);
    expect(rimsOf(w)).toBe(2);
    expect(rimsOf(countRims(w, 1))).toBe(3);
  });

  it("has no more rims between the jaws than the chain has pins", () => {
    const short = startWizard(8);
    expect(rimsOf(short)).toBe(8);
    expect(rimsOf(countRims(short, 1))).toBe(8);
    expect(rimsOf(countRims(short, -1))).toBe(7);
    // The pitch and the result are from those rims: 8 rims, 7 pitches.
    const typed = typeIn(short, "99.79");
    expect(pitchSoFar(typed, SNAP)).toBeCloseTo(13, 9);
    expect(skip(skip(next(typed, SNAP), SNAP), SNAP).result).toMatchObject({ pitch_mm: 13 });
    // The count corrected: the rims are as they were.
    expect(rimsOf({ ...short, pins: 15 })).toBe(10);
    let w = startWizard(15);
    for (let i = 0; i < 9; i++) w = countRims(w, 1);
    expect(rimsOf(w)).toBe(15);
  });

  it("gives the pitch as it is typed, and none while half typed", () => {
    let w = startWizard(13);
    expect(pitchSoFar(w, SNAP)).toBeNull();
    expect(pitchSoFar(typeIn(w, "12"), SNAP)).toBeNull();
    expect(pitchSoFar(typeIn(w, "x"), SNAP)).toBeNull();
    w = typeIn(w, "125,16");
    expect(pitchSoFar(w, SNAP)).toBeCloseTo((125.16 - 8.79) / 9, 9);
    w = next(w, SNAP);
    expect(pitchSoFar(w, SNAP)).toBeCloseTo((125.16 - 8.79) / 9, 9);      // from the outside span until the inside one is typed
    expect(pitchSoFar(typeIn(w, "107.74"), SNAP)).toBeCloseTo(12.9389, 4);
    expect(halfSoFar(w, SNAP)).toBe(4.39);
    expect(halfSoFar({ ...w, typed: { ...w.typed, widths: "8.8\n9.0" } }, SNAP)).toBeCloseTo(4.45, 9);
  });

  it("Skip clears the inside span and the widths: the result from the outside span alone, the design's half width", () => {
    let w = next(typeIn(startWizard(13), "125.16"), SNAP);
    w = typeIn(w, "999");                                        // typed, then skipped
    w = skip(w, SNAP);
    expect(w.step).toBe(2);
    expect(w.typed.inside).toBe("");
    w = skip(w, SNAP);
    expect(w.result).toMatchObject({ method: "outside" });
    expect(w.result?.half_width_mm).toBeUndefined();
    expect(skip(startWizard(13), SNAP).step).toBe(0);              // the outside span can't be skipped
  });

  it("draws the jaws on the rims' edges, at the design's own size, for the rims counted", () => {
    // Read back, the drawing's jaws give the design's pitch and rim.
    for (const n of [4, 10, 13]) {
      const [a, b] = jawsAt("outside", n), [c, d] = jawsAt("inside", n);
      expect(((b - a) + (d - c)) / (2 * (n - 1))).toBeCloseTo(SNAP.pitch_mm, 9);
      expect(((b - a) - (d - c)) / 2).toBeCloseTo(SNAP.rim_mm, 9);
    }
    for (const s of STEPS) expect(jawsSvg(s.field, s.hint, 10, null)).toMatch(/^<svg class="jaws"/);
    // The calipers are open by that much, in the drawing's mm.
    const open = (svg: string) => Number(svg.match(/data-part="moving" transform="translate\(([\d.]+) 0\)"/)![1]);
    for (const n of [2, 4, 10]) {
      for (const field of ["outside", "inside"] as const) {
        const [a, b] = jawsAt(field, n);
        expect(open(jawsSvg(field, "x", n, null)), `${field}, ${n} rims`).toBeCloseTo(b - a, 1);
      }
    }
    expect(open(jawsSvg("widths", "x", 10, null))).toBeCloseTo(2 * SNAP.half_width_mm, 1);
    // More rims than there is room for at that size: drawn smaller, as wide as ten.
    for (const n of [11, 13, MAX_RIMS]) expect(open(jawsSvg("outside", "x", n, null))).toBeCloseTo(open(jawsSvg("outside", "x", 10, null)), 1);
  });

  it("numbers the rims, up to as many as have room", () => {
    const numbers = (n: number) => [...jawsSvg("outside", "x", n, null).split('data-part="rims"')[1]!.matchAll(/>(\d+)</g)].map((m) => Number(m[1]));
    expect(numbers(12)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(numbers(40)).toEqual([]);
  });

  it("shows what is typed on the calipers' display, and nothing until then", () => {
    const reading = (r: number | null) => jawsSvg("outside", "x", 10, r).match(/data-reading="([^"]*)"/)![1];
    expect(reading(125.16)).toBe("125.16");
    expect(reading(8.9)).toBe("8.90");
    expect(reading(null)).toBe("");
    expect(reading(9999.99)).toBe("9999.99");
    expect(reading(9999.999)).toBe("----");                      // more than its six digits
    // The digits are segments: 2 for the 1s, 5 for 2 and 5, 6 for the 6, and the point.
    const lit = (r: number | null) => (jawsSvg("outside", "x", 10, r).match(/<path d="([^"]*)" fill="#1d262c"/)![1]!.match(/Z/g) ?? []).length;
    expect(lit(125.16)).toBe(2 + 5 + 5 + 1 + 2 + 6);
    expect(lit(null)).toBe(0);
  });
});
