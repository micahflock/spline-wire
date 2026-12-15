import { describe, expect, it } from "vitest";
import type { Design } from "../print/calibrate";
import { jawsSvg } from "./jaws";
import { STEPS, back, next, skip, startWizard, typeIn } from "./wizard";

/** The snap-fit preset's numbers, as calibrate.test.ts has them. */
const SNAP: Design = { base: "snap", pitch_mm: 13, half_width_mm: 4.39, rim_mm: 8.79 };

describe("the calibration wizard", () => {
  it("has the calculator's four measurements, in order, the last two skippable", () => {
    expect(STEPS.map((s) => s.label)).toEqual(["Rims spanned", "Outside span, mm", "Inside span, mm", "Widths across the chain, mm"]);
    expect(STEPS.map((s) => s.opt ?? "")).toEqual(["", "", "recommended", "optional"]);
    expect(STEPS.map((s) => s.skippable)).toEqual([false, false, true, true]);
    expect(startWizard().typed.rims).toBe("10");
  });

  it("goes step by step to the owner's numbers (calibrate.test.ts)", () => {
    let w = next(startWizard(), SNAP);
    expect(w.step).toBe(1);
    w = next(typeIn(w, "125.16"), SNAP);
    expect(w.step).toBe(2);
    w = next(typeIn(w, "107.74"), SNAP);
    w = next(typeIn(w, "8.89\n8.91\n8.87"), SNAP);
    expect(w.step).toBe(4);
    expect(w.result).toMatchObject({ ok: true, pitch_mm: 12.94, method: "spans", half_width_mm: 4.45 });
    expect(back(w)).toMatchObject({ step: 3, result: null });
  });

  it("stops on a step with its problem, and goes back to the step a problem is about", () => {
    let w = next(typeIn(startWizard(), "1"), SNAP);
    expect(w).toMatchObject({ step: 0 });
    expect(w.error).toMatch(/whole number, 2 or more/);
    w = next(typeIn(w, "10"), SNAP);
    w = next(w, SNAP);                                          // no outside span yet
    expect(w.step).toBe(1);
    expect(w.error).toMatch(/Type the outside span/);
    // Eleven rims' span typed for ten: the miscount is the rims step's problem.
    w = next(typeIn(w, "138.16"), SNAP);
    expect(w.step).toBe(0);
    expect(w.error).toMatch(/Were there 11 rims\?/);
  });

  it("Skip clears the inside span and the widths: the result from the outside span alone, the design's half width", () => {
    let w = next(startWizard(), SNAP);
    w = next(typeIn(w, "125.16"), SNAP);
    w = typeIn(w, "999");                                        // typed, then skipped
    w = skip(w, SNAP);
    expect(w.step).toBe(3);
    expect(w.typed.inside).toBe("");
    w = skip(w, SNAP);
    expect(w.result).toMatchObject({ method: "outside" });
    expect(w.result?.half_width_mm).toBeUndefined();
    expect(skip({ ...startWizard(), step: 1 }, SNAP).step).toBe(1);   // the outside span can't be skipped
  });

  it("draws where the jaws go for each step", () => {
    for (const s of STEPS) expect(jawsSvg(s.field, s.hint)).toMatch(/^<svg class="jaws"/);
    expect(jawsSvg("outside", "x")).toContain("outside span");
    expect(jawsSvg("inside", "x")).toContain("inside span");
  });
});
