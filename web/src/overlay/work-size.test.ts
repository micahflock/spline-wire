import { describe, expect, it } from "vitest";
import { AUTO, WORK_SIZE_CHOICES, WORK_SIZES, WorkSizer, isWorkSize, regionLine } from "./work-size";

describe("work size", () => {
  it("is standard (scale 1) unless chosen, and fixed sizes never change", () => {
    expect(WORK_SIZES.standard).toBe(1);
    const standard = new WorkSizer();
    expect(standard.chosen).toBe("standard");
    expect(standard.scale).toBe(1);
    for (const size of ["standard", "small", "smaller"] as const) {
      const w = new WorkSizer(size);
      for (let i = 0; i < 50; i++) expect(w.observe(500)).toBe(false);    // however slow
      expect(w.current).toBe(size);
      expect(w.scale).toBe(WORK_SIZES[size]);
    }
    expect(WORK_SIZES.small).toBeLessThan(1);
    expect(WORK_SIZES.smaller).toBeLessThan(WORK_SIZES.small);
  });

  it("knows its choices", () => {
    expect(WORK_SIZE_CHOICES).toEqual(["standard", "small", "smaller", "auto"]);
    for (const c of WORK_SIZE_CHOICES) expect(isWorkSize(c)).toBe(true);
    for (const c of ["", "tiny", 1, null, undefined]) expect(isWorkSize(c)).toBe(false);
  });

  it("auto: standard on a fast phone, a step down for each run of slow frames, never back up", () => {
    const fast = new WorkSizer("auto");
    expect(fast.current).toBe("standard");
    // The iPhone: tracked ~3 ms, the scan's regions ~10-15 ms.
    for (let i = 0; i < 200; i++) fast.observe(i % 5 === 0 ? 15 : 3);
    expect(fast.current).toBe("standard");
    expect(fast.steps).toBe(0);

    const slow = new WorkSizer("auto");
    const steps: boolean[] = [];
    for (let i = 0; i < AUTO.frames - 1; i++) steps.push(slow.observe(400));
    expect(slow.current).toBe("standard");                 // not before AUTO.frames frames
    steps.push(slow.observe(400));
    expect(steps.indexOf(true)).toBe(AUTO.frames - 1);
    expect(slow.current).toBe("small");
    expect(slow.scale).toBe(WORK_SIZES.small);
    // Judged again on frames at the new size.
    for (let i = 0; i < AUTO.frames - 1; i++) expect(slow.observe(400)).toBe(false);
    expect(slow.observe(400)).toBe(true);
    expect(slow.current).toBe("smaller");
    for (let i = 0; i < 100; i++) expect(slow.observe(400)).toBe(false);   // the smallest
    for (let i = 0; i < 100; i++) slow.observe(1);                         // fast again: stays
    expect(slow.current).toBe("smaller");
    expect(slow.steps).toBe(2);
  });

  it("auto: counts only tracked frames, and a few slow ones among fast ones do not step it down", () => {
    const w = new WorkSizer("auto");
    for (let i = 0; i < 100; i++) w.observe(5 * AUTO.slowMs, false);    // the scan's larger regions
    expect(w.current).toBe("standard");
    for (let i = 0; i < 100; i++) w.observe(i % 3 === 0 ? 5 * AUTO.slowMs : AUTO.slowMs / 2);
    expect(w.current).toBe("standard");
    for (let i = 0; i < 100; i++) w.observe(NaN);
    expect(w.current).toBe("standard");
  });

  it("says itself on the camera view's info line", () => {
    expect(new WorkSizer().text).toBe("work standard");
    expect(new WorkSizer("small").text).toBe(`work small ×${WORK_SIZES.small}`);
    expect(new WorkSizer("smaller").text).toBe(`work smaller ×${WORK_SIZES.smaller}`);
    const auto = new WorkSizer("auto");
    expect(auto.text).toBe("work auto: standard");
    for (let i = 0; i < AUTO.frames; i++) auto.observe(1000);
    expect(auto.text).toBe(`work auto: small ×${WORK_SIZES.small}`);
    expect(regionLine("track 722×605", "work standard")).toBe("region track 722×605, work standard");
    expect(regionLine("", "work auto: standard")).toBe("region –, work auto: standard");
    expect(regionLine("", "")).toBe("region –");
  });
});
