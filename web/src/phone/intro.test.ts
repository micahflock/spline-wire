// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { isCodeLink, showsIntro, type IntroInput } from "./intro";

const fresh: IntroInput = { past: false, chain: false, paired: false, curves: 0 };

describe("the opening on the phone", () => {
  it("is for a phone with no chain set, no paired computer and no curves", () => {
    expect(showsIntro(fresh)).toBe(true);
    expect(showsIntro({ ...fresh, chain: true })).toBe(false);
    expect(showsIntro({ ...fresh, paired: true })).toBe(false);
    expect(showsIntro({ ...fresh, curves: 1 })).toBe(false);
  });

  it("is over once the person has gone on to setup", () => {
    expect(showsIntro({ ...fresh, past: true })).toBe(false);
  });

  it("waits for the stored curves only when they decide it", () => {
    expect(showsIntro({ ...fresh, curves: null })).toBeNull();
    expect(showsIntro({ ...fresh, curves: null, paired: true })).toBe(false);
    expect(showsIntro({ ...fresh, curves: null, past: true })).toBe(false);
  });

  it("is skipped by the link of a chain card or a pairing code, readable or not", () => {
    for (const hash of ["#cal=1;base=snap;p=12.94;k=l", "#pair=AAAAAAAAAAAAAAAAAAAAAA", "#pair=AAAAAAAAAAAAAAAAAAAAAA&use=1;p=1", "#cal=damaged"]) {
      expect(isCodeLink(`https://splinelink.com/phone/${hash}`), hash).toBe(true);
    }
    for (const rest of ["", "#", "?debug", "#calibrate", "?cal=1#settings"]) expect(isCodeLink(`https://splinelink.com/phone/${rest}`), rest).toBe(false);
  });
});
