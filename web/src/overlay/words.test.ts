import { describe, expect, it } from "vitest";
import { followChain } from "./trace";
import type { CoachState } from "./types";
import { ARROW_DETAIL, countWords, GLARE_ARROW_DETAIL, PROBLEM_WORDS, pinsText, sayFor } from "./words";

const state = (s: Partial<CoachState>): CoachState =>
  ({ phase: "adjusting", problems: [], hold: 0, pinsFound: 11, pinsExpected: 13, arrow: null, ...s });
const ready = { engineReady: true };

describe("what the camera view says", () => {
  it("names the most important problem in a person's words", () => {
    expect(sayFor(state({ problems: ["too-far", "moving"] }), ready).title).toBe("Move closer");
    expect(sayFor(state({ problems: ["moving"] }), ready).title).toBe("Hold still");
    expect(sayFor(state({ problems: ["tilted"] }), ready).title).toBe("Tilted too far");
    expect(sayFor(state({ problems: ["pins-missing"] }), ready).title).toBe("Some rims can't be read");
    expect(sayFor(state({ problems: ["blurred"] }), ready).title).toBe("Too blurry");
    expect(sayFor(state({ phase: "searching", problems: ["no-chain"] }), ready)).toEqual({ title: "Point the camera at the chain", detail: "" });
    for (const w of Object.values(PROBLEM_WORDS)) expect(w.title.length).toBeLessThan(40);
  });

  it("says hold still while the ring fills, and what it is waiting for", () => {
    expect(sayFor(state({ phase: "steady", hold: 0.5 }), ready)).toEqual({ title: "Hold still…", detail: "" });
    expect(sayFor(state({ phase: "capture" }), ready).title).toBe("Taking the photo…");
    expect(sayFor(state({ problems: [] }), ready).title).toBe("Hold still…");      // a problem not shown yet
    expect(sayFor(state({}), { engineReady: false }).title).toMatch(/engine/);
  });

  it("says to move the phone aside for the torch's glare, pointing to the arrow when there is one", () => {
    expect(sayFor(state({ problems: ["glare", "pins-missing"] }), ready)).toEqual(PROBLEM_WORDS.glare);
    const arrow = { dir: [0, -1] as [number, number], tiltDeg: 16, glare: true };
    expect(sayFor(state({ problems: ["glare"], arrow }), ready)).toEqual({ title: PROBLEM_WORDS.glare.title, detail: GLARE_ARROW_DETAIL });
  });

  it("points to the arrow when the phone is tilted and there is one", () => {
    expect(sayFor(state({ problems: ["tilted"] }), ready)).toEqual(PROBLEM_WORDS.tilted);
    const arrow = { dir: [0, 1] as [number, number], tiltDeg: 30 };
    expect(sayFor(state({ problems: ["tilted"], arrow }), ready)).toEqual({ title: PROBLEM_WORDS.tilted.title, detail: ARROW_DETAIL });
    expect(sayFor(state({ problems: ["moving"], arrow }), ready)).toEqual(PROBLEM_WORDS.moving);
  });

  it("names both counts when the one in view is steady and not the one set, and which to change", () => {
    const fewer = sayFor(state({ problems: ["pins-fewer", "tilted"], pinsFound: 13, pinsExpected: 15 }), ready);
    expect(fewer).toEqual(countWords(13, 15));
    expect(fewer.title).toBe("13 pins found, but Pins is set to 15");
    expect(fewer.detail).toBe("If the chain has 13 pins, tap outside the picture and set Pins to 13. Otherwise, shade the chain with your hand to block glare.");
    const extra = sayFor(state({ problems: ["pins-extra"], pinsFound: 14 }), ready);
    expect(extra.title).toBe("14 pins found, but Pins is set to 13");
    expect(extra.detail).toBe("If the chain has 14 pins, tap outside the picture and set Pins to 14. Otherwise, move the chain away from anything beside its ends.");
    expect(pinsText(state({ problems: ["pins-extra"], pinsFound: 14 }))).toBe("14/13");
  });

  it("counts pins found of the chain's, none while searching", () => {
    expect(pinsText(state({}))).toBe("11/13");
    expect(pinsText(state({ phase: "searching", pinsFound: 0 }))).toBe("0/13");
    expect(pinsText(state({ phase: "searching", pinsFound: 2 }))).toBe("0/13");
    expect(pinsText(state({ phase: "searching", pinsFound: 0, pinsExpected: 0 }))).toBe("");
  });
});

describe("the trace over the video", () => {
  it("follows the current frame's blobs, and keeps pins without one close by", () => {
    const chain: [number, number][] = [[0, 0], [100, 0], [200, 0], [300, 0]];
    const blob = (x: number, y: number) => ({ x, y, d: 10, contrast: 50, sharpness: 1 });
    const now = followChain(chain, [blob(8, 3), blob(108, 2), blob(250, 60), blob(500, 500)]);
    expect(now).toEqual([[8, 3], [108, 2], [200, 0], [300, 0]]);  // more than half a link from any pin
    expect(followChain([], [blob(0, 0)])).toEqual([]);
  });
});
