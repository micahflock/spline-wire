import { describe, expect, it } from "vitest";
import { COUNT, CountWatch, extraPins, mode, pastEnds } from "./pin-count";
import type { Blob } from "./types";

const blob = (x: number, y = 0, contrast = 150, d = 30): Blob => ({ x, y, d, contrast, sharpness: 0.9 });
/** `n` pins a pitch (50 px) apart on a gentle arc, from (0, 0). */
const arc = (n: number): Blob[] => {
  const out = [blob(0)];
  for (let k = 1; k < n; k++) out.push(blob(out[k - 1]!.x + 50 * Math.cos(0.15 * k), out[k - 1]!.y + 50 * Math.sin(0.15 * k)));
  return out;
};

describe("pins past the chain's ends", () => {
  it("are found past either end, however many, in order from the end outward", () => {
    const all = arc(13);
    // Ordering stopped at the 10 set, anywhere along the 13.
    for (const from of [0, 1, 3]) {
      const chain = all.slice(from, from + 10);
      for (const c of [chain, [...chain].reverse()]) {
        const past = pastEnds(c, all, 110);
        const [before, after] = c === chain ? [past.before, past.after] : [past.after, past.before];
        expect(before).toEqual(all.slice(0, from).reverse());
        expect(after).toEqual(all.slice(from + 10));
        expect(extraPins(c, past)).toBe(3);
      }
    }
    expect(pastEnds(all, all, 110)).toEqual({ before: [], after: [], any: false });
  });

  it("leaves out what is not like the chain's pins, but says something lies there", () => {
    const chain = arc(13), at = arc(14)[13]!;
    // The end pin's shadow on the owner's clip: contrast 25 by rims of 150. Something much larger; a hexagon nut's hole.
    for (const other of [{ ...at, contrast: 25 }, { ...at, d: 60 }, { ...at, d: 18 }, { ...at, contrast: 400 }]) {
      const past = pastEnds(chain, [...chain, other], 110);
      expect(past).toEqual({ before: [], after: [], any: true });
      expect(extraPins(chain, past)).toBe(0);
    }
    // Two pitches on, half a pitch on, or back beside the chain: not the next pin.
    const end = chain.at(-1)!;
    for (const far of [blob(end.x - 95, end.y + 30), blob(end.x - 12, end.y + 22)]) expect(pastEnds(chain, [...chain, far], 110).any).toBe(false);
    expect(pastEnds(chain, [...chain, at], 110).after).toEqual([at]);          // like them: one more pin
  });

  it("does not count a pin past one end when ordering took a look-alike for the other end's", () => {
    // 13 pins and a faint spot past the last; ordering gave the 13 from the second pin to the spot.
    const pins = arc(13), spot = { ...arc(14)[13]!, contrast: 60 };
    const chain = [...pins.slice(1), spot], past = pastEnds(chain, [...pins, spot], 110);
    expect(past.before).toEqual([pins[0]]);
    expect(extraPins(chain, past)).toBe(0);
  });

  it("does not go round a closed loop", () => {
    const loop = Array.from({ length: 13 }, (_, k) => blob(104 * Math.cos((2 * Math.PI * k) / 13), 104 * Math.sin((2 * Math.PI * k) / 13)));
    expect(pastEnds(loop, loop, 110)).toEqual({ before: [], after: [], any: false });
  });
});

describe("the pin count that holds", () => {
  const feed = (w: CountWatch, from: number, to: number, step: number, n: (k: number) => number) => {
    let out: number | null = null;
    for (let t = from, k = 0; t <= to; t += step, k++) {
      w.add(t, n(k));
      out = w.steady();
    }
    return out;
  };

  it("is given after COUNT.ms of readings that agree, on a fast phone and a slow one", () => {
    expect(feed(new CountWatch(), 0, COUNT.ms - 25, 25, () => 13)).toBeNull();
    expect(feed(new CountWatch(), 0, COUNT.ms, 25, () => 13)).toBe(13);
    // A reading every 1.6 s: four of them.
    expect(feed(new CountWatch(), 0, 3200, 1600, () => 13)).toBeNull();
    expect(feed(new CountWatch(), 0, 4800, 1600, () => 13)).toBe(13);
  });

  it("allows a pin lost now and then, not a count that goes up and down, and follows a change", () => {
    const w = new CountWatch();
    expect(feed(w, 0, 6000, 50, (k) => (k % 9 === 0 ? 12 : 13))).toBe(13);
    expect(feed(new CountWatch(), 0, 6000, 50, (k) => 11 + (k % 3))).toBeNull();
    // Down to the looser share it is kept, not given afresh.
    expect(feed(w, 6050, 12000, 50, (k) => (k % 10 < 7 ? 13 : 12))).toBe(13);
    expect(feed(new CountWatch(), 0, 6000, 50, (k) => (k % 10 < 7 ? 13 : 12))).toBeNull();
    expect(feed(w, 12050, 16000, 50, () => 11)).toBe(11);
    w.clear();
    expect(w.steady()).toBeNull();
  });

  it("mode: the commonest, the larger of two as common", () => {
    expect(mode([1, 2, 2, 3])).toBe(2);
    expect(mode([1, 1, 3, 3])).toBe(3);
    expect(mode([])).toBe(0);
  });
});
