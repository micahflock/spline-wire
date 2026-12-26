import { describe, expect, it } from "vitest";
import { SCHEMA, type MeasurementDocument } from "../core/types";
import { NAMED, OTHER, TRIALS, coloursFor, coloursText, findColours, namedKey, type Colours } from "./colours";

const doc = (ok: boolean, pins = 13, missing = 0): MeasurementDocument => ({
  schema: SCHEMA, name: "p.jpg", info: {} as MeasurementDocument["info"], ok, error: ok ? null : { message: "No chain found", problem: null },
  result: ok ? { pins, missing_pins: missing } as MeasurementDocument["result"] : null, curve: null, view: null,
});

describe("named colours", () => {
  it("names the combinations it knows, and Other for the rest", () => {
    expect(namedKey({ shade: "light", channel: "luma" })).toBe("light");
    expect(namedKey({ shade: "dark", channel: "b" })).toBe("orange");
    expect(namedKey({ shade: "light", channel: "g" })).toBe(OTHER);
    expect(new Set(NAMED.map((n) => `${n.shade}/${n.channel}`)).size).toBe(NAMED.length);   // one name each
    expect(coloursText({ shade: "dark", channel: "b" })).toBe("orange rims on white links");
    expect(coloursText({ shade: "light", channel: "g" })).toBe("light rims on dark links, read through green");
  });
});

describe("colours from filament colours", () => {
  it("reads white on black and black on white in gray", () => {
    expect(coloursFor("white", "black")).toMatchObject({ shade: "light", channel: "luma", weak: false });
    expect(coloursFor("black", "white")).toMatchObject({ shade: "dark", channel: "luma", weak: false });
  });
  it("reads orange on off-white through blue, dark: what experiments/colour_channel measured", () => {
    expect(coloursFor("orange", "natural")).toMatchObject({ shade: "dark", channel: "b", weak: false });
    expect(coloursFor("orange", "white")).toMatchObject({ shade: "dark", channel: "b" });
  });
  it("says when the two are too close to rely on", () => {
    expect(coloursFor("white", "natural").weak).toBe(true);
    expect(coloursFor("white", "white")).toMatchObject({ contrast: 0, weak: true });
  });
  it("refuses a colour it doesn't know", () => {
    expect(() => coloursFor("plaid", "white")).toThrow("plaid");
  });
});

describe("colours from a photo", () => {
  const current: Colours = { shade: "light", channel: "luma" };
  it("tries every other reading, gray first, and stops at the first that finds the whole chain", async () => {
    const tried: string[] = [];
    const found = await findColours(async (c) => {
      tried.push(`${c.shade}/${c.channel}`);
      return doc(c.shade === "dark" && c.channel === "b");
    }, current, 13);
    expect(found?.colours).toEqual({ shade: "dark", channel: "b" });
    expect(tried).toEqual(["dark/luma", "light/b", "dark/b"]);
    expect(TRIALS).toHaveLength(8);
  });
  it("else keeps the reading that found most pins, else none", async () => {
    const most = await findColours(async (c) => (c.channel === "g" ? doc(true, 12, 1) : c.channel === "r" ? doc(true, 10, 3) : doc(false)), current, 13);
    expect(most?.colours.channel).toBe("g");
    expect(await findColours(async () => doc(false), current, 13)).toBeNull();
  });
  it("does not stop at a gap-free part of the chain: 6 of 13 pins is not the whole chain (the audit's item 1)", async () => {
    const tried: string[] = [];
    const found = await findColours(async (c) => {
      tried.push(`${c.shade}/${c.channel}`);
      return c.channel === "luma" ? doc(true, 6, 0) : c.channel === "b" && c.shade === "light" ? doc(true, 13, 0) : doc(false);
    }, current, 13);
    expect(found?.colours).toEqual({ shade: "light", channel: "b" });
    expect(tried).toEqual(["dark/luma", "light/b"]);
  });
});
