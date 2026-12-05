// trace.ts: decide() is the comparison it is given, NaN included; a traced
// measurement is the same measurement, with every stage and decision recorded.

import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import type { MeasureOptions, MeasurementDocument } from "../core/types";
import { readGrayPng } from "./golden/png";
import { PhotoSession } from "./session";
import { decide, key, stage, traced, tracing, type Op } from "./trace";

describe("decide", () => {
  const values = [-1, 0, 0.5, 1, Infinity, -Infinity, NaN];
  const ops: [Op, (a: number, b: number) => boolean][] = [
    ["<", (a, b) => a < b], ["<=", (a, b) => a <= b], [">", (a, b) => a > b], [">=", (a, b) => a >= b],
  ];
  it("returns the comparison, traced or not", () => {
    for (const [op, f] of ops) {
      for (const a of values) {
        for (const b of values) {
          expect(decide("s", "n", [], a, op, b, "px")).toBe(f(a, b));
          expect(traced(() => decide("s", "n", [], a, op, b, "px")).result).toBe(f(a, b));
        }
      }
    }
  });

  it("records only inside traced(), and keeps what keep says", () => {
    expect(tracing()).toBe(false);
    expect(key(1.4, 2.6)).toEqual([]);
    const { trace } = traced(() => {
      expect(tracing()).toBe(true);
      decide("a", "x", key(1.4, 2.6), 3, "<", 4, "px");
      decide("a", "x", key(7), 9, "<", 4, "px");
      stage("a.end", () => ({ done: true }));
    }, { keep: (d) => d.result });
    expect(tracing()).toBe(false);
    expect(trace.decisions).toEqual([{ stage: "a", name: "x", key: [1, 3], value: 3, op: "<", threshold: 4, unit: "px", result: true }]);
    expect(trace.counts.get("a/x")).toEqual({ made: 2, true: 1, kept: 1 });
    expect(trace.stages).toEqual([{ stage: "a.end", data: { done: true } }]);
  });
});

describe("a traced measurement", () => {
  const cases = JSON.parse(gunzipSync(readFileSync(new URL("./golden/session.json.gz", import.meta.url))).toString("utf-8")) as
    { photo: string; options: MeasureOptions; document: MeasurementDocument }[];
  const c = cases.find((k) => k.photo === "photo-snap-07.png" && k.document.ok)!;
  const fresh = () => new PhotoSession(c.photo, readGrayPng(new URL(`./golden/${c.photo}`, import.meta.url)), null, c.document.info);

  it("is the same measurement, each stage recorded", () => {
    const plain = fresh().measure(c.options);
    const { result, trace } = traced(() => fresh().measure(c.options), { timings: true });
    expect(result).toEqual(plain);
    const stages = new Set(trace.stages.map((s) => s.stage));
    for (const s of ["detect.mask", "detect.candidates", "detect.fiducials", "session", "order.polarity", "order.chain",
      "rectify", "measure.round", "measure.result"]) expect(stages.has(s), s).toBe(true);
    expect(trace.stages.every((s) => typeof s.ms === "number")).toBe(true);
    const names = new Set(trace.decisions.map((d) => d.stage));
    for (const s of ["detect", "refine", "order", "rectify", "measure", "contact"]) expect(names.has(s), s).toBe(true);
  });
});
