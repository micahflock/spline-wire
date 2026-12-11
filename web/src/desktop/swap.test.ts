// swap.ts: the desktop's Swap side against the phone's. The phone swaps by
// measuring the photo again with the other side (PhotoSession.measure); the
// desktop works the other side out from the curve alone. Checked on the
// golden photos (pipeline/golden/session.json.gz): each document's own side
// rebuilt exactly (so the contact and the gaps are found), and each photo
// measured on both sides by the session, the desktop's swap of one equal to
// the session's other (missing pins, both contacts, a side picked in the photo).

import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import type { MeasureOptions, MeasurementDocument } from "../core/types";
import { readGrayPng, readRgbaPng } from "../pipeline/golden/png";
import { grayFromRgba } from "../pipeline/decode";
import { PhotoSession } from "../pipeline/session";
import type { GrayChannel } from "../pipeline/types";
import { CURVE_VERSION, type Curve, type Point } from "../relay/messages";
import { contactOf, gapsOf, SAME_MM, swapped, swappedFiles } from "./swap";

interface Case { photo: string; options: MeasureOptions; document: MeasurementDocument }

const cases = (JSON.parse(
  gunzipSync(readFileSync(new URL("../pipeline/golden/session.json.gz", import.meta.url))).toString("utf-8"),
) as Case[]).filter((c) => c.document.ok);

/** A document as the phone sends it (phone/send.ts: the curve's points and pins). */
function curveOf(doc: MeasurementDocument, chain: MeasureOptions["chain"]): Curve {
  const r = doc.result!;
  return {
    v: CURVE_VERSION, id: "c", rev: 1, measured_at: "2026-11-30T12:00:00Z", photo: "p.jpg",
    chain: { name: "test", pitch_mm: chain.pitch_mm ?? 10, half_width_mm: chain.half_width_mm, n_pins: chain.n_pins },
    points_mm: doc.curve!.points as Point[], pins_mm: doc.curve!.pins as Point[], object_side: r.object_side,
    warnings: r.warnings, notes: r.notes,
    diagnostics: { focal_source: "override", focal_35mm: 26, tilt_deg: 0, missing_pins: r.missing_pins, link_residual_rms_mm: 0, link_residual_max_mm: 0 },
  };
}

function photoGray(photo: string, channel: GrayChannel) {
  const url = new URL(`../pipeline/golden/${photo}`, import.meta.url);
  if (photo !== "photo-snap-orange.png") return readGrayPng(url);
  const rgba = readRgbaPng(url);
  return grayFromRgba(rgba.data, rgba.width, rgba.height, channel);
}

function near(got: readonly Point[], want: readonly Point[], tol: number): void {
  expect(got.length).toBe(want.length);
  const worst = Math.max(...got.map((p, i) => Math.hypot(p[0] - want[i]![0], p[1] - want[i]![1])));
  expect(worst).toBeLessThanOrEqual(tol);
}

describe("swap.ts", () => {
  it("rebuilds every golden curve's own side: its contact and its gaps found", () => {
    let gapped = 0;
    for (const c of cases) {
      const curve = curveOf(c.document, c.options.chain);
      const how = contactOf(curve);
      expect(how, `${c.photo}`).not.toBeNull();
      expect(how!.gaps.length).toBe(c.document.result!.missing_pins);
      if (how!.gaps.length) gapped++;
      // The snap-fit chain's round contact; the O-ring chain's edges where some link is bent toward the object.
      if (c.options.chain.contact === "round") expect(how!.round).toBe(true);
    }
    expect(gapped).toBeGreaterThan(0);
  });

  it("swaps as the phone does: the session's other side, on every golden photo", () => {
    let compared = 0;
    for (const c of cases) {
      const side = c.document.result!.object_side;
      const other = side === "inside" ? "outside" : "inside";
      const channel = (c.options.chain.gray_channel ?? "luma") as GrayChannel;
      const s = new PhotoSession(c.photo, photoGray(c.photo, channel), null, c.document.info, channel);
      const mine = s.measure(c.options);
      const theirs = s.measure({ ...c.options, side: other });
      expect(mine.ok, `${c.photo}: ${mine.error}`).toBe(true);
      expect(theirs.ok, `${c.photo}: ${theirs.error}`).toBe(true);
      const got = swapped(curveOf(mine, c.options.chain));
      expect(got, `${c.photo}`).not.toBeNull();
      expect(got!.object_side).toBe(other);
      near(got!.points_mm, theirs.curve!.points as Point[], SAME_MM);
      compared++;
    }
    expect(compared).toBeGreaterThanOrEqual(19);
  }, 120000);

  it("finds every gap where half the steps are gaps, as order.py's local rule does (the audit's item 7)", () => {
    // Pins on a line, 13 mm apart, with every other pin of some stretches missing:
    // steps 1,2,2,1,2,2,1,2,2 links. A median over the whole curve is 2 links: no gap at all.
    const at = [0, 1, 3, 5, 6, 8, 10, 11, 13, 15];
    const pins = at.map((x): Point => [13 * x, 0]);
    expect(gapsOf(pins)).toEqual([1, 2, 4, 5, 7, 8]);
  });

  it("swaps back to the curve's own points", () => {
    const c = cases.find((k) => k.document.result!.missing_pins > 0)!;
    const curve = curveOf(c.document, c.options.chain);
    const twice = swapped(swapped(curve)!)!;
    expect(twice.object_side).toBe(curve.object_side);
    near(twice.points_mm, curve.points_mm, SAME_MM);
  });

  it("refuses a curve it cannot rebuild (another half width, points moved)", () => {
    const curve = curveOf(cases[0]!.document, cases[0]!.options.chain);
    expect(swapped({ ...curve, chain: { ...curve.chain, half_width_mm: curve.chain.half_width_mm + 0.5 } })).toBeNull();
    expect(swapped({ ...curve, points_mm: curve.points_mm.slice(1) })).toBeNull();
    expect(swapped({ ...curve, pins_mm: curve.pins_mm.slice(0, 1) })).toBeNull();
  });

  it("finds gaps longer than 1.5 links, a link being the local median step", () => {
    expect(gapsOf([[0, 0], [10, 0], [30, 0], [40, 0], [60, 0]])).toEqual([1, 3]);
    // 1.6 links beside steps of 1 and 2: the local link is 1.3, so not a gap (order.py's rule).
    expect(gapsOf([[0, 0], [10, 0], [30, 0], [40, 0], [56, 0]])).toEqual([1]);
    expect(gapsOf([[0, 0], [10, 0], [24.9, 0]])).toEqual([]);
    expect(gapsOf([[0, 0], [3, 0], [9, 0], [12, 0]])).toEqual([1]);
    expect(gapsOf([[0, 0]])).toEqual([]);
  });

  it("makes the files from the swapped points, without the JSON", () => {
    const curve = swapped(curveOf(cases[0]!.document, cases[0]!.options.chain))!;
    const f = swappedFiles(curve);
    expect(Object.keys(f).sort()).toEqual(["csv", "dxf", "fusion_csv", "svg"]);
    expect(f.csv!.split("\r\n").length).toBe(curve.points_mm.length + 2);
    expect(f.svg).toContain(`<g id="curve-points"`);
  });
});
