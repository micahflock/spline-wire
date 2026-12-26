// detect.ts against splinelink/detect.py.
//
// Always: two small photos committed with Python's detections
// (golden/detect.json.gz, web/scripts/golden_detect.py): the same fiducials in
// the same order, every field.
//
// With SPLINELINK_FULL_GOLDEN=1 and the renders cached in out/ (by
// experiments/cv_benchmark.py and web/scripts/golden.py): all 191 scenes of
// golden/scenes.json.gz from pixels to curve, the TypeScript detections then
// measured by measure.ts and compared with Python's measurements. About 8
// minutes; it prints how many scenes agree and the largest differences.

import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import type { Problem, Remark } from "../core/remarks";
import { Claims, detectFiducials } from "./detect";
import { PipelineError } from "./errors";
import { readGrayPng } from "./golden/png";
import { measureDetections } from "./measure";
import type { Vec2 } from "./numeric";
import type { ChainSpec, Fiducial, Side } from "./types";

const read = (name: string) =>
  JSON.parse(gunzipSync(readFileSync(new URL(`./golden/${name}`, import.meta.url))).toString("utf-8"));

const PX = 1e-6;

function expectSameFiducials(got: Fiducial[], want: Fiducial[]): number {
  expect(got.length).toBe(want.length);
  let worst = 0;
  got.forEach((g, i) => {
    const w = want[i]!;
    expect(g.polarity).toBe(w.polarity);
    for (const [a, b] of [[g.center_px, w.center_px], [g.outer_axes_px, w.outer_axes_px], [g.inner_axes_px, w.inner_axes_px]] as const) {
      worst = Math.max(worst, Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
    }
    // The outline's stretch and which way it goes (rectify.ts reads the camera's tilt from it); the angle alone means little on a near circle.
    const [a, b] = [g, w].map((f) => {
      const size = Math.log(f.outer_axes_px[0] / f.outer_axes_px[1]), twice = (f.angle_deg * Math.PI) / 90;
      return [size * Math.cos(twice), size * Math.sin(twice)] as const;
    }) as [readonly [number, number], readonly [number, number]];
    expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(1e-6);
    expect(Math.abs(g.contrast - w.contrast)).toBeLessThan(1e-3);
    expect(Math.abs(g.surround - w.surround)).toBeLessThan(1e-3);
  });
  expect(worst).toBeLessThan(PX);
  return worst;
}

describe("detection against Python, committed photos", () => {
  for (const rec of read("detect.json.gz") as { photo: string; chain: ChainSpec; fiducials: Fiducial[] }[]) {
    it(rec.photo, () => {
      const img = readGrayPng(new URL(`./golden/${rec.photo}`, import.meta.url));
      expectSameFiducials(detectFiducials(img, rec.chain), rec.fiducials);
    }, 60000);
  }
});

interface Run {
  name: string; spec: ChainSpec; focal_px: number | null; side: Side | Vec2; error?: Problem | string;
  result?: { indices: number[]; pins_mm: Vec2[]; contacts_mm: Vec2[]; warnings: Remark[] };
}
interface Scene { id: string; size: [number, number]; fiducials: number[][]; runs: Run[] }

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const full = env.SPLINELINK_FULL_GOLDEN === "1";

describe.skipIf(!full)("from pixels to curve, all scenes (SPLINELINK_FULL_GOLDEN=1)", () => {
  it("matches Python on every cached render", () => {
    const scenes = (read("scenes.json.gz") as { scenes: Scene[] }).scenes;
    let photos = 0, sameDetections = 0, runs = 0, sameRuns = 0, worstPx = 0, worstMm = 0, ms = 0;
    const differ: string[] = [];
    for (const sc of scenes) {
      const path = new URL(sc.id.startsWith("snap")
        ? `../../../out/golden-snap/${sc.id}.png` : `../../../out/cv-benchmark/dot/${sc.id}.png`, import.meta.url);
      if (!existsSync(path)) continue;
      photos++;
      const img = readGrayPng(path);
      const t0 = performance.now();
      const got = detectFiducials(img, sc.runs[0]!.spec);
      ms = Math.max(ms, performance.now() - t0);
      const want = sc.fiducials;
      let worst = got.length === want.length ? 0 : Infinity;
      if (worst === 0) {
        got.forEach((f, i) => {
          const w = want[i]!;
          worst = Math.max(worst, Math.abs(f.center_px[0] - w[0]!), Math.abs(f.center_px[1] - w[1]!),
            Math.abs(f.outer_axes_px[0] - w[2]!), Math.abs(f.outer_axes_px[1] - w[3]!));
          if (f.polarity !== w[5]) worst = Infinity;
        });
      }
      if (worst < PX) sameDetections++;
      else differ.push(`${sc.id}: ${got.length} against ${want.length} fiducials, worst ${worst.toExponential(1)} px`);
      if (Number.isFinite(worst)) worstPx = Math.max(worstPx, worst);
      for (const run of sc.runs) {
        runs++;
        let m;
        try {
          m = measureDetections(got, sc.size, run.spec, run.focal_px, run.side);
        } catch (err) {
          if (!(err instanceof PipelineError)) throw err;
          if (JSON.stringify(err.problem ?? err.message) === JSON.stringify(run.error)) sameRuns++;
          else differ.push(`${sc.id} ${run.name}: error ${err.message}`);
          continue;
        }
        const r = run.result;
        if (!r || m.order.indices.join() !== r.indices.join() || JSON.stringify(m.warnings) !== JSON.stringify(r.warnings)) {
          differ.push(`${sc.id} ${run.name}: chain or warnings differ`);
          continue;
        }
        let d = 0;
        m.rectification.pins_mm.forEach((p, i) => (d = Math.max(d, Math.hypot(p[0] - r.pins_mm[i]![0], p[1] - r.pins_mm[i]![1]))));
        m.contacts_mm.forEach((p, i) => (d = Math.max(d, Math.hypot(p[0] - r.contacts_mm[i]![0], p[1] - r.contacts_mm[i]![1]))));
        worstMm = Math.max(worstMm, d);
        // random-063's marks are no chain, so no plane fits them and the solver stops where it may (golden.test.ts).
        if (d < (sc.id === "random-063" ? 1e-2 : 1e-4)) sameRuns++;
        else differ.push(`${sc.id} ${run.name}: ${d.toExponential(1)} mm`);
      }
    }
    console.log(`[detect] ${photos} photos: detections identical in ${sameDetections} (worst ${worstPx.toExponential(1)} px); `
      + `${sameRuns} of ${runs} measurements match Python (worst ${worstMm.toExponential(1)} mm); slowest detection ${ms.toFixed(0)} ms`);
    for (const d of differ) console.log(`[detect]   ${d}`);
    expect(photos).toBeGreaterThan(0);
    expect(differ).toEqual([]);
  }, 3600000);
});

describe("rims that fill a close-up", () => {
  // Three pins of the snap-fit chain, straight from above, `pitch` px from pin to pin.
  const spec: ChainSpec = {
    pitch_mm: 13, half_width_mm: 4.39, fiducial_mm: 8.79, n_pins: 3, fiducial: "ring", ring_inner_mm: 7.07, max_bend_deg: 110, contact: "round",
    fiducial_shade: "light", gray_channel: "luma",
  };
  function closeUp(pitch: number): { img: { data: Uint8Array; width: number; height: number }; pins: Vec2[] } {
    const width = 1500, height = 900, px = pitch / 13;
    const pins: Vec2[] = [-1, 0, 1].map((k) => [750.3 + k * pitch, 450.6]);
    const data = new Uint8Array(width * height).fill(200);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const link = x > pins[0]![0] && x < pins[2]![0] && Math.abs(y - 450.6) < 3.2 * px;
        const r = Math.min(...pins.map((p) => Math.hypot(x - p[0], y - p[1])));
        const inside = (radius: number) => Math.min(1, Math.max(0, radius - r + 0.5));
        const rim = inside(4.395 * px), hole = inside(3.535 * px);
        data[y * width + x] = Math.round((link ? 45 : 200) * (1 - rim) + 235 * (rim - hole) + 45 * hole);
      }
    }
    return { img: { data, width, height }, pins };
  }

  it.each([200, 420])("finds each once, %i px from pin to pin", (pitch) => {
    const { img, pins } = closeUp(pitch);
    const found = detectFiducials(img, spec);
    // Over ~380 px the rim's band is wider than the threshold window, whose ring inside the band stood in for the hole.
    for (const p of pins) {
      const near = found.filter((f) => Math.hypot(f.center_px[0] - p[0], f.center_px[1] - p[1]) < 1);
      expect(near).toHaveLength(1);
      expect(near[0]!.outer_axes_px[0] / ((8.79 * pitch) / 13)).toBeCloseTo(1, 1);
    }
  });
});

describe("Claims (detect._Claims): a reach that is not finite or covers the photo many times over", () => {
  it("is checked against every point, at once, instead of filling the grid (the audit's H11)", () => {
    const c = new Claims<string>();
    c.add(5, 5, Infinity, "inf");
    c.add(100, 100, 1e7, "huge");          // ~ 4e11 cells if spread
    c.add(Number.NaN, 0, 3, "nan");
    c.add(64, 64, 4, "small");
    expect(c.near(5000, -3, []).sort()).toEqual(["huge", "inf", "nan"]);
    expect(c.near(64, 64, []).sort()).toEqual(["huge", "inf", "nan", "small"]);
    expect(c.near(Number.NaN, 1, ["a", "b"])).toEqual(["a", "b"]);
  });
});

