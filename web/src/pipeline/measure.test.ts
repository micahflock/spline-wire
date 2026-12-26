// measure.ts's warnings on the golden scenes' snap-fit renders with the pin
// count changed; what it makes of each photo as it is, golden.test.ts holds to
// Python's.

import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { measureDetections } from "./measure";
import type { ChainSpec, Fiducial } from "./types";

interface Scene { id: string; size: [number, number]; focal_px: number; fiducials: number[][]; runs: { spec: ChainSpec }[] }

const { scenes } = JSON.parse(
  gunzipSync(readFileSync(new URL("./golden/scenes.json.gz", import.meta.url))).toString("utf-8"),
) as { scenes: Scene[] };

const fiducials = (rows: number[][]): Fiducial[] => rows.map(([cx, cy, major, minor, contrast, polarity, surround, angle]) => ({
  center_px: [cx!, cy!], outer_axes_px: [major!, minor!], inner_axes_px: [0, 0], angle_deg: angle!,
  residual_px: 0, contrast: contrast!, polarity: polarity!, surround: surround!,
}));

describe("a pin count below the chain's", () => {
  const snap = scenes.filter((s) => s.id.startsWith("snap-"));

  it.each([1, 2])("is a warning on every render, %i too low", (fewer) => {
    expect(snap).toHaveLength(24);
    for (const s of snap) {
      const spec = s.runs[0]!.spec;
      const count = (n: number) => measureDetections(fiducials(s.fiducials), s.size, { ...spec, n_pins: n }, s.focal_px, "inside").warnings;
      expect(count(spec.n_pins), s.id).toEqual([]);
      expect(count(spec.n_pins - fewer).filter((w) => w.startsWith("the chain seems to go on past its end")), s.id).toHaveLength(1);
    }
  });
});
