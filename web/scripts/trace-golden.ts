// A trace of the TypeScript engine (src/pipeline/trace.ts) over the golden
// inputs, written to one gzipped JSON: every decision near its threshold and
// what each stage ended with, for each of
//   - the committed photos, under each of golden/session.json.gz's options
//     (edits and failures included), each in a fresh session;
//   - the committed photos of golden/detect.json.gz, detection alone;
//   - every run of golden/scenes.json.gz, from the scene's fiducial list
//     (no pixels: from ordering on);
//   - any other photos given by path (8-bit gray, RGB or RGBA PNG), measured
//     with the options file given before them.
// It is a debugging aid, and a reference for checking another implementation
// of the engine stage by stage against this one.
//
// Run from web/:
//   npx vite-node scripts/trace-golden.ts -- --out trace.json.gz \
//     [--all] [--options options.json] [--photo photo.png]...
//
// --options: a measurement's options as the pages send them (the "options"
// of a golden/session.json.gz case: chain, focal_override_35mm, side,
// edits...), for the --photo arguments after it. --all keeps every decision;
// by default a decision is kept when it is within its unit's band below of
// its threshold, and the rest are only counted. The file is the same, byte
// for byte, for the same engine and inputs.

import { readFileSync, writeFileSync } from "node:fs";
import { basename } from "node:path";
import { gzipSync, gunzipSync } from "node:zlib";
import type { MeasureOptions, MeasurementDocument } from "../src/core/types";
import { grayFromRgba } from "../src/pipeline/decode";
import { detectFiducials } from "../src/pipeline/detect";
import { PipelineError } from "../src/pipeline/errors";
import { readGrayPng, readRgbaPng } from "../src/pipeline/golden/png";
import { measureDetections } from "../src/pipeline/measure";
import type { Vec2 } from "../src/pipeline/numeric";
import { PhotoSession } from "../src/pipeline/session";
import { traced, type Decision, type Trace, type Unit } from "../src/pipeline/trace";
import type { ChainSpec, Fiducial, GrayChannel, Side } from "../src/pipeline/types";

/** How near its threshold a decision must be to be kept: absolute, or
 * relative to the threshold for ratio and cost. */
export const BANDS: Record<Unit, number> = {
  px: 0.5, gray: 5, mm: 0.05, deg: 0.5, rad: 0.01, ratio: 0.01, count: 1, cost: 1e-4,
};

function near(d: Decision): boolean {
  const margin = Math.abs(d.value - d.threshold);
  const band = BANDS[d.unit];
  return d.unit === "ratio" || d.unit === "cost" ? margin <= band * Math.abs(d.threshold) : margin <= band;
}

const GOLDEN = new URL("../src/pipeline/golden/", import.meta.url);
const gz = (name: string) => JSON.parse(gunzipSync(readFileSync(new URL(name, GOLDEN))).toString("utf-8"));

interface Args { out: string; all: boolean; photos: { path: string; options: MeasureOptions }[] }

function parseArgs(argv: string[]): Args {
  const args: Args = { out: "", all: false, photos: [] };
  let options: MeasureOptions | null = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    const value = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`${a} needs a value`);
      return v;
    };
    if (a === "--") continue;
    else if (a === "--out") args.out = value();
    else if (a === "--all") args.all = true;
    else if (a === "--options") options = JSON.parse(readFileSync(value(), "utf-8")) as MeasureOptions;
    else if (a === "--photo") {
      if (!options) throw new Error("--photo needs an --options file before it");
      args.photos.push({ path: value(), options });
    } else throw new Error(`unknown argument ${a}`);
  }
  if (!args.out) throw new Error("usage: trace-golden.ts --out trace.json.gz [--all] [--options options.json] [--photo photo.png]...");
  return args;
}

/** A trace as JSON: decisions as [stage, name, key, value, op, threshold, unit, result]. */
function traceJson(t: Trace) {
  return {
    decisions: t.decisions.map((d) => [d.stage, d.name, d.key, d.value, d.op, d.threshold, d.unit, d.result]),
    counts: Object.fromEntries([...t.counts].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([k, c]) => [k, [c.made, c.true, c.kept]])),
    stages: t.stages.map((s) => (s.ms === undefined ? { stage: s.stage, data: s.data } : s)),
  };
}

/** A golden photo as the engine reads it for `channel`: gray PNGs as they are, colour ones converted as decode.ts does. */
function photoGray(path: string | URL, channel: GrayChannel) {
  try {
    return readGrayPng(path);
  } catch {
    const rgba = readRgbaPng(path);
    return grayFromRgba(rgba.data, rgba.width, rgba.height, channel);
  }
}

function channelOf(options: MeasureOptions): GrayChannel {
  const raw = (options.chain as { gray_channel?: string }).gray_channel ?? "luma";
  return (["luma", "r", "g", "b"].includes(raw) ? raw : "luma") as GrayChannel;
}

function sessionCase(photo: string, path: string | URL, options: MeasureOptions, info: MeasurementDocument["info"], keep: TraceKeep) {
  const channel = channelOf(options);
  const s = new PhotoSession(photo, photoGray(path, channel), null, info, channel);
  const { result, trace } = traced(() => s.measure(options), keep);
  return { photo, options, document: result, trace: traceJson(trace) };
}

type TraceKeep = { keep?: (d: Decision) => boolean };

interface Run { name: string; spec: ChainSpec; focal_px: number | null; side: Side | Vec2 }
interface Scene { id: string; size: [number, number]; fiducials: number[][]; runs: Run[] }

function fiducials(rows: number[][]): Fiducial[] {
  return rows.map(([cx, cy, major, minor, contrast, polarity, surround, angle]) => ({
    center_px: [cx!, cy!], outer_axes_px: [major!, minor!], inner_axes_px: [0, 0], angle_deg: angle!,
    residual_px: 0, contrast: contrast!, polarity: polarity!, surround: surround!,
  }));
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  const keep: TraceKeep = args.all ? {} : { keep: near };
  const t0 = performance.now();

  const sessions = (gz("session.json.gz") as { photo: string; options: MeasureOptions; document: MeasurementDocument }[])
    .map((c) => sessionCase(c.photo, new URL(c.photo, GOLDEN), c.options, c.document.info, keep));

  const detections = (gz("detect.json.gz") as { photo: string; chain: ChainSpec }[]).map((c) => {
    const { result, trace } = traced(() => detectFiducials(readGrayPng(new URL(c.photo, GOLDEN)), c.chain), keep);
    return { photo: c.photo, chain: c.chain, fiducials: result, trace: traceJson(trace) };
  });

  const scenes = (gz("scenes.json.gz") as { scenes: Scene[] }).scenes.flatMap((sc) => sc.runs.map((run) => {
    const { result, trace } = traced(() => {
      try {
        const m = measureDetections(fiducials(sc.fiducials), sc.size, run.spec, run.focal_px, run.side);
        return {
          indices: m.order.indices, links: m.order.links, gaps: m.order.gaps, rejected: m.order.rejected,
          pins_mm: m.rectification.pins_mm, focal_px: m.rectification.focal_px, contacts_mm: m.contacts_mm,
          warnings: m.warnings, notes: m.notes,
        };
      } catch (err) {
        if (err instanceof PipelineError) return { error: err.problem ?? err.message };
        throw err;
      }
    }, keep);
    return { scene: sc.id, run: run.name, result, trace: traceJson(trace) };
  }));

  const photos = args.photos.map((p) => {
    const gray = photoGray(p.path, channelOf(p.options));
    const info = { format: "PNG", width: gray.width, height: gray.height, make: null, model: null, focal_mm: null, focal_35mm: null };
    return sessionCase(basename(p.path), p.path, p.options, info as MeasurementDocument["info"], keep);
  });

  const doc = {
    schema: "splinelink/trace@1",
    bands: args.all ? null : BANDS,
    sessions, detections, scenes, photos,
  };
  const json = JSON.stringify(doc);
  const out = gzipSync(json, { level: 9 });
  writeFileSync(args.out, out);
  const decisions = [...sessions, ...detections, ...scenes, ...photos].reduce((n, c) => n + c.trace.decisions.length, 0);
  console.log(`[trace] ${sessions.length} sessions, ${detections.length} detections, ${scenes.length} scene runs, `
    + `${photos.length} photos; ${decisions} decisions kept; ${(json.length / 1e6).toFixed(1)} MB of JSON, `
    + `${(out.length / 1e6).toFixed(1)} MB gzipped, in ${((performance.now() - t0) / 1000).toFixed(1)} s -> ${args.out}`);
}

main();
