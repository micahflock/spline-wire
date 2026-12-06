// The frames and regions of texture.ts and texture_ab.ts: make_texture_frames.py's
// renders and the real iPhone frame, each with the regions the camera view
// would read from it (the tracked region round the chain; with `scan`, the
// scan's full frame and four quarters).
import { readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { detectBlobs, shapeOf } from "../../web/src/overlay/blobs.ts";
import { RegionTracker, type Region } from "../../web/src/overlay/region.ts";
import { analyse } from "../../web/src/pipeline/live.ts";
import { specFromDict } from "../../web/src/pipeline/chain.ts";
import type { GrayFrame } from "../../web/src/overlay/types.ts";

export interface Case {
  name: string;
  video: GrayFrame;
  /** The pins in video pixels (renders), or null (the real frame). */
  truth: [number, number][] | null;
  regions: Region[];
}

export const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]!; };

export /** Area-average the source rectangle of `src` into the region's work frame (regions.ts's draw). */
function draw(src: GrayFrame, r: Region): GrayFrame {
  const { workWidth: dw, workHeight: dh } = r;
  const weights = (start: number, len: number, n: number, limit: number) => {
    const s = len / n, out: { i0: number; w: number[] }[] = [];
    for (let k = 0; k < n; k++) {
      const a = start + k * s, b = a + s, i0 = Math.max(0, Math.floor(a)), i1 = Math.min(limit, Math.ceil(b));
      const w: number[] = [];
      for (let i = i0; i < i1; i++) w.push((Math.min(b, i + 1) - Math.max(a, i)) / s);
      out.push({ i0, w });
    }
    return out;
  };
  const wx = weights(r.x, r.width, dw, src.width), wy = weights(r.y, r.height, dh, src.height);
  const rows = new Float32Array(src.height * dw);
  const y0 = wy[0]!.i0, y1 = wy[dh - 1]!.i0 + wy[dh - 1]!.w.length;
  for (let y = y0; y < y1; y++) {
    for (let k = 0; k < dw; k++) {
      const { i0, w } = wx[k]!;
      let s = 0;
      for (let i = 0; i < w.length; i++) s += w[i]! * src.data[y * src.width + i0 + i]!;
      rows[y * dw + k] = s;
    }
  }
  const data = new Uint8Array(dw * dh);
  for (let k = 0; k < dh; k++) {
    const { i0, w } = wy[k]!;
    for (let x = 0; x < dw; x++) {
      let s = 0;
      for (let i = 0; i < w.length; i++) s += w[i]! * rows[(i0 + i) * dw + x]!;
      data[k * dw + x] = Math.min(255, Math.round(s));
    }
  }
  return { width: dw, height: dh, data };
}

/** An 8-bit gray, non-interlaced PNG (real_frame.ts's reader). */
export function readPng(path: string): GrayFrame {
  const buf = readFileSync(path);
  let pos = 8, width = 0, height = 0;
  const idat: Buffer[] = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos), type = buf.toString("ascii", pos + 4, pos + 8), body = buf.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      width = body.readUInt32BE(0);
      height = body.readUInt32BE(4);
    } else if (type === "IDAT") idat.push(body);
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat)), data = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (width + 1)]!, row = raw.subarray(y * (width + 1) + 1, (y + 1) * (width + 1));
    for (let x = 0; x < width; x++) {
      const a = x ? data[y * width + x - 1]! : 0, b = y ? data[(y - 1) * width + x]! : 0, c = x && y ? data[(y - 1) * width + x - 1]! : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      const pred = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f]!;
      data[y * width + x] = (row[x]! + pred) & 255;
    }
  }
  return { width, height, data };
}

/** `src` with Gaussian noise of σ gray levels, the same every run. */
export function noisy(src: GrayFrame, sigma: number, seed: number): GrayFrame {
  if (sigma === 0) return src;
  let s = seed >>> 0;
  const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) + 0.5) / 4294967296;
  const data = new Uint8Array(src.data.length);
  for (let i = 0; i < data.length; i++) {
    const g = Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
    data[i] = Math.min(255, Math.max(0, Math.round(src.data[i]! + sigma * g)));
  }
  return { width: src.width, height: src.height, data };
}

/** Every frame of `dir` (make_texture_frames.py) with noise in `noises`, then
 * the real frame `realPng` with noise σ in `realNoises` added. */
export function cases(dir: string, noises: number[], realPng: string, realNoises: number[], scan: boolean): { cases: Case[]; meta: any } {
  const meta = JSON.parse(readFileSync(dir + "/meta.json", "utf8"));
  const spec = specFromDict(meta.chain), shape = shapeOf(meta.chain);
  const out: Case[] = [];
  const add = (name: string, video: GrayFrame, truth: [number, number][] | null, rimPx: number) => {
    const VW = video.width, VH = video.height;
    // The tracked region: a tracker told where the chain is (as an analysis would).
    const tracker = new RegionTracker(shape, spec.n_pins);
    tracker.next(VW, VH);
    let pins = truth;
    if (!pins) {
      // The real frame: the chain as the analysis orders it on the whole frame.
      const blobs = detectBlobs(video, 1, shape);
      const a = analyse(blobs.map((b) => [b.x, b.y]), blobs.map((b) => b.d), [VW, VH], spec, null);
      pins = a.order.map((i) => [blobs[i]!.x, blobs[i]!.y]);
    }
    tracker.chainFound(pins, pins.map(() => rimPx), 0);
    const regions: Region[] = [tracker.next(VW, VH)];
    if (scan) {
      const scanner = new RegionTracker(shape, spec.n_pins);
      for (let k = 0; k < 5; k++) regions.push(scanner.next(VW, VH));
    }
    out.push({ name, video, truth, regions });
  };
  const [VW, VH] = meta.size as [number, number];
  for (const f of meta.frames as { table: string; span: number; noise: number; file: string }[]) {
    if (!noises.includes(f.noise)) continue;
    const video = { width: VW, height: VH, data: new Uint8Array(readFileSync(`${dir}/${f.file}`)) };
    add(`${f.table} s${f.span} n${f.noise}`, video, meta.pins[String(f.span)], meta.rim_px[String(f.span)]);
  }
  // The real frame (data/wood-table-iphone.png, 1184×1579, rims ~33 px): its own video.
  const real = readPng(realPng);
  for (const sigma of realNoises) add(`real-wood n${sigma}`, noisy(real, sigma, 7 + sigma), null, 33);
  return { cases: out, meta };
}
