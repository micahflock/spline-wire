// Decodes a QR code in a camera frame (qr-scan.ts), off the page's thread.
// The pairing code is dark on a white quiet zone (desktop/qr.ts), so inverted
// codes are not tried: that halves the cost.
//
// The frame comes at the stream's own resolution (up to QR_SIZE), read as it is
// and, if no code is found, again at half size. A small code (a card or the
// pairing code on a screen at arm's length) needs the pixels: modelled, 3 px a
// module at the stream's resolution reads at full size and never at half. A
// noisy frame needs the averaging: modelled, at 6 grey levels of noise a larger
// code reads at half size and not at full, where jsQR's local thresholds split
// the noise (docs/web-build-log.md, 2026-11-30, the Scan key and small codes).
//
// Where the live view grabs its frames in a worker (camera/grab.ts), the frame
// comes as a VideoFrame and is drawn and read back here, as grab-worker.ts does:
// on the page that draw and read back of 2048×1536 px (12.5 MB) took ~50 ms
// of the page's thread a read in headless Chromium. Elsewhere the page sends
// the pixels, as before. The VideoFrame is always closed here.

import jsQR from "jsqr";
import { type CanvasKind, CanvasTrial } from "./grab";

/** The pixels, read on the page; or the video's frame, to be drawn here at
 * width × height (the whole frame, as the page draws it: qr-scan.ts), into the
 * kind of canvas `canvas` asks for or, without it, the faster (CanvasTrial). */
export type QrRequest =
  | { data: Uint8ClampedArray; width: number; height: number }
  | { frame: VideoFrame; width: number; height: number; canvas?: CanvasKind };

export interface QrReply {
  text: string | null;
  /** Where the code is, for the camera view's mark: its four corners (jsQR's finder-pattern corners: top left, top
   * right, bottom right, bottom left of the code as printed) as x, y pairs in pixels of the frame read (width ×
   * height, whichever scale found it). Only with a text. */
  corners?: number[];
  /** The decode's time (both reads when the first finds nothing), ms. */
  ms: number;
  scale: "full" | "half" | null;
  /** For a VideoFrame: the draw and read back here (ms), and the canvas it was drawn into. */
  grabMs?: number;
  canvas?: CanvasKind;
  /** A VideoFrame that could not be drawn here: why (the page then reads its frames itself). */
  error?: string;
}

function decode(data: Uint8ClampedArray, width: number, height: number): { text: string; corners: number[] } | null {
  try {
    const code = jsQR(data, width, height, { inversionAttempts: "dontInvert" });
    if (!code?.data) return null;
    const { topLeftCorner: a, topRightCorner: b, bottomRightCorner: c, bottomLeftCorner: d } = code.location;
    return { text: code.data, corners: [a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y] };
  } catch {
    return null;
  }
}

/** The frame at half size, each pixel the mean of 2×2 (RGBA, alpha opaque). */
export function halfSize(data: Uint8ClampedArray, width: number, height: number): { data: Uint8ClampedArray; width: number; height: number } {
  const w = width >> 1, h = height >> 1, out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const r0 = 2 * y * width * 4, r1 = r0 + width * 4;
    for (let x = 0; x < w; x++) {
      const a = r0 + 8 * x, b = r1 + 8 * x, o = 4 * (y * w + x);
      for (let c = 0; c < 3; c++) out[o + c] = (data[a + c]! + data[a + 4 + c]! + data[b + c]! + data[b + 4 + c]! + 2) >> 2;
      out[o + 3] = 255;
    }
  }
  return { data: out, width: w, height: h };
}

/** The frame read at full size, then at half if that finds nothing; the corners in the full frame's pixels. */
function read(data: Uint8ClampedArray, width: number, height: number): Pick<QrReply, "text" | "scale" | "corners"> {
  const full = decode(data, width, height);
  if (full) return { ...full, scale: "full" };
  const half = halfSize(data, width, height);
  const h = decode(half.data, half.width, half.height);
  return h ? { text: h.text, corners: h.corners.map((v) => v * 2), scale: "half" } : { text: null, scale: null };
}

// One canvas of each kind (grab.ts, CanvasKind), tried in turn, the faster kept, as grab-worker.ts does.
const canvases: Partial<Record<CanvasKind, { canvas: OffscreenCanvas; g: OffscreenCanvasRenderingContext2D }>> = {};
let trial: CanvasTrial | null = null;

function workCanvas(kind: CanvasKind, width: number, height: number): OffscreenCanvasRenderingContext2D {
  let c = canvases[kind];
  if (!c) {
    const canvas = new OffscreenCanvas(width, height);
    const g = canvas.getContext("2d", { willReadFrequently: kind === "cpu" });
    if (!g) throw new Error("no 2D context on an OffscreenCanvas");
    c = canvases[kind] = { canvas, g };
  } else if (c.canvas.width !== width || c.canvas.height !== height) {
    c.canvas.width = width;                        // another stream size: the whole frame is read, so the canvas is its size
    c.canvas.height = height;
  }
  return c.g;
}

/** The frame drawn whole at width × height, as the page draws the video (default
 * smoothing, no source rectangle), and read back. Closes the frame. */
function grab(frame: VideoFrame, width: number, height: number, forced: CanvasKind | undefined): { data: Uint8ClampedArray; ms: number; kind: CanvasKind } {
  try {
    const t0 = performance.now();
    trial ??= new CanvasTrial(forced ?? null);
    const kind = trial.next();
    const g = workCanvas(kind, width, height);
    g.drawImage(frame, 0, 0, width, height);
    frame.close();                                 // the camera's buffer back before the decode
    const { data } = g.getImageData(0, 0, width, height);
    const ms = performance.now() - t0;
    trial.record(kind, ms);
    const other: CanvasKind = kind === "gpu" ? "cpu" : "gpu";
    if (trial.chosen === kind && canvases[other]) {
      canvases[other].canvas.width = canvases[other].canvas.height = 0;   // its 12.5 MB back at once
      delete canvases[other];
    }
    return { data, ms, kind };
  } finally {
    try {
      frame.close();
    } catch {
      /* closed already */
    }
  }
}

const scope = self as unknown as { onmessage: ((e: MessageEvent<QrRequest>) => void) | null; postMessage(msg: QrReply): void };

scope.onmessage = (e) => {
  const req = e.data;
  let data: Uint8ClampedArray, grabMs: number | undefined, canvas: CanvasKind | undefined;
  if ("frame" in req) {
    try {
      ({ data, ms: grabMs, kind: canvas } = grab(req.frame, req.width, req.height, req.canvas));
    } catch (err) {
      scope.postMessage({ text: null, ms: 0, scale: null, error: err instanceof Error ? `${err.name}: ${err.message}` : String(err) });
      return;
    }
  } else data = req.data;
  const t0 = performance.now();
  const found = read(data, req.width, req.height);
  scope.postMessage({ ...found, ms: performance.now() - t0, ...(grabMs !== undefined ? { grabMs, canvas } : {}) });
};
