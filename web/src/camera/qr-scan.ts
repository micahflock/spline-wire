// Looks for a QR code in the live camera's frames, beside the chain overlay:
// so the desktop page's pairing code can be scanned without leaving the camera.
//
// Every QR_EVERY_FRAMES video frames (about once a second), whatever the overlay
// tracks: a hold while a chain was tracked (2026-11-30) never let go on the
// owner's phone, since the code's own modules were tracked as a chain
// (2026-12-14). With most of a chain's pins in view the reads are only spaced by
// what the last one cost (QR_REST, `paced`): on a phone that takes a second a
// read, the decoder was at work without a pause, on the cores the frames and the
// analysis need. The whole frame is drawn at the stream's own resolution, up to QR_SIZE
// (as camera-view.ts draws it: drawImage's source rectangle is unreliable on
// iPhone), and decoded in a worker, at that size and then at half (qr-worker.ts).
// Read at 1024 px, a 220 px code on a laptop screen at 25-30 cm was not found
// on the owner's iPhone (2026-11-30): 2-3 px a module.
//
// Where the live view grabs its frames in a worker (camera/grab.ts: VideoFrame,
// OffscreenCanvas and workers, and its check of the worker's copy not failed),
// the page hands the worker a VideoFrame of the video (~0 ms) and the worker
// draws and reads it back; the page's draw and read back of 2048×1536 px
// (12.5 MB) took ~50 ms of its thread a read in headless Chromium. Elsewhere
// (the grab on the page: older Safari, Firefox without VideoFrame, ?grab=main,
// a failed check), or once a VideoFrame cannot be made or the worker cannot
// draw one, the page reads the frame itself, as before. The decoder reads the
// frame the way it comes: Safari on iPhone gives a portrait video's frames in
// the sensor's landscape (grab.ts, Turn), and a code reads any way round.
//
// Every read is reported, with where the code is in the video (its corners, for
// the camera view's mark: the person sees the moment it is read), and whether it
// is fresh: a code not read in the last QR_AGAIN_MS, which the page acts on.
// Until 2026-12-15 each code was reported once while the view lived, and a code
// seen again said nothing. A frame turned from the video (Safari on iPhone) is
// sent to the worker only once the grab's check has found its turn, so the
// corners can be turned back; until then the page reads it, upright.

import type { CanvasKind, Turn } from "./grab";
import type { QrReply, QrRequest } from "./qr-worker";

/** The longer side of the frame the decoder reads. */
export const QR_SIZE = 2048;
/** Video frames from one frame handed to the decoder to the next (at least: not while it decodes). */
export const QR_EVERY_FRAMES = 30;
/** Paced, the decoder rests this many times as long as its last read took: at work a quarter of the time at most. A
 * phone that reads a frame in under a third of a second reads as often as ever (QR_EVERY_FRAMES). */
export const QR_REST = 3;
/** A code not read for this long is fresh when read again (ms): taken away and brought back, as a second scan. A
 * code held in view is read about every 1-1.5 s on a phone (QR_EVERY_FRAMES and the decode), and some reads miss. */
export const QR_AGAIN_MS = 5000;

/** A code read: its text, its corners in the video's pixels (x, y pairs: top left, top right, bottom right and bottom
 * left of the code as printed) and the video's size then, and whether it is fresh (QR_AGAIN_MS). */
export interface QrRead {
  text: string;
  corners: number[] | null;
  width: number;
  height: number;
  fresh: boolean;
}

/** Corners found in a frame read at read.width × read.height, of a frame frameW × frameH that the video shows turned
 * by `turn` (grab.ts, transformFor): the same corners in the video's pixels. */
export function cornersInVideo(corners: readonly number[], read: { width: number; height: number }, frameW: number, frameH: number,
  turn: Turn): number[] {
  const kx = frameW / read.width, ky = frameH / read.height, out: number[] = [];
  for (let i = 0; i + 1 < corners.length; i += 2) {
    const u = corners[i]! * kx, v = corners[i + 1]! * ky;
    const [x, y] = turn === 90 ? [frameH - v, u] : turn === 180 ? [frameW - u, frameH - v] : turn === 270 ? [v, frameW - u] : [u, v];
    out.push(x, y);
  }
  return out;
}

/** The size a frame of width × height is read at: its own, or smaller to QR_SIZE on its longer side. */
export function qrFrameSize(width: number, height: number): { width: number; height: number } {
  const scale = Math.min(1, QR_SIZE / Math.max(width, height));
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}

export interface QrWorkerLike {
  postMessage(msg: QrRequest, transfer: Transferable[]): void;
  terminate(): void;
  onmessage: ((e: MessageEvent<QrReply>) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
  onmessageerror: ((e: MessageEvent) => void) | null;
}

const makeWorker = (): QrWorkerLike => new Worker(new URL("./qr-worker.ts", import.meta.url), { type: "module" }) as unknown as QrWorkerLike;

export class QrScan {
  /** Decoding time of the last frame (ms), for the camera's stats. */
  lastMs = 0;
  /** The page's own time for the last frame taken (ms): the VideoFrame and the
   * post when the worker draws, else the draw and the read back. */
  grabMs = 0;
  /** The worker's draw and read back of the last frame it drew (ms), and its canvas. */
  drawMs = 0;
  canvas: CanvasKind | null = null;
  /** Where the last frame taken was drawn and read back. */
  where: "worker" | "page" | null = null;
  /** Why the page reads its frames itself though the grab is in a worker: a
   * VideoFrame could not be made or sent, or the worker could not draw one. */
  why = "";
  /** Which read found the last code: the frame as streamed, or at half size. */
  lastScale: "full" | "half" | null = null;
  frames = 0;
  private worker: QrWorkerLike | null = null;
  private busy = false;
  /** Video frames since the last taken (tick): the first is taken at once. */
  private since = QR_EVERY_FRAMES;
  /** When the last read was done, and whether it found a code. */
  private doneAt = -Infinity;
  private hit = false;
  /** Each code read, and when it was last read. */
  private readonly seen = new Map<string, number>();
  /** The frame with the decoder: its size, the video's size, and the turn from one to the other. */
  private pending: { frameW: number; frameH: number; read: { width: number; height: number }; videoW: number; videoH: number; turn: Turn } | null = null;
  /** The page's canvas, made only when the page reads a frame. */
  private page: { canvas: HTMLCanvasElement; g: CanvasRenderingContext2D | null } | null = null;

  /** `found` is called for every read. `canvas`: the worker draws into this
   * kind of canvas only (?canvas=, grab.ts), not the faster. */
  constructor(private readonly found: (read: QrRead) => void, private readonly make: () => QrWorkerLike = makeWorker,
    private readonly canvasKind: CanvasKind | null = null, private readonly now: () => number = () => performance.now()) {}

  /** Called for every video frame, the live view's skipped ones too. */
  tick(): void {
    this.since++;
  }

  /** Called for each video frame the live view works on; does nothing most of
   * the time. Returns whether it took this frame (the page's time it spent is grabMs).
   * `inWorker`: the live view grabs its frames in a worker (FrameGrab's mode is
   * not "main"), so a VideoFrame of the video can be drawn in one; `turn`: how
   * the video is turned from its VideoFrames, once the grab's check has found it.
   * `paced`: a chain is in view (OverlaySession.chainInView), so a code is not
   * what the camera is pointed at, unless the last read found one. */
  frame(video: HTMLVideoElement, inWorker = false, turn: Turn | null = null, paced = false): boolean {
    if (this.busy || this.since < QR_EVERY_FRAMES || !video.videoWidth) return false;
    if (paced && !this.hit && this.now() - this.doneAt < QR_REST * (this.drawMs + this.lastMs)) return false;
    const w = this.worker ?? this.start();
    const t0 = performance.now();
    if (!(inWorker && !this.why && this.toWorker(w, video, turn)) && !this.onPage(w, video)) return false;
    this.since = 0;
    this.grabMs = performance.now() - t0;
    return true;
  }

  /** The video's frame to the worker, to be drawn there; false if it cannot go (and the page reads from now on, unless
   * it is only that the frame is turned from the video and the turn is not known yet: then the page reads this one). */
  private toWorker(w: QrWorkerLike, video: HTMLVideoElement, known: Turn | null): boolean {
    let frame: VideoFrame;
    try {
      frame = new VideoFrame(video, { timestamp: Math.round(performance.now() * 1000) });
    } catch (e) {
      this.why = `VideoFrame failed (${(e as Error).name})`;
      return false;
    }
    const fw = frame.displayWidth, fh = frame.displayHeight, vw = video.videoWidth, vh = video.videoHeight;
    const turn = known ?? (fw === vw && fh === vh ? 0 : null);
    if (turn === null || (turn % 180 === 0 ? fw !== vw || fh !== vh : fw !== vh || fh !== vw)) {
      frame.close();                                 // turned (or another size, the stream changing): read upright on the page
      return false;
    }
    const size = qrFrameSize(fw, fh);
    try {
      this.busy = true;
      w.postMessage({ frame, ...size, ...(this.canvasKind ? { canvas: this.canvasKind } : {}) }, [frame as unknown as Transferable]);
    } catch (e) {
      this.busy = false;
      try {
        frame.close();
      } catch {
        /* closed already */
      }
      this.why = `VideoFrame not sent (${(e as Error).name})`;
      return false;
    }
    this.where = "worker";
    this.pending = { frameW: fw, frameH: fh, read: size, videoW: vw, videoH: vh, turn };
    return true;
  }

  /** The frame drawn and read back here, and the pixels to the worker. */
  private onPage(w: QrWorkerLike, video: HTMLVideoElement): boolean {
    if (!this.page) {
      const canvas = document.createElement("canvas");
      this.page = { canvas, g: canvas.getContext("2d", { willReadFrequently: true }) };
    }
    const { canvas, g } = this.page;
    if (!g) return false;
    const { width, height } = qrFrameSize(video.videoWidth, video.videoHeight);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    g.drawImage(video, 0, 0, width, height);
    const { data } = g.getImageData(0, 0, width, height);
    this.busy = true;
    this.where = "page";
    const vw = video.videoWidth, vh = video.videoHeight;
    this.pending = { frameW: vw, frameH: vh, read: { width, height }, videoW: vw, videoH: vh, turn: 0 };
    try {
      w.postMessage({ data, width, height }, [data.buffer]);
    } catch {
      this.close();                                  // not sent: no scanning, the camera goes on
    }
    return true;
  }

  private start(): QrWorkerLike {
    const w = this.make();
    w.onmessage = (e) => {
      this.busy = false;
      const r = e.data;
      if (r.error !== undefined) {
        this.why = `worker: ${r.error}`;             // this frame lost; the page reads the next
        this.pending = null;
        return;
      }
      this.frames++;
      this.lastMs = r.ms;
      if (r.grabMs !== undefined) {
        this.drawMs = r.grabMs;
        this.canvas = r.canvas ?? null;
      }
      this.doneAt = this.now();
      this.hit = !!r.text;
      const text = r.text, p = this.pending;
      this.pending = null;
      if (!text || !p) return;
      this.lastScale = r.scale;
      const now = this.now(), last = this.seen.get(text);
      this.seen.set(text, now);
      const corners = r.corners?.length === 8 ? cornersInVideo(r.corners, p.read, p.frameW, p.frameH, p.turn) : null;
      this.found({ text, corners, width: p.videoW, height: p.videoH, fresh: last === undefined || now - last > QR_AGAIN_MS });
    };
    w.onerror = () => this.close();                  // no worker: no scanning, the camera goes on
    w.onmessageerror = () => this.close();
    this.worker = w;
    return w;
  }

  /** For the camera view's info line: frames decoded (and the one with the
   * worker), the page's time for the last taken, the worker's draw (when it
   * drew) and decode of the last done, and which read found the last code.
   * "3 × page 0.1 ms, worker 38+420 ms gpu, read full". */
  describe(): string {
    const ms = (t: number) => (t < 10 ? t.toFixed(1) : t.toFixed(0));
    const worker = !this.frames ? "worker –"                 // nothing decoded yet
      : this.where === "worker"
      ? `worker ${ms(this.drawMs)}+${ms(this.lastMs)} ms${this.canvas ? ` ${this.canvas}` : ""}`
      : `worker ${ms(this.lastMs)} ms`;
    return `${this.frames + (this.busy ? 1 : 0)} × page ${ms(this.grabMs)} ms, ${worker}` +
      (this.lastScale ? `, read ${this.lastScale}` : "");
  }

  close(): void {
    this.worker?.terminate();
    this.worker = null;
    this.busy = true;                                // a closed scan stays closed
    if (this.page) this.page.canvas.width = this.page.canvas.height = 0;
    this.page = null;
  }
}
