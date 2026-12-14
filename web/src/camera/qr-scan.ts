// Looks for a QR code in the live camera's frames, beside the chain overlay:
// so the desktop page's pairing code can be scanned without leaving the camera.
//
// Every QR_EVERY_FRAMES video frames (about once a second), whatever the overlay
// tracks: a hold while a chain was tracked (2026-11-30) never let go on the
// owner's phone, since the code's own modules were tracked as a chain
// (2026-12-14). The whole frame is drawn at the stream's own resolution, up to QR_SIZE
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

import type { CanvasKind } from "./grab";
import type { QrReply, QrRequest } from "./qr-worker";

/** The longer side of the frame the decoder reads. */
export const QR_SIZE = 2048;
/** Video frames from one frame handed to the decoder to the next (at least: not while it decodes). */
export const QR_EVERY_FRAMES = 30;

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
  private readonly seen = new Set<string>();
  /** The page's canvas, made only when the page reads a frame. */
  private page: { canvas: HTMLCanvasElement; g: CanvasRenderingContext2D | null } | null = null;

  /** `found` is called once per distinct code while this scan lives. `canvas`:
   * the worker draws into this kind of canvas only (?canvas=, grab.ts), not the faster. */
  constructor(private readonly found: (text: string) => void, private readonly make: () => QrWorkerLike = makeWorker,
    private readonly canvasKind: CanvasKind | null = null) {}

  /** Called for every video frame, the live view's skipped ones too. */
  tick(): void {
    this.since++;
  }

  /** Called for each video frame the live view works on; does nothing most of
   * the time. Returns whether it took this frame (the page's time it spent is grabMs).
   * `inWorker`: the live view grabs its frames in a worker (FrameGrab's mode is
   * not "main"), so a VideoFrame of the video can be drawn in one. */
  frame(video: HTMLVideoElement, inWorker = false): boolean {
    if (this.busy || this.since < QR_EVERY_FRAMES || !video.videoWidth) return false;
    const w = this.worker ?? this.start();
    const t0 = performance.now();
    if (!(inWorker && !this.why && this.toWorker(w, video)) && !this.onPage(w, video)) return false;
    this.since = 0;
    this.grabMs = performance.now() - t0;
    return true;
  }

  /** The video's frame to the worker, to be drawn there; false (and the page reads from now on) if it cannot go. */
  private toWorker(w: QrWorkerLike, video: HTMLVideoElement): boolean {
    let frame: VideoFrame;
    try {
      frame = new VideoFrame(video, { timestamp: Math.round(performance.now() * 1000) });
    } catch (e) {
      this.why = `VideoFrame failed (${(e as Error).name})`;
      return false;
    }
    const size = qrFrameSize(frame.displayWidth, frame.displayHeight);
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
        return;
      }
      this.frames++;
      this.lastMs = r.ms;
      if (r.grabMs !== undefined) {
        this.drawMs = r.grabMs;
        this.canvas = r.canvas ?? null;
      }
      const text = r.text;
      if (text) this.lastScale = r.scale;
      if (text && !this.seen.has(text)) {
        this.seen.add(text);
        this.found(text);
      }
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
