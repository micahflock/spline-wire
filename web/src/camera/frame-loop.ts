// The live view's frame loop (phone/camera-view.ts): each video frame (requestVideoFrameCallback, or
// animation frames where there is none or it stalls), the region round the chain (overlay/region.ts)
// drawn small and read back as gray, in a worker where the browser can (camera/grab.ts) or on the page
// (the faster of two work canvases, tried on the first frames), into the overlay session; now and
// then a frame for the pairing code (camera/qr-scan.ts) instead. At 30-60 Hz on a phone: nothing is
// allocated a frame that need not be, and the page keeps at least half of its time (BUSY_SHARE).

import { releaseScratch, toGray } from "../overlay/blobs";
import type { Region } from "../overlay/region";
import type { OverlaySession } from "../overlay/session";
import { median } from "../overlay/work-size";
import { canvasAsked, compareGrays, FrameGrab, grayCorrelation, grayDifference, turnsFor, whyNotWorker, type GrabWorkerLike } from "./grab";
import { type CameraStats, push } from "./info";
import { frameLight } from "./light";
import { QR_CHAIN_PINS, QR_QUIET_MS, QrScan } from "./qr-scan";
import type { StreamControl, ViewState } from "./stream-control";

export type VideoWithCallback = HTMLVideoElement & {
  requestVideoFrameCallback?(cb: (now: number, meta?: { width: number; height: number; presentedFrames?: number }) => void): number;
};

type WorkMode = "gpu" | "cpu";
interface WorkCanvas {
  canvas: HTMLCanvasElement | OffscreenCanvas;
  g: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
}
/** Frames each work canvas is tried on before choosing. */
const TRIAL_FRAMES = 8;

/** A video frame callback this late, with the video playing, means the browser
 * stopped giving them (as it may for a video covered by Settings' chain-only
 * view): frames are then taken on animation frames, as without the callback. */
const VFC_STALL_MS = 1000;

/** Time per frame the page spends on the overlay, as a share of the time between frames. */
const BUSY_SHARE = 0.5;

export class FrameLoop {
  /** The opening the loop runs for (ViewState.gen): it stops by itself once the view's moves on. */
  private gen = -1;
  private session: OverlaySession | null = null;
  /** The frame grab in a worker, when this browser can (camera/grab.ts). */
  private grab: FrameGrab | null = null;
  /** Looks for the desktop page's pairing code in the frames (camera/qr-scan.ts). */
  private qr: QrScan | null = null;
  private lastWork = -Infinity;
  private gap = 0;
  private work: Partial<Record<WorkMode, WorkCanvas>> = {};
  /** Which work canvas is cheaper here, once tried (see workCanvas). */
  private workMode: WorkMode | null = null;
  private trial: Record<WorkMode, number[]> = { gpu: [], cpu: [] };
  /** The gray work frame, reused from frame to frame. */
  private gray = new Uint8Array(0);
  /** When a chain was last tracked: no code is looked for until QR_QUIET_MS after. */
  private trackedAt = -Infinity;
  /** Frames the scan for a code was held off by a chain tracked lately (diagnostics). */
  private qrHeld = 0;
  /** The video frame callbacks stopped while the video played (VFC_STALL_MS): animation frames from then on, for the visit. */
  private vfcStalled = false;
  /** The one VFC_STALL_MS timer of the loop: cleared at each frame and on stop, so they do not pile up. */
  private stallTimer: ReturnType<typeof setTimeout> | undefined;

  /** `code`: a QR code seen in the frames. */
  constructor(private readonly video: VideoWithCallback, private readonly stats: CameraStats, private readonly view: ViewState,
    private readonly stream: StreamControl, private readonly code: (text: string) => void) {}

  /** Run for this opening, feeding `session`, until stop() or the view's gen moves on. */
  start(session: OverlaySession): void {
    this.gen = this.view.gen;
    this.session = session;
    this.grab = new FrameGrab(() => new Worker(new URL("./grab-worker.ts", import.meta.url), { type: "module" }) as unknown as GrabWorkerLike,
      whyNotWorker(location.search), undefined, canvasAsked(location.search));
    this.stats.grab = this.grabText();
    this.qr = new QrScan(this.code, undefined, canvasAsked(location.search));
    this.trackedAt = -Infinity;
    this.qrHeld = 0;
    this.loop(this.gen);
  }

  /** Stop, and give back the workers and buffers (a phone counts canvas memory). */
  stop(): void {
    clearTimeout(this.stallTimer);
    this.stallTimer = undefined;
    this.session = null;
    this.grab?.close();
    this.grab = null;
    this.qr?.close();
    this.qr = null;
    for (const w of Object.values(this.work)) w.canvas.width = w.canvas.height = 0;
    this.work = {};
    this.gray = new Uint8Array(0);
    releaseScratch();                            // the page's blob search's buffers (the worker's go with it)
    this.workMode = null;
    this.trial = { gpu: [], cpu: [] };
  }

  /** Where frames are grabbed, for the info's last line (camera/grab.ts, FrameGrab.describe); null before the loop runs. */
  describe(): string | null {
    return this.grab?.describe() ?? null;
  }

  private loop(gen: number): void {
    const v = this.video;
    let waiting = 0;
    const next = () => {
      if (gen !== this.view.gen) return;
      const id = ++waiting;
      // Whichever comes first for this wait; the other finds `waiting` moved on.
      const go = (now: number) => {
        if (id !== waiting) return;
        clearTimeout(this.stallTimer);
        tick(now);
      };
      clearTimeout(this.stallTimer);
      if (v.requestVideoFrameCallback && !this.vfcStalled) {
        v.requestVideoFrameCallback((now, meta) => {
          this.stream.rate.frame(now, meta?.presentedFrames);
          go(now);
        });
        this.stallTimer = setTimeout(() => {
          if (id !== waiting || gen !== this.view.gen || v.paused || v.readyState < 2 || this.view.shooting) return;
          this.vfcStalled = true;
          this.stats.loop = `animation frames (no video frame for ${VFC_STALL_MS} ms)`;
          requestAnimationFrame(go);
        }, VFC_STALL_MS);
      } else {
        requestAnimationFrame(go);
      }
    };
    const tick = (now: number) => {
      if (gen !== this.view.gen) return;
      next();
      this.frame(now);
    };
    this.stats.loop = "requestVideoFrameCallback" in v && !this.vfcStalled ? "video frames" : this.stats.loop || "animation frames";
    next();
  }

  private frame(now: number): void {
    const v = this.video, session = this.session;
    if (this.view.shooting || !session || v.readyState < 2 || !v.videoWidth) return;
    // Leave the page at least half of its time: skip frames after a slow one;
    // and while the worker has the last frame, wait for it.
    if (now - this.lastWork < this.gap || this.grab?.busy) {
      this.stats.skipped++;
      return;
    }
    const t0 = performance.now();
    // A pairing code or chain card (camera/qr-scan.ts), looked for once a second
    // while no chain of QR_CHAIN_PINS or more is tracked or has been for QR_QUIET_MS:
    // measuring is never slowed, and look-alikes tracked for a moment do not stop it.
    // A frame it takes is the overlay's frame skipped, under the same budget;
    // asked before the region, so that it does not use up a step of the scan.
    if (session.trackedPins >= QR_CHAIN_PINS) this.trackedAt = now;
    const quiet = now - this.trackedAt > QR_QUIET_MS;
    if (this.qr && !quiet) this.qrHeld++;
    // Drawn in a worker, from a VideoFrame, where the live view grabs in one (camera/qr-scan.ts).
    if (this.qr && quiet && this.qr.frame(v, now, !!this.grab && this.grab.mode !== "main")) {
      const cost = this.qr.grabMs;
      this.stats.qr = this.qr.describe() + (this.qrHeld ? ` · held ${this.qrHeld}` : "") +
        (this.qr.why ? ` · on the page: ${this.qr.why}` : "");
      this.lastWork = now;
      this.gap = cost / BUSY_SHARE - cost;
      return;
    }
    // Only the part of the frame round the chain while it is tracked, drawn
    // finely; else the whole frame, or a quarter of it (overlay/region.ts).
    const r = session.region(v.videoWidth, v.videoHeight);
    // In a worker when the browser can (camera/grab.ts); a check frame is
    // grabbed here as well, and the two copies compared.
    let check: VideoFrame | null = null;
    // The check skips whole frames: a whole frame came out right on an iPhone
    // while regions came out shifted, so only a region tests the worker's drawing.
    if (this.grab && (this.grab.mode === "worker" || r.kind !== "full") && this.grab.wants()) {
      const frame = this.videoFrame(this.grab);
      if (frame && this.grab.mode === "worker") {
        this.toWorker(this.grab, session, frame, now, r, t0);
        return;
      }
      check = frame;
    }
    try {
      this.drawFrame(session, r, t0, now, check);
    } catch (e) {
      check?.close();                            // not handed to the worker: give the frame back
      throw e;
    }
  }

  /** The frame's region drawn and read here (the page's grab), the overlay fed, and a check frame handed on. */
  private drawFrame(session: OverlaySession, r: Region, t0: number, now: number, check: VideoFrame | null): void {
    const v = this.video;
    // The trial takes turns, so that both canvases see the same mix of regions.
    const mode = this.workMode ?? (this.trial.gpu.length <= this.trial.cpu.length ? "gpu" : "cpu");
    const work = this.workCanvas(mode, r.workWidth, r.workHeight);
    // The whole frame, scaled and shifted so that the region lands on the
    // canvas: not drawImage's source rectangle, which Safari on iPhone took in
    // the camera sensor's landscape, not the portrait video's (owner's
    // screenshots, 2026-11-19: overlays off the chain, a chain in plain view
    // not found). A whole-frame draw is what the page did before regions.
    work.g.drawImage(v, -r.x / r.scaleX, -r.y / r.scaleY, v.videoWidth / r.scaleX, v.videoHeight / r.scaleY);
    const n = r.workWidth * r.workHeight;
    if (this.gray.length < n) this.gray = new Uint8Array(n);
    const gray = toGray(work.g.getImageData(0, 0, r.workWidth, r.workHeight).data, r.workWidth, r.workHeight, this.gray,
      session.shape.channel);
    const t1 = performance.now();
    this.stream.lightTick(now, r.kind === "full" ? frameLight(gray, (r.scaleX + r.scaleY) / 2) : undefined);
    // The worker's from here: check() closes it.
    if (check) this.check(this.grab!, session, check, r, gray.data.slice());
    if (!this.workMode) {
      this.trial[mode].push(t1 - t0);
      if (this.trial.cpu.length >= TRIAL_FRAMES && this.trial.gpu.length >= TRIAL_FRAMES) {
        this.workMode = median(this.trial.gpu) <= median(this.trial.cpu) ? "gpu" : "cpu";
        const other = this.work[this.workMode === "gpu" ? "cpu" : "gpu"];
        if (other) other.canvas.width = other.canvas.height = 0;
        this.stats.work = `${this.workMode} canvas (gpu ${median(this.trial.gpu).toFixed(1)} ms, cpu ${median(this.trial.cpu).toFixed(1)} ms)`;
      }
    }
    const blobsBefore = session.stats.blobMs;
    session.frame(gray, v.videoWidth, v.videoHeight, now, r);
    const cost = performance.now() - t0;
    this.lastWork = now;
    this.gap = cost / BUSY_SHARE - cost;
    this.counted(session, r, t1 - t0, session.stats.blobMs - blobsBefore, cost);
  }

  private counted(session: OverlaySession, r: Region, grabMs: number, blobMs: number, pageMs: number): void {
    const st = this.stats;
    st.frames++;
    st.regions[r.kind]++;
    st.region = `${r.kind} ${r.workWidth}×${r.workHeight}`;
    st.workSize = session.work.text;
    push(st.grabMs, grabMs);
    push(st.blobMs, blobMs);
    push(st.pageMs, pageMs);
    if (session.stats.analysed !== st.analysed) {
      st.analysed = session.stats.analysed;
      push(st.analyseMs, session.stats.lastAnalyseMs);
    }
  }

  /** The video's current frame as a VideoFrame of the video's own size, or null
   * (and the page grabs from now on) if the browser cannot make one. */
  private videoFrame(grab: FrameGrab): VideoFrame | null {
    const v = this.video;
    let frame: VideoFrame;
    try {
      frame = new VideoFrame(v, { timestamp: Math.round(performance.now() * 1000) });
    } catch (e) {
      this.grabFailed(grab, `VideoFrame failed (${(e as Error).name})`);
      return null;
    }
    // The frame may come the sensor's way round (Safari on iPhone: 4032×3024 for
    // a 3024×4032 video): the worker turns it upright, and the check finds which way.
    const turns = turnsFor(frame.displayWidth, frame.displayHeight, v.videoWidth, v.videoHeight,
      (frame as unknown as { rotation?: unknown }).rotation);
    if (!turns || (grab.turnsKnown() && !turns.includes(grab.turn))) {
      // The stream changing size (resize, the still's full size, the torch): the video and its frames
      // disagree for a moment. Skipped, not failed: a failure gives up the worker for the visit.
      if (!this.stream.settling(performance.now())) {
        this.grabFailed(grab, `VideoFrame ${frame.displayWidth}×${frame.displayHeight}, video ${v.videoWidth}×${v.videoHeight}`);
      }
      frame.close();
      return null;
    }
    grab.setTurns(turns);
    return frame;
  }

  /** The worker draws `frame` from `r` too: is its copy the page's (`page`)? */
  private check(grab: FrameGrab, session: OverlaySession, frame: VideoFrame, r: Region, page: Uint8Array): void {
    const gen = this.gen;
    grab.run(frame, r, session.shape, true).then((reply) => {
      if (gen !== this.view.gen || this.grab !== grab) return;
      const worker = reply.gray ?? new Uint8Array(0);
      grab.checked(compareGrays(page, worker), grayDifference(page, worker), grayCorrelation(page, worker));
      this.stats.grab = this.grabText();
    }, (e: Error) => {
      if (gen === this.view.gen) this.grabFailed(grab, `worker: ${e.message}`);
    });
  }

  /** Hand this frame to the grab worker, which draws `r` and finds its blobs. */
  private toWorker(grab: FrameGrab, session: OverlaySession, frame: VideoFrame, now: number, r: Region, t0: number): void {
    const v = this.video, gen = this.gen;
    const vw = v.videoWidth, vh = v.videoHeight;
    let pageMs = 0;
    grab.run(frame, r, session.shape).then((reply) => {
      if (gen !== this.view.gen || this.session !== session || this.view.shooting) return;
      this.stats.canvas = grab.canvas;
      this.stream.lightTick(now, reply.light);
      session.found(reply.blobs ?? [], vw, vh, now, reply.blobMs ?? 0);
      this.counted(session, r, reply.grabMs ?? 0, reply.blobMs ?? 0, pageMs);
    }, (e: Error) => {
      if (gen === this.view.gen) this.grabFailed(grab, `worker: ${e.message}`);
    });
    pageMs = performance.now() - t0;
    this.lastWork = now;
    this.gap = 0;                                // the page's share is the VideoFrame and the post: next frame at once
  }

  private grabFailed(grab: FrameGrab, why: string): void {
    if (this.grab !== grab) return;
    grab.fallBack(why);
    this.stats.grab = this.grabText();
  }

  private grabText(): string {
    const g = this.grab;
    return !g ? "" : g.mode === "main" ? `main: ${g.why}` : g.mode;
  }

  /** The small canvas a frame is drawn into and read back from. Which kind is
   * cheaper depends on the browser: a GPU canvas scales the frame on the GPU
   * and reads back only the small copy; a CPU one (willReadFrequently) avoids
   * the read-back but may copy the whole frame out of the GPU first. In
   * headless Chromium (no GPU) a 3024×4032 frame took 34 ms into a GPU canvas
   * and 21 ms into a CPU one; a phone has a GPU. So the first frames try each,
   * and the rest use the faster. */
  private workCanvas(mode: WorkMode, width: number, height: number): WorkCanvas {
    let w = this.work[mode];
    if (!w) {
      const canvas = typeof OffscreenCanvas === "function" ? new OffscreenCanvas(width, height) : document.createElement("canvas");
      const g = canvas.getContext("2d", { willReadFrequently: mode === "cpu" }) as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
      w = this.work[mode] = { canvas, g };
    }
    // The regions change size from frame to frame: the canvas only grows, and
    // each frame is drawn into its top-left corner (resizing reallocates it).
    if (w.canvas.width < width || w.canvas.height < height) {
      w.canvas.width = Math.max(w.canvas.width, width);
      w.canvas.height = Math.max(w.canvas.height, height);
    }
    w.g.imageSmoothingEnabled = true;
    w.g.imageSmoothingQuality = "high";          // area-like averaging, as the coach was calibrated with
    return w;
  }
}
