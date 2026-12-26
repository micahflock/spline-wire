// Runs the overlay: frames in, coaching out, and the still at the right moment.
//
// The page owns the camera, the canvas and the worker; this owns the order of
// events. It is driven by the page calling frame() for each video frame
// (requestVideoFrameCallback) and has no timers of its own.
//
//   const overlay = new OverlaySession({
//     chain, focalPx: () => focalForThisVideoSize,          // null: estimate from the chain
//     analyse: (points) => live.analyse(points),            // src/pipeline/live-client.ts
//     show: (view) => draw(view),                           // every frame
//     capture: () => takeStillAndMeasure(),                 // once per good hold; resolves when done
//   });
//   video.requestVideoFrameCallback(function each(now) {
//     const r = overlay.region(video.videoWidth, video.videoHeight);   // which part, how finely (region.ts)
//     overlay.frame(grabWorkFrame(video, r), video.videoWidth, video.videoHeight, now, r);
//     video.requestVideoFrameCallback(each);
//   });
//
// Blobs are found on every frame (a few ms). The analysis is slower (a few to
// ~160 ms in its worker), so only one runs at a time and frames
// that arrive meanwhile are not analysed: the coach hears a few readings a
// second, which is what its timings assume.

import type { FrameAnalysis, FramePoints } from "../core/protocol";
import type { ChainSpec } from "../core/types";
import { detectBlobs, median, shapeOf, type Shape, type Window } from "./blobs";
import { COACH, Coach } from "./coach";
import { extraPins, pastEnds } from "./pin-count";
import { makeReading } from "./reading";
import { RegionTracker, type Region } from "./region";
import type { Blob, CoachState, FrameReading, GrayFrame, Point } from "./types";
import { WorkSizer, type WorkSize } from "./work-size";

export interface OverlayView {
  state: CoachState;
  /** The chain to trace over the video, in video pixels, from the latest analysis. */
  chain: Point[];
  /** Every dot candidate of this frame, for a debug view. */
  blobs: Blob[];
}

export interface OverlayOptions {
  chain: ChainSpec;
  /** The focal length in pixels of the video frame, if known. */
  focalPx: () => number | null;
  /** The torch is on: the coach then keeps the pins off the point below the phone (reading.ts glareOf). */
  torch?: () => boolean;
  analyse: (points: FramePoints) => Promise<FrameAnalysis>;
  show: (view: OverlayView) => void;
  /** The analysis fails every time (FAILING): said once, no reading will come. */
  failed?: (e: Error) => void;
  /** Take the still and deal with it. The overlay coaches again when the promise settles. */
  capture: () => Promise<void>;
  /** With false, the overlay coaches but never takes the still itself (a shutter button does). */
  autoCapture?: boolean;
  /** Start an analysis at most this often, ms (default 0: whenever the last
   * one is done). For when each costs more than the phone should spend, such
   * as estimating the focal length (camera/focal.ts estimatingIntervalMs). */
  minIntervalMs?: () => number;
  /** How finely the regions are drawn (work-size.ts; debug mode's Settings,
   * Work size): "standard" (the default) as measured, smaller for a slow phone,
   * or "auto". */
  workSize?: WorkSize;
}

/** The pins that say a chain is in view: this many at least, and this share of those set. Of a QR code's modules
 * (pairing codes and chain cards, 1/7 to 0.7 of the frame wide, 144 runs with the snap-fit chain and the dot one)
 * the order made a chain of 6 pins at most, of 13. */
export const IN_VIEW = { pins: 7, share: 0.6 };

/** Failed analyses in a row, over at least this long, that are a worker that can't be loaded (a page left open over a
 * deploy, no connection) rather than one restarting. */
export const FAILING = { times: 5, ms: 2000 };

/** What the loop has done, for the page's diagnostics and the performance test. */
export interface OverlayStats {
  frames: number;
  analysed: number;
  /** Time spent finding blobs, ms, over all frames. */
  blobMs: number;
  /** The last analysis, ms from asking to the answer. */
  lastAnalyseMs: number;
}

export class OverlaySession {
  readonly coach = new Coach();
  private busy = false;
  private capturing = false;
  /** Recent readings, oldest first: motion is measured over COACH.motionBaseMs. */
  private history: FrameReading[] = [];
  private chain: Point[] = [];
  private lastStart = -Infinity;
  /** Analyses failed since the last that did not: how many, and since when. */
  private failures = { n: 0, since: 0 };
  private readonly regions: RegionTracker;
  /** The work size in use (work-size.ts): its text goes on the camera view's info line. */
  readonly work: WorkSizer;
  /** The kind of the last region asked for: Auto counts only tracked frames. */
  private lastKind: Region["kind"] | null = null;
  readonly stats: OverlayStats = { frames: 0, analysed: 0, blobMs: 0, lastAnalyseMs: 0 };

  /** The chain's fiducial (a dot or a ring): what the frames are searched for,
   * and how large the page should draw them (blobs.workSize). */
  get shape(): Shape {
    return shapeOf(this.o.chain);
  }

  constructor(private readonly o: OverlayOptions) {
    this.regions = new RegionTracker(this.shape, o.chain.n_pins);
    this.work = new WorkSizer(o.workSize);
  }

  /** The part of the next video frame to draw, and its work size (region.ts):
   * round the chain while it is tracked, else the whole frame or a quarter of it. */
  region(videoWidth: number, videoHeight: number): Region {
    this.regions.workScale = this.work.scale;
    const r = this.regions.next(videoWidth, videoHeight);
    this.lastKind = r.kind;
    return r;
  }

  /** True while the chain is tracked (the regions are drawn round it). */
  get tracking(): boolean {
    return this.regions.tracking;
  }

  /** Most of a chain's pins are in view (IN_VIEW): it is a chain, not a QR code whose modules were ordered as one. */
  get chainInView(): boolean {
    const s = this.coach.current;
    return s.phase !== "searching" && s.pinsFound >= Math.max(IN_VIEW.pins, IN_VIEW.share * s.pinsExpected);
  }

  /** One video frame: `work` is the frame drawn small and gray (toGray), from
   * `region` (this.region()); without one, from the whole frame (blobs.workSize). */
  frame(work: GrayFrame, videoWidth: number, videoHeight: number, t: number, region?: Window): void {
    const from: Window = region ?? { x: 0, y: 0, scaleX: videoWidth / work.width, scaleY: videoHeight / work.height };
    const t0 = performance.now();
    // The chain's own fiducial: a dot, or a ring like the snap-fit chain's rim.
    const blobs = detectBlobs(work, from, this.shape);
    this.found(blobs, videoWidth, videoHeight, t, performance.now() - t0);
  }

  /** One video frame's blobs (video pixels), found elsewhere (camera/grab-worker.ts)
   * from this.region() with this.shape, in `blobMs`. */
  found(all: Blob[], videoWidth: number, videoHeight: number, t: number, blobMs = 0): void {
    const blobs = withoutFaint(all, this.o.chain.n_pins);
    this.regions.observe(blobs);
    this.work.observe(blobMs, this.lastKind === "track");
    this.stats.blobMs += blobMs;
    this.stats.frames++;
    this.o.show({ state: this.coach.current, chain: this.chain, blobs });
    if (this.busy || this.capturing) return;
    if (t - this.lastStart < (this.o.minIntervalMs?.() ?? 0)) return;
    this.lastStart = t;
    this.busy = true;
    void this.analyse(blobs, videoWidth, videoHeight, t).finally(() => (this.busy = false));
  }

  private async analyse(found: Blob[], width: number, height: number, t: number): Promise<void> {
    let analysis: FrameAnalysis = { order: [], gaps: [], tilt_deg: null, link_residual_max_mm: null, tilt_dir: null };
    let blobs = found;
    if (blobs.length >= 3) {
      const t0 = performance.now();
      const ask = (b: Blob[]) => this.o.analyse({
        points: b.map((p) => [p.x, p.y]), diameters: b.map((p) => p.d),
        width, height, chain: this.o.chain, focal_px: this.o.focalPx(),
      });
      try {
        analysis = await ask(blobs);
        // More pins than the chain has: a look-alike lies about a pitch past an
        // end. Drop the end that stands out from its neighbours and ask again
        // (rare, so the second analysis is affordable).
        for (let k = 0; k < 2 && analysis.order.length + analysis.gaps.length > this.o.chain.n_pins; k++) {
          const drop = extraEnd(analysis.order, blobs);
          if (drop === null) break;
          blobs = blobs.filter((_, i) => i !== drop);
          analysis = await ask(blobs);
        }
      } catch (e) {
        // The worker restarting: no reading for this frame.
        if (this.failures.n++ === 0) this.failures.since = t;
        else if (this.failures.n >= FAILING.times && t - this.failures.since >= FAILING.ms) {
          this.failures.since = Infinity;                            // said once
          this.o.failed?.(e as Error);
        }
        return;
      }
      this.failures.n = 0;
      this.stats.lastAnalyseMs = performance.now() - t0;
      this.stats.analysed++;
    }
    if (this.capturing) return;
    // With every pin of the count set in view: are there more past the ends? The coach says so if there always are.
    const chain = analysis.order.map((i) => blobs[i]!);
    const past = chain.length + analysis.gaps.length >= this.o.chain.n_pins ? pastEnds(chain, found, this.o.chain.max_bend_deg ?? 80) : null;
    const extra = past ? extraPins(chain, past) : 0;
    const torch = this.o.torch?.() ? { focalPx: this.o.focalPx(), clearDeg: COACH.glareDeg.enter } : null;
    const reading = makeReading(t, { width, height }, blobs, analysis, this.o.chain.n_pins, motionBase(this.history, t), torch,
      { extra, any: !!past?.any });
    this.history.push(reading);
    while (this.history.length > 1 && t - this.history[1]!.t >= COACH.motionBaseMs) this.history.shift();
    // A reading that lost the chain keeps the trace for as long as a problem
    // takes to show (the coach rides it out too): one bad frame does not blink it.
    const lastGood = [...this.history].reverse().find((h) => h.chain.length >= 3);
    this.chain = reading.chain.length >= 3 || !lastGood || t - lastGood.t >= COACH.PROBLEM_MS ? reading.chain : lastGood.chain;
    // The box followed holds the pins past the ends too, so that the next frame shows how far the chain goes on.
    const whole = past && extra > 0 ? [...past.before].reverse().concat(chain, past.after) : chain;
    const points = whole.map((b): Point => [b.x, b.y]);
    this.regions.chainFound(points, whole.map((b) => b.d), reading.missing);
    const state = this.coach.update(reading);
    if (state.problems[0] === "pins-extra") this.chain = points;      // traced to the pins the message counts
    if (state.phase !== "capture") return;
    if (this.o.autoCapture === false) {
      this.coach.reset();       // keep coaching; the person presses the shutter
      return;
    }
    this.capturing = true;
    try {
      await this.o.capture();
    } catch {
      /* the page reports its own failure */
    } finally {
      this.capturing = false;
      this.history = [];
      this.coach.reset();
    }
  }
}

/** Blobs fainter than this share of the chain's typical contrast are left out
 * (withoutFaint). Measured on the owner's clips (2026-12-01/02,
 * experiments/live_view/coach_clip.ts): on a mat printed with arcs the rims
 * read 100-200 and ~420 of ~470 look-alikes under 30; far, tilted rims on a
 * dotted mat 40-200 within the whole clip; the end pin's shadow 21-29 against
 * rims of 98-170. 0 keeps every blob. */
export const FAINT = { ratio: 0.3 };

/** `blobs` without those fainter than FAINT.ratio of the median contrast of the
 * `nPins` strongest: a chain's rims stand out alike, a printed pattern or a
 * shadow on the table much less. Relative, so a dim scene or a dark chain keeps
 * its rims. */
export function withoutFaint(blobs: Blob[], nPins: number, ratio = FAINT.ratio): Blob[] {
  if (!(ratio > 0) || blobs.length < 3) return blobs;
  const floor = ratio * median(blobs.map((b) => b.contrast).sort((a, b) => b - a).slice(0, Math.max(3, nPins)));
  return blobs.filter((b) => b.contrast >= floor);
}

/** With more pins ordered than the chain has, the end blob (an index into
 * `blobs`) that looks least like a pin: the one whose contrast differs more,
 * as a ratio, from the median of its two neighbours'. A pin's rim stands out
 * from its link; a look-alike past the end is on the table, and the one the
 * owner's camera clip showed (2026-12-01) was the end pin's own shadow on the
 * mat, a dark spot ringed by lighter mat a pitch away: contrast 21-29 against
 * the rims' 98-170 (experiments/live_view/coach_clip.ts). The still drops an
 * extra end the same way, by its surround and size (pipeline.py _misfits).
 * Null with too few pins to judge. */
export function extraEnd(order: readonly number[], blobs: readonly Blob[]): number | null {
  if (order.length < 6) return null;
  const c = (k: number) => Math.max(1, blobs[order[k]!]!.contrast);
  const odd = (k: number, a: number, b: number) => Math.abs(Math.log(c(k) / ((c(a) + c(b)) / 2)));
  const n = order.length;
  return odd(0, 1, 2) >= odd(n - 1, n - 2, n - 3) ? order[0]! : order[n - 1]!;
}

/** The reading to measure motion from at time `t`: the newest at least
 * COACH.motionBaseMs older, else the oldest kept; null with none. */
export function motionBase(history: readonly FrameReading[], t: number): FrameReading | null {
  for (let i = history.length - 1; i >= 0; i--) if (t - history[i]!.t >= COACH.motionBaseMs) return history[i]!;
  return history[0] ?? null;
}
