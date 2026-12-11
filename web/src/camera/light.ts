// Is the light too low for the camera view? (experiments/low_light/README.md)
//
// A phone keeps its picture's brightness in a dim room by exposing longer (up
// to 1/30 s at 30 fps: a hand's movement smears the rims) and by gain (noise,
// which fills the detector's masks with specks). A room can be dim enough for
// both while looking ordinary to the eye, which adapts. What the browser tells:
//
//   - exposureMs, iso: the camera's own settings, where reported
//     (track.getSettings(): Chrome on Android; Safari reports neither);
//   - fps: video frames a second, from the video frame callbacks: a camera
//     allowed to slow down does so in the dark, exposing longer still;
//   - level: the picture's median gray, which falls once the longest exposure
//     and the highest gain are not enough;
//   - noise: the frame's noise (blobs.ts noiseSigma) at mid gray and in video
//     pixels: the gain, the one sign on an iPhone before the picture darkens.
//
// The limits are from simulated frames (experiments/low_light), not yet from a
// phone: the readings are shown in debug mode's diagnostics to set them by.
// Wood grain reads as noise too (in the simulation 2.0 at span 0.40 and 4.2 at
// 0.25 in daylight): the noise limit may warn on a grained table in good light.

import { noiseSigma } from "../overlay/blobs";
import type { GrayFrame } from "../overlay/types";

/** Each signal's limit to turn the warning on (enter) and to keep it on (keep). */
export const LIGHT = {
  /** Reported exposure, ms: 1/33 s and longer. */
  exposureMs: { enter: 30, keep: 25 },
  /** Video frames a second: under 20, the camera stretched its exposure past 1/20 s. */
  fps: { enter: 20, keep: 24 },
  /** The picture's median gray: under 30 it is nearly black, the camera out of exposure and gain.
   * Not higher: a dark table in good light reads 50 (the simulation's), as dark as a dim room on paper. */
  level: { enter: 30, keep: 38 },
  /** Noise at mid gray, gray levels per video pixel, on the scan's whole frame. Simulated 1440×1920
   * frames on flat tables read 0.8-1.2 in daylight, 2.1-2.2 indoors, 3.0-3.1 dim, 4.4-4.5 dimmer and
   * 5.9-6.0 dark (experiments/low_light/README.md): the limit is between indoors and dim. */
  noise: { enter: 2.6, keep: 2.4 },
  /** A signal past its limit this long turns the warning on; all within theirs this long, off. */
  enterMs: 1000,
  leaveMs: 2000,
  /** A reading older than this is not used (the scan's full frames stop while a chain is tracked). */
  staleMs: 5000,
};

export interface LightReadings {
  exposureMs: number | null;
  iso: number | null;
  fps: number | null;
  level: number | null;
  noise: number | null;
}
type Signal = keyof Omit<LightReadings, "iso">;
const SIGNALS: Signal[] = ["exposureMs", "fps", "level", "noise"];

/** The level and noise of a gray work frame drawn at `scale` video pixels a work pixel: the
 * median gray (every other pixel each way) and noiseSigma brought to mid gray (noise grows as
 * the square root of the signal) and to video pixels (drawing `scale` times smaller averages
 * noise down by about that much). */
export function frameLight(frame: GrayFrame, scale: number): { level: number; noise: number } {
  const { width: w, height: h, data } = frame;
  const hist = new Uint32Array(256);
  let n = 0;
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      hist[data[y * w + x]!]!++;
      n++;
    }
  }
  let level = 0;
  for (let below = 0; level < 255 && below + hist[level]! < n / 2; level++) below += hist[level]!;
  const noise = noiseSigma(frame) * Math.sqrt(144 / (level + 16)) * Math.max(1, scale);
  return { level, noise };
}

/** The exposure time and ISO a track reports (Chrome on Android), else null. The
 * Image Capture spec gives exposureTime in units of 100 microseconds. */
export function trackExposure(settings: MediaTrackSettings | undefined): { exposureMs: number | null; iso: number | null } {
  const s = settings as { exposureTime?: unknown; iso?: unknown } | undefined;
  const t = typeof s?.exposureTime === "number" && s.exposureTime > 0 ? s.exposureTime / 10 : null;
  const iso = typeof s?.iso === "number" && s.iso > 0 ? s.iso : null;
  return { exposureMs: t, iso };
}

/** Video frames a second from the video frame callbacks' presentedFrames over the last second or so. */
export class FrameRate {
  private marks: { t: number; frames: number }[] = [];
  /** A video frame callback at `t` ms (its metadata's presentedFrames, else counted). */
  frame(t: number, presentedFrames?: number): void {
    const last = this.marks[this.marks.length - 1];
    const frames = presentedFrames ?? (last ? last.frames + 1 : 0);
    if (last && frames < last.frames) this.marks = [];      // another stream
    this.marks.push({ t, frames });
    while (this.marks.length > 2 && t - this.marks[1]!.t >= 1000) this.marks.shift();
  }
  /** Frames a second, or null before half a second of frames. */
  get fps(): number | null {
    const a = this.marks[0], b = this.marks[this.marks.length - 1];
    if (!a || !b || b.t - a.t < 500) return null;
    return ((b.frames - a.frames) * 1000) / (b.t - a.t);
  }
  reset(): void {
    this.marks = [];
  }
}

/** Whether the light is low, from readings given as they come, with hysteresis. */
export class LightMeter {
  readonly readings: LightReadings = { exposureMs: null, iso: null, fps: null, level: null, noise: null };
  private at: Partial<Record<Signal, number>> = {};
  private overSince: number | null = null;
  private clearSince: number | null = null;
  /** The warning: on once a signal has been past its limit for LIGHT.enterMs. */
  dim = false;
  /** The signals past their limits at the last update. */
  why: Signal[] = [];

  /** New readings at `t` ms (any of them; the others keep their last values until stale). */
  update(t: number, r: Partial<LightReadings>): void {
    for (const k of Object.keys(r) as (keyof LightReadings)[]) {
      const v = r[k];
      if (v === undefined) continue;
      this.readings[k] = v;
      if (k !== "iso") this.at[k] = t;
    }
    this.why = SIGNALS.filter((k) => this.over(k, t));
    if (this.why.length) {
      this.clearSince = null;
      this.overSince ??= t;
      if (!this.dim && t - this.overSince >= LIGHT.enterMs) this.dim = true;
    } else {
      this.overSince = null;
      this.clearSince ??= t;
      if (this.dim && t - this.clearSince >= LIGHT.leaveMs) this.dim = false;
    }
  }

  /** Start again (the light changed: the torch went on or off, another camera). */
  reset(): void {
    Object.assign(this.readings, { exposureMs: null, iso: null, fps: null, level: null, noise: null });
    this.at = {};
    this.overSince = this.clearSince = null;
    this.dim = false;
    this.why = [];
  }

  private over(k: Signal, t: number): boolean {
    const v = this.readings[k];
    if (v === null || t - (this.at[k] ?? -Infinity) > LIGHT.staleMs) return false;
    const lim = LIGHT[k], limit = this.dim ? lim.keep : lim.enter;
    // Frame rate and level are low when dim; exposure and noise high.
    return k === "fps" || k === "level" ? v < limit : v >= limit;
  }

  /** The readings in a line for debug mode: "exp 33 ms ISO 1200 · 30 fps · level 112 · noise 1.4 · low light (exposure)". */
  text(): string {
    const r = this.readings, parts: string[] = [];
    if (r.exposureMs !== null) parts.push(`exp ${r.exposureMs.toFixed(r.exposureMs < 10 ? 1 : 0)} ms` + (r.iso !== null ? ` ISO ${Math.round(r.iso)}` : ""));
    else if (r.iso !== null) parts.push(`ISO ${Math.round(r.iso)}`);
    parts.push(r.fps !== null ? `${r.fps.toFixed(0)} fps` : "fps –");
    parts.push(r.level !== null ? `level ${Math.round(r.level)}` : "level –");
    parts.push(r.noise !== null ? `noise ${r.noise.toFixed(1)}` : "noise –");
    const names: Record<Signal, string> = { exposureMs: "exposure", fps: "frame rate", level: "dark", noise: "noise" };
    if (this.dim) parts.push(`low light${this.why.length ? ` (${this.why.map((k) => names[k]).join(", ")})` : ""}`);
    return parts.join(" · ");
  }
}
