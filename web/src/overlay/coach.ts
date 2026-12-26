// The coach: from a stream of frame readings to what the person is told and
// the moment the still is taken. A pure state machine: feed it readings, read
// its state. No timers, no DOM.
//
// Entering "steady" needs every check to pass; staying there tolerates a
// little more (the `keep` thresholds), so a reading on the borderline does not
// make the hold flicker. A problem must persist for PROBLEM_MS before it is
// shown, so one bad frame does not flash a message, and before it breaks a
// hold, so one bad frame does not turn the trace from green to yellow and back
// (the owner's iPhone, build 24: flickering while held still, once the live
// view read ~40 frames a second). The still is taken only on a reading with no
// problem at all.

import { median } from "./blobs";
import { COUNT, CountWatch, mode } from "./pin-count";
import type { CoachState, FrameReading, Point, Problem } from "./types";

export interface Limits {
  enter: number;
  keep: number;
}

/** The thresholds, in one place. Calibrated (2026-11-17) on S5's renders
 * (experiments/video_frame_accuracy.py, its 167 scenes) drawn small and gray
 * as the camera view does: each frame area-averaged to a 640 px work frame and
 * run through blobs.ts in Node. "1080p" and "4K" below are those renders; the
 * phone streams 3024×4032 (S3), which shrinks to its work frame by 6.3, like
 * the 4K renders (6). Not yet checked against a real phone's video. The
 * live view now draws the region round the chain finer than that (region.ts);
 * sharpness is still read in the full-frame work frame's pixels (blobs.Window
 * refScale), so these limits keep their meaning. */
export const COACH = {
  /** Good readings must span this long before the shot. */
  HOLD_MS: 700,
  /** A gap between readings longer than this starts the hold again: the page
   * was hidden or the analysis stalled. On a phone that always takes about as
   * long it does not: past this, a gap is long when it is over `pace` times the
   * median of the last `gaps` (after two of them), and in any case over `most`.
   * (Fixed at 1.5 s until 2026-12-26: a phone at 750 ms a frame, its readings
   * two frames apart, held its 13 pins steady for ever and took no photo.) */
  STALE_MS: 1500,
  stale: { pace: 2, gaps: 5, most: 6000 },
  /** A problem is shown, and breaks a hold, once it has lasted this long. One
   * is the exception: the still is taken only once every reading of a whole
   * hold had the full pin count (the owner, 2026-11-23); a reading with a pin
   * short starts the countdown again, though the hold stays steady (green). */
  PROBLEM_MS: 250,
  /** Motion is measured against the newest reading at least this much older
   * (session.ts): pin centres jitter by a fraction of a pixel from frame to
   * frame, and divided by the ~25 ms between readings at 40 frames a second
   * that read as motion. Over 200 ms the same jitter counts an eighth as much. */
  motionBaseMs: 200,
  /** Camera tilt from straight-on, degrees. In simulation a 2% focal error costs
   * up to 0.05 mm at 25° and 0.11 mm at 40° (docs/open-items.md, Real-world accuracy): block the shot
   * above 25°. Under that nothing is said (D42): the chain reads best 15 to 25°
   * from straight down, and straight down is where a lamp overhead, or the
   * phone's own light, shines back. (Until 2026-12-22 the coach nudged toward
   * straighter from 12°.) */
  tiltDeg: { enter: 25, keep: 30 } as Limits,
  /** The arrow showing which way to move the phone (CoachState.arrow). Its
   * direction is a running average of the readings' unit vectors, each
   * counting `arrowWeight`; the average's length is how well they agree (1 all
   * the same, near 0 scattered). It shows while "tilted" is said, with the
   * readings agreeing to `arrowAgree`, and stays down to the looser limit, so
   * it does not blink on the borderline.
   * One reading's direction is sound on a curved chain from about 12 degrees, on
   * a near-straight one from about 20: a straight line says little about a tilt
   * round itself (experiments/live_view/tilt_direction.py, pin centres off by
   * 0.014 pitch; without noise it is right to 2 degrees at any tilt). Through
   * these limits, 8 readings a pose, from 12 degrees of tilt (where it showed
   * until 2026-12-22): an arrow in 54-88% of readings (never on the first),
   * more than 45 degrees off in at most 3% of those (10% on the near-straight
   * chain with twice the noise), typically 1-8 degrees off (2026-11-19). */
  arrowAgree: { enter: 0.6, keep: 0.4 } as Limits,
  /** A reading's weight in the arrow's average, per 100 ms since the last
   * (time-based since 2026-11-21: at ~40 readings a second a fixed weight per
   * reading turned it four times as fast as at the ~10 it was set for). */
  arrowWeight: 0.4,
  /** The chain's extent (its pins') as a fraction of the frame's shorter side.
   * Recalibrated 2026-11-19 for the snap-fit chain, now that the live view
   * reads the region round the chain at its own scale (region.ts) rather than
   * the whole frame at 800 px (experiments/live_view/README.md, Findings). With
   * the pins' extent plus a rim as "span": the live view finds 13 of 13 rims
   * from a cold start down to 0.22 and tracks them to ~0.18
   * (experiments/live_view/regions.ts; the 800 px frame lost them below 0.40),
   * and the still measures its worst pin to 0.003-0.004 mm from 0.40 to 0.26,
   * 0.007 at 0.22, and loses a pin at 0.18 (still_by_span.py, clean renders).
   * So the shot needs 0.26 and keeps going to 0.22. The experiments' span is
   * the pins' greatest distance plus a rim; this one is their bounding box,
   * never more: a chain at 0.22 here spans at least 0.23 there (more when it
   * lies diagonally). (Was 0.40 / 0.33, the 800 px frame's edge; before that 0.45 / 0.38.) The dot chain's dots are drawn at 12 work pixels the same
   * way, as large as at 0.55 on the old 640 px frame. */
  minSpan: { enter: 0.26, keep: 0.22 } as Limits,
  /** Clear frame around the chain, as a fraction of the shorter side. A pin at
   * the edge may be cut off in the still, whose field of view can differ (S3). */
  minMargin: { enter: 0.04, keep: 0.025 } as Limits,
  /** Motion in pitches per second. What matters is the smear during the still's
   * exposure, on the chain: S5 found 4 px of blur at 1080p (0.5 mm at its
   * 7.8 px/mm) costs nothing measurable and 8 px (1.0 mm) costs (p95 0.061 ->
   * 0.092 mm). With a 10 mm pitch at 1/30 s, 1 pitch/s smears 0.33 mm and 1.5
   * pitch/s 0.5 mm. A phone held still turns 0.5-3°/s (S5), which at 25 cm is
   * 0.2-1.3 pitch/s: the old 0.3 would have stopped most steady hands. */
  maxMotion: { enter: 1.0, keep: 1.5 } as Limits,
  /** Median edge sharpness of the pins (blobs.ts), 0-1. On the 4K renders,
   * blur that costs nothing (S5: up to 4 px at 1080p) reads 0.79 or more in 90%
   * of scenes (median 0.96); blur that costs (8 px at 1080p) reads a median of
   * 0.67 and 0.73 at the 90th percentile. The 1080p renders, shrunk by 3, read
   * a little lower: 0.74 and 0.65 / 0.73. Enter at 0.65, keep to 0.55: what is
   * flagged is blur that costs. (Was 0.35 / 0.28, which only a frame blurred
   * far past 8 px reached.) Defocus was not rendered; it reads the same way. */
  minSharpness: { enter: 0.65, keep: 0.55 } as Limits,
  /** With the torch on: the smallest angle, degrees, between a pin's line of
   * sight and the table's normal (reading.ts GLARE has the measurements). On
   * the owner's clip, pins are found 99% at 16-18 degrees, 95% at 14-16 and
   * 72-83% at 10-14; the chain's worst link residual (frames with all 14 pins)
   * is 0.087-0.091 mm at 18-24 degrees, 0.099 at 15-18, and 0.55-0.88 on the
   * few frames under 15. So the shot needs 16 and keeps going to 14. The window
   * it leaves: the phone moved aside until the chain lies 16 degrees or more
   * off the point below it, within the tilt's 25. */
  glareDeg: { enter: 16, keep: 14 } as Limits,
};

/** Shown in this order: fix the first before worrying about the rest (ordered).
 * The torch's glare comes before pins missing: it is why they went. */
const PRIORITY: Problem[] = ["no-chain", "glare", "pins-missing", "at-edge", "too-far", "tilted", "moving", "blurred"];
// "pins-fewer" is said in place of "pins-missing", and "pins-extra" alone, where the photo would be taken (Coach.update).

/** The problems in the order they are shown (PRIORITY), but blur ahead of
 * pins missing: when the pins that are left are soft, the blur is the likely
 * reason the others went, and "check for glare" sends the person after the
 * wrong thing. In a dim room the camera exposes each frame for up to 1/30 s,
 * and a hand's movement then smears the rims: on 47 frames from a phone's
 * camera in a dim room (ISO ~1000, 1/30 s), drawn into coach_clip.ts, the
 * readings a pin short or more had the pins' median sharpness under
 * minSharpness.enter in 4 of 16, those with every pin in 1 of 8 (2026-12-06). */
export function ordered(found: readonly Problem[]): Problem[] {
  const out = PRIORITY.filter((p) => found.includes(p));
  if (out.includes("pins-missing") && out.includes("blurred")) return ["blurred", ...out.filter((p) => p !== "blurred")];
  return out;
}

export class Coach {
  private goodSince: number | null = null;
  private lastT: number | null = null;
  /** The last reading had no problem but motion. */
  private wasGood = false;
  /** The latest gaps between readings, ms (staleAfter). Kept through a reset: they are the phone's. */
  private gaps: number[] = [];
  private since = new Map<Problem, number>();        // when each current problem began
  private done = false;
  private state: CoachState = blank(0);
  private arrow: ArrowTrack = NO_ARROW;
  /** The way off the torch's glare, averaged as the tilt's arrow is. */
  private glare: ArrowTrack = NO_ARROW;
  /** Since when every reading had the full pin count and said how far the chain had moved (null: the last did not). */
  private fullSince: number | null = null;
  /** The limited checks the last reading passed: they are held to their `keep` limits (check). */
  private passed = new Set<Problem>();
  /** The pin count seen, while it is short of the one set (pins-fewer). */
  private readonly count = new CountWatch();
  /** Pins past the chain's ends in the latest readings with every pin: a hold's length of them, 3 at least (pins-extra). */
  private extras: { t: number; extra: number }[] = [];
  /** Holds broken, by the problem that broke them (for the camera view's diagnostics). */
  readonly breaks: Partial<Record<Problem, number>> = {};

  get current(): CoachState {
    return this.state;
  }

  /** After the still has been dealt with (measured, or it failed): coach again. */
  reset(): void {
    this.done = false;
    this.goodSince = null;
    this.lastT = null;
    this.wasGood = false;
    this.since.clear();
    this.fullSince = null;
    this.passed.clear();
    this.count.clear();
    this.extras = [];
    this.arrow = NO_ARROW;
    this.glare = NO_ARROW;
    this.state = blank(this.state.pinsExpected);
  }

  update(r: FrameReading): CoachState {
    if (this.done) return (this.state = { ...this.state, pinsFound: r.chain.length, pinsExpected: r.pinsExpected, phase: "captured", arrow: null });
    const arrowBefore = this.arrow;
    this.arrow = nextArrow(this.arrow, r);
    this.glare = nextGlareArrow(this.glare, r);
    let base = { pinsFound: r.chain.length, pinsExpected: r.pinsExpected, arrow: null };

    const holding = this.goodSince !== null;
    const before = this.lastT;
    const stale = before !== null && r.t - before > this.staleAfter();
    if (before !== null) this.gaps = [...this.gaps, r.t - before].slice(-COACH.stale.gaps);
    if (stale) {
      this.passed.clear();
      this.count.clear();
      this.extras = [];
    }
    const found = check(r, holding, this.passed);
    // What this reading passed, for the next. A chain not seen, or cut off, says nothing: what passed before stands.
    if (!found.includes("no-chain") && !found.includes("pins-missing")) {
      this.passed = new Set(LIMITED.filter((p) => !found.includes(p)));
      if (r.motion === null) this.passed.delete("moving");             // not told, not passed
    }
    // The countdown runs only while every reading has had the full pin count; and from the first that says the chain has
    // not moved, not from the first there is: two readings far apart alike may be a phone passing back over the chain.
    if (found.includes("no-chain") || found.includes("pins-missing") || r.motion === null) this.fullSince = null;
    else this.fullSince ??= r.t;
    this.lastT = r.t;

    // Track how long each problem has lasted.
    for (const p of [...this.since.keys()]) if (!found.includes(p)) this.since.delete(p);
    for (const p of found) if (!this.since.has(p)) this.since.set(p, r.t);
    // Motion is a move since the reading before: on a phone whose readings are PROBLEM_MS apart or more it has lasted.
    if (before !== null && r.t - before >= COACH.PROBLEM_MS && this.since.get("moving") === r.t) this.since.set("moving", before);
    let shown = ordered(found).filter((p) => r.t - this.since.get(p)! >= COACH.PROBLEM_MS);
    // Pins missing, and always as many: the count set may be wrong.
    const fewer = this.fewer(r);
    if (fewer !== null && shown.includes("pins-missing")) {
      shown = shown.map((p) => (p === "pins-missing" ? "pins-fewer" : p));
      base = { ...base, pinsFound: fewer };
    }
    this.pastEnds(r, found);
    // Where a hold beginning now counts from. Readings far apart each speak for the time since the one before, in which
    // the chain did not move: half a hold of it counts, so that one such reading is never a hold.
    const heldFrom = before !== null && !stale && this.wasGood && r.t - before >= COACH.PROBLEM_MS ? Math.max(before, r.t - COACH.HOLD_MS / 2) : r.t;
    this.wasGood = found.every((p) => p === "moving");

    // A hold rides out problems that have not lasted: it stays steady, and
    // goes on counting, but does not end on such a reading.
    if (holding && !stale && found.length > 0 && shown.length === 0) {
      if (this.state.problems[0] === "pins-extra") return this.state;   // what was said stays meanwhile
      const hold = Math.min(0.99, this.counted(r.t) / COACH.HOLD_MS);
      return (this.state = { ...base, phase: "steady", problems: [], hold });
    }
    if (found.length > 0 || stale) {
      // The chain gone for a moment (a smeared frame in a quick move: the
      // owner's clip, 2026-12-01, 3-5 spells under PROBLEM_MS): "searching"
      // waits PROBLEM_MS like any other problem, and what was said, the arrow
      // with it, stays meanwhile.
      if (!stale && found.includes("no-chain") && this.state.phase === "adjusting"
          && r.t - this.since.get("no-chain")! < COACH.PROBLEM_MS) {
        this.arrow = arrowBefore;
        return this.state;
      }
      if (holding && shown[0]) this.breaks[shown[0]] = (this.breaks[shown[0]] ?? 0) + 1;
      this.goodSince = found.length > 0 ? null : r.t;
      const searching = found.includes("no-chain");
      // The glare shown: the arrow points off it, not toward straight down. With the torch on, the tilt's arrow, which
      // points toward the glare, shows only while the tilt is what is said.
      // Once shown it stays while the tilt does, though the chain gone for a frame starts the tilt's PROBLEM_MS again.
      const tilted = shown.includes("tilted") || (found.includes("tilted") && this.state.arrow !== null && !this.state.arrow.glare);
      const arrow = searching ? null : shown[0] === "glare" ? this.glare.shown
        : shown[0] === "tilted" || (tilted && !r.glare) ? this.arrow.shown : null;
      return (this.state = {
        ...base, arrow,
        phase: searching ? "searching" : found.length ? "adjusting" : "steady",
        // While searching, the only thing to say is "find the chain".
        problems: searching ? ["no-chain"] : shown, hold: 0,
      });
    }
    if (r.motion !== null) this.goodSince ??= heldFrom;
    const hold = Math.min(1, this.counted(r.t) / COACH.HOLD_MS);
    // More pins than the count set, throughout the hold: no photo without the chain's last pins.
    const extra = hold >= 1 ? this.steadyExtra() : 0;
    if (extra > 0) return (this.state = { ...base, pinsFound: r.pinsExpected + extra, phase: "adjusting", problems: ["pins-extra"], hold: 0 });
    if (hold >= 1) {
      this.done = true;
      return (this.state = { ...base, phase: "capture", problems: [], hold: 1 });
    }
    return (this.state = { ...base, phase: "steady", problems: [], hold });
  }

  /** The longest gap between two readings of one hold, ms, by this phone's pace (COACH.STALE_MS). */
  private staleAfter(): number {
    const paced = this.gaps.length >= 2 ? COACH.stale.pace * median(this.gaps) : 0;
    return Math.min(COACH.stale.most, Math.max(COACH.STALE_MS, paced));
  }

  /** The pin count that holds, when it is short of the one set (pin-count.ts CountWatch); else null. A chain cut off
   * at the frame's edge says nothing about its count. */
  private fewer(r: FrameReading): number | null {
    if (r.chain.length < 3 || extent(r).margin < COACH.minMargin.enter) return null;
    this.count.add(r.t, r.chain.length + r.missing);
    const n = this.count.steady();
    return n !== null && n < r.pinsExpected ? n : null;
  }

  private pastEnds(r: FrameReading, found: readonly Problem[]): void {
    if (found.includes("no-chain") || found.includes("pins-missing")) return;
    this.extras.push({ t: r.t, extra: r.extra ?? 0 });
    while (this.extras.length > 3 && r.t - this.extras[1]!.t >= COACH.HOLD_MS) this.extras.shift();
  }

  /** How many pins past the chain's ends most of the latest readings saw; 0 unless nearly all saw some. A look-alike
   * there is mostly not like the pins, or not there in every reading: the photo is then taken without it, as ever. */
  private steadyExtra(): number {
    const some = this.extras.map((e) => e.extra).filter((n) => n > 0);
    return some.length >= COUNT.share.enter * this.extras.length ? mode(some) : 0;
  }

  /** How long the countdown has run at `t`: since the hold began, and since the pin count was last short or the
   * motion not known, whichever is later. */
  private counted(t: number): number {
    if (this.goodSince === null || this.fullSince === null) return 0;
    return t - Math.max(this.goodSince, this.fullSince);
  }
}

/** The arrow's running state: the average of the readings' directions
 * (not normalised: its length is their agreement) and what is shown. */
export interface ArrowTrack {
  mean: Point;
  /** The last reading's time, ms (null: none yet). */
  t: number | null;
  shown: CoachState["arrow"];
}

export const NO_ARROW: ArrowTrack = { mean: [0, 0], t: null, shown: null };

/** The tilt's arrow after reading `r` (COACH.arrowAgree, arrowWeight), at any
 * tilt: whether it is shown is the coach's to say ("tilted"). Gone with the
 * chain or the tilt; a reading straight on (no direction) leaves the average as
 * it was. */
export function nextArrow(prev: ArrowTrack, r: FrameReading): ArrowTrack {
  if (r.chain.length < 3 || r.tiltDeg === null) return NO_ARROW;
  if (r.tiltDir === null) return { mean: prev.mean, t: r.t, shown: null };
  // The weight for the time since the last reading: arrowWeight per 100 ms, the first reading arrowWeight.
  const w = prev.t === null ? COACH.arrowWeight : 1 - (1 - COACH.arrowWeight) ** (Math.max(0, r.t - prev.t) / 100);
  const mean: Point = [(1 - w) * prev.mean[0] + w * r.tiltDir[0], (1 - w) * prev.mean[1] + w * r.tiltDir[1]];
  const agree = Math.hypot(mean[0], mean[1]);
  const show = agree > (prev.shown ? COACH.arrowAgree.keep : COACH.arrowAgree.enter);
  return { mean, t: r.t, shown: show ? { dir: [mean[0] / agree, mean[1] / agree], tiltDeg: r.tiltDeg } : null };
}

/** The way off the torch's glare after reading `r`: the readings' ways
 * (FrameReading.glare.dir) averaged as nextArrow averages the tilt's, shown
 * while they agree to COACH.arrowAgree. Gone with the glare or the chain. */
export function nextGlareArrow(prev: ArrowTrack, r: FrameReading): ArrowTrack {
  if (r.chain.length < 3 || !r.glare) return NO_ARROW;
  const dir = r.glare.dir;
  if (dir === null) return { mean: prev.mean, t: r.t, shown: null };
  const w = prev.t === null ? 1 : 1 - (1 - COACH.arrowWeight) ** (Math.max(0, r.t - prev.t) / 100);
  const mean: Point = [(1 - w) * prev.mean[0] + w * dir[0], (1 - w) * prev.mean[1] + w * dir[1]];
  const agree = Math.hypot(mean[0], mean[1]);
  const show = agree > (prev.shown ? COACH.arrowAgree.keep : COACH.arrowAgree.enter);
  const short = Math.max(0, COACH.glareDeg.enter - r.glare.deg);
  return { mean, t: r.t, shown: show ? { dir: [mean[0] / agree, mean[1] / agree], tiltDeg: COACH.tiltDeg.enter + short, glare: true } : null };
}

/** The problems judged against a limit, each with its own hysteresis (Coach.passed). */
export const LIMITED: readonly Problem[] = ["at-edge", "too-far", "tilted", "moving", "blurred", "glare"];

/** The problems of one reading. `holding` applies the looser `keep` limits to
 * all; `passed`, to the problems the last reading passed: a check that has
 * passed keeps passing until it fails its `keep` limit, whatever the others do.
 * Without it, a hold broken by a moment's motion at ~45 cm said "Move closer"
 * next, the chain's span being between minSpan's keep and enter (the owner's
 * screen recording, 2026-12-02: "Hold still" and "Move closer" in turn for 8 s). */
export function check(r: FrameReading, holding: boolean, passed: ReadonlySet<Problem> = new Set()): Problem[] {
  const lim = (p: Problem, l: Limits) => (holding || passed.has(p) ? l.keep : l.enter);
  if (r.chain.length < 3) return ["no-chain"];
  const out: Problem[] = [];
  if (r.chain.length + r.missing < r.pinsExpected || r.missing > 0) out.push("pins-missing");
  const { span, margin } = extent(r);
  if (margin < lim("at-edge", COACH.minMargin)) out.push("at-edge");
  // A chain that is cut off looks small: say "at the edge" or "pins missing", not "too far".
  else if (span < lim("too-far", COACH.minSpan) && !out.includes("pins-missing")) out.push("too-far");
  if (r.tiltDeg !== null && r.tiltDeg > lim("tilted", COACH.tiltDeg)) out.push("tilted");
  if (r.motion !== null && r.motion > lim("moving", COACH.maxMotion)) out.push("moving");
  if (r.sharpness < lim("blurred", COACH.minSharpness)) out.push("blurred");
  if (r.glare && r.glare.deg < lim("glare", COACH.glareDeg)) out.push("glare");
  return out;
}

/** The chain's larger extent and its smallest distance to the frame's edge,
 * both as fractions of the frame's shorter side. */
export function extent(r: Pick<FrameReading, "chain" | "width" | "height">): { span: number; margin: number } {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of r.chain) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const short = Math.min(r.width, r.height);
  return {
    span: Math.max(x1 - x0, y1 - y0) / short,
    margin: Math.min(x0, y0, r.width - 1 - x1, r.height - 1 - y1) / short,
  };
}

function blank(pinsExpected: number): CoachState {
  return { phase: "searching", problems: [], hold: 0, pinsFound: 0, pinsExpected, arrow: null };
}
