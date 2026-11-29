// What the camera view animates over the video, apart from the coach's state:
// the arrow eased to where the coach says (turning, sliding and growing
// smoothly with some inertia, so the jitter of the pins it is placed by does
// not shake it, and fading in and out instead of popping) and the lock-on rings, one
// round each pin, closing in on it as the hold fills (coach.ts HOLD_MS) until
// they meet it as the still is taken. Pure: the page calls these once a frame
// with the time, and draws what they return.

import type { Point } from "./types";

export const ANIM = {
  /** The arrow's place, direction, distance and length follow their targets as a critically damped spring
   * (no overshoot) that gets 90 % of the way after a step in this long, ms. */
  arrowSettleMs: 500,
  /** The arrow fades in or out over this long, ms. */
  arrowFadeMs: 220,
  /** A lock-on ring starts at this many times its pin's ring, and closes to 1. */
  lockScale: 2.2,
  /** A hold that falls back (a problem broke it) is shown opening out again with this time constant, ms. */
  lockReleaseTauMs: 120,
};

/** Where the arrow is drawn: the point it is placed round (the chain's centre),
 * its direction (a unit vector), how far its centre is from that point, its
 * length (all in canvas pixels), and its opacity. */
export interface ArrowPose {
  centre: Point;
  dir: Point;
  along: number;
  length: number;
  alpha: number;
}

/** One step of a critically damped spring pulling `x` (moving at `v`) to `goal`, `dt` ms
 * at `w` per ms. Exact for any step, so a late frame neither overshoots nor jumps. */
export function spring(x: number, v: number, goal: number, w: number, dt: number): [number, number] {
  const y = x - goal, e = Math.exp(-w * dt), c = v + w * y;
  return [goal + (y + c * dt) * e, (v - w * c * dt) * e];
}

/** A critically damped spring's rate for one that gets 90 % of the way in `ms`: (1 + wt) e^(-wt) = 0.1 at wt = 3.89. */
export const springRate = (ms: number): number => 3.89 / Math.max(1, ms);

type Moving = "cx" | "cy" | "angle" | "along" | "length";

export class ArrowAnimator {
  private pose: ArrowPose | null = null;
  /** The pose's parts as the spring moves them (the direction as an angle, unwrapped), and their velocities. */
  private x: Record<Moving, number> | null = null;
  private v: Record<Moving, number> = { cx: 0, cy: 0, angle: 0, along: 0, length: 0 };
  private t: number | null = null;

  /** The pose to draw at `now` (ms), moving toward `target` (null: the coach
   * shows none, so it stops and fades out where it is); null once faded out. */
  update(target: Omit<ArrowPose, "alpha"> | null, now: number): ArrowPose | null {
    const dt = this.t === null ? 0 : Math.max(0, now - this.t);
    this.t = now;
    if (!this.pose || !this.x) {
      if (!target) return null;
      // Appears where it should be, still, fading in.
      this.pose = { ...target, centre: [target.centre[0], target.centre[1]], dir: [target.dir[0], target.dir[1]], alpha: 0 };
      this.x = { cx: target.centre[0], cy: target.centre[1], angle: Math.atan2(target.dir[1], target.dir[0]), along: target.along, length: target.length };
      this.v = { cx: 0, cy: 0, angle: 0, along: 0, length: 0 };
    }
    const p = this.pose, x = this.x;
    if (target) {
      // Turn the short way round.
      let turn = Math.atan2(target.dir[1], target.dir[0]) - x.angle;
      turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI));
      const goal: Record<Moving, number> = { cx: target.centre[0], cy: target.centre[1], angle: x.angle + turn, along: target.along, length: target.length };
      const w = springRate(ANIM.arrowSettleMs);
      for (const k of Object.keys(goal) as Moving[]) [x[k], this.v[k]] = spring(x[k], this.v[k], goal[k], w, dt);
      p.centre = [x.cx, x.cy];
      p.dir = [Math.cos(x.angle), Math.sin(x.angle)];
      p.along = x.along;
      p.length = x.length;
    }
    const fade = ANIM.arrowFadeMs > 0 ? dt / ANIM.arrowFadeMs : 1;
    p.alpha = Math.min(1, Math.max(0, p.alpha + (target ? fade : -fade)));
    if (!target && p.alpha <= 0) {
      this.reset();
      return null;
    }
    return { ...p, centre: [p.centre[0], p.centre[1]], dir: [p.dir[0], p.dir[1]] };
  }

  reset(): void {
    this.pose = null;
    this.x = null;
    this.t = null;
  }
}

/** The hold as the lock-on rings show it: following the coach's as it fills
 * (it fills steadily), easing back out when a hold is broken rather than jumping. */
export class HoldAnimator {
  private shown = 0;
  private t: number | null = null;

  update(hold: number, now: number): number {
    const dt = this.t === null ? 0 : Math.max(0, now - this.t);
    this.t = now;
    const h = Math.min(1, Math.max(0, hold));
    this.shown = h >= this.shown ? h : this.shown + (h - this.shown) * (1 - Math.exp(-dt / ANIM.lockReleaseTauMs));
    if (this.shown < 0.002) this.shown = 0;
    return this.shown;
  }

  reset(): void {
    this.shown = 0;
    this.t = null;
  }
}

/** A lock-on ring's radius for a pin's ring of radius `r` at `hold` (0 to 1):
 * ANIM.lockScale × r at the start, closing fast and then settling, r at 1. */
export function lockRadius(r: number, hold: number): number {
  const h = Math.min(1, Math.max(0, hold));
  return r * (1 + (ANIM.lockScale - 1) * (1 - h) ** 1.5);
}

/** A lock-on ring's opacity at `hold`: none at 0, plain at once while wide (it must be seen), firm as it closes. */
export function lockAlpha(hold: number): number {
  const h = Math.min(1, Math.max(0, hold));
  return Math.min(1, 10 * h) * (0.55 + 0.4 * h);
}
