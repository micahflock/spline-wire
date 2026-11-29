import { describe, expect, it } from "vitest";
import { ANIM, ArrowAnimator, HoldAnimator, lockAlpha, lockRadius } from "./animate";

const angle = (d: [number, number]) => (Math.atan2(d[1], d[0]) * 180) / Math.PI;

describe("the arrow's animation", () => {
  const at = (centre: [number, number], deg: number, along = 100, length = 80) =>
    ({ centre, dir: [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)] as [number, number], along, length });
  const run = (a: ArrowAnimator, target: ReturnType<typeof at>, from: number, to: number) => {
    let p = a.update(target, from)!;
    for (let t = from + 16; t <= to; t += 16) p = a.update(target, t)!;
    return p;
  };

  it("fades in where the coach puts it, then follows it smoothly, the short way round", () => {
    const a = new ArrowAnimator();
    expect(a.update(null, 0)).toBeNull();
    const target = at([200, 300], 0);
    expect(a.update(target, 0)).toMatchObject({ centre: [200, 300], dir: [1, 0], along: 100, alpha: 0 });
    expect(a.update(target, ANIM.arrowFadeMs / 2)!.alpha).toBeCloseTo(0.5);
    expect(a.update(target, 1000)!.alpha).toBe(1);
    // A turn from 170 to -170 degrees goes through 180, not through 0.
    const b = new ArrowAnimator();
    b.update(at([0, 0], 170), 0);
    expect(Math.abs(angle(run(b, at([0, 0], -170), 16, ANIM.arrowSettleMs / 2).dir))).toBeGreaterThan(170);
  });

  it("moves with inertia: starts slowly, gets 90 % of the way in arrowSettleMs, and does not overshoot", () => {
    const a = new ArrowAnimator();
    a.update(at([0, 0], 0), 0);
    const goal = at([100, 0], 90, 200);
    const first = a.update(goal, 16)!;
    expect(first.centre[0]).toBeLessThan(2);                  // a spring starts from rest: barely moved after a frame
    expect(angle(first.dir)).toBeLessThan(2);
    const settled = run(a, goal, 32, ANIM.arrowSettleMs);
    expect(settled.centre[0]).toBeGreaterThan(88);
    expect(settled.centre[0]).toBeLessThan(92);
    expect(angle(settled.dir)).toBeGreaterThan(79);
    let most = 0;
    for (let t = ANIM.arrowSettleMs + 16; t <= 3000; t += 16) most = Math.max(most, a.update(goal, t)!.centre[0]);
    expect(most).toBeLessThanOrEqual(100);
    expect(most).toBeCloseTo(100, 1);
  });

  it("shakes far less than the chain it is placed by", () => {
    // The chain's centre jumping a few pixels each frame (its pins' jitter, a pin found
    // or lost): the arrow drawn round it moves a small fraction of that from frame to frame.
    let seed = 1;
    const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2;   // -1..1
    const a = new ArrowAnimator();
    let shown: [number, number] | null = null, given: [number, number] | null = null, moved = 0, jumped = 0;
    for (let t = 0; t <= 5000; t += 33) {
      const target = at([300 + 6 * noise(), 400 + 6 * noise()], 30 + 10 * noise());
      const p = a.update(target, t)!;
      const tip: [number, number] = [p.centre[0] + p.dir[0] * p.along, p.centre[1] + p.dir[1] * p.along];
      const raw: [number, number] = [target.centre[0] + target.dir[0] * target.along, target.centre[1] + target.dir[1] * target.along];
      if (t > 1000 && shown && given) {
        moved += Math.hypot(tip[0] - shown[0], tip[1] - shown[1]);
        jumped += Math.hypot(raw[0] - given[0], raw[1] - given[1]);
      }
      shown = tip;
      given = raw;
    }
    expect(moved / jumped).toBeLessThan(0.1);
  });

  it("fades out where it was when the coach drops it, then is gone", () => {
    const a = new ArrowAnimator();
    const target = at([10, 20], -90, 50, 60);
    a.update(target, 0);
    a.update(target, 1000);
    const going = a.update(null, 1000 + ANIM.arrowFadeMs / 2)!;
    expect(going.alpha).toBeCloseTo(0.5);
    expect(going.dir[1]).toBeCloseTo(-1);
    expect(a.update(null, 1000 + ANIM.arrowFadeMs + 1)).toBeNull();
    expect(a.update(target, 2000)).toMatchObject({ centre: [10, 20], alpha: 0 });   // and comes back fresh
  });
});

describe("the lock-on rings", () => {
  it("close from lockScale times the pin's ring to the ring itself as the hold fills", () => {
    expect(lockRadius(10, 0)).toBeCloseTo(10 * ANIM.lockScale);
    expect(lockRadius(10, 1)).toBe(10);
    expect(lockRadius(10, 0.5)).toBeLessThan(10 * (1 + ANIM.lockScale) / 2);     // fast at first, then settling
    expect(lockAlpha(0)).toBe(0);
    expect(lockAlpha(1)).toBeCloseTo(0.95);
    expect(lockAlpha(0.5)).toBeGreaterThan(lockAlpha(0.1));
  });

  it("follow the hold as it fills, and open out smoothly when it is broken", () => {
    const h = new HoldAnimator();
    expect(h.update(0.2, 0)).toBe(0.2);
    expect(h.update(0.6, 16)).toBe(0.6);
    const after = h.update(0, 32);
    expect(after).toBeGreaterThan(0.4);                       // not snapped open
    let v = after;
    for (let t = 48; t <= 1000; t += 16) v = h.update(0, t);
    expect(v).toBe(0);
  });
});
