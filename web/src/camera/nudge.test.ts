import { describe, expect, it } from "vitest";
import type { CoachState, Problem } from "../overlay/types";
import { NO_PHOTO, NoPhoto, PARTIAL_LOCK, PartialLock } from "./nudge";

describe("the live view's partial lock", () => {
  const { SEEN_MS, LOST_MS } = PARTIAL_LOCK;
  /** Readings every `step` ms from `t0` to `t1`, each `s`; what the last said. */
  const feed = (lock: PartialLock, t0: number, t1: number, s: { phase: "searching" | "adjusting" | "steady" | "capture" | "captured"; pinsFound: number }, step = 1000) => {
    let out = false;
    for (let t = t0; t <= t1; t += step) out = lock.update(t, s);
    return out;
  };

  it("is offered once the chain has been in view SEEN_MS without the still", () => {
    const lock = new PartialLock();
    expect(feed(lock, 0, SEEN_MS - 1000, { phase: "adjusting", pinsFound: 5 })).toBe(false);
    expect(lock.update(SEEN_MS, { phase: "adjusting", pinsFound: 5 })).toBe(true);
    // A hold that never completes (readings too far apart on a slow phone) counts the same.
    expect(lock.update(SEEN_MS + 1000, { phase: "steady", pinsFound: 13 })).toBe(true);
  });

  it("does not count time without the chain, and starts again after a long spell without it", () => {
    const lock = new PartialLock();
    expect(feed(lock, 0, 60_000, { phase: "searching", pinsFound: 0 })).toBe(false);
    expect(feed(lock, 61_000, 64_000, { phase: "adjusting", pinsFound: 4 })).toBe(false);
    // Lost for longer than LOST_MS: the count starts again.
    expect(lock.update(64_000 + LOST_MS + 1, { phase: "adjusting", pinsFound: 4 })).toBe(false);
    // A short spell without it (a smeared frame) does not.
    const lock2 = new PartialLock();
    feed(lock2, 0, 3000, { phase: "adjusting", pinsFound: 4 });
    lock2.update(4000, { phase: "searching", pinsFound: 0 });
    expect(feed(lock2, 5000, SEEN_MS, { phase: "adjusting", pinsFound: 4 })).toBe(true);
  });

  it("goes when the chain has gone for LOST_MS", () => {
    const lock = new PartialLock();
    expect(feed(lock, 0, SEEN_MS, { phase: "adjusting", pinsFound: 4 })).toBe(true);
    expect(lock.update(SEEN_MS + LOST_MS + 1, { phase: "searching", pinsFound: 0 })).toBe(false);
  });

  it("is not offered once the still is taken, and counts again from then", () => {
    const lock = new PartialLock();
    feed(lock, 0, SEEN_MS - 1000, { phase: "adjusting", pinsFound: 4 });
    expect(lock.update(SEEN_MS - 500, { phase: "capture", pinsFound: 13 })).toBe(false);
    expect(lock.update(SEEN_MS, { phase: "adjusting", pinsFound: 4 })).toBe(false);
    expect(feed(lock, SEEN_MS + 1000, 2 * SEEN_MS, { phase: "adjusting", pinsFound: 4 })).toBe(true);
  });

  it("needs three pins: fewer is no chain", () => {
    const lock = new PartialLock();
    expect(feed(lock, 0, 3 * SEEN_MS, { phase: "adjusting", pinsFound: 2 })).toBe(false);
  });
});

describe("no photo taken: the other ways", () => {
  const { STALLED_MS, MOST_MS } = NO_PHOTO;
  type State = Pick<CoachState, "phase" | "pinsFound" | "problems">;
  const seen = (pinsFound: number, ...problems: Problem[]): State => ({ phase: problems.length ? "adjusting" : "steady", pinsFound, problems });
  const none: State = { phase: "searching", pinsFound: 0, problems: ["no-chain"] };
  /** `state(t)` every `step` ms from `t0` to `t1`; when it was first offered. */
  const feed = (p: NoPhoto, t0: number, t1: number, state: (t: number) => State | null, step = 100): number | null => {
    let at: number | null = null;
    for (let t = t0; t <= t1; t += step) if (p.update(t, state(t)) && at === null) at = t;
    return at;
  };

  it("are offered after STALLED_MS without headway, whatever the view shows, and on a phone with no readings", () => {
    for (const s of [null, none, seen(13), seen(13, "tilted"), seen(7, "pins-missing")]) expect(feed(new NoPhoto(), 0, 60_000, () => s), JSON.stringify(s)).toBe(STALLED_MS);
    expect(feed(new NoPhoto(), 0, 60_000, () => seen(13, "tilted"), 1600)).toBe(16_000);
    // The same few messages by turns are no headway, nor a chain lost for a moment.
    expect(feed(new NoPhoto(), 0, 60_000, (t) => (t % 4000 < 1500 ? seen(13, "tilted") : t % 4000 < 2000 ? none : seen(12, "pins-missing")))).toBeLessThan(STALLED_MS + 4100);
  });

  it("are not offered while the person gets nearer, but are after MOST_MS", () => {
    // Framed at 5 s; more pins every 4 s; then the tilt; then steady at 20 s, and the photo.
    const p = new NoPhoto();
    const aiming = (t: number) => (t < 5000 ? none : t < 17_000 ? seen(5 + 2 * Math.floor((t - 5000) / 4000), "pins-missing") : t < 20_000 ? seen(13, "tilted") : seen(13));
    expect(feed(p, 0, 20_700, aiming)).toBeNull();
    expect(p.update(20_800, { phase: "capture", pinsFound: 13, problems: [] })).toBe(false);
    // The still failed: the time starts over.
    expect(feed(p, 22_000, 22_000 + STALLED_MS - 100, () => seen(13))).toBeNull();
    // Always nearer, and never there.
    let k = 0;
    expect(feed(new NoPhoto(), 0, 60_000, (t) => seen(3 + Math.floor((k = t) / 5000), "pins-missing"))).toBe(MOST_MS);
    expect(k).toBe(60_000);
  });

  it("go when a chain comes into view, if there was none; stay, once offered, while the person tries on", () => {
    const p = new NoPhoto();
    expect(feed(p, 0, 16_000, () => none)).toBe(STALLED_MS);
    expect(p.update(16_100, seen(13, "too-far"))).toBe(false);
    expect(feed(p, 16_200, 16_100 + STALLED_MS, () => seen(13, "too-far"))).toBe(16_100 + STALLED_MS);
    expect(p.update(32_000, seen(13))).toBe(true);
    expect(feed(p, 32_100, 40_000, () => none)).not.toBeNull();
  });

  it("start over when something else came of the view, and stay away once put away, until the next opening", () => {
    const p = new NoPhoto();
    feed(p, 0, 14_000, () => none);
    p.restart();                                                     // a code read, the lens taught
    expect(feed(p, 14_100, 29_000, () => none)).toBeNull();
    expect(p.update(29_100, none)).toBe(true);
    p.putAway();
    expect(feed(p, 29_200, 90_000, () => none)).toBeNull();
    p.begin();
    expect(feed(p, 100_000, 120_000, () => none)).toBe(100_000 + STALLED_MS);
  });
});
