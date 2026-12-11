import { describe, expect, it } from "vitest";
import { PARTIAL_LOCK, PartialLock } from "./nudge";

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
