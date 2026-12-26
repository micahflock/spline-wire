// When the live view half-locks: the chain is in view, some or all of its pins
// found, but the still is never taken. The camera view then offers to teach the
// camera's focal length (camera-view.ts), since without it
// the live view reads a stream at the full sensor size (stream.ts) and, on a
// camera other than the phone's main one, works the focal length out from the
// chain on every analysis (10-100 times the cost with it known, focal.ts
// estimatingIntervalMs; on every camera until 2026-12-26). On a two-year-old Galaxy
// (2026-12-11, the owner) it found a few pins and never locked; with the
// focal length taught from a photo it did better.
//
// Pure: feed it the coach's state as it is drawn, read whether to offer.

import type { CoachState } from "../overlay/types";

export const PARTIAL_LOCK = {
  /** The chain seen this long without the still being taken. Not measured: a
   * person who frames the chain in a few seconds is not asked; one who has
   * been at it for twice as long is. */
  SEEN_MS: 6000,
  /** A spell without the chain longer than this starts the count again: the
   * phone put down or pointed away. Longer than the coach's own gaps between
   * readings with the focal length estimated (once a second, more on a slow phone). */
  LOST_MS: 2500,
};

/** Has the live view seen the chain for PARTIAL_LOCK.SEEN_MS without taking the still? */
export class PartialLock {
  private since: number | null = null;
  private lastSeen = -Infinity;

  /** The coach's state at time `t` (ms). True while the view is half-locked. */
  update(t: number, s: Pick<CoachState, "phase" | "pinsFound">): boolean {
    if (s.phase === "capture" || s.phase === "captured") {
      this.reset();
      return false;
    }
    if (s.phase !== "searching" && s.pinsFound >= 3) {
      if (this.since === null || t - this.lastSeen > PARTIAL_LOCK.LOST_MS) this.since = t;
      this.lastSeen = t;
    }
    return this.since !== null && t - this.lastSeen <= PARTIAL_LOCK.LOST_MS && t - this.since >= PARTIAL_LOCK.SEEN_MS;
  }

  reset(): void {
    this.since = null;
    this.lastSeen = -Infinity;
  }
}
