// What the camera view offers when the still is not taken (camera-view.ts), one card at a time over the picture.
//
// PartialLock: the live view half-locks: the chain is in view, some or all of its pins
// found, but the still is never taken. The camera view then offers to teach the
// camera's focal length, since without it
// the live view reads a stream at the full sensor size (stream.ts) and, on a
// camera other than the phone's main one, works the focal length out from the
// chain on every analysis (10-100 times the cost with it known, focal.ts
// estimatingIntervalMs; on every camera until 2026-12-26). On a two-year-old Galaxy
// (2026-12-11, the owner) it found a few pins and never locked; with the
// focal length taught from a photo it did better.
//
// NoPhoto: no still for a while and no headway, whatever the reason: the system camera and Upload are offered, which
// until 2026-12-26 a view that opened never did.
//
// Pure: feed them the coach's state as it is drawn, read whether to offer.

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

export const NO_PHOTO = {
  /** Without headway for this long. Not measured: twice what framing the chain takes, and more than any one of the
   * coach's messages takes to read and act on. */
  STALLED_MS: 15_000,
  /** And in any case after this long. */
  MOST_MS: 30_000,
  /** The lens card (PartialLock) stays up this long at least before this one takes its place: time to read it. */
  LENS_MS: 10_000,
};

/** Has the view gone on for long without taking the still, and without getting nearer to it? */
export class NoPhoto {
  /** When this try began, and its last headway. */
  private from: number | null = null;
  private headway = 0;
  private lastSeen = -Infinity;
  private best = 0;
  private readonly said = new Set<string>();
  /** Offered: stays until answered, but if there was no chain in view then, until there is one. */
  private offered: "chain" | "no chain" | null = null;
  /** Put away for this opening (Keep scanning). */
  private away = false;

  get answered(): boolean {
    return this.away;
  }

  /** The coach's state at time `t` (ms), or null before there is one. True while the other ways are offered.
   * Headway is the chain come into view, more of its pins than before, something the coach had not said yet, or the
   * hold begun: a person being coached, not one who is stuck. */
  update(t: number, s: Pick<CoachState, "phase" | "pinsFound" | "problems"> | null): boolean {
    if (this.away) return false;
    if (s?.phase === "capture" || s?.phase === "captured") {
      this.restart();
      return false;
    }
    if (s && s.phase !== "searching" && s.pinsFound >= 3) {
      const back = t - this.lastSeen > PARTIAL_LOCK.LOST_MS, say = s.phase === "steady" ? "steady" : s.problems[0];
      if (back && this.offered === "no chain") this.restart();
      if (back || s.pinsFound > this.best || (say && !this.said.has(say))) this.headway = t;
      this.lastSeen = t;
      this.best = Math.max(this.best, s.pinsFound);
      if (say) this.said.add(say);
    }
    if (this.from === null) this.from = this.headway = t;
    if (!this.offered && (t - this.headway >= NO_PHOTO.STALLED_MS || t - this.from >= NO_PHOTO.MOST_MS)) {
      this.offered = t - this.lastSeen > PARTIAL_LOCK.LOST_MS ? "no chain" : "chain";
    }
    return this.offered !== null;
  }

  /** The time starts over: something else came of the view (a code read, the lens taught), or a still. */
  restart(): void {
    this.from = null;
    this.lastSeen = -Infinity;
    this.best = 0;
    this.said.clear();
    this.offered = null;
  }

  /** Not offered again in this opening. */
  putAway(): void {
    this.away = true;
  }

  /** A new opening. */
  begin(): void {
    this.restart();
    this.away = false;
  }
}
