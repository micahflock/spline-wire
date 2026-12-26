// Does the chain in view have the number of pins that is set? The live view
// is told the count (Settings, Pins) and coached toward it, so a wrong one
// showed as "Some rims can't be read" for ever (more set than the chain has)
// or as a full count and a photo without the chain's last pins (fewer set).
//
//   - Fewer pins than set, and always as many: CountWatch.
//   - More: ordering stops at the set count (order.ts, nPins), so the pins past
//     the ends are looked for here, among the frame's other blobs (pastEnds).
//
// The coach says so (coach.ts); the measured photo has its own warning (pipeline).

import { median } from "./blobs";
import type { Blob } from "./types";

/** What a blob past an end must be to count as one more pin, against the three pins it follows. */
export const PAST_END = {
  /** Its distance from the end, in links. */
  link: [0.75, 1.25] as const,
  /** Its contrast and its diameter, as a share of theirs. A look-alike that is not a pin stays out: the end pin's own
   * shadow on the owner's clip of 2026-12-01 (contrast 21-29 by rims of 98-170), a washer a pitch past the end in one
   * of 50 rendered scenes (0.55 of the dots'). The rims on that clip differ from their neighbors by up to 1.4. */
  contrast: [0.6, 1.67] as const,
  diameter: [0.75, 1.33] as const,
  /** Followed no farther than this from an end. */
  most: 200,
};

export interface PastEnds {
  /** Pins like the chain's own past its first pin and past its last, from the end outward. */
  before: Blob[];
  after: Blob[];
  /** Something lies where the next pin would be, like a pin or not: ordering may take it for the end pin in one
   * frame and not in the next, so the chain's pins are not the same ones from frame to frame. */
  any: boolean;
}

/** The blobs that carry `chain` (in order) on past its ends, among `all`: a pitch on, turning no more than
 * `maxBendDeg`, and like the pins they follow (PAST_END). */
export function pastEnds(chain: readonly Blob[], all: readonly Blob[], maxBendDeg: number): PastEnds {
  if (chain.length < 4) return { before: [], after: [], any: false };
  const used = new Set(chain);
  const a = follow([...chain].reverse(), all, used, maxBendDeg), b = follow([...chain], all, used, maxBendDeg);
  return { before: a.pins, after: b.pins, any: a.any || b.any };
}

function follow(walk: Blob[], all: readonly Blob[], used: Set<Blob>, maxBendDeg: number): { pins: Blob[]; any: boolean } {
  const pins: Blob[] = [];
  let any = false;
  while (pins.length < PAST_END.most) {
    const [p, q, r, s] = [walk.at(-1)!, walk.at(-2)!, walk.at(-3)!, walk.at(-4)!];
    const link = median([dist(p, q), dist(q, r), dist(r, s)]);
    const heading = Math.atan2(p.y - q.y, p.x - q.x);
    let best: Blob | null = null, bestCost = Infinity;
    for (const b of all) {
      if (used.has(b)) continue;
      const links = dist(b, p) / link;
      if (links < PAST_END.link[0] || links > PAST_END.link[1]) continue;
      let turn = Math.abs(Math.atan2(b.y - p.y, b.x - p.x) - heading);
      if (turn > Math.PI) turn = 2 * Math.PI - turn;
      if (turn > (maxBendDeg * Math.PI) / 180) continue;
      any = true;
      if (!alike(b, [p, q, r])) continue;
      const cost = turn / Math.PI + Math.abs(links - 1);
      if (cost < bestCost) [best, bestCost] = [b, cost];
    }
    if (!best) break;
    pins.push(best);
    used.add(best);
    walk.push(best);
  }
  return { pins, any };
}

/** Whether `b` looks like the pins `by`: as contrasty, and as large. */
export function alike(b: Blob, by: readonly Blob[]): boolean {
  const c = b.contrast / Math.max(1, median(by.map((p) => p.contrast))), d = b.d / median(by.map((p) => p.d));
  return c >= PAST_END.contrast[0] && c <= PAST_END.contrast[1] && d >= PAST_END.diameter[0] && d <= PAST_END.diameter[1];
}

/** How many more pins than the `chain.length` ordered are in view. An end of `chain` unlike the pins next to it is a
 * look-alike that ordering took in a pin's place, and makes up for one of those found past the other end. */
export function extraPins(chain: readonly Blob[], past: PastEnds): number {
  const found = past.before.length + past.after.length;
  if (!found) return 0;
  const odd = Number(!alike(chain[0]!, chain.slice(1, 4))) + Number(!alike(chain.at(-1)!, chain.slice(-4, -1)));
  return Math.max(0, found - odd);
}

function dist(a: Blob, b: Blob): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** When the same count holds. */
export const COUNT = {
  /** The readings judged: the last `ms`, or the last `readings` when those took longer (a slow phone). Long enough
   * that a phone still being brought over the chain, or a hand shading it, has changed the count meanwhile. */
  ms: 3000,
  readings: 4,
  /** The share of them that must agree, and the looser share that keeps a count once it was given. */
  share: { enter: 0.8, keep: 0.6 },
};

/** The pin count most of the last readings agree on. */
export class CountWatch {
  private seen: { t: number; n: number }[] = [];
  private given: number | null = null;

  /** One reading's count at `t`, ms. */
  add(t: number, n: number): void {
    this.seen.push({ t, n });
    while (this.seen.length > COUNT.readings && t - this.seen[1]!.t >= COUNT.ms) this.seen.shift();
  }

  /** The count, or null while there are too few readings or they differ. */
  steady(): number | null {
    const s = this.seen;
    if (s.length < COUNT.readings || s.at(-1)!.t - s[0]!.t < COUNT.ms) return (this.given = null);
    const n = mode(s.map((r) => r.n)), share = s.filter((r) => r.n === n).length / s.length;
    return (this.given = share >= (this.given === n ? COUNT.share.keep : COUNT.share.enter) ? n : null);
  }

  clear(): void {
    this.seen = [];
    this.given = null;
  }
}

/** The commonest value (the larger of two as common); 0 for none. */
export function mode(v: readonly number[]): number {
  const times = new Map<number, number>();
  for (const x of v) times.set(x, (times.get(x) ?? 0) + 1);
  return [...times].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0]?.[0] ?? 0;
}
