// The live view's work size: how finely the camera view draws the regions its
// detector reads (overlay/region.ts), for phones too slow for the standard size
// (debug mode's Settings, Work size; docs/web-build.md Log, 2026-12-06).
//
// The scale applies to the tracked rims' size (REGIONS.target) and to the
// scan's full frame and quarters (fullLongSide, tileLongSide); work pixels, and
// so the detector's time, go with its square. Not to the finest a tracked
// region is drawn (finestLongSide): a chain whose rims are already under the
// target there is drawn as finely as before (on the 1440×1920 stream the rims
// are ~34 video px at a span of 0.40 and ~21 at 0.25, and the finest is the
// video's own pixels), since rims drawn under ~17 px were lost on the renders.
// The dot chain's regions are left as they are (region.ts, RegionTracker.workScale). Measured in experiments/live_view/work_size.ts
// (README.md, Findings 2026-12-06): see WORK_SIZES.
//
// Auto starts at the standard size and steps down one size each time the
// detector's median over the last AUTO.frames tracked frames is over
// AUTO.slowMs; it never steps back up while the view is open (a phone that was
// slow stays slow, and a size going up and down would make the readings hard
// to compare). Only tracked frames count: the scan's regions are several times
// larger by design (a full frame of ~1.1 MP against a tracked region's
// 0.1-0.3), and the hold is made while tracking.

export type FixedWorkSize = "standard" | "small" | "smaller";
export type WorkSize = FixedWorkSize | "auto";

/** The work sizes, as a scale of the standard one (1: as measured for the
 * snap-fit chain's rims, REGIONS). */
export const WORK_SIZES: Record<FixedWorkSize, number> = { standard: 1, small: 0.75, smaller: 0.6 };
export const WORK_SIZE_CHOICES: readonly WorkSize[] = ["standard", "small", "smaller", "auto"];
const STEPS: readonly FixedWorkSize[] = ["standard", "small", "smaller"];

/** Auto's limits: a detector slower than `slowMs` on a tracked frame (median of
 * the last `frames` tracked frames) steps the size down. The iPhone's tracked
 * region costs ~3 ms (frame 20+3 ms, build 24), so it never steps; the Android
 * phone's 329-585 ms (2026-12-05) does after `frames` tracked frames, a few
 * seconds at its 1-2 frames a second. */
export const AUTO = { slowMs: 40, frames: 6 };

export function isWorkSize(v: unknown): v is WorkSize {
  return (WORK_SIZE_CHOICES as readonly unknown[]).includes(v);
}

/** The work size a view reads at, and Auto's choice frame by frame. */
export class WorkSizer {
  private size: FixedWorkSize;
  private recent: number[] = [];
  /** Steps Auto has taken down (0 for a fixed size). */
  steps = 0;

  constructor(readonly chosen: WorkSize = "standard") {
    this.size = chosen === "auto" ? "standard" : chosen;
  }

  /** The size in use now. */
  get current(): FixedWorkSize {
    return this.size;
  }

  /** Scale of the standard work size (WORK_SIZES). */
  get scale(): number {
    return WORK_SIZES[this.size];
  }

  /** One frame's detector time, ms, and whether it was a tracked region's.
   * With Auto, true when the size just stepped down. */
  observe(blobMs: number, tracked = true): boolean {
    if (this.chosen !== "auto" || !tracked || !Number.isFinite(blobMs)) return false;
    this.recent.push(blobMs);
    if (this.recent.length > AUTO.frames) this.recent.shift();
    if (this.recent.length < AUTO.frames || this.size === STEPS.at(-1)) return false;
    if (median(this.recent) <= AUTO.slowMs) return false;
    this.size = STEPS[STEPS.indexOf(this.size) + 1]!;
    this.steps++;
    this.recent = [];                    // the next step judged on frames at the new size
    return true;
  }

  /** For the camera view's info line: "work standard", "work small ×0.75", "work auto: small ×0.75". */
  get text(): string {
    const now = this.size === "standard" ? "standard" : `${this.size} ×${WORK_SIZES[this.size]}`;
    return this.chosen === "auto" ? `work auto: ${now}` : `work ${now}`;
  }
}

/** The middle value (the upper of the two middle ones for an even count); 0 for none. */
export function median(v: readonly number[]): number {
  if (!v.length) return 0;
  const s = [...v].sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

/** The camera view's region line (Debug): the last region drawn and the work
 * size, "region track 722×605, work small ×0.75" ("region –" before the first). */
export function regionLine(region: string, work: string): string {
  return `region ${region || "–"}` + (work ? `, ${work}` : "");
}
