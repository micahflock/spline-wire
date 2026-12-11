// Which photo the core measures next, and each photo's status.
//
//   loading    waiting for the core to be ready (a photo taken before then
//              is measured as soon as it is)
//   queued     waiting for another photo's measurement
//   measuring
//   done       measured (document ok)
//   error      the document says what went wrong (with `view`, the photo can
//              still be fixed by hand), or there is no document: not a photo,
//              or a bug
//
// The worker runs one call at a time and Python cannot be interrupted, so the
// page asks for one measurement at a time too and coalesces: a photo whose
// options change while it is being measured (taps on the side buttons, a pin
// count typed digit by digit) is measured once more afterwards with the
// newest options, and the result in between is not shown. The photo the
// person is editing goes ahead of photos picked in bulk from the library.

import type { MeasureSteps, PhotoSource } from "../core/client";
import { CoreError, type Failure } from "../core/protocol";
import type { MeasureOptions, MeasurementDocument } from "../core/types";
import type { Status } from "./photos";

export interface CoreLike {
  measure(photo: string, options: MeasureOptions, source: PhotoSource, steps?: MeasureSteps): Promise<MeasurementDocument>;
}

/** How long a measurement took, ms (debug mode's photo details): in all, the
 * wait for the photos ahead of it, and the core's steps (core/client.ts). */
export interface MeasureTiming extends MeasureSteps {
  ms: number;
  waited: number;
}

export interface Update {
  status: Status;
  doc?: MeasurementDocument;
  failure?: Failure | null;
  /** How long the measurement took, ms. */
  ms?: number;
  /** And where the time went. */
  timing?: MeasureTiming;
}

export interface MeasurerDeps {
  core: CoreLike;
  /** The options to measure a photo with now; null if it was deleted. */
  options(id: string): MeasureOptions | null;
  source(id: string): PhotoSource;
  update(id: string, update: Update): void;
  now?: () => number;
}

export class Measurer {
  private ready = false;
  private readonly waiting: string[] = [];
  private running: string | null = null;
  private readonly again = new Set<string>();
  /** Forgotten (deleted) while being measured: its result is not delivered. */
  private readonly gone = new Set<string>();
  /** A task has the core to itself (exclusive), and the tasks waiting for it. */
  private held = false;
  private readonly holders: (() => void)[] = [];
  /** When each waiting photo was first asked for (its wait, for MeasureTiming). */
  private readonly asked = new Map<string, number>();
  private readonly now: () => number;

  constructor(private readonly deps: MeasurerDeps) {
    this.now = deps.now ?? (() => performance.now());
  }

  /** The core has loaded: start on what is waiting. */
  coreReady(): void {
    this.ready = true;
    for (const id of this.waiting) this.deps.update(id, { status: "queued" });
    void this.pump();
  }

  /** The core is loading again (its worker died): photos wait for it. */
  coreLoading(): void {
    this.ready = false;
    for (const id of this.waiting) this.deps.update(id, { status: "loading" });
  }

  /** Measure this photo with its current options. `urgent`: the person is
   * looking at it, so it goes before the others. */
  request(id: string, urgent = false): void {
    if (this.running === id) {
      this.gone.delete(id);                      // asked for again: wanted after all
      this.again.add(id);
      return;
    }
    const at = this.waiting.indexOf(id);
    if (at >= 0) this.waiting.splice(at, 1);
    if (!this.asked.has(id)) this.asked.set(id, this.now());
    if (urgent) this.waiting.unshift(id);
    else this.waiting.push(id);
    this.deps.update(id, { status: this.ready ? "queued" : "loading" });
    void this.pump();
  }

  /** The photo was deleted. */
  forget(id: string): void {
    const at = this.waiting.indexOf(id);
    if (at >= 0) this.waiting.splice(at, 1);
    this.again.delete(id);
    this.asked.delete(id);
    if (this.running === id) this.gone.add(id);
  }

  /** Run `task` with the core to itself: after the measurement under way, and before the next starts.
   * For what measures a photo outside the queue (finding colours measures it with trial options, the
   * files of a photo the worker let go measure it again): a queued measurement in between would see
   * the worker's copy with another channel, or leave its last measurement another than the page's. */
  exclusive<T>(task: () => Promise<T>): Promise<T> {
    const turn = new Promise<void>((resolve) => this.holders.push(resolve));
    this.handOver();
    return turn.then(task).finally(() => {
      this.held = false;
      if (!this.handOver()) void this.pump();
    });
  }

  /** The core to the next task waiting for it, if it is free. */
  private handOver(): boolean {
    if (this.held || this.running !== null || !this.holders.length) return false;
    this.held = true;
    this.holders.shift()!();
    return true;
  }

  /** Whether a measurement of this photo is waiting or under way: the page
   * takes no taps on it meanwhile, since a tap's meaning depends on the
   * pins the last measurement found. */
  busy(id: string): boolean {
    return this.running === id || this.waiting.includes(id);
  }

  private async pump(): Promise<void> {
    if (!this.ready || this.running !== null || this.held) return;
    const id = this.waiting.shift();
    if (id === undefined) return;
    this.running = id;
    let update: Update | null = null;
    try {
      update = await this.run(id);
    } finally {
      this.running = null;
    }
    // Options changed meanwhile: this result is already out of date, and the
    // next measurement follows at once. Otherwise it is published once the
    // photo is no longer busy, so the page can act on it at once.
    if (this.gone.delete(id)) update = null;     // deleted meanwhile: nothing to say about it
    else if (this.again.delete(id)) this.waiting.unshift(id);
    else if (update) this.deps.update(id, update);
    if (!this.handOver()) void this.pump();
  }

  private async run(id: string): Promise<Update | null> {
    const options = this.deps.options(id);
    if (!options) return null;
    this.deps.update(id, { status: "measuring" });
    const t0 = this.now();
    const waited = t0 - (this.asked.get(id) ?? t0);
    this.asked.delete(id);
    const steps: MeasureSteps = {};
    let update: Update;
    try {
      const doc = await this.deps.core.measure(id, options, this.deps.source(id), steps);
      update = { status: doc.ok ? "done" : "error", doc, failure: null };
    } catch (err) {
      update = { status: "error", failure: toFailure(err) };
    }
    update.ms = this.now() - t0;
    update.timing = { ms: update.ms, waited, ...steps };
    return update;
  }
}

/** For debug mode's photo details: "measured 3.4 s (read 0.1, open 1.2, measure 2.1 s), waited 0.5 s". */
export function measureTimingText(t: MeasureTiming): string {
  const s = (ms: number) => (ms / 1000).toFixed(1);
  const parts = (["read", "open", "measure"] as const).filter((k) => t[k] !== undefined).map((k) => `${k} ${s(t[k]!)}`);
  return `measured ${s(t.ms)} s${parts.length ? ` (${parts.join(", ")} s)` : ""}${t.waited >= 50 ? `, waited ${s(t.waited)} s` : ""}`;
}

export function toFailure(err: unknown): Failure {
  if (err instanceof CoreError) return err.failure;
  const e = err as { name?: string; message?: string };
  return { kind: "bug", type: e?.name ?? "Error", message: String(e?.message ?? err) };
}
