// A trace of one run of the engine, for debugging it and for checking another
// implementation of it stage by stage: every decision that compares a value
// with a threshold (decide), and what each stage ends with (stage).
//
// Off by default. Off, a hook costs one branch: decide() makes its comparison
// and returns it, stage() returns at once. On (traced), decide() records the
// comparison it made, so the recorded test is the one that ran, with its key,
// value, threshold and unit; the margin is value - threshold.
//
// Keys are positions, never loop counters: a candidate's rounded centre in
// photo pixels, a pin's place on the chain, a solver start's number. A
// detection one implementation misses then does not shift the keys after it.
// The same key may repeat (a refinement's two passes, a step tried from
// several walks): records keep the order they were made in.

export type Op = "<" | "<=" | ">" | ">=";

/** What a decision's value is measured in. "ratio" and "cost" are compared
 * relative to the threshold, the rest absolutely. */
export type Unit = "px" | "gray" | "mm" | "deg" | "rad" | "ratio" | "count" | "cost";

export interface Decision {
  stage: string;
  name: string;
  key: readonly number[];
  value: number;
  op: Op;
  threshold: number;
  unit: Unit;
  result: boolean;
}

export interface StageRecord {
  stage: string;
  data: unknown;
  /** Milliseconds since the previous stage record (or the trace's start), with timings on. */
  ms?: number;
}

export interface TraceOptions {
  /** Time each stage record from the one before it. */
  timings?: boolean;
  /** Keep only the decisions this says yes to; every decision is still counted. */
  keep?: (d: Decision) => boolean;
}

export class Trace {
  readonly decisions: Decision[] = [];
  readonly stages: StageRecord[] = [];
  /** Per "stage/name": decisions made, how many came out true, how many were kept. */
  readonly counts = new Map<string, { made: number; true: number; kept: number }>();
  private mark: number;

  constructor(readonly options: TraceOptions = {}) {
    this.mark = options.timings ? performance.now() : 0;
  }

  decision(d: Decision): void {
    const id = `${d.stage}/${d.name}`;
    let c = this.counts.get(id);
    if (!c) this.counts.set(id, (c = { made: 0, true: 0, kept: 0 }));
    c.made++;
    if (d.result) c.true++;
    if (this.options.keep && !this.options.keep(d)) return;
    c.kept++;
    this.decisions.push(d);
  }

  stage(name: string, data: unknown): void {
    const rec: StageRecord = { stage: name, data };
    if (this.options.timings) {
      const now = performance.now();
      rec.ms = now - this.mark;
      this.mark = now;
    }
    this.stages.push(rec);
  }
}

let current: Trace | null = null;

/** Whether a trace is being recorded: for a hook whose data costs time to gather. */
export function tracing(): boolean {
  return current !== null;
}

/** Run fn with a trace recording; the trace in force before is restored after. */
export function traced<T>(fn: () => T, options: TraceOptions = {}): { result: T; trace: Trace } {
  const outer = current;
  const trace = new Trace(options);
  current = trace;
  try {
    return { result: fn(), trace };
  } finally {
    current = outer;
  }
}

/** value op threshold, recorded when a trace is on. Write `a < b` as
 * decide(stage, name, key, a, "<", b, unit): the same comparison, NaN
 * included, so the code's behaviour is unchanged. */
export function decide(stage: string, name: string, key: readonly number[], value: number, op: Op, threshold: number, unit: Unit): boolean {
  const result = op === "<" ? value < threshold : op === "<=" ? value <= threshold : op === ">" ? value > threshold : value >= threshold;
  if (current !== null) current.decision({ stage, name, key, value, op, threshold, unit, result });
  return result;
}

/** What a stage ended with; `data` is called only when a trace is on. */
export function stage(name: string, data: () => unknown): void {
  if (current !== null) current.stage(name, data());
}

const NO_KEY: readonly number[] = [];

/** A key from up to six numbers, each rounded to a whole number (Math.round,
 * halves up): positions to whole pixels; indices stay as they are. Off, it
 * makes nothing. */
export function key(a: number, b?: number, c?: number, d?: number, e?: number, f?: number): readonly number[] {
  if (current === null) return NO_KEY;
  const out = [Math.round(a)];
  for (const v of [b, c, d, e, f]) if (v !== undefined) out.push(Math.round(v));
  return out;
}
