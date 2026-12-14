// The page's handle on the core worker: typed calls that return promises.
//
//   const core = new CoreClient(() => makeCoreWorker());
//   const doc = await core.measure(photoId, options, () => blobFromIndexedDb(photoId));
//
// Calls run one at a time in the worker. A stale measure (the person changed
// the options again before the last one finished) is not cancelled, since a
// worker's work cannot be interrupted; instead `latest` lets the page skip
// work that is already out of date.

import { CoreError, type Commands, type EnginePreviews, type Failure } from "./protocol";
import { RpcClient, type WorkerLike } from "./rpc";
import type { MeasureOptions, MeasurementDocument } from "./types";

export type { WorkerLike };

export interface PhotoSource {
  name: string;
  /** A fresh copy of the photo's bytes: they are transferred to the worker. */
  bytes(): Promise<ArrayBuffer>;
}

/** Where a measurement's time went, ms: the photo's bytes read from the page's
 * store, the photo opened in the worker (decoded, its previews made), and the
 * pipeline itself (with a first, refused try while the photo was not open). */
export interface MeasureSteps {
  read?: number;
  open?: number;
  measure?: number;
}

export class CoreClient {
  /** Set it to have the engine make the previews of photos the browser cannot draw
   * (HEIC outside Safari) when it opens them for measuring: called with each. */
  onPreviews: ((photo: string, previews: EnginePreviews) => void) | null = null;
  private readonly rpc: RpcClient<Commands, Failure>;
  private readonly generation = new Map<string, number>();

  constructor(make: () => WorkerLike) {
    this.rpc = new RpcClient(make, {
      failed: (failure) => new CoreError(failure),
      // A worker that dies (out of memory on a phone, most likely) takes its
      // calls with it; the next call starts a new worker.
      died: (ev) => new CoreError({
        kind: "bug", type: "WorkerError",
        message: ev ? ev.message || "the measuring engine stopped (the browser may be out of memory)"
          : "a reply from the measuring engine could not be read",
      }),
      // Not sent (the arguments could not be cloned, or a buffer was transferred already): a bug, not the photo.
      unsent: (e) => new CoreError({ kind: "bug", type: e.name || "Error", message: `the request could not be sent: ${e.message}` }),
    });
  }

  call<C extends keyof Commands>(cmd: C, args: Commands[C]["args"], transfer: Transferable[] = []): Promise<Commands[C]["result"]> {
    return this.rpc.call(cmd, args, transfer);
  }

  /** Start the worker now, e.g. while the person is still taking the photo. */
  preload(): Promise<Commands["load"]["result"]> {
    return this.call("load", {});
  }

  /** Measure a photo, opening it in the worker first if it is not (or no longer) open there.
   * `steps`, if given, is filled in with where the time went (debug mode's photo details). */
  async measure(photo: string, options: MeasureOptions, source: PhotoSource, steps?: MeasureSteps): Promise<MeasurementDocument> {
    let t = performance.now();
    const lap = (key: keyof MeasureSteps) => {
      const now = performance.now();
      if (steps) steps[key] = (steps[key] ?? 0) + (now - t);
      t = now;
    };
    try {
      return await this.call("measure", { photo, options });
    } catch (err) {
      if (!(err instanceof CoreError) || err.failure.kind !== "closed") throw err;
    } finally {
      lap("measure");
    }
    const data = await source.bytes();
    lap("read");
    const opened = await this.call("open", {
      photo, name: source.name, data, previews: !!this.onPreviews, channel: options.chain.gray_channel ?? "luma",
    }, [data]);
    lap("open");
    if (opened.previews) this.onPreviews?.(photo, opened.previews);
    try {
      return await this.call("measure", { photo, options });
    } finally {
      lap("measure");
    }
  }

  /** For "measure the latest options only": returns a function that says
   * whether a newer request for this photo has been made since. */
  latest(photo: string): () => boolean {
    const g = (this.generation.get(photo) ?? 0) + 1;
    this.generation.set(photo, g);
    return () => this.generation.get(photo) === g;
  }

  /** Throw the worker away and free its memory. The next call starts a new one. */
  restart(): void {
    this.rpc.close(new CoreError({ kind: "bug", message: "the measuring engine was restarted" }));
  }
}
