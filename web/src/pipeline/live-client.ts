// The page's side of live-worker.ts: analyse(points) as a promise (core/rpc.ts).
// The worker is made on first use; if it dies, the next call makes a new one.

import type { FrameAnalysis, FramePoints } from "../core/protocol";
import { RpcClient, type WorkerLike } from "../core/rpc";

/** The live analysis worker's one method. */
export interface LiveMethods {
  analyse: { args: FramePoints; result: FrameAnalysis };
}

export class LiveAnalyser {
  private readonly rpc: RpcClient<LiveMethods>;

  constructor(makeWorker: () => WorkerLike) {
    this.rpc = new RpcClient(makeWorker, {
      died: (ev) => new Error(ev ? `the live analysis stopped: ${ev.message}` : "a reply from the live analysis could not be read"),
      unsent: (e) => new Error(`the live analysis could not be sent: ${e.message}`),
    });
  }

  analyse(points: FramePoints): Promise<FrameAnalysis> {
    return this.rpc.call("analyse", points);
  }

  close(): void {
    this.rpc.close(new Error("the live analysis was closed"));
  }
}
