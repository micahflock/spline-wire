import { afterEach, describe, expect, it, vi } from "vitest";
import { RpcClient, serve, transfer, type WorkerLike } from "./rpc";

interface Methods {
  twice: { args: number; result: number };
  wait: { args: { ms: number; v: string }; result: string };
  bytes: { args: number; result: Uint8Array };
  fail: { args: string; result: never };
}

/** A worker running serve() in this thread: what the page posts reaches the worker's
 * scope, what the worker posts reaches the page, each a task later, with what was transferred. */
function pair(opts: { died?: (ev: ErrorEvent | null) => Error; timeoutMs?: number } = {}) {
  const posted: { msg: unknown; transfer: Transferable[] }[] = [];
  const scope = {
    onmessage: null as ((ev: MessageEvent) => void) | null,
    postMessage(msg: unknown, transfer: Transferable[] = []) {
      posted.push({ msg, transfer });
      setTimeout(() => worker.onmessage?.({ data: msg } as MessageEvent));
    },
  };
  const worker: WorkerLike & { terminated: boolean } = {
    onmessage: null, onerror: null, onmessageerror: null, terminated: false,
    postMessage: (msg) => void setTimeout(() => scope.onmessage?.({ data: msg } as MessageEvent)),
    terminate: () => void (worker.terminated = true),
  };
  serve<Methods>({
    twice: (n) => 2 * n,
    wait: ({ ms, v }) => new Promise((r) => setTimeout(() => r(v), ms)),
    bytes: (n) => {
      const b = new Uint8Array(n);
      return transfer(b, [b.buffer]);
    },
    fail: (why) => {
      throw new RangeError(why);
    },
  }, (err) => `${(err as Error).name}: ${(err as Error).message}`, scope);
  let made = 0;
  const client = new RpcClient<Methods>(() => (made++, worker), {
    died: opts.died ?? ((ev) => new Error(ev ? `stopped: ${ev.message}` : "unreadable")),
    ...(opts.timeoutMs ? { timeout: { ms: opts.timeoutMs, error: () => new Error("no answer") } } : {}),
  });
  return { client, worker, posted, made: () => made };
}

afterEach(() => void vi.useRealTimers());

describe("the worker RPC", () => {
  it("answers each call with its own result, in order, an async handler finished before the next starts", async () => {
    const { client, made } = pair();
    const order: string[] = [];
    const calls = [
      client.call("wait", { ms: 20, v: "slow" }).then((v) => void order.push(v)),
      client.call("wait", { ms: 0, v: "fast" }).then((v) => void order.push(v)),
      client.call("twice", 21).then((v) => void order.push(String(v))),
    ];
    expect(client.pending).toBe(3);
    await Promise.all(calls);
    expect(order).toEqual(["slow", "fast", "42"]);
    expect(client.pending).toBe(0);
    expect(made()).toBe(1);
  });

  it("transfers what a handler marks, and carries failures and unknown commands back", async () => {
    const { client, posted } = pair();
    const b = await client.call("bytes", 4);
    expect(b).toHaveLength(4);
    expect(posted[0]!.transfer).toEqual([(posted[0]!.msg as { result: Uint8Array }).result.buffer]);
    await expect(client.call("fail", "too far")).rejects.toThrow(new Error("RangeError: too far"));
    await expect(client.call("nothing" as "twice", 1)).rejects.toThrow("TypeError: unknown command nothing");
    await expect(client.call("toString" as "twice", 1)).rejects.toThrow("unknown command toString");
  });

  it("fails every call in flight when the worker dies, and makes a new one next time", async () => {
    const { client, worker, made } = pair();
    const a = client.call("wait", { ms: 50, v: "a" }), b = client.call("twice", 1);
    worker.onerror!({ message: "out of memory" } as ErrorEvent);
    await expect(a).rejects.toThrow("stopped: out of memory");
    await expect(b).rejects.toThrow("stopped: out of memory");
    expect(worker.terminated).toBe(true);
    expect(client.pending).toBe(0);
    const c = client.call("twice", 2);
    worker.onmessageerror!({} as MessageEvent);
    await expect(c).rejects.toThrow("unreadable");
    expect(made()).toBe(2);
  });

  it("gives up on a call not answered in time, ignores its late answer, and keeps the worker", async () => {
    vi.useFakeTimers();
    const { client, worker } = pair({ timeoutMs: 10 });
    const late = client.call("wait", { ms: 100, v: "late" });
    const caught = expect(late).rejects.toThrow("no answer");
    await vi.advanceTimersByTimeAsync(11);
    await caught;
    expect(client.pending).toBe(0);
    await vi.advanceTimersByTimeAsync(200);
    const next = client.call("twice", 4);
    await vi.advanceTimersByTimeAsync(1);
    await expect(next).resolves.toBe(8);
    expect(worker.terminated).toBe(false);
  });

  it("fails a call that cannot be posted with postMessage's error, leaving nothing waiting, and close fails the rest", async () => {
    const { client, worker } = pair();
    const waiting = client.call("wait", { ms: 50, v: "a" });
    const post = worker.postMessage;
    worker.postMessage = () => {
      throw new DOMException("could not be cloned", "DataCloneError");
    };
    await expect(client.call("twice", 1)).rejects.toMatchObject({ name: "DataCloneError" });
    expect(client.pending).toBe(1);
    worker.postMessage = post;
    client.close(new Error("closed"));
    await expect(waiting).rejects.toThrow("closed");
    expect(worker.terminated).toBe(true);
  });
});
