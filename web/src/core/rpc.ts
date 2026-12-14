// One request, one reply, matched by id, between a page and one of its workers:
// the measuring engine (core/engine.ts), the live analysis (pipeline/live-worker.ts)
// and the live view's frame grab (camera/grab-worker.ts). The QR worker keeps its
// own messages (camera/qr-scan.ts): nobody waits on its replies, and a frame that
// cannot be posted to it is read on the page in the same call.
//
// On the page:
//   const rpc = new RpcClient<LiveMethods>(() => new Worker(...), { died: ... });
//   const result = await rpc.call("analyse", points, [transferred]);
// In the worker:
//   serve<LiveMethods>({ analyse: (points) => ... }, (err) => String(err));
//
// Messages: { id, cmd, args } in; { id, ok: true, result } or { id, ok: false,
// error } out, `error` whatever the worker's `failure` makes of what its handler
// threw. The worker is made on the first call; one that dies (or sends a reply
// that cannot be read) fails every call in flight, and the next call makes a new one.

/** The parts of Worker the client uses, so tests can supply a fake. The handlers
 * take the DOM's event types so that a real Worker fits; a fake passes `{ data } as MessageEvent`. */
export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent) => void) | null;
  onerror: ((ev: ErrorEvent) => void) | null;
  /** A reply that could not be read (structured clone failed): its call would wait for ever. */
  onmessageerror?: ((ev: MessageEvent) => void) | null;
  terminate(): void;
}

/** A worker's methods, M: each one's arguments and result. */
export type Methods<M> = { [K in keyof M]: { args: unknown; result: unknown } };

export type RpcRequest<M extends Methods<M>> = { [K in keyof M]: { id: number; cmd: K; args: M[K]["args"] } }[keyof M];

export type RpcReply<E> = { id: number; ok: true; result: unknown } | { id: number; ok: false; error: E };

export interface ClientOptions<E> {
  /** The error a call fails with when the worker answers with a failure (default: Error(String(error))). */
  failed?(error: E): Error;
  /** The error every call in flight fails with when the worker stops (its ErrorEvent), or a reply cannot be read (null). */
  died(ev: ErrorEvent | null): Error;
  /** The error a call fails with when its request cannot be posted (not cloneable, or a buffer transferred
   * already); default: postMessage's own. Nothing was sent, so whatever was to be transferred is still the page's. */
  unsent?(err: Error): Error;
  /** A call not answered in `ms` fails with `error()`; the worker is kept, and a late answer ignored. */
  timeout?: { ms: number; error(): Error };
}

export class RpcClient<M extends Methods<M>, E = string> {
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private readonly waiting = new Map<number, { resolve(v: unknown): void; reject(e: Error): void; timer?: ReturnType<typeof setTimeout> }>();

  constructor(private readonly make: () => WorkerLike, private readonly options: ClientOptions<E>) {}

  /** Calls in flight. */
  get pending(): number {
    return this.waiting.size;
  }

  /** Call `cmd` in the worker; `transfer` is moved to it, not copied. */
  call<K extends keyof M & string>(cmd: K, args: M[K]["args"], transfer: Transferable[] = []): Promise<M[K]["result"]> {
    const worker = this.ensure();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timeout = this.options.timeout;
      const timer = timeout && setTimeout(() => {
        if (this.waiting.delete(id)) reject(timeout.error());
      }, timeout.ms);
      this.waiting.set(id, { resolve: resolve as (v: unknown) => void, reject, timer });
      try {
        worker.postMessage({ id, cmd, args }, transfer);
      } catch (e) {
        clearTimeout(timer);
        this.waiting.delete(id);
        reject(this.options.unsent ? this.options.unsent(e as Error) : e);
      }
    });
  }

  /** Throw the worker away: every call in flight fails with `err`. The next call makes a new one. */
  close(err: Error): void {
    this.worker?.terminate();
    this.worker = null;
    this.failAll(err);
  }

  private ensure(): WorkerLike {
    if (this.worker) return this.worker;
    const w = this.make();
    w.onmessage = (ev) => this.receive(ev.data as RpcReply<E>);
    const died = (ev: ErrorEvent | null) => {
      if (this.worker === w) this.worker = null;
      w.terminate();
      this.failAll(this.options.died(ev));
    };
    w.onerror = (ev) => died(ev);
    // A reply that cannot be read is lost, and with it which call it answered: start again.
    w.onmessageerror = () => died(null);
    return (this.worker = w);
  }

  private receive(msg: RpcReply<E>): void {
    const w = this.waiting.get(msg.id);
    if (!w) return;
    this.waiting.delete(msg.id);
    clearTimeout(w.timer);
    if (msg.ok) w.resolve(msg.result);
    else w.reject(this.options.failed ? this.options.failed(msg.error) : new Error(String(msg.error)));
  }

  private failAll(err: Error): void {
    for (const w of this.waiting.values()) {
      clearTimeout(w.timer);
      w.reject(err);
    }
    this.waiting.clear();
  }
}

/** A handler's result with what to transfer back with it (not copied). */
class Transfer<T> {
  constructor(readonly result: T, readonly list: Transferable[]) {}
}

export function transfer<T>(result: T, list: Transferable[]): Transfer<T> {
  return new Transfer(result, list);
}

export type Handlers<M extends Methods<M>> = {
  [K in keyof M]: (args: M[K]["args"]) => M[K]["result"] | Transfer<M[K]["result"]> | Promise<M[K]["result"] | Transfer<M[K]["result"]>>;
};

interface Scope {
  onmessage: ((ev: MessageEvent) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

/** In the worker: answer each request with its handler, one at a time and in order (an
 * async handler finishes before the next request starts). What a handler throws, or an
 * unknown `cmd` (a TypeError), goes back as `failure(err)`. */
export function serve<M extends Methods<M>, E = string>(handlers: Handlers<M>, failure: (err: unknown) => E,
  scope: Scope = self as unknown as Scope): void {
  let queue: Promise<void> = Promise.resolve();
  scope.onmessage = (ev) => {
    const { id, cmd, args } = ev.data as RpcRequest<M>;
    queue = queue.then(async () => {
      let reply: RpcReply<E>, list: Transferable[] = [];
      try {
        const handler = Object.hasOwn(handlers, cmd) ? handlers[cmd] : undefined;
        if (!handler) throw new TypeError(`unknown command ${String(cmd)}`);
        const out: unknown = await handler(args);
        if (out instanceof Transfer) list = out.list;
        reply = { id, ok: true, result: out instanceof Transfer ? out.result : out };
      } catch (err) {
        reply = { id, ok: false, error: failure(err) };
      }
      scope.postMessage(reply, list);
    });
  };
}
