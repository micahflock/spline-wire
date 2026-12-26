// One page's connection to its pairing's room on the relay: connect, stay
// connected, seal what goes out, open and check what comes in.
//
// The link promises nothing about delivery. It reports what it sees (state,
// how many peers are in the room, messages that arrive); outbox.ts and
// inbox.ts build delivery on top.
//
// It has no DOM dependencies beyond WebSocket and timers, both injectable, so
// it runs under vitest against relay/rules.ts.

import { CLOSE, MAX_FRAME_CHARS, PING, PONG, RATE_LIMIT, roomPath } from "../../relay/rules";
import { open, seal, sealedLength, type Keys, type Role } from "./crypto";
import { parseMessage, splitState, type Message } from "./messages";

export type LinkState =
  /** No socket, and not trying (not started, or stopped). */
  | "off"
  | "connecting"
  | "open"
  /** Lost or refused; will retry. `LinkStatus.retryInMs` says when. */
  | "waiting";

export interface LinkStatus {
  state: LinkState;
  /** Other sockets in the room (0 when not open). Any peer may be a second tab of our own role. */
  peers: number;
  /** A page of the other role is among them: one has been heard since the last socket left. A page that greets the
   * room whenever its count changes (greets) hears back from any build of the other. */
  other?: boolean;
  retryInMs?: number;
  /** Why the last connection ended, for the person, when it is worth saying. */
  problem?: string;
}

/** Whether a page says who and what it holds: on connecting, and when a socket joins or leaves while others stay. */
export const greets = (now: LinkStatus, before: LinkStatus): boolean =>
  now.state === "open" && (before.state !== "open" || (now.peers > 0 && now.peers !== before.peers));

export interface LinkEvents {
  status(status: LinkStatus): void;
  /** A checked message from a peer of the other role. */
  message(message: Message): void;
}

/** The parts of WebSocket the link uses, so tests can supply a fake. */
export interface SocketLike {
  send(data: string): void;
  close(code?: number, reason?: string): void;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: ((ev: { code: number; reason: string }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
}

export interface LinkOptions {
  /** The relay's base address, ws:// or wss://, with no trailing slash. */
  relayUrl: string;
  keys: Keys;
  role: Role;
  events: LinkEvents;
  socket?: (url: string) => SocketLike;
  /** Timers, injectable for tests. */
  setTimeout?: (fn: () => void, ms: number) => unknown;
  clearTimeout?: (handle: unknown) => void;
  random?: () => number;
  /** The clock for pacing (ms), injectable for tests. */
  now?: () => number;
}

/** Reconnect waits: doubling from 1 s to 30 s, each with ±30% jitter so the
 * pages of a pairing do not retry in step. */
export const BACKOFF = { firstMs: 1000, maxMs: 30_000, jitter: 0.3 };
/** A ping every 25 s keeps idle connections alive through proxies and tells
 * a dead socket from a quiet one. No pong (or anything) in 2 pings: reconnect. */
export const PING_MS = 25_000;
/** A connection attempt that has neither opened nor failed by then is given
 * up and retried. Some never end on their own: a server that accepts the TCP
 * connection but does not answer the upgrade (a relay starting up, a captive
 * portal, a half-dead network), and a browser may wait minutes before failing it. */
export const CONNECT_TIMEOUT_MS = 10_000;
/** Frames the link sends at most in any window this long: under the relay's limit (RATE_LIMIT, 60 in 10 s),
 * with room for frames that arrive bunched up. More wait their turn: a phone sending fifty queued curves,
 * and the computer answering each, would otherwise be cut off by the relay and start again, for ever. */
export const PACE = { frames: Math.floor(RATE_LIMIT.frames * 0.75), windowMs: RATE_LIMIT.windowMs + 1000 };

/** Whether `message`, sealed by `role`, fits in one of the relay's frames. */
export function fitsFrame(role: Role, message: Message): boolean {
  return sealedLength(role, message) <= MAX_FRAME_CHARS;
}

export class RelayLink {
  private socket: SocketLike | null = null;
  private status: LinkStatus = { state: "off", peers: 0 };
  private attempt = 0;
  private retryTimer: unknown = null;
  private pingTimer: unknown = null;
  private connectTimer: unknown = null;
  private heard = true;                 // anything received since the last ping
  /** When the frames of the last PACE window went out (ms). */
  private sentAt: number[] = [];
  private readonly o: Required<Omit<LinkOptions, "socket">> & { socket: (url: string) => SocketLike };

  constructor(options: LinkOptions) {
    this.o = {
      socket: (url) => new WebSocket(url) as unknown as SocketLike,
      setTimeout: (fn, ms) => setTimeout(fn, ms),
      clearTimeout: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
      random: Math.random,
      now: Date.now,
      ...options,
    };
  }

  get current(): LinkStatus {
    return this.status;
  }

  /** Connect and stay connected until stop(). */
  start(): void {
    if (this.status.state !== "off") return;
    this.connect();
  }

  stop(): void {
    this.o.clearTimeout(this.retryTimer);
    this.o.clearTimeout(this.connectTimer);
    this.o.clearTimeout(this.pingTimer);
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onclose = s.onmessage = s.onopen = s.onerror = null;
      s.close(1000, "bye");
    }
    this.set({ state: "off", peers: 0 });
  }

  /** Try again now instead of waiting (the page became visible, the network came back). */
  retryNow(): void {
    if (this.status.state !== "waiting") return;
    this.o.clearTimeout(this.retryTimer);
    this.connect();
  }

  /** Seal and send. False if there is no open connection, or the message is too large for the relay
   * (sending it would only get the socket closed): the message is not queued here (see outbox.ts). A state
   * too large for one frame goes as several (messages.ts splitState). Frames are paced (PACE), so this may
   * wait. True means handed to the socket, not delivered. */
  async send(message: Message): Promise<boolean> {
    if (!fitsFrame(this.o.role, message)) {
      if (message.type !== "state") return false;
      const parts = splitState(message, (m) => fitsFrame(this.o.role, m));
      if (!parts.length) return false;
      let all = true;
      for (const part of parts) all = (await this.sendFrame(part)) && all;
      return all;
    }
    return this.sendFrame(message);
  }

  private async sendFrame(message: Message): Promise<boolean> {
    const frame = await seal(this.o.keys, this.o.role, message);
    if (!(await this.slot())) return false;
    const s = this.socket;
    if (!s || this.status.state !== "open") return false;
    try {
      s.send(frame);
      return true;
    } catch {
      return false;
    }
  }

  /** Wait until a frame may go out under PACE, and count it. False if the link is not open by then. */
  private async slot(): Promise<boolean> {
    for (;;) {
      if (this.status.state !== "open") return false;
      const now = this.o.now();
      this.sentAt = this.sentAt.filter((t) => now - t < PACE.windowMs);
      if (this.sentAt.length < PACE.frames) {
        this.sentAt.push(now);
        return true;
      }
      const wait = Math.max(1, PACE.windowMs - (now - this.sentAt[0]!));
      await new Promise<void>((resolve) => this.o.setTimeout(resolve, wait));
    }
  }

  private connect(): void {
    this.set({ state: "connecting", peers: 0 });
    let s: SocketLike;
    try {
      s = this.o.socket(this.o.relayUrl + roomPath(this.o.keys.room));
    } catch (err) {
      this.retry(`could not reach the relay: ${String(err)}`);
      return;
    }
    this.socket = s;
    this.connectTimer = this.o.setTimeout(() => {
      if (this.socket !== s || this.status.state !== "connecting") return;
      this.socket = null;
      s.onclose = s.onmessage = s.onopen = s.onerror = null;
      try {
        s.close();
      } catch {
        /* not open yet in some implementations */
      }
      this.retry();
    }, CONNECT_TIMEOUT_MS);
    s.onopen = () => {
      if (this.socket !== s) return;
      this.o.clearTimeout(this.connectTimer);
      this.attempt = 0;
      this.heard = true;
      this.set({ state: "open", peers: 0 });
      this.schedulePing();
    };
    s.onmessage = (ev) => {
      if (this.socket !== s) return;
      this.heard = true;
      void this.receive(ev.data);
    };
    s.onclose = (ev) => {
      if (this.socket !== s) return;
      this.socket = null;
      this.o.clearTimeout(this.pingTimer);
      this.o.clearTimeout(this.connectTimer);
      // 4001: the room is full. Retrying at once would not help, but a stale
      // tab may close, so keep trying at the slowest pace and say why.
      if (ev.code === CLOSE.roomFull) {
        this.attempt = 99;
        this.retry("this pairing is already open in too many tabs");
      } else if (ev.code === CLOSE.tooFast) {
        // Sent faster than the relay allows (an older build, or another tab of this pairing sharing
        // nothing of this one's pace): come back once its window has passed, not at once, or the same
        // burst closes the next socket too.
        this.attempt = Math.max(this.attempt, 4);
        this.sentAt = [];
        this.retry("messages were sent faster than the relay allows");
      } else if (ev.code === CLOSE.tooBig) {
        // send() never sends what is too large; a frame from an older build might. Slowly.
        this.attempt = 99;
        this.retry("a message was too large for the relay");
      } else {
        this.retry();
      }
    };
    s.onerror = () => {};       // a close always follows
  }

  private retry(problem?: string): void {
    const base = Math.min(BACKOFF.maxMs, BACKOFF.firstMs * 2 ** Math.min(this.attempt, 10));
    const wait = Math.round(base * (1 + BACKOFF.jitter * (2 * this.o.random() - 1)));
    this.attempt++;
    this.set({ state: "waiting", peers: 0, retryInMs: wait, problem });
    this.retryTimer = this.o.setTimeout(() => this.connect(), wait);
  }

  private schedulePing(): void {
    this.pingTimer = this.o.setTimeout(() => {
      const s = this.socket;
      if (!s) return;
      if (!this.heard) {
        s.close(4000, "no answer");        // onclose reconnects
        // Some sockets take long to report a close on a dead network: do not wait for it.
        if (this.socket === s) {
          s.onclose = s.onmessage = null;
          this.socket = null;
          this.retry();
        }
        return;
      }
      this.heard = false;
      try {
        s.send(PING);
      } catch {
        /* the close handler deals with it */
      }
      this.schedulePing();
    }, PING_MS);
  }

  private async receive(data: unknown): Promise<void> {
    if (typeof data !== "string" || data === PONG) return;
    if (data.startsWith("!")) {
      try {
        const control = JSON.parse(data.slice(1)) as { peers?: unknown };
        if (typeof control.peers === "number" && this.status.state === "open") {
          const peers = Math.max(0, control.peers - 1), { peers: before, other } = this.status;
          this.set({ state: "open", peers, ...(other && peers >= before ? { other } : {}) });   // whoever left may have been it
        }
      } catch {
        /* not a control frame we know */
      }
      return;
    }
    const socket = this.socket;
    const opened = await open(this.o.keys, data);
    // Decrypting takes a turn of the event loop: the link may have been
    // stopped or reconnected meanwhile, and then the frame is not ours to report.
    if (this.socket !== socket || this.status.state === "off") return;
    // Frames from our own role are another tab of ours: not for us.
    if (!opened || opened.sender === this.o.role) return;
    // Even from a build newer than this one, whose messages it may not know. (Not once the count is back to 0.)
    if (this.status.state === "open" && this.status.peers > 0 && !this.status.other) this.set({ ...this.status, other: true });
    const message = parseMessage(opened.body);
    if (message) this.o.events.message(message);
  }

  private set(status: LinkStatus): void {
    this.status = status;
    this.o.events.status(status);
  }
}
