// The pre-release audit's relay and storage findings (2026-12-11): what a page does with full storage, odd
// stored values, ids named like Object.prototype's members, frames too large or too many for the relay.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MAX_FRAME_CHARS, RATE_LIMIT } from "../../relay/rules";
import { deriveKeys, newSecret, sealedLength } from "./crypto";
import { Inbox } from "./inbox";
import { PACE, RelayLink, fitsFrame, type LinkStatus, type SocketLike } from "./link";
import { CURVE_VERSION, MAX_TIME_MS, newCurveId, parseMessage, splitState, type Curve, type Message, type StateMessage } from "./messages";
import { Outbox, onWire } from "./outbox";
import { InsertLog } from "../desktop/fusion";
import { MemoryStore, isPrototypeKey, readJson, readMap, type KeyValueStore } from "./store";

function curve(id = newCurveId(), extra: Partial<Curve> = {}): Curve {
  return {
    v: CURVE_VERSION, id, rev: 1, measured_at: "2026-11-18T08:00:00Z", photo: "IMG_0001.jpg",
    chain: { name: "snap", pitch_mm: 13, half_width_mm: 4.39, n_pins: 13 },
    points_mm: [[0, 0], [9.5, 1.25]], pins_mm: [[0, 4], [10, 5]], object_side: "inside", warnings: [], notes: [],
    diagnostics: { focal_source: "exif", focal_35mm: 26, tilt_deg: 12.5, missing_pins: 0,
      link_residual_rms_mm: 0.03, link_residual_max_mm: 0.06 },
    ...extra,
  };
}

/** A store that holds at most `chars` characters in all. */
class SmallStore implements KeyValueStore {
  readonly map = new Map<string, string>();
  constructor(public chars: number) {}
  get(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  set(key: string, value: string): boolean {
    let used = value.length;
    for (const [k, v] of this.map) if (k !== key) used += v.length;
    if (used > this.chars) return false;
    this.map.set(key, value);
    return true;
  }
  remove(key: string): void {
    this.map.delete(key);
  }
}

describe("stored values of the wrong shape (B5)", () => {
  it("fall back to the default, whatever valid JSON is there", () => {
    const store = new MemoryStore();
    for (const text of ["null", "5", '"x"', "true", "[]", "{}"]) {
      store.set("k", text);
      const list = readJson<string[]>(store, "k", []);
      const map = readJson<Record<string, number>>(store, "k", {});
      expect(Array.isArray(list), text).toBe(true);
      expect(typeof map === "object" && map !== null && !Array.isArray(map), text).toBe(true);
    }
    store.set("k", "[1]");
    expect(readJson<unknown>(store, "k", null)).toEqual([1]);
    store.set("k", "7");
    expect(readJson<unknown>(store, "k", null)).toBeNull();
  });

  it("do not stop an inbox or an outbox from starting", () => {
    const store = new MemoryStore();
    for (const key of ["inbox", "inbox-revs", "inbox-here", "inbox-stars", "inbox-names", "inbox-corners", "inbox-swapped", "inbox-deleted", "outbox"]) {
      store.set(key, "null");
    }
    store.set("inbox", JSON.stringify([null, 3, "x", curve("abcdefgh1")]));
    const inbox = new Inbox(store, { send: async () => true });
    expect(inbox.curves.map((c) => c.id)).toEqual(["abcdefgh1"]);
    expect(inbox.isStarred("abcdefgh1")).toBe(false);
    expect(new Outbox(store, { send: async () => true, current: { state: "off", peers: 0 } }).items).toEqual([]);
  });
});

describe("ids named like Object.prototype's members (item 10)", () => {
  it("are refused off the network", () => {
    for (const id of ["__proto__", "constructor", "toString", "hasOwnProperty", "valueOf__"]) {
      const known = isPrototypeKey(id);
      expect(parseMessage({ type: "ack", ids: [id] }) === null, id).toBe(known);
      expect(parseMessage({ type: "curve", curve: curve(id) }) === null, id).toBe(known);
    }
  });

  it("have no mark in the Fusion palette's insert log", () => {
    const store = new MemoryStore();
    store.set("inserted", '{"__proto__":{"state":"waiting"},"abcdefgh":{"state":"waiting"}}');
    const log = new InsertLog(store);
    expect(log.get("constructor")).toBeUndefined();
    expect(log.get("toString")).toBeUndefined();
    expect(log.get("__proto__")).toBeUndefined();
    expect(log.get("abcdefgh")).toEqual({ state: "waiting" });
    log.forget("constructor");
    log.set("__proto__", { state: "waiting" });
    log.set("abcdefgh2", { state: "waiting" });
    expect(Object.keys(JSON.parse(store.get("inserted")!))).toEqual(["abcdefgh", "abcdefgh2"]);
  });

  it("are not read from stored maps", () => {
    const store = new MemoryStore();
    store.set("m", '{"__proto__":{"on":true,"at":5},"constructor":1,"abcdefgh":2}');
    const m = readMap<unknown>(store, "m");
    expect(Object.keys(m)).toEqual(["abcdefgh"]);
    expect(m["constructor"]).toBeUndefined();
    expect(Object.getPrototypeOf(m)).toBeNull();
  });
});

describe("what a peer may say (item 11)", () => {
  it("refuses a chain with no length or too many pins, and times that would win every merge", () => {
    expect(parseMessage({ type: "curve", curve: curve(undefined, { chain: { name: "x", pitch_mm: 0, half_width_mm: 4, n_pins: 13 } }) })).toBeNull();
    expect(parseMessage({ type: "curve", curve: curve(undefined, { chain: { name: "x", pitch_mm: -13, half_width_mm: 4, n_pins: 13 } }) })).toBeNull();
    expect(parseMessage({ type: "curve", curve: curve(undefined, { chain: { name: "x", pitch_mm: 13, half_width_mm: 4, n_pins: 1e9 } }) })).toBeNull();
    expect(parseMessage({ type: "curve", curve: curve(undefined, { chain: { name: "x", pitch_mm: 13, half_width_mm: 4, n_pins: 12.5 } }) })).toBeNull();
    const state = (at: number) => ({ type: "state", full: false, deleted: [], curves: [{ id: "abcdefgh", rev: 1, star: true, star_at: at }] });
    expect(parseMessage(state(Date.now()))).not.toBeNull();
    expect(parseMessage(state(MAX_TIME_MS + 1))).toBeNull();
    expect(parseMessage(state(2 ** 53))).toBeNull();
    expect(parseMessage(state(1.5))).toBeNull();
  });
});

describe("full storage on the computer (H6)", () => {
  it("drops older curves' files, then the oldest curves, to keep a new one", () => {
    const store = new SmallStore(1e9);
    const sent: Message[] = [];
    const inbox = new Inbox(store, { send: async (m) => (sent.push(m), true) });
    const files = { json: "A".repeat(2000), svg: "B".repeat(2000) };
    const old = [curve(newCurveId(1)), curve(newCurveId(2))].map((c) => ({ ...c, files }));
    for (const c of old) inbox.onMessage({ type: "curve", curve: c });
    store.chars = store.get("inbox")!.length + store.get("inbox-revs")!.length + 500;
    const next = { ...curve(newCurveId(3)), files };
    inbox.onMessage({ type: "curve", curve: next });
    expect(inbox.curves.map((c) => c.id)).toContain(next.id);
    expect(inbox.curves.find((c) => c.id === next.id)!.files).toEqual(files);         // the new one whole
    expect(sent.filter((m) => m.type === "ack").map((m) => (m as { ids: string[] }).ids[0])).toContain(next.id);
  });

  it("does not take, or acknowledge, a curve it cannot keep, and says so", () => {
    const store = new SmallStore(10);
    const sent: Message[] = [];
    const unstored: string[] = [];
    const inbox = new Inbox(store, { send: async (m) => (sent.push(m), true) }, { unstored: (c) => unstored.push(c.id) });
    const c = curve();
    inbox.onMessage({ type: "curve", curve: c });
    expect(inbox.curves).toEqual([]);
    expect(sent).toEqual([]);
    expect(unstored).toEqual([c.id]);
    // Sent again once there is room: taken then.
    store.chars = 1e9;
    inbox.onMessage({ type: "curve", curve: c });
    expect(inbox.curves.map((x) => x.id)).toEqual([c.id]);
    expect(sent.map((m) => m.type)).toEqual(["ack", "state"]);
  });
});

describe("frames the relay would refuse (H7)", () => {
  it("knows what fits in one frame", () => {
    expect(fitsFrame("phone", { type: "curve", curve: curve() })).toBe(true);
    const huge = curve(undefined, { files: { json: "A".repeat(MAX_FRAME_CHARS) } });
    expect(fitsFrame("phone", { type: "curve", curve: huge })).toBe(false);
    expect(onWire(huge)).toEqual(curve(huge.id));                           // sent without its files
    const many = curve(undefined, { points_mm: Array.from({ length: 2000 }, (_, i): [number, number] => [i + 0.123456, -i - 0.654321]) });
    expect(onWire({ ...many, pins_mm: many.points_mm })).toBeNull();
  });

  it("splits a state too large for one frame, the first part keeping `full`", () => {
    const curves = Array.from({ length: 500 }, (_, i) => ({
      id: newCurveId(i), rev: 1, star: true, star_at: 1, name: "n".repeat(100), name_at: 1,
      corners: Array.from({ length: 20 }, (_, k): [number, number] => [-12345.6 + k, -12345.6]), corners_at: 1,
    }));
    const deleted = Array.from({ length: 500 }, (_, i) => newCurveId(1e6 + i));
    const whole: StateMessage = { type: "state", full: true, curves, deleted };
    expect(sealedLength("desktop", whole)).toBeGreaterThan(MAX_FRAME_CHARS);
    const parts = splitState(whole, (m) => fitsFrame("desktop", m));
    expect(parts.length).toBeGreaterThan(1);
    for (const p of parts) expect(fitsFrame("desktop", p)).toBe(true);
    expect(parts.map((p) => p.full)).toEqual([true, ...parts.slice(1).map(() => false)]);
    expect(parts.flatMap((p) => p.curves)).toEqual(curves);
    expect(parts.flatMap((p) => p.deleted)).toEqual(deleted);
  });
});

/** A socket that opens when told and records what is sent. */
class Recorder implements SocketLike {
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: { code: number; reason: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  readonly sent: string[] = [];
  send(data: string): void {
    this.sent.push(data);
  }
  close(): void {}
}

const realSetTimeout = globalThis.setTimeout;
/** Fake time forward, giving WebCrypto (which runs on real time) turns as it goes. */
async function advance(ms: number): Promise<void> {
  for (let t = 0; t < ms; t += Math.max(10, ms / 20)) {
    await vi.advanceTimersByTimeAsync(Math.max(10, ms / 20));
    await new Promise((r) => realSetTimeout(r, 5));
  }
}

describe("the link's frames (H7, H8)", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  async function openLink(role: "phone" | "desktop" = "desktop") {
    const sockets: Recorder[] = [];
    const seen: LinkStatus[] = [];
    const link = new RelayLink({
      relayUrl: "ws://relay.test", keys: await deriveKeys(newSecret()), role, random: () => 0.5,
      socket: () => {
        const s = new Recorder();
        sockets.push(s);
        return s;
      },
      events: { status: (s) => seen.push(s), message: () => {} },
    });
    link.start();
    sockets[0]!.onopen?.({});
    return { link, sockets, seen };
  }

  it("sends nothing larger than the relay takes, and a large state as several frames", async () => {
    const { link, sockets } = await openLink();
    expect(await link.send({ type: "curve", curve: curve(undefined, { files: { json: "A".repeat(MAX_FRAME_CHARS) } }) })).toBe(false);
    expect(sockets[0]!.sent).toEqual([]);
    const deleted = Array.from({ length: 3000 }, (_, i) => newCurveId(i));
    expect(await link.send({ type: "state", full: true, curves: [], deleted })).toBe(true);
    expect(sockets[0]!.sent.length).toBeGreaterThan(1);
    for (const f of sockets[0]!.sent) expect(f.length).toBeLessThanOrEqual(MAX_FRAME_CHARS);
    link.stop();
  });

  it("paces its frames under the relay's rate limit", async () => {
    const { link, sockets } = await openLink();
    const all = Array.from({ length: PACE.frames + 10 }, () => link.send({ type: "ack", ids: ["abcdefgh"] }));
    await advance(200);
    expect(sockets[0]!.sent.length).toBe(PACE.frames);
    expect(PACE.frames).toBeLessThan(RATE_LIMIT.frames);
    await advance(PACE.windowMs);
    expect(await Promise.all(all)).toEqual(all.map(() => true));
    expect(sockets[0]!.sent.length).toBe(PACE.frames + 10);
    link.stop();
  });

  it("comes back slowly after the relay closed it for sending too fast or too much", async () => {
    const { link, sockets } = await openLink();
    sockets[0]!.onclose?.({ code: 4002, reason: "too many messages" });
    expect(link.current.state).toBe("waiting");
    expect(link.current.retryInMs!).toBeGreaterThanOrEqual(RATE_LIMIT.windowMs);
    await vi.advanceTimersByTimeAsync(link.current.retryInMs! + 10);
    sockets[1]!.onopen?.({});
    sockets[1]!.onclose?.({ code: 4003, reason: "message too large" });
    expect(link.current.retryInMs!).toBeGreaterThanOrEqual(20_000);
    expect(link.current.problem).toMatch(/too large/);
    link.stop();
  });
});

describe("the phone's outbox (H8)", () => {
  it("runs one flush at a time: triggers during one run cost one more pass", async () => {
    let inFlight = 0, most = 0, sends = 0;
    const link = {
      current: { state: "open", peers: 1 } as LinkStatus,
      send: async () => {
        inFlight++;
        most = Math.max(most, inFlight);
        sends++;
        await new Promise((r) => setTimeout(r, 1));
        inFlight--;
        return true;
      },
    };
    const outbox = new Outbox(new MemoryStore(), link);
    for (let i = 0; i < 5; i++) await outbox.put(curve());
    sends = 0;
    // A desktop appeared: the room grew, and its hello came, while the first pass was under way.
    outbox.onStatus({ state: "open", peers: 1 }, { state: "open", peers: 0 });
    outbox.onMessage({ type: "hello", role: "desktop", device: "d", app: "a" });
    outbox.onMessage({ type: "hello", role: "desktop", device: "d", app: "a" });
    await new Promise((r) => setTimeout(r, 50));
    expect(most).toBe(1);
    expect(sends).toBe(10);                     // two passes of five, not three
  });
});
