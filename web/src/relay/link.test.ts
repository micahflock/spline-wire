// RelayLink on its own, for what the in-memory relay cannot imitate.
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { deriveKeys, newSecret, seal } from "./crypto";
import { CONNECT_TIMEOUT_MS, greets, RelayLink, type LinkStatus, type SocketLike } from "./link";

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
});
afterEach(() => {
  vi.useRealTimers();
});

/** A socket that neither opens nor fails until told to. */
class Silent implements SocketLike {
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: { code: number; reason: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  closed = false;
  send(): void {}
  close(): void {
    this.closed = true;
  }
}

// Found against `wrangler dev` restarting: its port accepted the connection
// before the relay behind it was up, and the upgrade was never answered. The
// link sat in "connecting" for good and the queued curve never went.
it("gives up a connection attempt that never answers, and tries again", async () => {
  const sockets: Silent[] = [];
  const seen: LinkStatus[] = [];
  const link = new RelayLink({
    relayUrl: "ws://relay.test",
    keys: await deriveKeys(newSecret()),
    role: "phone",
    socket: () => {
      const s = new Silent();
      sockets.push(s);
      return s;
    },
    random: () => 0.5,
    events: { status: (s) => seen.push(s), message: () => {} },
  });
  link.start();
  expect(link.current.state).toBe("connecting");
  await vi.advanceTimersByTimeAsync(CONNECT_TIMEOUT_MS + 10);
  expect(sockets[0]!.closed).toBe(true);
  expect(link.current.state).toBe("waiting");
  await vi.advanceTimersByTimeAsync(link.current.retryInMs!);
  expect(sockets.length).toBe(2);
  sockets[1]!.onopen?.({});
  expect(link.current.state).toBe("open");
  // An opened socket is not timed out by the attempt that made it.
  await vi.advanceTimersByTimeAsync(CONNECT_TIMEOUT_MS * 2);
  expect(link.current.state).toBe("open");
  expect(sockets.length).toBe(2);
  link.stop();
});

// Found by the desktop page: a frame still being decrypted when stop() was
// called was reported afterwards, to a page that had already let go of the link.
it("reports nothing that arrives while it is being stopped", async () => {
  vi.useRealTimers();
  const keys = await deriveKeys(newSecret());
  const socket = new Silent();
  const got: unknown[] = [];
  const link = new RelayLink({
    relayUrl: "ws://relay.test", keys, role: "desktop", socket: () => socket,
    events: { status: () => {}, message: (m) => got.push(m) },
  });
  link.start();
  socket.onopen?.({});
  const frame = await seal(keys, "phone", { type: "ack", ids: ["abcdefgh"] });
  socket.onmessage?.({ data: frame });
  await new Promise((r) => setTimeout(r, 20));
  expect(got.length).toBe(1);                      // delivered while open
  socket.onmessage?.({ data: frame });
  link.stop();                                     // before the decryption finishes
  await new Promise((r) => setTimeout(r, 20));
  expect(got.length).toBe(1);
});

it("counts a page of the other role only once it is heard, and anew whenever a socket leaves", async () => {
  const sockets: Silent[] = [], seen: LinkStatus[] = [], greeted: number[] = [];
  const keys = await deriveKeys(newSecret());
  let last: LinkStatus = { state: "off", peers: 0 };
  const link = new RelayLink({
    relayUrl: "ws://relay.test", keys, role: "phone",
    socket: () => {
      const s = new Silent();
      sockets.push(s);
      return s;
    },
    events: {
      status(s) {
        if (greets(s, last)) greeted.push(s.peers);
        seen.push(last = s);
      },
      message() {},
    },
  });
  link.start();
  const s = sockets[0]!;
  s.onopen!({});
  const say = async (data: string, expected: Partial<LinkStatus>) => {
    s.onmessage!({ data });
    await vi.waitFor(() => expect(link.current).toMatchObject(expected));
  };
  const hello = (role: "phone" | "desktop") => seal(keys, role, { type: "hello", role, device: "x", app: "1" });
  await say('!{"peers":2}', { peers: 1 });
  s.onmessage!({ data: await hello("phone") });              // our own second tab
  await say('!{"peers":3}', { peers: 2 });
  expect(link.current.other).toBeUndefined();
  await say(await hello("desktop"), { peers: 2, other: true });
  await say('!{"peers":4}', { peers: 3, other: true });      // one more: it is still here
  await say('!{"peers":2}', { peers: 1 });
  expect(link.current.other).toBeUndefined();               // it may be the one that left
  await say(await hello("desktop"), { peers: 1, other: true });
  await say('!{"peers":1}', { peers: 0 });
  expect(link.current.other).toBeUndefined();
  // Greets on connecting and on each change of the count but the last, with nobody there; not on hearing a page.
  expect(greeted).toEqual([0, 1, 2, 3, 1]);
  link.stop();
});
