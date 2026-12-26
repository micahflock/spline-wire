// Phone to desktop through a relay, end to end: the delivery rules of
// outbox.ts and inbox.ts against the dull cases (web-build.md D12): the desktop's page closed, frames
// lost, the relay gone.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRelay } from "../../relay/memory-relay";
import { deriveKeys, newSecret, type Keys, type Role } from "./crypto";
import { Inbox } from "./inbox";
import { RelayLink, type LinkStatus } from "./link";
import { CURVE_VERSION, newCurveId, parseCurve, parseMessage, pointsTsv, type Curve, type Message } from "./messages";
import { Outbox } from "./outbox";
import { chainFromHash, desktopSecret, hashParam, hashWithout, hashWithoutPairing, pairingUrl, phoneSecret, useFromHash } from "./pairing";
import { hasLink, parseLink } from "../pipeline/chainlink";
import { MemoryStore } from "./store";

function curve(id = newCurveId()): Curve {
  return {
    v: CURVE_VERSION, id, rev: 1, measured_at: "2026-11-18T08:00:00Z", photo: "IMG_0001.jpg",
    chain: { name: "O-ring chain", pitch_mm: 10, half_width_mm: 4, n_pins: 13 },
    points_mm: [[0, 0], [9.5, 1.25], [19, 3]], pins_mm: [[0, 4], [10, 5], [20, 7]],
    object_side: "inside", warnings: [], notes: [{ code: "look_alikes", count: 2 }],
    diagnostics: { focal_source: "exif", focal_35mm: 26, tilt_deg: 12.5, missing_pins: 0,
      link_residual_rms_mm: 0.03, link_residual_max_mm: 0.06 },
  };
}

let relay: MemoryRelay;
let keys: Keys;

/** A page: a link with an outbox (phone) or an inbox (desktop) wired as the pages wire them. */
function page(role: Role, store = new MemoryStore()) {
  const arrived: Curve[] = [];
  let last: LinkStatus = { state: "off", peers: 0 };
  let outbox: Outbox | undefined;
  let inbox: Inbox | undefined;
  const link: RelayLink = new RelayLink({
    relayUrl: "ws://relay.test", keys, role, socket: relay.socket,
    events: {
      status(s) {
        outbox?.onStatus(s, last);
        last = s;
      },
      message(m: Message) {
        outbox?.onMessage(m);
        inbox?.onMessage(m);
      },
    },
  });
  if (role === "phone") outbox = new Outbox(store, link);
  else inbox = new Inbox(store, link, { arrived: (c) => arrived.push(c) });
  return { link, outbox: outbox!, inbox: inbox!, arrived, store };
}

const realSetTimeout = globalThis.setTimeout;

// Timers are faked, but WebCrypto finishes on real time: give both a few turns.
async function advance(ms: number): Promise<void> {
  const step = Math.max(50, ms / 40);
  for (let t = 0; t < ms; t += step) {
    await vi.advanceTimersByTimeAsync(step);
    await new Promise((r) => realSetTimeout(r, 3));
  }
}
const settle = () => advance(250);

beforeEach(async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  relay = new MemoryRelay();
  relay.now = () => Date.now();
  keys = await deriveKeys(newSecret());
});

describe("delivery", () => {
  it("delivers a curve, once, and the relay cannot read it", async () => {
    const phone = page("phone"), desktop = page("desktop");
    phone.link.start();
    desktop.link.start();
    await settle();
    expect(phone.link.current).toEqual({ state: "open", peers: 1 });
    const c = curve();
    await phone.outbox.put(c);
    await settle();
    expect(desktop.arrived).toEqual([c]);
    expect(phone.outbox.items).toEqual([]);
    expect(phone.outbox.delivered).toEqual([c.id]);
    expect(relay.forwarded.join("")).not.toContain("IMG_0001");
    expect(relay.forwarded.join("")).not.toContain(c.id);
  });

  it("queues while the desktop page is closed and delivers when it opens", async () => {
    const phone = page("phone");
    phone.link.start();
    await settle();
    // Ids order by the millisecond: b one later, or two made in the same one come in either order.
    const now = Date.now(), a = curve(newCurveId(now)), b = curve(newCurveId(now + 1));
    await phone.outbox.put(a);
    await phone.outbox.put(b);
    expect(phone.outbox.items.map((i) => i.state)).toEqual(["queued", "queued"]);
    const desktop = page("desktop");
    desktop.link.start();
    await settle();
    expect(desktop.arrived.map((c) => c.id)).toEqual([a.id, b.id]);
    expect(phone.outbox.items).toEqual([]);
  });

  it("survives a reload of the phone page with curves still queued", async () => {
    const store = new MemoryStore();
    const before = page("phone", store);
    const c = curve();
    await before.outbox.put(c);                  // never connected
    const phone = page("phone", store), desktop = page("desktop");
    expect(phone.outbox.items.map((i) => i.curve.id)).toEqual([c.id]);
    phone.link.start();
    desktop.link.start();
    await settle();
    expect(desktop.arrived.map((x) => x.id)).toEqual([c.id]);
  });

  it("sends again after a lost reply, and the desktop shows the curve once", async () => {
    const phone = page("phone"), desktop = page("desktop");
    phone.link.start();
    desktop.link.start();
    await settle();
    let dropped = 0;
    // The desktop's replies (an ack and a state) to the curve, the first frame forwarded.
    relay.lose = () => relay.forwarded.length >= 1 && dropped++ < 2;
    const c = curve();
    await phone.outbox.put(c);
    await settle();
    expect(desktop.arrived.length).toBe(1);
    expect(phone.outbox.items.map((i) => i.state)).toEqual(["sent"]);       // no reply heard
    relay.cutAll();                                                          // both reconnect
    await advance(3000);
    expect(phone.outbox.items).toEqual([]);
    expect(desktop.arrived.length).toBe(1);
    expect(desktop.inbox.curves.length).toBe(1);
  });

  it("reconnects with backoff while the relay is down, and delivers after", async () => {
    const phone = page("phone"), desktop = page("desktop");
    relay.up = false;
    phone.link.start();
    desktop.link.start();
    await settle();
    expect(phone.link.current.state).toBe("waiting");
    await phone.outbox.put(curve());
    await advance(10_000);
    expect(phone.link.current.state).toBe("waiting");
    expect(phone.link.current.retryInMs).toBeGreaterThan(1000);              // backed off
    relay.up = true;
    await advance(40_000);
    expect(desktop.arrived.length).toBe(1);
    expect(phone.outbox.items).toEqual([]);
  });

  it("notices a dead connection by its missing pongs", async () => {
    const phone = page("phone");
    phone.link.start();
    await settle();
    const real = relay.fromPage.bind(relay);
    relay.fromPage = () => {};                                               // the network went silent
    relay.up = false;
    await advance(51_000);
    expect(phone.link.current.state).not.toBe("open");
    relay.fromPage = real;
  });

  it("keeps a second phone and a second pairing apart", async () => {
    const phone = page("phone"), phone2 = page("phone"), desktop = page("desktop");
    keys = await deriveKeys(newSecret());
    const stranger = page("desktop");
    for (const p of [phone, phone2, desktop, stranger]) p.link.start();
    await settle();
    const a = curve(), b = curve();
    await phone.outbox.put(a);
    await phone2.outbox.put(b);
    await settle();
    expect(desktop.arrived.map((c) => c.id).sort()).toEqual([a.id, b.id].sort());
    expect(stranger.arrived).toEqual([]);
    expect(phone.outbox.items).toEqual([]);
    expect(phone2.outbox.items).toEqual([]);
  });

  it("refuses a fifth tab in a room and says why", async () => {
    const pages = [1, 2, 3, 4, 5].map(() => page("desktop"));
    for (const p of pages) p.link.start();
    await settle();
    expect(pages.filter((p) => p.link.current.state === "open").length).toBe(4);
    expect(pages[4]!.link.current.problem).toMatch(/too many tabs/);
  });
});

const PRESETS = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };

describe("pairing", () => {
  it("keeps a chain in the pairing code to its own parameter, whatever it says", () => {
    const url = pairingUrl("https://example.org/phone/", "AAAAAAAAAAAAAAAAAAAAAA", "1;base=snap;p=13.2&cal=x#y z%");
    const hash = new URL(url).hash;
    expect(hashParam(hash, "cal")).toBeUndefined();
    expect(chainFromHash(hash)).toBe("1;base=snap;p=13.2&cal=x#y z%");
    expect(pairingUrl("https://example.org/phone/", "AAAAAAAAAAAAAAAAAAAAAA", "1;base=snap;p=13.2"))
      .toBe("https://example.org/phone/#pair=AAAAAAAAAAAAAAAAAAAAAA&chain=1;base=snap;p=13.2");
  });

  it("carries a chain measured on the computer as use=, in place of the phone's own chain", () => {
    const url = pairingUrl("https://example.org/phone/", "AAAAAAAAAAAAAAAAAAAAAA", "1;base=snap;p=13.2", "1;base=snap;p=12.94");
    expect(url).toBe("https://example.org/phone/#pair=AAAAAAAAAAAAAAAAAAAAAA&use=1;base=snap;p=12.94");
    expect(chainFromHash(new URL(url).hash)).toBeNull();
    expect(useFromHash(new URL(url).hash)).toBe("1;base=snap;p=12.94");
    expect(useFromHash(new URL(pairingUrl("https://example.org/phone/", "AAAAAAAAAAAAAAAAAAAAAA", "1;base=snap;p=13.2")).hash)).toBeNull();
  });

  it("takes the pairing's own parameters off the address, a card's cal kept", () => {
    expect(hashWithoutPairing("#pair=abc&use=1;base=snap;p=12.94&cal=1;base=snap;k=0")).toBe("#cal=1;base=snap;k=0");
    expect(hashWithoutPairing("#pair=abc&chain=1;base=snap")).toBe("");
    const phone = new MemoryStore();
    let rest: string | null = null;
    phoneSecret(phone, "#pair=AAAAAAAAAAAAAAAAAAAAAA&use=1;base=snap;p=12.94", (r) => { rest = r; });
    expect(rest).toBe("");
  });

  it("goes from the desktop to the phone through the QR link's fragment", () => {
    const desk = new MemoryStore(), phone = new MemoryStore();
    const secret = desktopSecret(desk);
    expect(desktopSecret(desk)).toBe(secret);                                // made once
    const url = pairingUrl("https://example.org/splinelink/phone/", secret);
    expect(new URL(url).search).toBe("");                                    // never sent to a server
    let cleared = false;
    expect(phoneSecret(phone, new URL(url).hash, () => (cleared = true))).toBe(secret);
    expect(cleared).toBe(true);
    expect(phoneSecret(phone, "", () => {})).toBe(secret);                   // remembered
    expect(phoneSecret(new MemoryStore(), "#pair=nonsense", () => {})).toBeNull();
  });

  // A chain card's link (pipeline/chainlink.ts) shares the fragment: pairing strips only `pair`.
  const CAL = "cal=1;base=snap;p=12.987;h=4.39;k=k";

  it("keeps a chain card's link when both are in one address, in either order", () => {
    const secret = desktopSecret(new MemoryStore());
    for (const hash of [`#pair=${secret}&${CAL}`, `#${CAL}&pair=${secret}`]) {
      const phone = new MemoryStore();
      let rest: string | null = null;
      expect(phoneSecret(phone, hash, (r) => (rest = r))).toBe(secret);
      expect(rest).toBe(`#${CAL}`);
      expect(parseLink(rest!, PRESETS).pitch_mm).toBe(12.987);
    }
  });

  it("carries the phone's chain in the pairing code, stripped with the secret and kept apart from a card's link", () => {
    const secret = desktopSecret(new MemoryStore());
    const chain = "1;base=snap;p=12.987;h=4.39;k=k";
    const url = pairingUrl("https://example.org/phone/", secret, chain);
    const hash = new URL(url).hash;
    expect(chainFromHash(hash)).toBe(chain);
    expect(parseLink(chainFromHash(hash)!, PRESETS).pitch_mm).toBe(12.987);
    expect(hasLink(hash)).toBe(false);                                       // not a card: the phone's own chains are kept
    let rest: string | null = null;
    expect(phoneSecret(new MemoryStore(), `${hash}&${CAL}`, (r) => (rest = r))).toBe(secret);
    expect(rest).toBe(`#${CAL}`);
    expect(chainFromHash(`#pair=${secret}`)).toBeNull();
    expect(pairingUrl("https://example.org/phone/", secret, null)).toBe(`https://example.org/phone/#pair=${secret}`);
  });

  it("card scanned before pairing: the card's link is left alone, then the pairing link is cleared", () => {
    const phone = new MemoryStore(), secret = desktopSecret(new MemoryStore());
    let calls = 0;
    expect(phoneSecret(phone, `#${CAL}`, () => calls++)).toBeNull();          // not paired yet: nothing to strip
    expect(calls).toBe(0);
    let rest: string | null = null;
    expect(phoneSecret(phone, `#pair=${secret}`, (r) => (rest = r))).toBe(secret);
    expect(rest).toBe("");
  });

  it("card scanned after pairing: the pairing is kept and the card's link is left for its reader", () => {
    const phone = new MemoryStore(), secret = desktopSecret(new MemoryStore());
    expect(phoneSecret(phone, `#pair=${secret}`, () => {})).toBe(secret);
    let calls = 0;
    expect(phoneSecret(phone, `#${CAL}`, () => calls++)).toBe(secret);       // still paired
    expect(calls).toBe(0);
    expect(phoneSecret(phone, `#pair=nonsense&${CAL}`, () => calls++)).toBe(secret);   // a bad secret changes nothing
    expect(calls).toBe(0);
  });

  it("strips one parameter and keeps the others as written", () => {
    expect(hashWithout("#pair=abc&cal=1%3Bbase%3Dsnap&x=1", "pair")).toBe("#cal=1%3Bbase%3Dsnap&x=1");
    expect(hashWithout("#cal=1;base=snap;k=0&pair=abc", "cal")).toBe("#pair=abc");
    expect(hashWithout("#pair=abc", "pair")).toBe("");
    expect(hashWithout("", "pair")).toBe("");
    expect(hashWithout("#&pair=abc&&cal=1", "pair")).toBe("#cal=1");
    expect(hashWithout("#pairing=1&pair", "pair")).toBe("#pairing=1");
  });

  it("finds one parameter as written, whatever the others", () => {
    expect(hashParam("#cal=1;base=snap;k=0&pair=abc", "cal")).toBe("cal=1;base=snap;k=0");
    expect(hashParam("#cal=1;base=snap;k=0", "cal")).toBe(hashParam("#pair=abc&cal=1;base=snap;k=0", "cal"));
    expect(hashParam("#pairing=1", "pair")).toBeUndefined();
    expect(hashParam("", "cal")).toBeUndefined();
  });
});

describe("messages", () => {
  it("carries the phone's chain as its card link, or null for a preset's numbers", () => {
    expect(parseMessage({ type: "chain", link: "1;base=snap;p=12.987;k=u" })).toEqual({ type: "chain", link: "1;base=snap;p=12.987;k=u" });
    expect(parseMessage({ type: "chain", link: null })).toEqual({ type: "chain", link: null });
    expect(parseMessage({ type: "chain", link: null, base: "oring" })).toEqual({ type: "chain", link: null, base: "oring" });
    for (const base of ["", "Snap", "__proto__", "x".repeat(33), 3, null]) {
      expect(parseMessage({ type: "chain", link: null, base }), String(base)).toEqual({ type: "chain", link: null });
    }
    for (const link of [undefined, "", 3, "x".repeat(301)]) expect(parseMessage({ type: "chain", link }), String(link)).toBeNull();
  });

  it("carries what the phone is doing: the camera open or closed", () => {
    expect(parseMessage({ type: "activity", camera: "open" })).toEqual({ type: "activity", camera: "open" });
    expect(parseMessage({ type: "activity", camera: "closed", extra: 1 })).toEqual({ type: "activity", camera: "closed" });
    for (const camera of [undefined, "", "on", true]) expect(parseMessage({ type: "activity", camera }), String(camera)).toBeNull();
    expect(parseMessage({ type: "focal", known: true })).toEqual({ type: "focal", known: true });
    expect(parseMessage({ type: "focal", known: false, extra: 1 })).toEqual({ type: "focal", known: false });
    expect(parseMessage({ type: "focal", known: true, focal35: 26 })).toEqual({ type: "focal", known: true, focal35: 26 });
    for (const focal35 of [0, 1, 4.9, 501, "26", null]) expect(parseMessage({ type: "focal", known: true, focal35 }), String(focal35)).toEqual({ type: "focal", known: true });
    expect(parseMessage({ type: "focal", known: false, focal35: 26 })).toEqual({ type: "focal", known: false });
    for (const known of [undefined, "yes", 1, null]) expect(parseMessage({ type: "focal", known }), String(known)).toBeNull();
  });

  it("checks a curve off the network and drops what it does not know", () => {
    const c = curve();
    expect(parseCurve({ ...c, extra: "from a newer build" })).toEqual(c);
    expect(parseCurve({ ...c, v: CURVE_VERSION - 1 })).toBeNull();
    expect(parseCurve({ ...c, v: CURVE_VERSION + 1 })).toBeNull();
    expect(parseCurve({ ...c, rev: undefined })).toBeNull();
    expect(parseCurve({ ...c, points_mm: [[0, "1"]] })).toBeNull();
    expect(parseCurve({ ...c, points_mm: [[0, Infinity], [1, 1]] })).toBeNull();
    expect(parseCurve({ ...c, warnings: ["2 pin(s) not detected"] })).toBeNull();
    expect(parseCurve({ ...c, notes: [{ code: "of a newer build" }] })).toBeNull();
    expect(parseCurve({ ...c, id: "a b" })).toBeNull();
  });

  it("writes the clipboard table exactly as output.points_tsv does", () => {
    // From Python: points_tsv(np.array([[0, 0], [9.5, 1.25], [-0.00004, 123.45675], [1e-9, -2.5]]))
    expect(pointsTsv([[0, 0], [9.5, 1.25], [-0.00004, 123.45675], [1e-9, -2.5]])).toBe(
      "x_mm\ty_mm\n0.0000\t0.0000\n9.5000\t1.2500\n-0.0000\t123.4567\n0.0000\t-2.5000\n",
    );
  });

  it("adds a corner column to the clipboard table when the curve has sharp corners", () => {
    expect(pointsTsv([[0, 0], [10, 0], [10, 10]], [1])).toBe("x_mm\ty_mm\tcorner\n0.0000\t0.0000\t0\n10.0000\t0.0000\t1\n10.0000\t10.0000\t0\n");
    expect(pointsTsv([[0, 0], [10, 0]], [])).toBe(pointsTsv([[0, 0], [10, 0]]));
  });
});
