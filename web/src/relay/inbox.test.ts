// The desktop's list of curves: a curve measured on the desktop (D9) beside
// those a phone sent.
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { INBOX_CAP, INBOX_KEYS, Inbox } from "./inbox";
import { CURVE_VERSION, newCurveId, type Curve, type Message } from "./messages";
import { Outbox } from "./outbox";
import { MemoryStore } from "./store";

function curve(id = newCurveId()): Curve {
  return {
    v: CURVE_VERSION, id, rev: 1, measured_at: "2026-11-18T08:00:00Z", photo: "IMG_0001.jpg",
    chain: { name: "O-ring chain", pitch_mm: 10, half_width_mm: 4, n_pins: 13 },
    points_mm: [[0, 0], [9.5, 1.25]], pins_mm: [[0, 4], [10, 5]], object_side: "inside", warnings: [], notes: [],
    diagnostics: { focal_source: "exif", focal_35mm: 26, tilt_deg: 12.5, missing_pins: 0,
      link_residual_rms_mm: 0.03, link_residual_max_mm: 0.06 },
  };
}

function inbox(store = new MemoryStore()) {
  const sent: Message[] = [];
  const arrived: Curve[] = [];
  const box = new Inbox(store, { send: async (m) => (sent.push(m), true) }, { arrived: (c) => arrived.push(c) });
  return { box, sent, arrived, store };
}

describe("a curve measured on this computer", () => {
  it("joins the list at the top, marked as made here, with nothing acknowledged and no arrival", () => {
    const { box, sent, arrived, store } = inbox();
    const phone = curve();
    box.onMessage({ type: "curve", curve: phone });
    const here = curve();
    box.addLocal(here);
    expect(box.curves.map((c) => c.id)).toEqual([here.id, phone.id]);
    expect(box.isLocal(here.id)).toBe(true);
    expect(box.isLocal(phone.id)).toBe(false);
    expect(sent).toEqual([{ type: "ack", ids: [phone.id] },
      { type: "state", full: false, curves: [{ id: phone.id, rev: 1, star: false, star_at: 0, name: "", name_at: 0 }], deleted: [] }]);
    expect(arrived).toEqual([phone]);
    // A new page reads the same list and marks.
    const again = new Inbox(store, { send: async () => true });
    expect(again.curves.map((c) => c.id)).toEqual([here.id, phone.id]);
    expect(again.isLocal(here.id)).toBe(true);
  });

  it("is added once, and its mark goes with it when deleted or pushed off the end", () => {
    const { box, store } = inbox();
    const here = curve();
    box.addLocal(here);
    box.addLocal(here);
    expect(box.curves).toHaveLength(1);
    box.remove(here.id);
    expect(box.isLocal(here.id)).toBe(false);
    expect(JSON.parse(store.get("inbox-here")!)).toEqual([]);
    const first = curve();
    box.addLocal(first);
    for (let i = 0; i < INBOX_CAP; i++) box.addLocal(curve());
    expect(box.curves).toHaveLength(INBOX_CAP);
    expect(box.isLocal(first.id)).toBe(false);
    expect(JSON.parse(store.get("inbox-here")!)).toHaveLength(INBOX_CAP);
  });
});

describe("a full list", () => {
  it("lets go of the oldest curve that nobody starred, named or measured here, then others, starred ones last; and says which", () => {
    const { box } = inbox();
    const dropped: string[] = [];
    const names = new Map<string, readonly string[]>();
    const box2 = new Inbox(new MemoryStore(), { send: async () => true }, { arrived: (c, _updated, gone) => names.set(c.id, gone) });
    const first = Array.from({ length: 4 }, (_, i) => ({ ...curve(), photo: `old${i}.jpg` }));
    const [starred, named, here, plain] = first as [Curve, Curve, Curve, Curve];
    for (const c of [starred, named]) box.onMessage({ type: "curve", curve: c });
    box.addLocal(here);
    box.onMessage({ type: "curve", curve: plain });
    box.setStar(starred.id, true);
    box.setName(named.id, "Bracket");
    const add = () => dropped.push(...box.addLocal({ ...curve(), photo: "new.jpg" }).dropped);
    while (box.curves.length < INBOX_CAP) add();
    expect(dropped).toEqual([]);
    for (let i = 0; i < 3; i++) add();
    expect(dropped).toEqual(["old3.jpg", "Bracket", "old2.jpg"]);
    expect(box.curves).toHaveLength(INBOX_CAP);
    expect(box.curves.at(-1)!.id).toBe(starred.id);
    // One that arrives says so too.
    for (let i = 0; i < INBOX_CAP; i++) box2.onMessage({ type: "curve", curve: { ...curve(), photo: `p${i}.jpg` } });
    const last = curve();
    box2.onMessage({ type: "curve", curve: last });
    expect(names.get(last.id)).toEqual(["p0.jpg"]);
    expect([...names.values()].filter((n) => n.length)).toHaveLength(1);
  });

  it("a curve measured here that the browser can't store is shown for the visit, said, and costs no other curve", () => {
    const store = new MemoryStore();
    const { box } = inbox(store);
    const kept = curve();
    box.onMessage({ type: "curve", curve: kept });
    const before = store.get("inbox");
    const set = store.set.bind(store);
    store.set = (k, v) => k !== "inbox" && set(k, v);
    const here = curve();
    expect(box.addLocal(here)).toEqual({ stored: false, dropped: [] });
    expect(box.curves.map((c) => c.id)).toEqual([here.id, kept.id]);
    expect(store.get("inbox")).toBe(before);
    store.set = set;
    expect(box.addLocal(curve()).stored).toBe(true);                 // room again: the one shown is stored too
    expect(JSON.parse(store.get("inbox")!)).toHaveLength(3);
  });
});

describe("Swap side on this computer", () => {
  it("is kept for the revision it was made on, not sent, and goes with the curve", () => {
    const { box, sent, store } = inbox();
    const c = curve();
    box.onMessage({ type: "curve", curve: c });
    const said = sent.length;
    box.setSwapped(c.id, true);
    expect(box.isSwapped(c.id)).toBe(true);
    expect(sent).toHaveLength(said);                       // the phone keeps its side
    expect(new Inbox(store, { send: async () => true }).isSwapped(c.id)).toBe(true);
    box.setSwapped(c.id, false);
    expect(box.isSwapped(c.id)).toBe(false);
    box.setSwapped(c.id, true);
    // A newer revision from the phone (a pin edit, its own swap) is shown as measured there.
    box.onMessage({ type: "curve", curve: { ...c, rev: 2 } });
    expect(box.isSwapped(c.id)).toBe(false);
    box.setSwapped(c.id, true);
    box.remove(c.id);
    expect(JSON.parse(store.get("inbox-swapped")!)).toEqual({});
    box.setSwapped("nothing", true);
    expect(box.isSwapped("nothing")).toBe(false);
  });
});

describe("curves stored by a build with another version of them", () => {
  it("are let go, and taken when the phone sends them again as the revision they were", () => {
    const store = new MemoryStore();
    const old = curve(), kept = curve();
    store.set("inbox", JSON.stringify([kept, { ...old, v: CURVE_VERSION - 1, warnings: ["2 pin(s) not detected"] }]));
    store.set("inbox-revs", JSON.stringify({ [old.id]: 1, [kept.id]: 1 }));
    const { box, arrived } = inbox(store);
    expect(box.curves).toEqual([kept]);
    expect((box.fullState() as { curves: { id: string }[] }).curves.map((c) => c.id)).toEqual([kept.id]);
    box.onMessage({ type: "curve", curve: old });
    expect(arrived).toEqual([old]);
    expect(box.curves).toEqual([old, kept]);
  });

  it("don't wait in a phone's outbox for a computer that would never take them", () => {
    const store = new MemoryStore();
    const old = curve(), kept = curve();
    store.set("outbox", JSON.stringify([{ ...old, v: CURVE_VERSION - 1 }, kept]));
    expect(new Outbox(store, { send: async () => true, current: { state: "off", peers: 0 } }).items).toEqual([{ curve: kept, state: "queued" }]);
  });
});

describe("INBOX_KEYS", () => {
  it("names every key the inbox keeps, so another tab's change to any is read again (audit H13)", () => {
    const source = new TextDecoder().decode(readFileSync(new URL("./inbox.ts", import.meta.url)));
    const used = new Set(source.match(/"inbox(?:-[a-z]+)?"/g)!.map((k) => k.slice(1, -1)));
    expect(used.size).toBeGreaterThan(5);
    for (const k of used) expect(INBOX_KEYS).toContain(k);
  });
});
