// The desktop's list of curves: a curve measured on the desktop (D9) beside
// those a phone sent.
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { INBOX_CAP, INBOX_KEYS, Inbox } from "./inbox";
import { newCurveId, type Curve, type Message } from "./messages";
import { MemoryStore } from "./store";

function curve(id = newCurveId()): Curve {
  return {
    v: 1, id, rev: 1, measured_at: "2026-11-18T08:00:00Z", photo: "IMG_0001.jpg",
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

describe("INBOX_KEYS", () => {
  it("names every key the inbox keeps, so another tab's change to any is read again (audit H13)", () => {
    const source = new TextDecoder().decode(readFileSync(new URL("./inbox.ts", import.meta.url)));
    const used = new Set(source.match(/"inbox(?:-[a-z]+)?"/g)!.map((k) => k.slice(1, -1)));
    expect(used.size).toBeGreaterThan(5);
    for (const k of used) expect(INBOX_KEYS).toContain(k);
  });
});
