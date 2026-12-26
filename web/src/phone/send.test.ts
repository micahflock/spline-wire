import { describe, expect, it } from "vitest";
import { SCHEMA, type MeasurementDocument, type Point } from "../core/types";
import type { OutboxItem } from "../relay/outbox";
import type { Curve } from "../relay/messages";
import type { PhotoRecord } from "./photos";
import {
  applyState, curveIdOf, curveKey, delivery, deliveryText, displayName, forgetRoom, isLost, nameOf, nextRevision, phoneState, sendOffer, setName, setStar, setSync,
  starOf, syncOf, syncsOf, type CurveSync,
} from "./send";

function doc(points: Point[], side: "inside" | "outside" = "inside", ok = true): MeasurementDocument {
  return {
    schema: SCHEMA, name: "a.jpg", ok, error: ok ? null : { message: "nope", problem: null }, view: null,
    info: { format: "JPEG", width: 1, height: 1, make: null, model: null, focal_mm: null, focal_35mm: null },
    curve: ok ? { points, pins: points, spline: points } : null,
    result: ok ? { object_side: side } as MeasurementDocument["result"] : null,
  };
}

const record = (d: MeasurementDocument | null, more: Partial<PhotoRecord> = {}): PhotoRecord =>
  ({ id: "p1", name: "a.jpg", doc: d, ...more }) as PhotoRecord;
const item = (id: string, state: OutboxItem["state"]): OutboxItem => ({ curve: { id } as Curve, state });
const ROOM = "room-a";

describe("the send rule", () => {
  const first = doc([[0, 0], [10, 0]]);
  const fixed = doc([[0, 0], [10, 1]]);

  it("offers nothing unpaired or without a curve", () => {
    expect(sendOffer(null, record(first), [item("c1", "queued")])).toEqual({ kind: "unpaired" });
    expect(sendOffer(ROOM, record(null), [item("c1", "queued")])).toEqual({ kind: "nothing" });
    expect(sendOffer(ROOM, record(doc([], "inside", false)), [item("c1", "queued")])).toEqual({ kind: "nothing" });
  });

  it("offers a button for a photo from before the pairing, and none once it is synced", () => {
    const r = record(first);
    expect(sendOffer(ROOM, r, [item("c1", "queued")])).toEqual({ kind: "send" });
    setSync(r, ROOM, { id: "c1", room: ROOM, rev: 1, key: curveKey(first)!, remoteRev: 0 });
    expect(sendOffer(ROOM, r, [item("c1", "queued")])).toEqual({ kind: "synced", sync: syncOf(r, ROOM) });
    expect(sendOffer("another room", r, [item("c1", "queued")])).toEqual({ kind: "send" });
  });

  it("makes a new revision of the same curve for each change, and none for the same curve", () => {
    const r = record(first, { autoSend: true });
    const one = nextRevision(r, ROOM, [], () => "c1")!;
    expect(one).toEqual({ id: "c1", room: ROOM, rev: 1, key: curveKey(first), remoteRev: 0 });
    setSync(r, ROOM, one);
    expect(nextRevision(r, ROOM, [item("c1", "queued")])).toBeNull();
    r.doc = fixed;
    expect(nextRevision(r, ROOM, [item("c1", "queued")])).toMatchObject({ id: "c1", rev: 2, key: curveKey(fixed) });
    r.doc = doc([[0, 0], [10, 0]], "outside");                   // the other side is a change too
    expect(nextRevision(r, ROOM, [item("c1", "queued")])!.rev).toBe(2);
    r.doc = doc([], "inside", false);                            // a failed measurement sends nothing
    expect(nextRevision(r, ROOM, [item("c1", "queued")])).toBeNull();
  });

  it("offers a lost curve again, as the revision it was, until the computer has confirmed it", () => {
    const r = record(first, { autoSend: true });
    const change: CurveSync = { id: "c1", room: ROOM, rev: 2, key: curveKey(first)!, remoteRev: 1 };
    setSync(r, ROOM, change);
    const waiting = [item("c1", "queued")];
    expect(isLost(change, waiting)).toBe(false);
    expect(isLost(change, [item("c2", "queued")])).toBe(true);
    expect(sendOffer(ROOM, r, [])).toEqual({ kind: "send", again: true });
    expect(nextRevision(r, ROOM, [])).toEqual(change);
    expect(deliveryText("lost", 2)).toBe("The change hasn't reached the computer.");
    setSync(r, ROOM, { ...change, remoteRev: 2 });
    expect(sendOffer(ROOM, r, [])).toEqual({ kind: "synced", sync: { ...change, remoteRev: 2 } });
    expect(nextRevision(r, ROOM, [])).toBeNull();
  });

  it("drops what a forgotten computer never got, so pairing with it again offers it; what it holds keeps its place", () => {
    const never = record(first, { autoSend: true });
    setSync(never, ROOM, { id: "c1", room: ROOM, rev: 1, key: curveKey(first)!, remoteRev: 0 });
    expect(forgetRoom(never, "another room")).toBe(false);
    expect(forgetRoom(never, ROOM)).toBe(true);
    expect(never.autoSend).toBe(false);
    expect(sendOffer(ROOM, never, [])).toEqual({ kind: "send" });
    const held = record(first, { autoSend: true });
    setSync(held, ROOM, { id: "c1", room: ROOM, rev: 1, key: curveKey(first)!, remoteRev: 1 });
    expect(forgetRoom(held, ROOM)).toBe(false);
    expect(sendOffer(ROOM, held, []).kind).toBe("synced");
  });

  it("keys a curve by its clipboard table, so rounding below 0.0001 mm is the same curve", () => {
    expect(curveKey(doc([[0, 0], [10.00001, 0]]))).toBe(curveKey(first));
    expect(curveKey(doc([], "inside", false))).toBeNull();
  });

  it("says where a curve is", () => {
    const s: CurveSync = { id: "c1", room: ROOM, rev: 1, key: "", remoteRev: 0 };
    const open = { state: "open" as const, peers: 0 };
    expect(delivery(s, [item("c1", "queued")], open)).toBe("queued-no-computer");
    expect(delivery(s, [item("c1", "queued")], { state: "waiting", peers: 0 })).toBe("queued-offline");
    expect(delivery(s, [item("c1", "sent")], { state: "open", peers: 1, other: true })).toBe("sent");
    expect(delivery(s, [item("c1", "sent")], { state: "open", peers: 1 })).toBe("queued-no-computer");   // only this page's own second tab
    expect(delivery(s, [], open)).toBe("lost");
    expect(delivery({ ...s, remoteRev: 1 }, [], open)).toBe("delivered");
    expect(deliveryText("queued-no-computer")).toMatch(/^Queued, because splinelink isn't open on the computer\. The curve is sent/);
    expect(deliveryText("queued-no-computer", 2)).toMatch(/The change is sent/);
  });
});

describe("the state a phone keeps in step", () => {
  const synced = (id: string, rev = 1): PhotoRecord =>
    record(doc([[0, 0], [1, 1]]), { id: `p-${id}`, syncs: [{ id, room: ROOM, rev, key: "k", remoteRev: 0 }] });

  it("says what it holds on this pairing only", () => {
    const a = synced("c1", 3), b = record(null, { id: "p2" }), c = synced("c3");
    c.syncs![0]!.room = "another room";
    setStar(a, true, 1000);
    setName(a, "Door knob", 2000);
    expect(phoneState([a, b, c], ["c9"], ROOM, true)).toEqual({ type: "state", full: true, deleted: ["c9"],
      curves: [{ id: "c1", rev: 3, star: true, star_at: 1000, name: "Door knob", name_at: 2000 }] });
    expect(phoneState([a], [], ROOM, false, []).curves).toEqual([]);
  });

  it("takes the desktop's revisions, its later stars and its deletions", () => {
    const a = synced("c1", 2), b = synced("c2"), c = synced("c3");
    setStar(b, true, 5000);
    const { changed, deleted } = applyState([a, b, c], {
      type: "state", full: true, deleted: ["c3", "c-unknown"],
      curves: [{ id: "c1", rev: 2, star: true, star_at: 10 }, { id: "c2", rev: 1, star: false, star_at: 4000 },
        { id: "c-other-phone", rev: 1, star: true, star_at: 1 }],
    }, ROOM);
    expect(changed).toEqual([a, b]);
    expect(syncOf(a, ROOM)!.remoteRev).toBe(2);
    expect(starOf(a)).toEqual({ on: true, at: 10 });
    expect(starOf(b)).toEqual({ on: true, at: 5000 });            // set here later: kept
    expect(syncOf(b, ROOM)!.remoteRev).toBe(1);
    expect(deleted).toEqual([c]);
  });

  it("takes the desktop's later names, and keeps its own later ones", () => {
    const a = synced("c1"), b = synced("c2"), c = synced("c3");
    setName(b, "Mine", 5000);
    const { changed } = applyState([a, b, c], {
      type: "state", full: true, deleted: [],
      curves: [{ id: "c1", rev: 1, star: false, star_at: 0, name: "  Pipe\n1.5in ", name_at: 10 },
        { id: "c2", rev: 1, star: false, star_at: 0, name: "Theirs", name_at: 4000 },
        { id: "c3", rev: 1, star: false, star_at: 0 }],                // a desktop from before names
    }, ROOM);
    expect(changed).toContain(a);
    expect(nameOf(a)).toEqual({ text: "Pipe 1.5in", at: 10 });
    expect(nameOf(b)).toEqual({ text: "Mine", at: 5000 });
    expect(nameOf(c)).toEqual({ text: "", at: 0 });       // tidied as typed names are
    expect(displayName(a)).toBe("Pipe 1.5in");
    expect(displayName(b)).toBe("Mine");
    expect(displayName(c)).toBe("a.jpg");                            // no name: the file's
  });

  it("renames only on a change, and an empty name gives the file's name back", () => {
    const r = synced("c1");
    expect(setName(r, "  ", 100)).toBe(false);
    expect(setName(r, "Bracket", 100)).toBe(true);
    expect(setName(r, "Bracket ", 200)).toBe(false);
    expect(setName(r, "", 300)).toBe(true);
    expect(nameOf(r)).toEqual({ text: "", at: 300 });
    expect(displayName(r)).toBe("a.jpg");
  });

  it("stamps a star later than the last, even if the clock is behind", () => {
    const r = synced("c1");
    setStar(r, true, 9000);
    setStar(r, false, 100);
    expect(starOf(r)).toEqual({ on: false, at: 9001 });
  });
});

describe("two pairings (the website and the Fusion palette)", () => {
  const ROOM_B = "room-b";
  const first = doc([[0, 0], [10, 0]]);

  it("sends a photo's curve to both with one id, each with its own revisions", () => {
    const r = record(first, { autoSend: true });
    const a = nextRevision(r, ROOM, [], () => "c1")!;
    setSync(r, ROOM, a);
    const b = nextRevision(r, ROOM_B, [], () => "never")!;
    expect(b).toEqual({ id: "c1", room: ROOM_B, rev: 1, key: curveKey(first), remoteRev: 0 });
    setSync(r, ROOM_B, b);
    expect(syncsOf(r).map((x) => x.room)).toEqual([ROOM, ROOM_B]);
    expect(curveIdOf(r)).toBe("c1");
    r.doc = doc([[0, 0], [10, 2]]);
    expect(nextRevision(r, ROOM, [item("c1", "queued")])!.rev).toBe(2);
    setSync(r, ROOM, nextRevision(r, ROOM, [item("c1", "queued")]));
    expect(syncOf(r, ROOM)!.rev).toBe(2);
    expect(syncOf(r, ROOM_B)!.rev).toBe(1);                      // its own: the change goes there as its revision 2
    expect(nextRevision(r, ROOM_B, [item("c1", "queued")])!.rev).toBe(2);
  });

  it("keeps each pairing's state apart", () => {
    const r = record(first, { syncs: [{ id: "c1", room: ROOM, rev: 3, key: "k", remoteRev: 2 }] });
    expect(syncOf(r, ROOM_B)).toBeNull();
    expect(sendOffer(ROOM_B, r, [item("c1", "queued")])).toEqual({ kind: "send" });     // sent before the second pairing: the button
    setSync(r, ROOM_B, { id: "c1", room: ROOM_B, rev: 1, key: "k", remoteRev: 0 });
    expect(phoneState([r], [], ROOM_B, true).curves.map((c) => c.rev)).toEqual([1]);
    applyState([r], { type: "state", full: true, deleted: [], curves: [{ id: "c1", rev: 1, star: false, star_at: 0 }] }, ROOM_B);
    expect(syncOf(r, ROOM_B)!.remoteRev).toBe(1);
    expect(syncOf(r, ROOM)!.remoteRev).toBe(2);
    setSync(r, ROOM_B, null);
    expect(syncsOf(r).map((x) => x.room)).toEqual([ROOM]);
  });
});

