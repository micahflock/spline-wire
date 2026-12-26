// How a photo's curve reaches the paired computer and stays in step with it
// (relay/sync.ts has the rules both pages follow).
//
// A photo taken while paired sends its curve by itself once it is measured
// (D26): one curve per photo, with one id for good. Each change to it after
// that (a pin edit, the object side) is a new revision of the same curve, and
// the computer replaces what it showed. The person looks at the pins on the
// phone and the computer follows; nothing piles up there.
//
// A photo from before the pairing (or before D26) is sent with a button, once;
// from then on it follows the same way. The computer and the phone keep each
// curve's star and name in step, and a curve deleted on one goes on the other.
//
// A phone may be paired with two computers (the website and the Fusion palette,
// for UI review/FLOW.md). A photo's curve keeps one id on
// both, so a star, a name or a deletion means the same curve everywhere; each
// pairing keeps its own revisions and what its computer holds (`syncs`).

import type { LinkStatus } from "../relay/link";
import type { CurveState, Message } from "../relay/messages";
import { newCurveId, pointsTsv } from "../relay/messages";
import type { OutboxItem } from "../relay/outbox";
import {
  cleanCorners, cleanName, laterCorners, laterName, laterStar, NO_CORNERS, NO_NAME, NO_STAR,
  sameCorners, sameName, sameStar, stamp, type Corners, type Name, type Star,
} from "../relay/sync";
import type { MeasurementDocument } from "../core/types";
import type { PhotoRecord } from "./photos";

/** A photo's curve as the computer of one pairing has it. */
export interface CurveSync {
  id: string;
  /** The pairing's room (relay/crypto.ts deriveKeys), not its secret: another pairing starts afresh. */
  room: string;
  /** The latest revision made here. */
  rev: number;
  /** curveKey of that revision. */
  key: string;
  /** The highest revision the computer is known to hold (0: none yet). */
  remoteRev: number;
}

/** What identifies a curve's content: the clipboard table and the side. */
export function curveKey(doc: MeasurementDocument): string | null {
  if (!doc.ok || !doc.curve || !doc.result) return null;
  return `${doc.result.object_side}\n${pointsTsv(doc.curve.points)}`;
}

/** The photo's curve on each pairing it has been sent on. Records from before two
 * pairings have `sync`, one pairing's. */
export function syncsOf(r: PhotoRecord): CurveSync[] {
  return r.syncs ?? (r.sync ? [r.sync] : []);
}

/** Keep `s` as the photo's curve on its pairing (replacing that pairing's), or forget the pairing's with null. */
export function setSync(r: PhotoRecord, room: string, s: CurveSync | null): void {
  r.syncs = [...syncsOf(r).filter((x) => x.room !== room), ...(s ? [s] : [])];
  delete r.sync;
}

/** The photo's curve id, the same on every pairing; null if it has never been sent. */
export function curveIdOf(r: PhotoRecord): string | null {
  return syncsOf(r)[0]?.id ?? r.sent?.at(-1)?.id ?? null;
}

/** The photo's curve for this pairing, if it has been sent on it. Records from
 * before revisions (`sent`, a list of separate curves) count their last as revision 1. */
export function syncOf(r: PhotoRecord, room: string): CurveSync | null {
  const s = syncsOf(r).find((x) => x.room === room);
  if (s || syncsOf(r).length) return s ?? null;
  const last = r.sent?.at(-1);
  if (!last) return null;
  const made = { id: last.id, room, rev: 1, key: last.key, remoteRev: last.delivered ? 1 : 0 };
  setSync(r, room, made);
  return made;
}

/** Made here, never confirmed by the computer, and no longer waiting in the outbox: only another send gets it there.
 * The outbox loses a curve when its store is full, past its cap (OUTBOX_CAP), and when another tab of the page writes
 * its own over it. */
export function isLost(s: CurveSync, outbox: readonly OutboxItem[]): boolean {
  return s.remoteRev < s.rev && !outbox.some((i) => i.curve.id === s.id);
}

/** After a measurement: the revision to send, or null when there is nothing new to send (not to be sent, or the curve
 * the computer already has). A lost one (isLost) goes again as the revision it was: the computer keeps the highest
 * it has seen, so one that did arrive is not shown twice. */
export function nextRevision(r: PhotoRecord, room: string, outbox: readonly OutboxItem[], newId: () => string = newCurveId): CurveSync | null {
  const key = r.doc && curveKey(r.doc);
  if (!key) return null;
  const s = syncOf(r, room);
  if (s) return s.key !== key ? { ...s, rev: s.rev + 1, key } : isLost(s, outbox) ? s : null;
  // Already sent on another pairing: the same curve, so a star or a deletion means it on both.
  return r.autoSend ? { id: curveIdOf(r) ?? newId(), room, rev: 1, key, remoteRev: 0 } : null;
}

export type SendOffer =
  /** No pairing: the page says how to pair. */
  | { kind: "unpaired" }
  /** Nothing to send (no successful measurement, or one under way). */
  | { kind: "nothing" }
  /** Not sent on this pairing (a photo from before it), or lost on the way (`again`): a button sends it. */
  | { kind: "send"; again?: true }
  /** On its way or there; `delivery` says which. */
  | { kind: "synced"; sync: CurveSync };

export function sendOffer(room: string | null, r: PhotoRecord, outbox: readonly OutboxItem[]): SendOffer {
  if (!room) return { kind: "unpaired" };
  const s = syncOf(r, room), key = r.doc && curveKey(r.doc);
  // Changed since: the measurement under way sends its own revision.
  if (s) return key === s.key && isLost(s, outbox) ? { kind: "send", again: true } : { kind: "synced", sync: s };
  return key ? { kind: "send" } : { kind: "nothing" };
}

export type Delivery =
  /** In the outbox; the link is open but no computer is in the room. */
  | "queued-no-computer"
  /** In the outbox; no connection to the relay at the moment. */
  | "queued-offline"
  /** Handed to a computer; not confirmed yet. */
  | "sent"
  /** Neither in the outbox nor on the computer (isLost). */
  | "lost"
  /** The computer has said that it holds this revision. */
  | "delivered";

/** Where a photo's curve is. */
export function delivery(sync: CurveSync, outbox: readonly OutboxItem[], link: LinkStatus): Delivery {
  const item = outbox.find((i) => i.curve.id === sync.id);
  if (!item) return isLost(sync, outbox) ? "lost" : "delivered";
  if (item.state === "sent" && link.other) return "sent";        // else only another tab of this page may have had it
  return link.state === "open" ? "queued-no-computer" : "queued-offline";
}

export function deliveryText(d: Delivery, rev = 1): string {
  const it = rev > 1 ? "The change" : "The curve";
  switch (d) {
    case "queued-no-computer":
      return `Queued, because splinelink isn't open on the computer. ${it} is sent when you open it.`;
    case "queued-offline":
      return `Queued, because the relay can't be reached. ${it} is sent when the connection is back.`;
    case "sent":
      return "Sent. Waiting for the computer to confirm.";
    case "lost":
      return `${it} hasn't reached the computer.`;
    case "delivered":
      return rev > 1 ? "Delivered to the computer, with your changes." : "Delivered to the computer.";
  }
}

export const starOf = (r: PhotoRecord): Star => r.star ?? NO_STAR;
export const nameOf = (r: PhotoRecord): Name => r.title ?? NO_NAME;
export const cornersOf = (r: PhotoRecord): Corners => r.corners ?? NO_CORNERS;
/** What the photo is called: the person's name for it, else its file name. */
export const displayName = (r: PhotoRecord): string => nameOf(r).text || r.name;

/** The pairing with this room was forgotten: a curve its computer never got is no longer to be sent there (the person was
 * told so), so pairing with it again offers Send. One it holds in an older revision keeps its place, and goes on when
 * the two pair again. True if the record changed. */
export function forgetRoom(r: PhotoRecord, room: string): boolean {
  const s = syncsOf(r).find((x) => x.room === room);
  if (!s || s.remoteRev > 0) return false;
  setSync(r, room, null);
  if (!syncsOf(r).length) r.autoSend = false;
  return true;
}

/** What this phone holds of its curves on this pairing (all of them with `full`, else `only`). */
export function phoneState(records: Iterable<PhotoRecord>, deleted: string[], room: string, full: boolean, only?: readonly string[]):
  Extract<Message, { type: "state" }> {
  const curves: CurveState[] = [];
  for (const r of records) {
    const s = syncOf(r, room);
    if (!s || (only && !only.includes(s.id))) continue;
    const star = starOf(r), name = nameOf(r);
    curves.push({
      id: s.id, rev: s.rev, star: star.on, star_at: star.at, name: name.text, name_at: name.at,
      ...(r.corners ? { corners: r.corners.marks, corners_at: r.corners.at } : {}),
    });
  }
  return { type: "state", full, curves, deleted };
}

/** A state from the computer, applied to the photos: the revisions it holds,
 * the stars that win, and the photos whose curves it deleted (to delete here).
 * `behind`: curves whose star, name or corners the computer holds an older
 * setting of than this phone (it got the curve after this phone's last state,
 * or another computer changed them): the phone tells it again. */
export function applyState(records: Iterable<PhotoRecord>, m: Extract<Message, { type: "state" }>, room: string):
  { changed: PhotoRecord[]; deleted: PhotoRecord[]; behind: string[] } {
  const byId = new Map<string, PhotoRecord>();
  for (const r of records) {
    const s = syncOf(r, room);
    if (s) byId.set(s.id, r);
  }
  const changed = new Set<PhotoRecord>(), deleted: PhotoRecord[] = [], behind: string[] = [];
  for (const id of m.deleted) {
    const r = byId.get(id);
    if (r) deleted.push(r);
  }
  for (const c of m.curves) {
    const r = byId.get(c.id);
    if (!r || deleted.includes(r)) continue;
    const s = syncOf(r, room)!;
    if (c.rev > s.remoteRev) {
      s.remoteRev = c.rev;
      changed.add(r);
    }
    const won = laterStar(starOf(r), { on: c.star, at: c.star_at });
    if (!sameStar(won, starOf(r))) {
      r.star = won;
      changed.add(r);
    }
    const named = laterName(nameOf(r), { text: cleanName(c.name ?? ""), at: c.name_at ?? 0 });
    if (!sameName(named, nameOf(r))) {
      r.title = named;
      changed.add(r);
    }
    const theirCorners = { marks: cleanCorners(c.corners ?? []), at: c.corners_at ?? 0 };
    const cornered = laterCorners(cornersOf(r), theirCorners);
    if (!sameCorners(cornered, cornersOf(r))) {
      r.corners = cornered;
      changed.add(r);
    }
    if (!sameStar(won, { on: c.star, at: c.star_at }) || !sameCorners(cornered, theirCorners)
      || (c.name !== undefined && !sameName(named, { text: cleanName(c.name), at: c.name_at ?? 0 }))) behind.push(c.id);
  }
  return { changed: [...changed], deleted, behind };
}

/** The person starred or unstarred a photo here. */
export function setStar(r: PhotoRecord, on: boolean, now = Date.now()): void {
  r.star = { on, at: stamp(starOf(r), now) };
}

/** The person renamed a photo's curve here ("" gives back the file name). False if nothing changed. */
export function setName(r: PhotoRecord, text: string, now = Date.now()): boolean {
  const name = cleanName(text);
  if (name === nameOf(r).text) return false;
  r.title = { text: name, at: stamp(nameOf(r), now) };
  return true;
}
