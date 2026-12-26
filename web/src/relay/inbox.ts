// The desktop's side of delivery: store the highest revision of each curve,
// and say what it holds every time a curve arrives (the phone repeats a curve
// until it hears that, and a reply can be lost too). Stars, names and
// deletions are kept in step with the phone (sync.ts), and so are the corners
// marked on the drawing. Curves measured on the desktop itself,
// from a photo dropped on the page (D9), join the same list, marked as made
// there; no phone knows them, so their stars, names and deletions stay here.
// Swap side on this page (desktop/swap.ts) stays here too: the phone does not
// hear of it. It holds for the revision it was made on; a newer one from the
// phone (a pin edit, its own Swap side) is shown as the phone measured it.

import type { RelayLink } from "./link";
import { STATE_LIMITS, type Curve, type CurveState, type Message } from "./messages";
import { readJson, readMap, toMap, type KeyValueStore } from "./store";
import {
  cleanCorners, cleanName, DeletedIds, laterCorners, laterName, laterStar, NO_CORNERS, NO_NAME, NO_STAR,
  sameCorners, sameName, sameStar, stamp, type Corners, type Name, type Star,
} from "./sync";

/** Curves the desktop keeps. Older ones go (oldestToGo), and the page says which, but their revisions are
 * remembered (SEEN_CAP) so a late repeat is not shown as new. */
export const INBOX_CAP = 100;
export const SEEN_CAP = 1000;
const KEY = "inbox";
/** id → the highest revision received. */
const REVS_KEY = "inbox-revs";
/** Before revisions: the ids received, each revision 1. */
const SEEN_KEY = "inbox-seen";
/** Ids of the curves in the list that were measured on this computer. */
const HERE_KEY = "inbox-here";
const STARS_KEY = "inbox-stars";
const NAMES_KEY = "inbox-names";
const CORNERS_KEY = "inbox-corners";
/** id → the revision the person swapped the side of here. */
const SWAPPED_KEY = "inbox-swapped";
/** Every key the inbox keeps (the deleted ids' too): another tab's change to any of them means read the inbox again. */
export const INBOX_KEYS: readonly string[] = [KEY, REVS_KEY, SEEN_KEY, HERE_KEY, STARS_KEY, NAMES_KEY, CORNERS_KEY, SWAPPED_KEY, "inbox-deleted"];

export interface InboxEvents {
  /** A curve arrived: new, or a newer revision of one in the list (`updated`). `dropped`: the names of the curves
   * let go to make room for it. */
  arrived(curve: Curve, updated: boolean, dropped: readonly string[]): void;
  /** The phone deleted these. */
  removed(curves: Curve[]): void;
  /** The phone starred, unstarred, renamed or marked corners on these. */
  edited(ids: string[]): void;
  /** A curve arrived that this computer's storage could not keep, even with older curves' files dropped and the
   * oldest curves let go: it was not taken, and the phone keeps it queued. */
  unstored(curve: Curve): void;
}

export class Inbox {
  private list: Curve[];
  private revs: Record<string, number>;
  private here: string[];
  private stars: Record<string, Star>;
  private names: Record<string, Name>;
  private corners: Record<string, Corners>;
  private swaps: Record<string, number>;
  private readonly deleted: DeletedIds;
  private readonly events: InboxEvents;

  constructor(
    private readonly store: KeyValueStore,
    private readonly link: Pick<RelayLink, "send">,
    events: Partial<InboxEvents> = {},
  ) {
    this.events = { arrived: () => {}, removed: () => {}, edited: () => {}, unstored: () => {}, ...events };
    // Kept by this page or an older one; checked as far as a bad entry could stop the page.
    this.list = readJson<unknown[]>(store, KEY, []).filter(isStoredCurve);
    // Maps without a prototype: an id is never read as one of Object.prototype's members (messages.ts isId).
    const revs = readJson<Record<string, number> | null>(store, REVS_KEY, null);
    this.revs = revs && !Array.isArray(revs)
      ? toMap(revs)
      : toMap(Object.fromEntries(readJson<unknown[]>(store, SEEN_KEY, []).filter((id) => typeof id === "string").map((id) => [id, 1])));
    this.here = readJson<unknown[]>(store, HERE_KEY, []).filter((id): id is string => typeof id === "string");
    this.stars = readMap<Star>(store, STARS_KEY);
    this.names = readMap<Name>(store, NAMES_KEY);
    this.corners = readMap<Corners>(store, CORNERS_KEY);
    this.swaps = readMap<number>(store, SWAPPED_KEY);
    this.deleted = new DeletedIds(store, "inbox-deleted");
  }

  /** Received curves, newest first. */
  get curves(): readonly Curve[] {
    return this.list;
  }

  /** Wire this to the link's message event. */
  onMessage(message: Message): void {
    if (message.type === "curve") this.receive(message.curve);
    else if (message.type === "state") this.merge(message.curves, message.deleted);
  }

  /** What this desktop holds of the phones' curves: sent whenever a phone may have appeared. */
  fullState(): Message {
    const curves = this.list.filter((c) => !this.isLocal(c.id)).slice(0, STATE_LIMITS.curves).map((c) => this.stateOf(c.id));
    return { type: "state", full: true, curves, deleted: this.deleted.recent() };
  }

  /** A curve measured on this computer. Stored like one that arrived, but
   * nothing is said: no phone is waiting for it. `stored`: false if the storage is full, and then it is
   * shown for this visit only. `dropped`: the names of the curves let go to make room for it. */
  addLocal(curve: Curve): { stored: boolean; dropped: string[] } {
    if (this.revs[curve.id]) return { stored: true, dropped: [] };
    const before = [...this.list];
    this.revs[curve.id] = curve.rev ?? 1;
    this.list.unshift(curve);
    this.here.unshift(curve.id);
    this.cap(curve.id);
    const stored = this.saveList(curve.id);
    // Nothing went in, so nothing need go: the older curves are still in the store.
    if (!stored) this.list = [curve, ...before];
    const dropped = this.namesGone(before);
    this.saveStars();
    this.saveHere();
    return { stored, dropped };
  }

  /** Whether the curve was measured on this computer rather than sent by a phone. */
  isLocal(id: string): boolean {
    return this.here.includes(id);
  }

  isStarred(id: string): boolean {
    return (this.stars[id] ?? NO_STAR).on;
  }

  /** The person starred or unstarred a curve here. */
  setStar(id: string, on: boolean, now = Date.now()): void {
    if (!this.list.some((c) => c.id === id)) return;
    // Later than anything seen for it, even if this computer's clock is behind the phone's.
    this.stars[id] = { on, at: stamp(this.stars[id] ?? NO_STAR, now) };
    this.saveStars();
    this.tell(id);
  }

  /** The person's name for a curve ("" when none): what the page shows in place of the photo's. */
  nameOf(id: string): string {
    return (this.names[id] ?? NO_NAME).text;
  }

  /** The person renamed a curve here ("" gives back the photo's name). */
  setName(id: string, text: string, now = Date.now()): void {
    if (!this.list.some((c) => c.id === id)) return;
    const name = cleanName(text);
    if (name === this.nameOf(id)) return;
    this.names[id] = { text: name, at: stamp(this.names[id] ?? NO_NAME, now) };
    this.saveStars();
    this.tell(id);
  }

  /** The points marked as sharp corners on a curve, mm (desktop/corners.ts). */
  cornersOf(id: string): [number, number][] {
    return (this.corners[id] ?? NO_CORNERS).marks;
  }

  /** The person marked or unmarked corners on a curve here: the whole list. */
  setCorners(id: string, marks: readonly [number, number][], now = Date.now()): void {
    if (!this.list.some((c) => c.id === id)) return;
    const clean = cleanCorners(marks);
    if (JSON.stringify(clean) === JSON.stringify(this.cornersOf(id))) return;
    this.corners[id] = { marks: clean, at: stamp(this.corners[id] ?? NO_CORNERS, now) };
    this.saveStars();
    this.tell(id);
  }

  /** Whether the person swapped the curve's side here (for the revision on show). */
  isSwapped(id: string): boolean {
    const c = this.list.find((x) => x.id === id);
    return !!c && this.swaps[id] === (c.rev ?? 1);
  }

  /** The person swapped the curve's side here, or swapped it back. Not sent: the phone keeps its side. */
  setSwapped(id: string, on: boolean): void {
    const c = this.list.find((x) => x.id === id);
    if (!c) return;
    if (on) this.swaps[id] = c.rev ?? 1;
    else delete this.swaps[id];
    this.saveStars();
  }

  /** A change to one curve, to the phone at once (the next meeting repeats it if it is lost). */
  private tell(id: string): void {
    if (!this.isLocal(id)) void this.link.send({ type: "state", full: false, curves: [this.stateOf(id)], deleted: [] });
  }

  /** The person deleted a curve here: the phone deletes it too. */
  remove(id: string): void {
    const local = this.isLocal(id);
    this.drop([id]);
    if (!local) {
      this.deleted.add([id]);
      void this.link.send({ type: "state", full: false, curves: [], deleted: [id] });
    }
  }

  private receive(curve: Curve): void {
    const rev = curve.rev ?? 1;
    if (this.deleted.has(curve.id)) {
      // Deleted here while the phone was away: it deletes its copy on hearing this.
      void this.link.send({ type: "state", full: false, curves: [], deleted: [curve.id] });
      void this.link.send({ type: "ack", ids: [curve.id] });
      return;
    }
    if (rev > (this.revs[curve.id] ?? 0)) {
      const before = { list: [...this.list], revs: toMap(this.revs) };
      this.revs[curve.id] = rev;
      const at = this.list.findIndex((c) => c.id === curve.id);
      if (at >= 0) this.list[at] = curve;
      else {
        this.list.unshift(curve);
        this.cap(curve.id);
      }
      // Stored before the reply goes out: a curve the phone settles is never lost. A curve that could
      // not be stored is not taken at all, and not acknowledged: the phone keeps it and sends it again.
      if (!this.saveList(curve.id)) {
        this.list = before.list;
        this.revs = before.revs;
        this.saveList();
        this.events.unstored(curve);
        return;
      }
      const dropped = this.namesGone(before.list);
      if (at < 0 || dropped.length) {
        this.saveStars();             // a curve let go takes its star, name and marks with it
        this.saveHere();
      }
      try {
        this.events.arrived(curve, at >= 0, dropped);
      } finally {
        // Stored is stored: the phone hears so even if the page fails to show it.
        this.reply(curve.id);
      }
      return;
    }
    this.reply(curve.id);
  }

  private reply(id: string): void {
    void this.link.send({ type: "ack", ids: [id] });
    void this.link.send({ type: "state", full: false, curves: [this.stateOf(id)], deleted: [] });
  }

  private merge(curves: readonly CurveState[], deleted: readonly string[]): void {
    const gone = this.list.filter((c) => deleted.includes(c.id) && !this.isLocal(c.id));
    this.deleted.add(deleted);
    if (gone.length) {
      this.drop(gone.map((c) => c.id));
      this.events.removed(gone);
    }
    const edited: string[] = [];
    for (const s of curves) {
      if (!this.list.some((c) => c.id === s.id) || this.isLocal(s.id)) continue;
      const mine = this.stars[s.id] ?? NO_STAR;
      const won = laterStar(mine, { on: s.star, at: s.star_at });
      if (!sameStar(won, mine)) this.stars[s.id] = won;
      const myName = this.names[s.id] ?? NO_NAME;
      const named = laterName(myName, { text: cleanName(s.name ?? ""), at: s.name_at ?? 0 });
      if (!sameName(named, myName)) this.names[s.id] = named;
      const myCorners = this.corners[s.id] ?? NO_CORNERS;
      const cornered = laterCorners(myCorners, { marks: cleanCorners(s.corners ?? []), at: s.corners_at ?? 0 });
      if (!sameCorners(cornered, myCorners)) this.corners[s.id] = cornered;
      if (!sameStar(won, mine) || !sameName(named, myName) || !sameCorners(cornered, myCorners)) edited.push(s.id);
    }
    if (edited.length) {
      this.saveStars();
      this.events.edited(edited);
    }
  }

  private stateOf(id: string): CurveState {
    const star = this.stars[id] ?? NO_STAR, name = this.names[id] ?? NO_NAME, corners = this.corners[id];
    return {
      id, rev: this.revs[id] ?? 1, star: star.on, star_at: star.at, name: name.text, name_at: name.at,
      ...(corners ? { corners: corners.marks, corners_at: corners.at } : {}),
    };
  }

  private drop(ids: readonly string[]): void {
    this.list = this.list.filter((c) => !ids.includes(c.id));
    for (const id of ids) {
      delete this.stars[id];
      delete this.names[id];
      delete this.corners[id];
      delete this.swaps[id];
    }
    this.saveList();
    this.saveStars();
    this.saveHere();
  }

  /** The curve to let go of when there is no room for `keep`: the oldest that the phone has too and nobody starred or
   * named, then the oldest without a star, then the oldest. */
  private oldestToGo(keep: string): string | undefined {
    const old = this.list.map((c) => c.id).filter((id) => id !== keep).reverse();
    return old.find((id) => !this.isStarred(id) && !this.nameOf(id) && !this.isLocal(id)) ?? old.find((id) => !this.isStarred(id)) ?? old[0];
  }

  /** What the curves of `before` that have left the list are called. */
  private namesGone(before: readonly Curve[]): string[] {
    const ids = new Set(this.list.map((c) => c.id));
    return before.filter((c) => !ids.has(c.id)).map((c) => this.nameOf(c.id) || c.photo);
  }

  private cap(keep: string): void {
    while (this.list.length > INBOX_CAP) {
      const goes = this.oldestToGo(keep);
      this.list = this.list.filter((c) => c.id !== goes);
    }
    const ids = Object.keys(this.revs);
    if (ids.length > SEEN_CAP) {
      // The oldest ids go first (ids are time-ordered); those in the list stay.
      const keep = new Set(this.list.map((c) => c.id));
      for (const id of ids.sort().slice(0, ids.length - SEEN_CAP)) if (!keep.has(id)) delete this.revs[id];
    }
  }

  /** Store the list and the revisions; false if they could not be. With `keep`, a full store is made room in
   * for that curve: first the other curves' files go (the page makes all of them again from the points but the
   * phone's JSON), then curves in the order the cap lets them go. */
  private saveList(keep?: string): boolean {
    const save = () => this.store.set(KEY, JSON.stringify(this.list)) && this.store.set(REVS_KEY, JSON.stringify(this.revs));
    if (save()) return true;
    if (keep === undefined) return false;
    this.list = this.list.map((c) => (c.id === keep || !c.files ? c : withoutFiles(c)));
    if (save()) return true;
    while (this.list.length > 1) {
      const goes = this.oldestToGo(keep);
      this.list = this.list.filter((c) => c.id !== goes);
      if (save()) return true;
    }
    return false;
  }

  /** The stars, names, corners and swaps, of curves still in the list. */
  private saveStars(): void {
    const ids = new Set(this.list.map((c) => c.id));
    for (const id of Object.keys(this.stars)) if (!ids.has(id)) delete this.stars[id];
    for (const id of Object.keys(this.names)) if (!ids.has(id)) delete this.names[id];
    for (const id of Object.keys(this.corners)) if (!ids.has(id)) delete this.corners[id];
    for (const id of Object.keys(this.swaps)) if (!ids.has(id)) delete this.swaps[id];
    this.store.set(SWAPPED_KEY, JSON.stringify(this.swaps));
    this.store.set(STARS_KEY, JSON.stringify(this.stars));
    this.store.set(NAMES_KEY, JSON.stringify(this.names));
    this.store.set(CORNERS_KEY, JSON.stringify(this.corners));
  }

  /** Only ids still in the list are kept, so the cap and deletes tidy this too. */
  private saveHere(): void {
    const ids = new Set(this.list.map((c) => c.id));
    this.here = this.here.filter((id) => ids.has(id));
    this.store.set(HERE_KEY, JSON.stringify(this.here));
  }
}

function withoutFiles(c: Curve): Curve {
  const { files: _files, ...bare } = c;
  return bare;
}

/** Enough of a stored curve for the page to show it without failing: older builds and other tabs write the list. */
function isStoredCurve(v: unknown): v is Curve {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  const c = v as Record<string, unknown>;
  return typeof c.id === "string" && Array.isArray(c.points_mm) && Array.isArray(c.pins_mm)
    && typeof c.chain === "object" && c.chain !== null && typeof c.diagnostics === "object" && c.diagnostics !== null;
}
