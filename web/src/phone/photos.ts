// The phone's photos and what was measured in them, in IndexedDB.
//
// Photos never leave the phone (D1, D5). They are kept here, keyed by the id
// the page gives CoreClient, so that a reload keeps them and the core worker,
// which closes photos to save memory, can open one again from its bytes.
//
// Two object stores: "photos" holds one small record per photo (its settings,
// edits, status and last measurement document); "blobs" holds the files
// themselves under "<id>:<kind>". Listing the photos then never reads a photo.
// Each photo has the original (what the core measures), a preview downscaled
// for the editor, and a thumbnail for the list; the page shows at most one
// preview at a time, so it never holds several decoded photos (S1's memory).
// Once measured it also has its output files ("outputs", a few KB), so that
// the photo itself can be deleted to save space and the curve kept: copied,
// downloaded and sent as before, but no longer measured again or edited.
//
// The IDBFactory is passed in, so tests run against fake-indexeddb.
//
// A write that never finishes. Safari writes a Blob out before the write that
// carries it joins the store's queue, and holds back every later request until
// it has (WebKit, IDBTransaction::putOrAddOnServer). In a Safari private tab on
// the owner's iPhone (2026-12-09) one photo was kept and every later one
// silently vanished, deleting included: the pattern of a Blob write that never
// came back. A request is therefore given STALL_MS: past it the store is called
// stalled, that request and every later one fail at once with StoreStalled, and
// the page keeps photos in memory for the visit (docs/storage.md).

import type { MeasureTiming } from "./measurer";
import type { Failure } from "../core/protocol";
import { SCHEMA, type Edits, type MeasurementDocument, type Point, type Side } from "../core/types";
import type { Exif } from "./exif";
import type { Corners, Name, Star } from "../relay/sync";
import { syncsOf, type CurveSync } from "./send";
import type { GrayChannel, Shade } from "./settings";
import type { PhotoCalibration } from "./calibration";

export type Status = "queued" | "loading" | "measuring" | "done" | "error";
export type BlobKind = "original" | "preview" | "thumb" | "outputs";
/** The photo's own files, deleted to save space; the outputs stay. "thumb": a thumbnail builds before
 * 2026-12-11 kept, never shown; deleted with the photo. */
export const PHOTO_FILES = ["original", "preview", "thumb"] as const;
const ALL_KINDS = ["original", "preview", "thumb", "outputs"] as const;

/** A curve sent from this photo before revisions (D26): each send a curve of its own. Read by send.ts syncOf. */
export interface SentCurve {
  id: string;
  /** curveKey of what was sent, to tell whether the curve changed since. */
  key: string;
  at: string;
  delivered: boolean;
}

export interface PhotoRecord {
  /** Also the core's photo id. */
  id: string;
  name: string;
  type: string;
  size: number;
  /** ms since 1970. */
  added: number;
  /** Where it came from: the system camera (the file input), the library, or
   * the page's own camera (S2 wants to know which keep EXIF). */
  via: "take" | "choose" | "camera";
  /** Chain preset key and pin count the photo is measured with. */
  chain: string;
  pins: number;
  /** Its chain's colours (settings.Shade); absent on photos from before they could be chosen: light. */
  shade?: Shade;
  /** Its chain's colour channel (settings.GrayChannel); absent on photos from before it could be chosen: gray. */
  channel?: GrayChannel;
  /** Added while the chains' presets had not loaded: `chain`, `pins` and `cal` are given once they have (library.ts giveChains). */
  awaitsChain?: true;
  /** A calibrated chain's numbers over the preset's (calibration.ts); absent: the preset's nominal ones. */
  cal?: PhotoCalibration;
  side: Side | Point;
  edits: Edits;
  status: Status;
  doc: MeasurementDocument | null;
  /** A failure that left no document (not a photo, a bug). */
  failure: Failure | null;
  /** The photo's size in px, upright, as the core sees it; null when this browser could not decode it. */
  pixels: { width: number; height: number } | null;
  /** The preview's size in px; null without one. */
  preview: { width: number; height: number } | null;
  /** Before D26; records since have `sync`. */
  sent?: SentCurve[];
  /** Before a phone could pair with two computers: its curve on the one (send.ts syncsOf). */
  sync?: CurveSync | null;
  /** Its curve on each paired computer it has been sent to, one id on all (send.ts). */
  syncs?: CurveSync[];
  /** Added while paired: its curve goes to the computer by itself once measured. */
  autoSend?: boolean;
  /** Starred, kept in step with the computer (relay/sync.ts). */
  star?: Star;
  /** The person's name for it, in place of `name` (the file's), kept in step the same way. */
  title?: Name;
  /** Points marked as sharp corners on the computer's drawing; the phone only keeps them in step. */
  corners?: Corners;
  /** The focal length settings the document was measured with (state.ts focalKey):
   * a photo measured before they changed is measured again when opened. */
  measuredWith: string | null;
  /** The tags the page read (exif.ts); missing in records from before D17. */
  exif?: Exif | null;
  /** A focal length this photo is measured with although its file does not
   * say so: a takePhoto still without the 35 mm tag (its lens's remembered
   * value), or a video frame (the frame's). Settings' override still wins. */
  focal?: PhotoFocal | null;
  /** For a photo from the page's camera. */
  camera?: CameraNote | null;
  /** How long its latest measurement took, and where the time went (shown in debug mode's photo details). */
  timing?: MeasureTiming;
  /** When its photo was deleted to save space (ms since 1970): the curve stays, from its outputs. */
  photoDeleted?: number;
}

export interface PhotoFocal {
  focal35: number;
  why: "lens" | "frame";
  /** The lens it was learned from; null for the saved setting. */
  lens: string | null;
}

export interface CameraNote {
  label: string;
  still: "photo" | "frame";
  /** The overlay's last chain and the video size, to compare fields of view (focal.fovRatio). */
  frameChain: Point[];
  frameSize: { width: number; height: number };
  /** The live view's scale against the still's, once measured: 1 when they agree. */
  fov: number | null;
  ms: number;
  /** Where `ms` went (camera-view.ts StillSteps): shown in debug mode's photo details. */
  steps?: { full: number; caps: number; take: number };
  /** For a frame: why takePhoto gave no photo, if it was tried. */
  why?: string;
}

/** Photos kept by default (Settings, Photos kept): past it the oldest lose their
 * photo and keep their curve. A 12-megapixel photo is 3-6 MB; a curve a few tens of KB. */
export const KEEP_PHOTOS = 10;
/** Curves kept. Past it the oldest go altogether. */
export const KEEP_CURVES = 200;
const DB_VERSION = 1;
/** How long a request may take before the store is called stalled. A 12-megapixel photo's
 * write takes well under a second on a phone; 10 s leaves room for a slow one. */
export const STALL_MS = 10_000;

/** The store stopped answering (a request took longer than STALL_MS): nothing more is asked of it. */
export class StoreStalled extends Error {
  constructor() {
    super("the phone's storage stopped answering");
    this.name = "StoreStalled";
  }
}

export interface StoreOptions {
  name?: string;
  /** STALL_MS unless given (the tests' is short). */
  stallMs?: number;
  /** Called once, when the store is first found stalled. */
  onStall?: () => void;
}

export class PhotoStore {
  private stalledAt: number | null = null;

  private constructor(private readonly db: IDBDatabase, private readonly opts: StoreOptions) {}

  /** Whether a request took too long: every request since fails at once. */
  get stalled(): boolean {
    return this.stalledAt !== null;
  }

  static open(factory: IDBFactory, opts: StoreOptions = {}): Promise<PhotoStore> {
    const name = opts.name ?? "splinelink-phone";
    return new Promise((resolve, reject) => {
      let gaveUp = false;
      const timer = setTimeout(() => {
        gaveUp = true;
        reject(new StoreStalled());
      }, opts.stallMs ?? STALL_MS);
      const done = <T>(f: (v: T) => void) => (v: T) => { clearTimeout(timer); f(v); };
      const req = factory.open(name, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("photos")) db.createObjectStore("photos", { keyPath: "id" });
        if (!db.objectStoreNames.contains("blobs")) db.createObjectStore("blobs");
      };
      req.onsuccess = () => {
        // Opened after the page gave up waiting (and keeps the photos in memory): close it, or it stays open
        // for the visit and blocks a newer tab's upgrade.
        if (gaveUp) req.result.close();
        else done(resolve)(new PhotoStore(req.result, opts));
      };
      req.onerror = () => done(reject)(req.error ?? new Error("could not open the photo store"));
      req.onblocked = () => done(reject)(new Error("the photo store is open in an older tab. Close that tab and reload the page"));
    });
  }

  /** Every photo, newest first. */
  async list(): Promise<PhotoRecord[]> {
    const all = await this.request<PhotoRecord[]>("photos", "readonly", (s) => s.getAll());
    return all.sort((a, b) => b.added - a.added);
  }

  get(id: string): Promise<PhotoRecord | undefined> {
    return this.request<PhotoRecord | undefined>("photos", "readonly", (s) => s.get(id));
  }

  /** Store a new photo with its files, in one transaction. */
  async add(record: PhotoRecord, blobs: Partial<Record<BlobKind, Blob>>): Promise<void> {
    await this.transaction(["photos", "blobs"], "readwrite", (tx) => {
      tx.objectStore("photos").put(record);
      for (const [kind, blob] of Object.entries(blobs)) {
        if (blob) tx.objectStore("blobs").put(blob, blobKey(record.id, kind as BlobKind));
      }
    });
  }

  /** Replace a photo's record (not its files). */
  async put(record: PhotoRecord): Promise<void> {
    await this.request("photos", "readwrite", (s) => s.put(record));
  }

  blob(id: string, kind: BlobKind): Promise<Blob | undefined> {
    return this.request<Blob | undefined>("blobs", "readonly", (s) => s.get(blobKey(id, kind)));
  }

  /** Store a blob of a photo's (its outputs) without touching its record. */
  async putBlob(id: string, kind: BlobKind, blob: Blob): Promise<void> {
    await this.request("blobs", "readwrite", (s) => s.put(blob, blobKey(id, kind)));
  }

  async delete(id: string): Promise<void> {
    await this.transaction(["photos", "blobs"], "readwrite", (tx) => {
      tx.objectStore("photos").delete(id);
      for (const kind of ALL_KINDS) tx.objectStore("blobs").delete(blobKey(id, kind));
    });
  }

  /** Delete a photo's own files and save its record (marked `photoDeleted`), in one transaction. */
  async deleteFiles(record: PhotoRecord): Promise<void> {
    await this.transaction(["photos", "blobs"], "readwrite", (tx) => {
      tx.objectStore("photos").put(record);
      for (const kind of PHOTO_FILES) tx.objectStore("blobs").delete(blobKey(record.id, kind));
    });
  }

  /** Everything: every photo, curve and file. */
  async clear(): Promise<void> {
    await this.transaction(["photos", "blobs"], "readwrite", (tx) => {
      tx.objectStore("photos").clear();
      tx.objectStore("blobs").clear();
    });
  }

  close(): void {
    this.db.close();
  }

  private request<T>(store: string, mode: IDBTransactionMode, make: (s: IDBObjectStore) => IDBRequest): Promise<T> {
    let req: IDBRequest | null = null;
    // Resolve when the transaction commits, not when the request succeeds:
    // a write is only safe once its transaction is done.
    return this.watched([store], mode, (tx) => { req = make(tx.objectStore(store)); }, () => req?.result as T,
      () => req?.error ?? null);
  }

  private transaction(stores: string[], mode: IDBTransactionMode, work: (tx: IDBTransaction) => void): Promise<void> {
    return this.watched(stores, mode, work, () => undefined, () => null);
  }

  /** One transaction, failed with StoreStalled if it is not done within the stall time (and at once once stalled). */
  private watched<T>(stores: string[], mode: IDBTransactionMode, work: (tx: IDBTransaction) => void,
    result: () => T, reqError: () => DOMException | null): Promise<T> {
    if (this.stalled) return Promise.reject(new StoreStalled());
    return new Promise((resolve, reject) => {
      let tx: IDBTransaction;
      try {
        tx = this.db.transaction(stores, mode);
        work(tx);
      } catch (e) {
        reject(e as Error);
        return;
      }
      const timer = setTimeout(() => {
        if (this.stalledAt === null) {
          this.stalledAt = Date.now();
          this.opts.onStall?.();
        }
        reject(new StoreStalled());
      }, this.opts.stallMs ?? STALL_MS);
      tx.oncomplete = () => { clearTimeout(timer); resolve(result()); };
      tx.onerror = () => { clearTimeout(timer); reject(tx.error ?? reqError() ?? new Error("photo store error")); };
      tx.onabort = () => { clearTimeout(timer); reject(tx.error ?? new Error("photo store write aborted (is the phone's storage full?)")); };
    });
  }
}

/** What to delete to keep the phone's storage small. */
export interface Cleanup {
  /** Photos to delete, keeping their curves. */
  photos: string[];
  /** Photos to delete altogether: ones with no curve to keep, and the oldest curves. */
  whole: string[];
}

/** Past the newest `keepPhotos` photos (records newest first; 0 for every one), a
 * photo with a curve loses its photo and keeps the curve, and one without a curve
 * (it failed) goes. Past the newest `keepCurves` records, everything goes. Photos
 * not finished measuring, and those in `spare` (the one on screen), are left alone. */
export function cleanupPlan(records: readonly PhotoRecord[], keepPhotos: number, keepCurves = KEEP_CURVES,
  spare: ReadonlySet<string> = new Set()): Cleanup {
  const out: Cleanup = { photos: [], whole: [] };
  let withPhoto = 0;
  for (const [i, r] of records.entries()) {
    const finished = r.status === "done" || r.status === "error";
    if (!finished || spare.has(r.id)) {
      if (!r.photoDeleted) withPhoto++;
      continue;
    }
    if (i >= keepCurves) out.whole.push(r.id);
    else if (r.photoDeleted) continue;
    else if (withPhoto < keepPhotos) withPhoto++;
    else if (hasCurve(r)) out.photos.push(r.id);
    else out.whole.push(r.id);
  }
  return out;
}

/** A measurement that gave a curve, which outlives the photo. */
export function hasCurve(r: PhotoRecord): boolean {
  return !!r.doc?.ok && !!r.doc.curve;
}

/** A stored record whose measurement is of another build's version is made ready to be measured again from its photo, and its
 * curve to be sent again (the computer lets go of its copy too, relay/inbox.ts). False if the photo was deleted: nothing
 * of the record can be used. */
export function renew(r: PhotoRecord): boolean {
  if (!r.doc || r.doc.schema === SCHEMA) return true;
  if (r.photoDeleted) return false;
  Object.assign(r, { status: "queued", doc: null, failure: null } satisfies Partial<PhotoRecord>);
  for (const s of syncsOf(r)) s.remoteRev = 0;
  return true;
}

function blobKey(id: string, kind: BlobKind): string {
  return `${id}:${kind}`;
}

/** A new photo id: time-ordered, unique on this phone, safe in a URL and as a Python dict key. */
export function newPhotoId(now: number = Date.now()): string {
  const rand = crypto.getRandomValues(new Uint8Array(4));
  return "p" + now.toString(36).padStart(9, "0") + Array.from(rand, (b) => b.toString(16).padStart(2, "0")).join("");
}
