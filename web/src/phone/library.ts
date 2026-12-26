// The phone's photos: their records and files (photos.ts keeps them in IndexedDB, else in memory for the visit),
// measuring them (measurer.ts, one at a time in the core worker), their output files, keeping the phone's storage
// small, and the measuring engine's start. What it changes it says with refresh("photos").

import { fovRatio, stillSearchBox } from "../camera/focal";
import type { PhotoSource } from "../core/client";
import { CoreError, type Commands, type EnginePreviews } from "../core/protocol";
import type { MeasureOptions, MeasurementDocument } from "../core/types";
import { previews } from "../photo/preview";
import { $ } from "../ui/dom";
import type { Still } from "./camera-view";
import { cameraView } from "./capture";
import { exifOfFile, type Exif } from "./exif";
import { closeExpanded } from "./expanded";
import { isFront, learn, lensFocal, savedFocal } from "./lenses";
import { deletedIds, sendChange, syncCurve } from "./link";
import { Measurer, type Update } from "./measurer";
import { select } from "./photo-edit";
import {
  KEEP_CURVES, PHOTO_FILES, PhotoStore, StoreStalled, cleanupPlan, hasCurve, newPhotoId, renew, type BlobKind, type PhotoFocal, type PhotoRecord,
} from "./photos";
import { curveIdOf, syncsOf } from "./send";
import { defaultPins, newPhotoChain } from "./settings";
import { setSettings } from "./settings-view";
import {
  NO_EDITS, allRecords, core, debug, focalKey, keepSettings, paired, presetsIn, refresh, specOf, state, store, toast,
} from "./state";
import { lookPrivate } from "./storage";
import { titleOf } from "./labels";
import { visitToast, type VisitOnly } from "./wording";

// ---- measuring ----

/** What a photo is measured with: its chain, side and edits, and the focal length settings. */
export function measureOptions(id: string): MeasureOptions | null {
  const r = state.records.get(id);
  if (!r) return null;
  // A photo from the live camera: look for the chain where the live view last saw it first (much faster on 12 MP).
  const search = r.camera && r.pixels ? stillSearchBox(r.camera.frameChain, r.camera.frameSize, r.pixels) : null;
  return {
    chain: specOf(r), side: r.side, edits: r.edits,
    saved_focal_35mm: savedFocal(state.settings)?.focal35 ?? null, focal_override_35mm: state.settings.focalOverride35 ?? r.focal?.focal35 ?? null,
    ...(search ? { search_px: search } : {}),
  };
}

export function source(id: string): PhotoSource {
  return {
    name: state.records.get(id)?.name ?? "photo.jpg",
    bytes: async () => {
      const blob = await getBlob(id, "original");
      if (!blob) throw new CoreError({ kind: "person", message: "this photo is no longer on the phone" });
      return blob.arrayBuffer();
    },
  };
}

export async function getBlob(id: string, kind: BlobKind): Promise<Blob | undefined> {
  return state.memBlobs.get(`${id}:${kind}`) ?? (await state.photos?.blob(id, kind).catch(() => undefined));
}

export const measurer = new Measurer({
  core,
  options: measureOptions,
  source,
  update(id, u) {
    const r = state.records.get(id);
    if (r) onUpdate(r, u);
  },
});

/** Measure a photo (again), unless its photo was deleted to save space: its curve then stays as it is. */
export function remeasure(id: string, urgent = false): void {
  if (state.records.get(id)?.photoDeleted) return;
  measurer.request(id, urgent);
}

function onUpdate(r: PhotoRecord, u: Update): void {
  r.status = u.status;
  if (u.status === "done" || u.status === "error") {
    if (u.ms !== undefined) debug.timings.push({ id: r.id, status: u.status, ms: Math.round(u.ms) });
    if (u.timing) r.timing = u.timing;
    if (u.doc) {
      r.doc = u.doc;
      r.failure = null;
      r.measuredWith = focalKey();
      const pins = u.doc.view?.pins;
      if (r.camera && pins && u.doc.view) {
        const still = [...pins].sort((a, b) => (a.k ?? 0) - (b.k ?? 0)).map((p): [number, number] => [p.x, p.y]);
        r.camera.fov = fovRatio(r.camera.frameChain, r.camera.frameSize, still, { width: u.doc.view.width, height: u.doc.view.height });
      }
    } else if (u.failure) {
      r.failure = u.failure;
      // An edit the core refused: the history and the edits go back to what was last measured.
      if (state.editing.has(r.id)) {
        state.histories.get(r.id)?.rollback();
        r.edits = r.doc?.view?.edits ?? NO_EDITS;
      } else if (state.undoing.has(r.id)) {
        state.histories.get(r.id)?.restore(state.undoing.get(r.id)!);   // the Undo failed: it can be tried again
        r.edits = r.doc?.view?.edits ?? NO_EDITS;
      }
      if (u.failure.type === "WorkerError") engineLost();
    }
    state.editing.delete(r.id);
    state.undoing.delete(r.id);
    if (r.id === state.selected) state.pending = null;
    persist(r);
    if (u.doc?.ok) {
      // Its files are kept while the photo is still open in the core, so that the photo can go later.
      void outputsOf(r.id).then(() => tidySoon(), () => {});
      void syncCurve(r);
    }
  }
  refresh("photos");
}

// ---- the photos ----

/** From now on photos are kept in memory for this visit: a private tab, a store that stopped
 * answering (photos.ts, StoreStalled) or none at all. Said once a tab, and shown in Settings, Kept,
 * and over the history. A photo already kept stays in the store, unread if it has stalled. */
function keepForVisit(why: VisitOnly, detail?: string): void {
  if (state.visitOnly) return;
  state.visitOnly = why;
  state.photos = null;
  const KEY = "splinelink-phone:visit-said";
  let said = false;
  try {
    said = sessionStorage.getItem(KEY) === why;
    sessionStorage.setItem(KEY, why);
  } catch { /* no sessionStorage: say it */ }
  if (!said) toast(visitToast(why) + (detail ? ` (${detail})` : ""), 9000);
  refresh("photos");
}

export function persist(r: PhotoRecord): void {
  state.photos?.put(r).catch((e: Error) => toast(`The changes to the photo couldn't be saved. ${e.message}`));
}

/** The photos the last visit kept (or none: in memory for this visit), and those it left half measured measured again. */
export async function loadPhotos(): Promise<void> {
  // A private tab keeps nothing past the tab, and Safari's stalled on photo writes (docs/storage.md):
  // there the photos are kept in memory from the start.
  if (await lookPrivate(navigator.storage)) keepForVisit("private");
  else {
    try {
      state.photos = await PhotoStore.open(indexedDB, { onStall: () => keepForVisit("stalled") });
      for (const r of await state.photos.list()) {
        if (!renew(r)) {
          void state.photos?.delete(r.id).catch(() => {});
          continue;
        }
        r.measuredWith ??= null;
        state.records.set(r.id, r);
        state.order.push(r.id);
      }
    } catch (e) {
      if (e instanceof StoreStalled) keepForVisit("stalled");
      else keepForVisit("unavailable", (e as Error).message);
    }
  }
  state.recordsLoaded = true;
  giveChains();
  refresh("photos");
  for (const id of [...state.order].reverse()) {
    const r = state.records.get(id)!;
    if (r.status !== "done" && r.status !== "error") remeasure(id);
  }
}

/** Photos added while the presets had not loaded (this visit or the last) get the chain in use, before they are measured. */
export function giveChains(): void {
  if (!presetsIn()) return;
  for (const r of state.records.values()) {
    if (!r.awaitsChain) continue;
    delete r.awaitsChain;
    Object.assign(r, newPhotoChain(state.settings, state.chains), { pins: defaultPins(state.settings, state.chains) });
    persist(r);
  }
}

export async function addFiles(files: File[], via: PhotoRecord["via"], still: Still | null = null): Promise<void> {
  // A photo taken before the presets are in would lose a calibrated chain (newPhotoChain needs them): if they
  // can't be loaded now, it gets its chain once they are (giveChains).
  await state.chainsLoaded?.catch(() => {});
  for (const [i, file] of files.entries()) {
    const id = newPhotoId(Date.now() + i);
    const [made, exif] = await Promise.all([previews(file), exifOfFile(file)]);
    const focal = learnFrom(exif, made?.pixels ?? null, still);
    const s = state.settings;
    const r: PhotoRecord = {
      id, name: file.name || "photo.jpg", type: file.type, size: file.size, added: Date.now() + i, via,
      ...newPhotoChain(s, state.chains), pins: defaultPins(s, state.chains), ...(presetsIn() ? {} : { awaitsChain: true as const }), shade: s.shade,
      ...(s.channel !== "luma" ? { channel: s.channel } : {}), side: s.side, edits: NO_EDITS,
      status: "queued", doc: null, failure: null, pixels: made?.pixels ?? null, preview: made?.previewSize ?? null, autoSend: paired(),
      measuredWith: null, exif, focal,
      camera: still ? { label: still.camera, still: still.kind, frameChain: still.frameChain, frameSize: still.frameSize, fov: null, ms: Math.round(still.ms),
        ...(still.steps ? { steps: still.steps } : {}), ...(still.why ? { why: still.why } : {}) } : null,
    };
    const blobs: Partial<Record<BlobKind, Blob>> = { original: file, preview: made?.preview };
    let kept = false;
    if (state.photos) {
      try {
        await state.photos.add(r, blobs);
        kept = true;
      } catch (e) {
        // A stalled store has said so (keepForVisit).
        if (!(e instanceof StoreStalled)) toast(`The photo couldn't be saved on the phone (${(e as Error).message}). The photo is measured for this visit only.`);
      }
    }
    if (!kept) for (const [k, b] of Object.entries(blobs)) if (b) state.memBlobs.set(`${id}:${k}`, b);
    state.records.set(id, r);
    state.order.unshift(id);
    if (i === 0) void select(id);
    remeasure(id, i === 0);
  }
  refresh("photos");
  tidySoon();
}

/** The engine's copies of a photo this browser cannot draw (HEIC outside Safari),
 * made when it opened the photo to measure it: kept as the browser's would be. */
async function takePreviews(id: string, p: EnginePreviews): Promise<void> {
  const r = state.records.get(id);
  if (!r || r.pixels || r.photoDeleted) return;       // the browser drew it, or the photo is gone
  r.pixels = p.pixels;
  r.preview = p.previewSize;
  // Its thumbnail is not kept: nothing on the page shows one.
  if (state.photos && !state.memBlobs.has(`${id}:original`)) {
    await state.photos.putBlob(id, "preview", p.preview).catch(() => state.memBlobs.set(`${id}:preview`, p.preview));
  } else state.memBlobs.set(`${id}:preview`, p.preview);
  // The lens's focal length is remembered with the photo's size (D17), known only now.
  if (r.exif) learnFrom(r.exif, p.pixels, null);
  persist(r);
  if (state.selected === id) await select(id);        // the photo under the pins, and on the card
  else refresh("photos");
}
core.onPreviews = (id, p) => void takePreviews(id, p);

/** D17: remember the lens's focal length from a photo that has it, and find
 * one for a photo that lacks it. Returns the focal length the photo is to be
 * measured with when its file does not say (PhotoRecord.focal). */
function learnFrom(exif: Exif, size: { width: number; height: number } | null, still: Still | null): PhotoFocal | null {
  const learned = size ? learn(state.settings, exif, size, { cameraLabel: still?.camera ?? null, facing: still?.facing ?? null }) : state.settings;
  if (learned !== state.settings) {
    keepSettings(learned);
    refresh("settings");
  }
  const cam = still ? state.settings.cameras[still.camera] : undefined;
  if (still && cam?.ultraWide && !isFront(exif, still.facing, still.camera)) {
    // S3: a Galaxy S23 Ultra's facingMode opened its ultra-wide. Measured all
    // the same, but the main camera distorts less: open another next time.
    const f = cam.focal35 ? `${cam.focal35} mm` : `${cam.focalMm} mm lens`;
    setSettings({ ...state.settings, camera: null });
    toast(cameraView.rearCount > 1
      ? `That photo came from the ultra-wide camera (${f}). The photo is still measured, but the camera will open on another back camera next time.`
      : `That photo came from an ultra-wide camera (${f}), which distorts more. The photo is still measured.`, 7000);
  }
  if (still?.kind === "frame") {
    const f = still.frameFocal;
    return f && f.from !== "override" ? { focal35: f.focal35, why: "frame", lens: f.lens } : null;
  }
  const known = lensFocal(state.settings, exif);
  return known ? { focal35: known.focal35, why: "lens", lens: known.lens } : null;
}

export async function deletePhoto(id: string): Promise<void> {
  const r = state.records.get(id);
  const curveId = r && paired() && syncsOf(r).length ? curveIdOf(r) : null;
  if (!r || !confirm(curveId ? `Delete ${titleOf(r)} from this phone and the computer?` : `Delete ${titleOf(r)} from this phone?`)) return;
  closeExpanded();
  if (curveId) {
    // The computers delete their copies when they hear this: now if open, else when next they are.
    deletedIds.add([curveId]);
    for (const p of state.computers) p.outbox.forget(curveId);
    sendChange([], [curveId]);
  }
  await removePhoto(id);
}

/** A photo gone from this phone: deleted here or on the computer. */
export async function removePhoto(id: string): Promise<void> {
  await state.photos?.delete(id).catch(() => {});
  drop(id);
  void core.call("close", { photo: id }).catch(() => {});
}

function drop(id: string): void {
  state.records.delete(id);
  state.order = state.order.filter((x) => x !== id);
  measurer.forget(id);
  state.histories.delete(id);
  state.undoing.delete(id);
  for (const k of ["original", "preview", "thumb", "outputs"]) state.memBlobs.delete(`${id}:${k}`);
  if (state.selected === id) void select(state.order[0] ?? null);
  refresh("photos");
}

// ---- keeping the phone's storage small ----

/** Delete a photo's own files and keep its curve (photos.ts): false if it has no curve or its files could not be made. */
async function deletePhotoFiles(id: string): Promise<boolean> {
  const r = state.records.get(id);
  if (!r || r.photoDeleted || !hasCurve(r)) return false;
  try {
    await outputsOf(id);
  } catch {
    return false;
  }
  if (state.records.get(id) !== r || measurer.busy(id) || !hasCurve(r)) return false;
  r.photoDeleted = Date.now();
  if (state.photos && !state.memBlobs.has(`${id}:original`)) {
    try {
      await state.photos.deleteFiles(r);
    } catch {
      delete r.photoDeleted;
      return false;
    }
  }
  for (const k of PHOTO_FILES) state.memBlobs.delete(`${id}:${k}`);
  state.histories.delete(id);
  state.undoing.delete(id);
  void core.call("close", { photo: id }).catch(() => {});
  if (state.selected === id) void select(id);         // shown again, without its photo
  return true;
}

interface Tidied { photos: number; whole: number; failed: number }
let tidyChain: Promise<unknown> = Promise.resolve();

/** Past the newest `keepPhotos`, photos lose their files and keep their curves (photos.ts cleanupPlan). One at a time. */
export function tidy(keepPhotos: number, spare: ReadonlySet<string>): Promise<Tidied> {
  const run = tidyChain.then(async (): Promise<Tidied> => {
    const plan = cleanupPlan(allRecords(), keepPhotos, KEEP_CURVES, spare);
    for (const id of plan.whole) await removePhoto(id);
    let done = 0;
    for (const id of plan.photos) if (await deletePhotoFiles(id)) done++;
    refresh("photos");
    return { photos: done, whole: plan.whole.length, failed: plan.photos.length - done };
  });
  tidyChain = run.catch(() => {});
  return run;
}

let tidyTimer: ReturnType<typeof setTimeout> | undefined;
/** After a photo is added or measured: what Settings, Photos kept says, sparing the photo on screen. */
export function tidySoon(): void {
  if (!state.recordsLoaded) return;
  clearTimeout(tidyTimer);
  tidyTimer = setTimeout(() => void tidy(state.settings.keepPhotos, new Set(state.selected ? [state.selected] : [])).catch(() => {}), 1500);
}

/** Settings, Delete photos, keep curves. */
export async function freeSpace(): Promise<void> {
  const all = allRecords();
  const plan = cleanupPlan(all, 0, KEEP_CURVES);
  const n = plan.photos.length, failed = plan.whole.length;
  if (!n && !failed) {
    toast(all.some((r) => !r.photoDeleted) ? "Wait until the photos have been measured." : "There are no photos left to delete, only curves.");
    return;
  }
  const what = [n ? `Delete ${n === 1 ? "1 photo" : `${n} photos`} and keep ${n === 1 ? "its curve" : "their curves"}?` : "",
    n ? "You can still copy, download and send the curves, but you can no longer correct their pins." : "",
    failed ? `${failed === 1 ? "1 photo that gave no curve is" : `${failed} photos that gave no curve are`} deleted${n ? " too" : ""}.` : ""];
  if (!confirm(what.filter(Boolean).join(" "))) return;
  const t = await tidy(0, new Set());
  toast([t.photos ? `Deleted ${t.photos === 1 ? "1 photo" : `${t.photos} photos`} and kept the curves.` : "",
    t.whole ? `Deleted ${t.whole === 1 ? "1 photo" : `${t.whole} photos`} without a curve.` : "",
    t.failed ? `${t.failed === 1 ? "1 photo was" : `${t.failed} photos were`} kept because ${t.failed === 1 ? "its curve's" : "their curves'"} files couldn't be made.` : ""]
    .filter(Boolean).join(" ") || "Nothing deleted.");
}

/** Settings, Clear history. */
export async function clearAll(): Promise<void> {
  const n = state.order.length;
  if (!n) return;
  const sent = paired() && allRecords().some((r) => syncsOf(r).length > 0);
  if (!confirm(`Delete all ${n === 1 ? "1 photo and its curve" : `${n} photos and curves`} from this phone?${sent ? " Curves already sent to the computer are kept." : ""}`)) return;
  await tidyChain;
  await state.photos?.clear().catch((e: Error) => toast(`The phone's storage couldn't be cleared. ${e.message}`));
  for (const id of [...state.order]) {
    drop(id);
    void core.call("close", { photo: id }).catch(() => {});
  }
  // Curves still waiting to go go too: they were measured from these photos.
  for (const p of state.computers) p.outbox.clear();
  for (const e of state.pairings) if (!state.computers.some((p) => p.secret === e.secret)) store.remove(e.outbox);
  toast(n === 1 ? "Deleted 1 photo." : `Deleted ${n} photos.`);
}

// ---- a photo's output files ----

export type Outputs = Commands["outputs"]["result"];
/** A photo's output files as kept beside it (photos.ts "outputs"), with the measurement they are of. */
interface KeptOutputs extends Outputs { doc: string }
const outputsWork = new Map<string, { doc: string; done: Promise<Outputs> }>();

/** What identifies a photo's files: its document and the choices it was measured with
 * (a tapped side and "inside" give the same curve, but the JSON file says which). Not the
 * focal length settings: a change to them measures the photo again, and a new document. */
function docKey(r: PhotoRecord, doc: MeasurementDocument): string {
  return JSON.stringify([doc, r.side, r.edits, r.pins, r.chain, r.shade ?? "light", r.channel ?? "luma", r.cal?.key ?? null]);
}

/** The photo's output files: kept ones while they are of its measurement, else made by the core and kept. */
export function outputsOf(id: string): Promise<Outputs> {
  const r = state.records.get(id);
  if (!r?.doc) return Promise.reject(new Error("the photo isn't measured"));
  const doc = r.doc, key = docKey(r, doc);
  const work = outputsWork.get(id);
  if (work?.doc === key) return work.done;
  const done = (async () => {
    const kept = await keptOutputs(id);
    if (kept?.doc === key) return { files: kept.files, names: kept.names };
    if (r.photoDeleted) throw new Error("its photo was deleted, and the curve's files with it");
    const out = await coreOutputs(id);
    // Measured again meanwhile: the files may be of either measurement, so not kept.
    if (state.records.get(id) === r && r.doc === doc && !measurer.busy(id)) {
      const blob = new Blob([JSON.stringify({ ...out, doc: key } satisfies KeptOutputs)], { type: "application/json" });
      if (state.photos && !state.memBlobs.has(`${id}:original`)) await state.photos.putBlob(id, "outputs", blob).catch(() => {});
      else state.memBlobs.set(`${id}:outputs`, blob);
    }
    return out;
  })();
  outputsWork.set(id, { doc: key, done });
  void done.finally(() => {
    if (outputsWork.get(id)?.done === done) outputsWork.delete(id);
  }).catch(() => {});
  return done;
}

async function keptOutputs(id: string): Promise<KeptOutputs | null> {
  const blob = await getBlob(id, "outputs");
  if (!blob) return null;
  try {
    return JSON.parse(await blob.text()) as KeptOutputs;
  } catch {
    return null;
  }
}

async function coreOutputs(id: string): Promise<Outputs> {
  // Between measurements (Measurer.exclusive): the worker's last measurement of the photo is the page's.
  return measurer.exclusive(async () => {
    try {
      return await core.call("outputs", { photo: id });
    } catch (err) {
      if (!(err instanceof CoreError) || err.failure.kind !== "closed") throw err;
    }
    // The worker closed the photo (memory) or the page was reloaded: open and
    // measure it again with the same options, which gives the same measurement.
    const o = measureOptions(id);
    if (!o) throw new Error("its photo was deleted, and the curve's files with it");
    await core.measure(id, o, source(id));
    return core.call("outputs", { photo: id });
  });
}

// ---- the engine (core worker) ----

/** The presets could not be loaded the last time startEngine waited for them. */
let presetsFailed = false;

/** Load the presets again if that failed: Scan needs them (capture.ts), as Try again does. */
export function againIfFailed(): void {
  if (presetsFailed) void startEngine();
}

/** The engine's line under the header while it loads (a 2 px bar and a mono label); a failure shows where the card is, with Try again. */
export async function startEngine(): Promise<void> {
  // Failed the last time: load the presets again (a request under way is left to finish).
  if (presetsFailed) state.loadChains();
  presetsFailed = false;
  const box = $("engine");
  box.hidden = false;
  $("engine-fail").hidden = true;
  $("engine-note").textContent = "";
  try {
    const [loaded] = await Promise.all([core.preload(), state.chainsLoaded]);
    debug.engine = { readyAt: performance.now() };
    box.hidden = true;
    footer(`engine ${loaded.versions.splinelink ?? "?"} (TypeScript)`);
    measurer.coreReady();
  } catch (e) {
    presetsFailed = !presetsIn();
    box.hidden = true;
    $("engine-why").textContent = `${(e as Error).message}. Check the connection and try again.`;
    $("engine-fail").hidden = false;
  }
}

/** The worker died (most likely out of memory): the next call starts a new one, which loads again. */
function engineLost(): void {
  measurer.coreLoading();
  void startEngine();
}

/** The build line in the footer, and the engine's version once it is known. */
export function footer(extra = ""): void {
  $("build").textContent = [`splinelink ${import.meta.env.APP_VERSION}`, `build ${import.meta.env.BUILD_ID}`, extra].filter(Boolean).join(" · ");
}
