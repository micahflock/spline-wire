// The selected photo and what can be changed on it: choosing it, its pins by touch in the shared editor
// (src/photo/view.ts, imperative: an SVG it draws itself), Undo and Reset, Swap side, and its own pin count,
// chain style and colours (Find colours tries the others). Draws the expanded view's photo and these controls.

import { editsAfterTap } from "../editor/edits";
import type { PointerKind } from "../editor/gestures";
import type { Pt } from "../editor/viewport";
import { greyCopy } from "../photo/preview";
import { PhotoEditor } from "../photo/view";
import { $ } from "../ui/dom";
import { html, nothing, render, unsafeSVG } from "../ui/html";
import { calLabel, findChain, photoCalibration, type Calibration } from "./calibration";
import { NAMED, OTHER, OTHER_LABEL, coloursText, findColours, named, namedKey, whole, type Colours } from "./colours";
import { curveDrawing } from "./drawings";
import { HELL_PINS } from "./hell";
import { deletePhoto, getBlob, measureOptions, measurer, remeasure, source } from "./library";
import type { PhotoRecord } from "./photos";
import { CHANNEL_TEXT, chainLabel, parsePins, presetKey, saveSettings, type GrayChannel, type Shade } from "./settings";
import { setHell, setSettings } from "./settings-view";
import {
  NO_EDITS, PhotoGone, core, focalKey, hasEdits, historyOf, lookOf, onRefresh, photoChainLabel, photosGrey, refresh, selectedRecord, state, store,
  toast,
} from "./state";
import { TapFilter } from "./taps";

// ---- the editor ----

/** The expanded view's photo, its editor and the double tap in front of it: made by mountPhotoEdit. */
export let photoSvg: SVGSVGElement;
export let taps: TapFilter<PointerKind>;
export let editor: PhotoEditor;
/** The photo's preview, as a blob: address, while it is selected (the editor's and the card's picture). */
export let previewUrl: string | null = null;

type Overlay = Parameters<PhotoEditor["show"]>[0];
/** What the editor last drew: it draws its markers again only when they change (a refresh for another photo leaves them). */
let shown: { view: Overlay; pending: Pt | null } | null = null;

function showOverlay(view: Overlay): void {
  if (shown?.view === view && shown.pending === state.pending) return;
  editor.show(view, { pending: state.pending });
  shown = { view, pending: state.pending };
}

/** Show this photo (or none) on the card and in the expanded view. */
export async function select(id: string | null): Promise<void> {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  editor.clear();
  shown = null;
  state.selected = id;
  state.pending = null;
  taps.cancel();
  refresh("photos");
  const r = id ? state.records.get(id) : undefined;
  if (!r) return;
  if (r.status !== "queued" && r.status !== "loading" && r.status !== "measuring" && r.measuredWith !== focalKey()) {
    remeasure(r.id, true);             // the focal length settings changed since it was measured
  }
  const blob = await getBlob(r.id, "preview");
  // Shown grey while the live camera is (Settings, Live camera shows): only what is shown.
  const grey = blob && photosGrey() ? (await greyCopy(blob)) ?? blob : blob;
  if (state.selected !== r.id) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  if (grey && r.pixels) previewUrl = URL.createObjectURL(grey);
  editor.setImage(previewUrl, r.pixels);
  editor.frame();
  refresh("photo");                    // the card's picture, now that the photo is here
}

/** The selected photo shown again (grey or in colour, as Settings, Live view now says). */
export function reselect(): void {
  if (state.selected) void select(state.selected);
}

function tap(p: Pt, slack: number): void {
  const r = selectedRecord();
  if (!r || r.photoDeleted || measurer.busy(r.id)) return;
  const v = r.doc?.view;
  if (!v) return;
  const { edits, mark } = editsAfterTap(v, p, slack);
  historyOf(r.id).commit(v.edits);
  state.editing.add(r.id);
  r.edits = edits;
  state.pending = mark;
  remeasure(r.id, true);
  refresh("photo");
}

function undo(): void {
  const r = selectedRecord();
  if (!r || measurer.busy(r.id)) return;
  const e = historyOf(r.id).undo();
  if (!e) return;
  state.undoing.set(r.id, e);
  r.edits = e;
  remeasure(r.id, true);
  refresh("photo");
}

function reset(): void {
  const r = selectedRecord();
  if (!r || measurer.busy(r.id) || !hasEdits(r.edits)) return;
  historyOf(r.id).commit(r.edits);
  state.editing.add(r.id);
  r.edits = NO_EDITS;
  remeasure(r.id, true);
  refresh("photo");
}

/** Swap side: the curve to the other side of the chain from the one it was measured on.
 * New photos start with the side last chosen. */
export function swapSide(): void {
  const r = selectedRecord();
  if (!r || r.photoDeleted) return;
  const now = r.doc?.result?.object_side ?? (Array.isArray(r.side) ? "inside" : r.side);
  const side = now === "inside" ? "outside" : "inside";
  r.side = side;
  state.settings = { ...state.settings, side };
  saveSettings(store, state.settings);
  remeasure(r.id, true);
  refresh("photo");
}

// ---- its chain: pins, style, colours ----

let pinsTimer: ReturnType<typeof setTimeout> | undefined;

/** A pin count's − and + keys and its field (the header's for new photos, the expanded view's for this one). */
export function stepper(box: HTMLElement, get: () => number, set: (n: number) => void): HTMLInputElement {
  const input = box.querySelector("input")!;
  const commit = (n: number) => {
    if (n === HELL_PINS) {                       // not a pin count: HELL MODE on or off (hell.ts)
      input.value = String(get());
      setHell(state.settings.hell ? null : "red");
      return;
    }
    const v = parsePins(String(n));
    if (v === "invalid") {
      input.value = String(get());
      return;
    }
    input.value = String(v);
    if (v !== get()) set(v);
  };
  for (const b of box.querySelectorAll<HTMLButtonElement>("button")) b.onclick = () => commit(get() + Number(b.dataset.step));
  input.onchange = () => commit(Number(input.value));
  return input;
}

const photoColours = (r: PhotoRecord): Colours => ({ shade: r.shade ?? "light", channel: r.channel ?? "luma" });

/** Measure this photo with these colours from now on. */
function setPhotoColours(r: PhotoRecord, c: Colours): void {
  r.shade = c.shade;
  if (c.channel === "luma") delete r.channel;
  else r.channel = c.channel;
  clearTimeout(pinsTimer);
  remeasure(r.id, true);
  refresh("photos");
}

/** Find colours: measure the photo with each other reading until one finds the whole chain (colours.ts),
 * then use it for this photo and for new photos, with Undo. */
export async function findPhotoColours(r: PhotoRecord): Promise<void> {
  if (state.finding || r.photoDeleted) return;
  const before = { photo: photoColours(r), settings: { shade: state.settings.shade, channel: state.settings.channel } };
  const nPins = measureOptions(r.id)?.chain.n_pins;
  if (nPins === undefined) return;
  const finding = (text: string) => {
    state.finding = { id: r.id, text };
    refresh("photo");
  };
  finding("Trying other colors…");
  const here = () => state.records.get(r.id) === r && !r.photoDeleted;
  let found;
  try {
    // With the core to itself (Measurer.exclusive): no queued measurement of this photo runs between its trials.
    found = await measurer.exclusive(() => findColours((c) => {
      const o = here() ? measureOptions(r.id) : null;
      if (!o) throw new PhotoGone();                          // deleted while the colours were tried
      return core.measure(r.id, { ...o, chain: { ...o.chain, fiducial_shade: c.shade, gray_channel: c.channel } }, source(r.id));
    }, before.photo, nPins, (i, n) => finding(`Trying other colors: ${i + 1} of ${n}…`)));
  } catch (err) {
    if (!(err instanceof PhotoGone)) toast(`The colors couldn't be found. ${(err as Error).message}`, 8000);
    found = null;
  } finally {
    state.finding = null;
  }
  if (!here()) {                                // deleted meanwhile: nothing to set, nothing to say
    refresh("photo");
    return;
  }
  if (!found) {
    remeasure(r.id, true);                  // the worker last measured a trial: measure as before again
    refresh("photo");
    toast("splinelink couldn't find the chain with any other color setting. Make sure the whole chain is in view, in focus and on a plain surface.", 9000);
    return;
  }
  setPhotoColours(r, found.colours);
  setSettings({ ...state.settings, shade: found.colours.shade, channel: found.colours.channel });
  const res = found.doc.result!;
  const all = whole(found.doc, nPins) ? "" : ` (${res.pins} pins, ${res.missing_pins} missing)`;
  toast(`Found the chain as ${coloursText(found.colours)}${all}. This photo and new photos use this setting.`, 10000, {
    label: "Undo", run: () => {
      setPhotoColours(r, before.photo);
      setSettings({ ...state.settings, ...before.settings });
      toast("Undone. The colors are as before.");
    },
  });
}

/** The chains a menu offers: the presets, then the phone's calibrated chains, and `own` (a photo's
 * calibrated chain the phone no longer lists) last. Values: a preset's key, or cal:<key>. */
export function chainChoices(own: { key: string; label: string } | null): [string, string][] {
  const { chains, settings } = state;
  const out: [string, string][] = Object.keys(chains).map((k) => [k, chainLabel(k)]);
  const listed = settings.chains.filter((c) => c.base in chains).map((c): [string, string] => [`cal:${calKeyOf(c)}`, calLabel(c, chains)]);
  out.push(...listed);
  if (own && !listed.some(([v]) => v === `cal:${own.key}`)) out.push([`cal:${own.key}`, own.label]);
  return out;
}
export const calKeyOf = (c: Calibration) => photoCalibration(c, state.chains).key;

/** A menu's options: lit-html changes only those that differ, so an unchanged menu is left as it is. */
export const optionsOf = (choices: readonly (readonly [string, string])[]) => choices.map(([v, t]) => html`<option value=${v}>${t}</option>`);

/** The chain style of this photo only (the default for new photos stays in Settings): a new chain brings its own pin count. */
function chooseChain(value: string): void {
  const r = selectedRecord();
  const { chains, settings } = state;
  if (!r || r.photoDeleted) return;
  if (value.startsWith("cal:")) {
    const c = findChain(settings.chains, value.slice(4), chains);
    if (!c || value.slice(4) === r.cal?.key) return;
    r.chain = c.base;
    r.cal = photoCalibration(c, chains);
    r.pins = c.n_pins ?? chains[c.base]!.n_pins;
    if (c.fiducial_shade) r.shade = c.fiducial_shade;
    if (c.gray_channel) r.channel = c.gray_channel;
  } else {
    if (!(value in chains) || (value === presetKey(chains, r.chain) && !r.cal)) return;
    r.chain = value;
    delete r.cal;
    r.pins = chains[value]!.n_pins;
  }
  clearTimeout(pinsTimer);
  remeasure(r.id, true);
  refresh("photos");
}

/** The colours of this photo's chain only (Settings' Rims is for new photos): measured again with them.
 * Most often chosen after a photo of a dark-rimmed chain found nothing, so the toast offers the same for new photos. */
function chooseShade(shade: Shade): void {
  const r = selectedRecord();
  if (!r || r.photoDeleted || (r.shade ?? "light") === shade) return;
  r.shade = shade;
  clearTimeout(pinsTimer);
  remeasure(r.id, true);
  refresh("photos");
  const words = shade === "dark" ? "dark rims on light links" : "light rims on dark links";
  const same = state.settings.shade === shade;
  toast(`This photo is read as ${words}.`, same ? 3500 : 8000, same ? undefined
    : { label: "New photos too", run: () => { setSettings({ ...state.settings, shade }); toast(`New photos are read as ${words}.`); } });
}

/** As Rims, this photo's colour channel. */
function chooseChannel(channel: GrayChannel): void {
  const r = selectedRecord();
  if (!r || r.photoDeleted || (r.channel ?? "luma") === channel) return;
  if (channel === "luma") delete r.channel;
  else r.channel = channel;
  clearTimeout(pinsTimer);
  remeasure(r.id, true);
  refresh("photo");
  toast(channel === "luma" ? "This photo is read in gray." : `This photo is read through the ${CHANNEL_TEXT[channel].toLowerCase()} channel only.`);
}

/** This photo's colours by name; Other shows Rims and Channel themselves. */
function chooseColours(key: string): void {
  const r = selectedRecord();
  if (!r || r.photoDeleted) return;
  const n = named(key);
  state.otherOpen.photo = n ? null : r.id;
  if (!n || namedKey(photoColours(r)) === n.key) {
    refresh("photo");
    return;
  }
  setPhotoColours(r, n);
  const s = state.settings, same = s.shade === n.shade && s.channel === n.channel;
  toast(`This photo is read as ${coloursText(n)}.`, same ? 3500 : 8000, same ? undefined
    : { label: "New photos too", run: () => { setSettings({ ...state.settings, shade: n.shade, channel: n.channel }); toast(`New photos are read as ${coloursText(n)}.`); } });
}

// ---- drawing ----

let photoPins: HTMLInputElement;

/** The expanded view's photo (or its drawing once the photo is deleted), and the sheet's tools and this photo's chain. */
function update(): void {
  const r = selectedRecord();
  if (!r) return;
  const busy = measurer.busy(r.id), gone = !!r.photoDeleted, v = r.doc?.view;
  photoSvg.classList.toggle("wait", busy);
  photoSvg.toggleAttribute("hidden", gone);
  showOverlay(gone ? null : v ?? null);
  const drawing = $("x-drawing");
  drawing.hidden = !gone;
  render(gone && r.doc?.curve ? unsafeSVG(curveDrawing(r.doc.curve, 1, { big: true, look: lookOf(r) })) : nothing, drawing);
  $<HTMLButtonElement>("undo").disabled = busy || gone || !historyOf(r.id).canUndo;
  $<HTMLButtonElement>("reset").disabled = busy || gone || !(v && hasEdits(v.edits));
  $("hint").textContent = gone ? ""
    : v ? "Tap a pin to remove it, or tap a rim to add a pin. Drag to move around the photo, pinch to zoom, and double-tap to see the whole photo."
    : r.pixels ? "" : "This browser can't show this photo, but splinelink can still measure it.";
  // A count being typed is left as it is: a refresh for another photo's measurement must not overwrite it.
  if (document.activeElement !== photoPins) photoPins.value = String(r.pins);
  for (const c of $("r-pins").querySelectorAll<HTMLInputElement | HTMLButtonElement>("input, button")) c.disabled = gone;
  const chain = $<HTMLSelectElement>("r-chain");
  render(optionsOf(chainChoices(r.cal ? { key: r.cal.key, label: photoChainLabel(r) } : null)), chain);
  chain.value = r.cal ? `cal:${r.cal.key}` : presetKey(state.chains, r.chain);
  chain.disabled = gone;
  const { finding } = state, colours = photoColours(r);
  const other = state.otherOpen.photo === r.id || namedKey(colours) === OTHER;
  const coloursMenu = $<HTMLSelectElement>("r-colours");
  coloursMenu.value = other ? OTHER : namedKey(colours);
  coloursMenu.disabled = gone || !!finding;
  $("r-colours-other").hidden = !other;
  const find = $<HTMLButtonElement>("r-find");
  find.disabled = gone || !!finding;
  find.textContent = finding?.id === r.id ? "Finding…" : "Find colors";
  const shade = $<HTMLSelectElement>("r-shade");
  shade.value = r.shade ?? "light";
  shade.disabled = gone;
  const channel = $<HTMLSelectElement>("r-channel");
  channel.value = r.channel ?? "luma";
  channel.disabled = gone;
}

export function mountPhotoEdit(): void {
  photoSvg = $("photo") as unknown as SVGSVGElement;
  // A double tap fits the chain to the view; a single tap edits once the double-tap window has passed (taps.ts).
  taps = new TapFilter(tap, () => editor.frame());
  editor = new PhotoEditor(photoSvg, (p, slack, kind) => taps.tap(p, slack, kind), { wholePhoto: "width" });   // no chain: the width across
  // The view changes size (the phone turned, the window resized): keep the same part in view.
  new ResizeObserver(() => editor.refit()).observe(photoSvg);
  $("undo").onclick = undo;
  $("reset").onclick = reset;
  $("delete").onclick = () => {
    if (state.selected) void deletePhoto(state.selected);
  };
  photoPins = stepper($("r-pins"), () => selectedRecord()?.pins ?? 13, (n) => {
    const r = selectedRecord();
    if (!r || r.photoDeleted) return;
    r.pins = n;
    state.settings = { ...state.settings, pins: n };   // as the current app does: the next photo has as many
    saveSettings(store, state.settings);
    refresh("settings");
    clearTimeout(pinsTimer);                       // a few taps on − or + in a row measure once
    pinsTimer = setTimeout(() => remeasure(r.id, true), 500);
  });
  const value = (e: Event) => (e.target as HTMLSelectElement).value;
  $<HTMLSelectElement>("r-chain").onchange = (e) => chooseChain(value(e));
  render([...NAMED.map((n) => html`<option value=${n.key}>${n.label}</option>`), html`<option value=${OTHER}>${OTHER_LABEL}</option>`], $("r-colours"));
  $<HTMLSelectElement>("r-colours").onchange = (e) => chooseColours(value(e));
  $<HTMLSelectElement>("r-shade").onchange = (e) => chooseShade(value(e) as Shade);
  $<HTMLSelectElement>("r-channel").onchange = (e) => chooseChannel(value(e) as GrayChannel);
  $("r-find").onclick = () => {
    const r = selectedRecord();
    if (r) void findPhotoColours(r);
  };
  onRefresh(["photo", "settings"], update);
}
