// Settings: the chain new photos are measured with (a preset, a chain card's link, a typed pitch), its colours,
// the camera, the focal length, the photos kept, debug mode and HELL MODE; and the chain strip under the header.
// setSettings is how any module changes a setting: kept, then refresh("settings").

import { labelled, rearCameras, type CameraInfo } from "../camera/choose";
import { WORK_SIZES, isWorkSize } from "../overlay/work-size";
import { pixelsOf } from "../photo/preview";
import { ChainLinkError, fmtMm, parseLink } from "../pipeline/chainlink";
import { hashParam, hashWithout } from "../relay/pairing";
import { $ } from "../ui/dom";
import { html, render, unsafeSVG } from "../ui/html";
import { calLabel, findChain, forgetChain, typedChain } from "./calibration";
import { cameras } from "./camera-view";
import { cameraView } from "./capture";
import { NAMED, OTHER, OTHER_LABEL, coloursText, named, namedKey } from "./colours";
import { stripSvg } from "./drawings";
import { exifOfFile } from "./exif";
import { HELL_COLORS, applyHell, isHellColor, withHell, type HellColor } from "./hell";
import { cameraLines, isFront, learn, lensFocal, lensName, mainLens, savedFocal } from "./lenses";
import { clearAll, freeSpace, persist, remeasure, tidy } from "./library";
import { linked, sendChain } from "./link";
import { calKeyOf, chainChoices, optionsOf, reselect, stepper } from "./photo-edit";
import {
  CHANNEL_TEXT, KEEP_PHOTO_CHOICES, activeChain, chainSpec, debugFromQuery, debugLeftovers, defaultPins, inUse, parseFocal, presetKey, settingsChainLabel,
  useChain, withComputerChain, type GrayChannel, type Settings, type Shade,
} from "./settings";
import { allRecords, core, focalKey, keepSettings, onRefresh, photosGrey, presetsIn, refresh, settingsKept, state, toast } from "./state";
import { askPersist, isStandalone, persistText, readStorage, storageText } from "./storage";
import type { Toast } from "../ui/toast";
import { cardErrorText, typedErrorText } from "./card-error";
import { FOCAL_ERROR, focalStatus, keptText, spaceText } from "./wording";

// ---- changing them ----

/** Keep new settings and draw what reads them; a new chain goes to the computers, and `measureAgain` measures the
 * open photo again (a focal length changed). */
export function setSettings(next: Settings, measureAgain = false): void {
  const before = state.settings;
  keepSettings(next);
  refresh("settings");
  if (state.settings.cal !== before.cal || state.settings.chain !== before.chain) sendChain();
  const r = measureAgain && state.selected ? state.records.get(state.selected) : undefined;
  if (r && (r.status === "done" || r.status === "error")) remeasure(r.id, true);
}

/** The pitch of the calibrated chain in use, and the pins it came with, or "" for a design's own numbers. */
function pitchText(): string {
  const c = activeChain(state.settings, state.chains);
  return c ? `Pitch ${fmtMm(c.pitch_mm)} mm${c.n_pins !== undefined ? `, ${c.n_pins} pins` : ""}.` : "";
}

/** A new chain is in use, however it came: said with its pitch, whether the computer has it too, and Undo, so a code
 * cannot change the chain unnoticed. `from`: where it came from, when that isn't what the person just did. */
function sayChain(before: Settings, say: Toast = toast, from = ""): void {
  const cal = activeChain(state.settings, state.chains);
  say([before.cal ? "The chain was changed." : "The chain is set.", cal ? pitchText() : `${settingsChainLabel(state.settings, state.chains)}.`, from,
    !from && state.computers.some(linked) ? "Your computer uses this chain too." : "",
    settingsKept() ? "" : "This browser isn't saving settings, so the chain is set for this visit only."].filter(Boolean).join(" "), 10000,
  { label: "Undo", run: () => { setSettings(before); say("Undone. New photos are measured as before."); } });
}

/** A chain card's link (#cal=…, pipeline/chainlink.ts): its chain becomes the one new photos are
 * measured with, said with Undo (`say`: the camera's note, for a card it read). The chain in use already is left as it is, and said so. */
export async function readCard(hash: string, say: Toast = toast): Promise<void> {
  try {
    await state.chainsLoaded;
  } catch {
    return;                                       // the page says the presets did not load
  }
  // Strip the link from the address as it is now: pairing may have taken its own part out meanwhile.
  if (hashParam(location.hash, "cal") === hashParam(hash, "cal")) {
    history.replaceState(history.state, "", location.pathname + location.search + hashWithout(location.hash, "cal"));
  }
  let link;
  try {
    link = parseLink(hash, state.chains);
  } catch (err) {
    if (!(err instanceof ChainLinkError)) throw err;
    say(cardErrorText(err, state.settings.debug), 8000);
    return;
  }
  const before = state.settings;
  if (inUse(before, link, state.chains)) {
    say(`This chain is already in use. ${pitchText()}`.trim());
    return;
  }
  setSettings(useChain(before, { ...link, via: "card", at: Date.now() }, state.chains));
  sayChain(before, say);
}

/** The chain the computer's pairing code carried (relay/pairing.ts): used only by a phone that has
 * no chain of its own (a private tab, a wiped Safari, a new Home Screen app), so that pairing again
 * brings it back; a phone with its own chains keeps them. Quiet if it can't be read. */
export async function restoreChain(value: string, say: Toast = toast): Promise<void> {
  try {
    await state.chainsLoaded;
  } catch {
    return;
  }
  restoreChainNow(value, say);
}

/** restoreChain once the presets are in: at once, so that the chain is sent before the preset's would be. */
export function restoreChainNow(value: string, say: Toast = toast): void {
  if (state.settings.chains.length) return;
  let card;
  try {
    card = parseLink(value, state.chains);
  } catch (err) {
    console.warn("the computer's chain:", (err as Error).message);
    return;
  }
  const before = state.settings;
  setSettings(useChain(before, { ...card, via: "card", at: Date.now() }, state.chains));
  sayChain(before, say, "The chain came from your computer.");
}

/** The chain the computer's calibration wizard put in its pairing code (`use=`, relay/pairing.ts, D37): made the one
 * new photos are measured with, whatever chains the phone holds, said in a toast with Undo. Taken with the pairing
 * only (link.ts startPairing), and also when the code's computer is paired already. Quiet if it can't be read, or
 * if it is already the chain in use. */
export async function useComputerChain(value: string, say: Toast = toast): Promise<void> {
  try {
    await state.chainsLoaded;
  } catch {
    return;
  }
  useComputerChainNow(value, say);
}

/** useComputerChain once the presets are in: at once, so that the chain is sent before the preset's would be. */
export function useComputerChainNow(value: string, say: Toast = toast): void {
  let link;
  try {
    link = parseLink(value, state.chains);
  } catch (err) {
    console.warn("the computer's calibration:", (err as Error).message);
    return;
  }
  const before = state.settings;
  const next = withComputerChain(before, link, state.chains);
  if (!next) return;
  setSettings(next);
  sayChain(before, say, "The chain came from your computer.");
}

/** HELL MODE in this colour, or off (hell.ts). */
export function setHell(color: HellColor | null): void {
  const view = state.settings.liveView;
  setSettings(withHell(state.settings, color));
  if (state.settings.liveView !== view) reselect();   // the photo shown again, grey or in colour
}

/** Debug mode on or off, in place, as loading the address with ?debug or ?debug=0 does; off the
 * address too, so a reload does not undo it (Leave debug mode, or a code saying otherwise). */
function setDebug(on: boolean): void {
  setSettings({ ...state.settings, debug: on });
  cameraView.debugChanged();                               // the camera's diagnostics, if it is open
  const asked = debugFromQuery(location.search);
  if (asked !== null && asked !== on) {
    const url = new URL(location.href);
    url.searchParams.delete("debug");
    history.replaceState(history.state, "", url);
  }
}

/** A debug link read by the Scan key (camera/qr.ts debugMeaning): the Home Screen app's way into
 * debug mode, which opens with nothing in its address. Said with Undo, as a chain card is, into the camera's note
 * (`say`), beside what a pairing code or card in the same link did (each its own line there since 2026-12-15). */
export function scannedDebug(on: boolean, say: Toast = toast): void {
  const before = state.settings.debug;
  if (on === before) {
    say(on ? "Debug mode is already on (Settings, Debug)." : "Debug mode is already off.");
    return;
  }
  setDebug(on);
  say(on ? "Debug mode is on (Settings, Debug)." : "Debug mode is off.", 10000, {
    label: "Undo",
    run: () => { setDebug(before); say(before ? "Undone. Debug mode is on, as before." : "Undone. Debug mode is off, as before."); },
  });
}

/** Teaching the focal length from any photo of this phone's camera (D17): what Android's in-page stills
 * leave out (S2: the Pixel's takePhoto has no 35 mm tag). */
async function teach(file: File): Promise<void> {
  const exif = await exifOfFile(file);
  if (isFront(exif)) {
    toast("That photo is from the front camera. Choose a photo taken with the back camera.", 6000);
    return;
  }
  if (exif.focal35 === null || exif.focalMm === null && !exif.lens) {
    toast("That photo doesn't include the lens's focal length. Choose a photo taken with your phone's camera app, not a screenshot or a shared copy.", 7000);
    return;
  }
  // The photo's size, upright: from the browser, or for a HEIC it cannot decode, from the engine.
  let pixels = await pixelsOf(file);            // the size alone: no 2560 px preview made only to be thrown away
  if (!pixels) {
    const id = `learn-${Date.now()}`;
    try {
      const data = await file.arrayBuffer();
      pixels = (await core.call("open", { photo: id, name: file.name || "photo", data, previews: true }, [data])).previews?.pixels ?? null;
    } catch {
      pixels = null;
    } finally {
      void core.call("close", { photo: id }).catch(() => {});
    }
  }
  if (!pixels) {
    toast("This browser can't read that photo, so splinelink can't set the lens from it.", 7000);
    return;
  }
  const before = focalKey();
  // A new main camera changes the focal length for photos without camera data: the open one is measured again.
  setSettings(learn(state.settings, exif, pixels), focalKey() !== before);
  const shown = cameraLines({ name: lensName(exif), focal35: exif.focal35!, focalMm: exif.focalMm });
  toast(`Learned ${shown.focal} for ${shown.camera}.`, 5000);
  // Photos already taken with that lens, which lacked it, are measured with it now.
  for (const r of state.records.values()) {
    if (r.focal || !r.exif || r.exif.focal35 !== null) continue;
    const known = lensFocal(state.settings, r.exif);
    if (!known) continue;
    r.focal = { focal35: known.focal35, why: "lens", lens: known.lens };
    r.measuredWith = null;
    persist(r);
    if (r.id === state.selected && (r.status === "done" || r.status === "error")) remeasure(r.id, true);
  }
}

// ---- the camera ----

// Settings, Camera: which back camera Scan opens. The phone names its cameras only once the camera has been
// allowed (Safari: once Scan has opened it in this visit); until then the menu holds the one remembered.
// Automatic: the main lens, as chooseCamera ranks them; the camera the view then opens is remembered, and shown
// here, as before.
let phoneCameras: CameraInfo[] = [];
export function listCameras(devices: CameraInfo[]): void {
  phoneCameras = labelled(devices) ? rearCameras(devices).filter((d) => d.deviceId) : [];
  updateCameraChoice();
}

function updateCameraChoice(): void {
  const select = $<HTMLSelectElement>("s-cam"), chosen = state.settings.camera;
  const list = [...phoneCameras];
  if (chosen?.deviceId && !list.some((d) => d.deviceId === chosen.deviceId || d.label === chosen.label)) list.unshift(chosen);
  const at = chosen ? list.find((d) => d.deviceId === chosen.deviceId) ?? list.find((d) => d.label === chosen.label) : undefined;
  render(optionsOf([["", "Automatic (the main lens)"], ...list.map((d, i) => [d.deviceId, d.label || `Camera ${i + 1}`] as const)]), select);
  select.value = at?.deviceId ?? "";
  $("s-cam-note").textContent = phoneCameras.length ? "" : "The other cameras are listed here after Scan has opened the camera once.";
}

// ---- drawing ----

/** The strip as last drawn, and what it was drawn for: drawn again only when that changes, so that a pin just
 * added (+) pops in once and is not drawn over by the next refresh. */
let strip = { pins: 0, width: 0, look: "", svg: "" };

/** The chain strip under the header: the chosen chain in its colours, one pin per pin of the chain, the new link
 * popping in on +. Empty until the presets are loaded. */
function updateStrip(): void {
  const box = $("chain-strip"), { settings, chains } = state;
  const pins = defaultPins(settings, chains), width = Math.round(box.clientWidth) || 358;
  const spec = presetsIn() ? chainSpec(chains, settings.chain, pins, settings.shade) : null;
  const look = spec ? `${presetKey(chains, settings.chain)} ${settings.shade}` : "";
  if (!strip.svg || pins !== strip.pins || width !== strip.width || look !== strip.look) {
    const grew = strip.pins && pins === strip.pins + 1 && width === strip.width && look === strip.look ? pins - 1 : -1;
    strip = { pins, width, look, svg: stripSvg(spec, pins, width, grew) };
  }
  render(unsafeSVG(strip.svg), box);
}

let settingsPins: HTMLInputElement;

function update(): void {
  const { settings, chains } = state;
  // The chain: the presets and the phone's calibrated chains (item 14), and Type a pitch.
  const select = $<HTMLSelectElement>("s-chain");
  render(optionsOf(chainChoices(null)), select);
  const cal = activeChain(settings, chains);
  select.value = cal ? `cal:${calKeyOf(cal)}` : presetKey(chains, settings.chain);
  $("s-cal-forget").hidden = !cal;
  $("s-cal-forget").parentElement!.hidden = !cal;        // its row too: no gap above Colours
  const other = state.otherOpen.settings || namedKey(settings) === OTHER;
  $<HTMLSelectElement>("s-colours").value = other ? OTHER : namedKey(settings);
  $("s-colours-other").hidden = !other;
  $<HTMLSelectElement>("s-shade").value = settings.shade;
  $<HTMLSelectElement>("s-channel").value = settings.channel;
  $<HTMLSelectElement>("s-live").value = settings.liveSize;
  $<HTMLSelectElement>("s-work").value = settings.liveWork;
  // The chain-only view is for debugging; one chosen there stays shown, so the menu tells the truth.
  $("s-view-chain").hidden = !settings.debug && !settings.hell && settings.liveView !== "chain";
  $<HTMLSelectElement>("s-view").value = settings.liveView;
  updateCameraChoice();
  applyHell(document.documentElement, settings.hell);
  $("hell-box").hidden = !settings.hell;
  $<HTMLSelectElement>("s-hell").value = settings.hell ?? "";
  $("debug-box").hidden = !settings.debug;
  if (settings.debug) void updateStorage();
  const leftovers = settings.debug ? [] : debugLeftovers(settings);
  $("debug-note").hidden = !leftovers.length;
  $("debug-note").textContent = leftovers.length ? `Some debug settings are still on: ${leftovers.join(", ")}. To change them, open the page with ?debug.` : "";
  document.documentElement.classList.toggle("photos-grey", photosGrey());
  $<HTMLSelectElement>("s-keep").value = String(settings.keepPhotos);
  settingsPins.value = String(defaultPins(settings, chains));
  updateStrip();
  // The focal length in use for photos without camera data: the one typed, else the detected camera's.
  // A field being typed in is left as it is.
  const focal = $<HTMLInputElement>("s-focal");
  const saved = savedFocal(settings), learned = mainLens(settings);
  if (document.activeElement !== focal) focal.value = saved?.focal35.toString() ?? "";
  const override = $<HTMLInputElement>("s-override");
  if (document.activeElement !== override) override.value = settings.focalOverride35?.toString() ?? "";
  $("s-focal-status").textContent = focalStatus(saved, learned);
  const shown = learned ? cameraLines(learned) : null;
  render(shown ? html`<span>${shown.camera}</span><b>${shown.focal}</b>` : html`<span>None yet</span>`, $("s-camera"));
}

/** Settings, Photos: what is kept and how much room it takes. */
function updatePhotos(): void {
  const all = allRecords(), withPhoto = all.filter((r) => !r.photoDeleted);
  $("space").textContent = spaceText(withPhoto.length, withPhoto.reduce((n, r) => n + r.size, 0), all.length - withPhoto.length);
  const kept = keptText(state.visitOnly);
  $("kept").textContent = kept.value;
  $("kept-note").textContent = kept.note ?? "";
  $("kept-note").hidden = !kept.note;
  $("free-space").hidden = withPhoto.length === 0;
}

/** Debug mode: whether the browser keeps this site's data (storage.ts, docs/storage.md). */
async function updateStorage(): Promise<void> {
  $("storage").textContent = storageText(await readStorage(navigator.storage, isStandalone(window)));
}

// ---- the controls ----

export function mountSettings(): void {
  const value = (e: Event) => (e.target as HTMLSelectElement).value;
  const s = () => state.settings;
  addEventListener("resize", updateStrip);

  $<HTMLSelectElement>("s-chain").onchange = (e) => {
    const v = value(e);
    const c = v.startsWith("cal:") ? findChain(s().chains, v.slice(4), state.chains) : undefined, before = s();
    // A new chain brings its own pin count.
    if (c) setSettings(useChain(s(), c, state.chains));
    else setSettings({ ...s(), chain: v, cal: null, pins: null });
    sayChain(before);
  };
  $("s-cal-add").onclick = () => {
    const pitch = $<HTMLInputElement>("s-cal-pitch"), half = $<HTMLInputElement>("s-cal-half");
    try {
      const before = s(), c = typedChain(presetKey(state.chains, s().chain), pitch.value, half.value, state.chains, Date.now());
      // A typed pitch is this chain's, measured: it says nothing of how many pins the chain has.
      setSettings({ ...useChain(before, c, state.chains), pins: before.pins });
      pitch.value = half.value = "";
      sayChain(before);
    } catch (err) {
      if (!(err instanceof ChainLinkError)) throw err;
      toast(typedErrorText(err, presetKey(state.chains, s().chain), state.chains), 8000);
    }
  };
  $("s-cal-forget").onclick = () => {
    const c = activeChain(s(), state.chains);
    if (!c) return;
    setSettings({ ...s(), chains: forgetChain(s().chains, calKeyOf(c), state.chains), cal: null });
    toast(`${calLabel(c, state.chains)} was removed. Photos already measured with this chain don't change.`);
  };

  // Rims and Channel in Settings are for the photos taken from now on (as Chain and the pin
  // count are); a photo already taken is changed in its expanded view (r-shade, r-channel).
  render([...NAMED.map((n) => [n.key, n.label] as const), [OTHER, OTHER_LABEL] as const].map(([k, l]) => html`<option value=${k}>${l}</option>`),
    $("s-colours"));
  $<HTMLSelectElement>("s-colours").onchange = (e) => {
    const n = named(value(e));
    state.otherOpen.settings = !n;
    if (!n) {
      refresh("settings");
      return;
    }
    setSettings({ ...s(), shade: n.shade, channel: n.channel });
    toast(`New photos are read as ${coloursText(n)}.`);
  };
  $<HTMLSelectElement>("s-shade").onchange = (e) => {
    const shade = value(e) as Shade;
    setSettings({ ...s(), shade });
    toast(shade === "dark" ? "New photos are read as dark rims on light links." : "New photos are read as light rims on dark links.");
  };
  $<HTMLSelectElement>("s-channel").onchange = (e) => {
    const channel = value(e) as GrayChannel;
    setSettings({ ...s(), channel });
    toast(channel === "luma" ? "New photos are read in gray." : `New photos are read through the ${CHANNEL_TEXT[channel].toLowerCase()} channel only.`);
  };

  $<HTMLSelectElement>("s-cam").onchange = (e) => {
    const id = value(e);
    const camera = [...phoneCameras, ...(s().camera ? [s().camera!] : [])].find((d) => d.deviceId === id) ?? null;
    setSettings({ ...s(), camera });
    toast(camera ? `Scan opens ${camera.label || "that camera"}.` : "Scan opens the main lens.");
  };
  void cameras().then(listCameras);
  navigator.mediaDevices?.addEventListener?.("devicechange", () => void cameras().then(listCameras));
  $<HTMLSelectElement>("s-live").onchange = (e) => {
    const liveSize = value(e) === "full" ? "full" : "fast";
    // Asked for again: a camera whose still came back small is tried at the fast size again.
    setSettings({ ...s(), liveSize, fullStreamCameras: [] });
    toast(liveSize === "fast" ? "The live camera reads a smaller picture once the lens is set. This is faster and suits close-up shots."
      : "The live camera reads the full picture. This is slower, but the camera can read a chain farther away.");
  };
  $<HTMLSelectElement>("s-work").onchange = (e) => {
    const v = value(e);
    const liveWork = isWorkSize(v) ? v : "standard";
    setSettings({ ...s(), liveWork });
    toast(liveWork === "standard" ? "The live view reads its regions at the standard size."
      : liveWork === "auto" ? "The live view reads smaller regions if its detector is slow on this phone. The camera's info line shows the size in use."
        : `The live view reads its regions at ×${WORK_SIZES[liveWork]} the standard size. This is faster, but the camera can't read a chain as far away.`);
  };
  $<HTMLSelectElement>("s-view").onchange = (e) => {
    const v = value(e);
    setSettings({ ...s(), liveView: v === "chain" || v === "color" ? v : "grey" });
    reselect();                                      // the photo shown again, grey or in colour
  };
  render([["", "Off"] as const, ...Object.keys(HELL_COLORS).map((c) => [c, c[0]!.toUpperCase() + c.slice(1)] as const)]
    .map(([k, l]) => html`<option value=${k}>${l}</option>`), $("s-hell"));
  $<HTMLSelectElement>("s-hell").onchange = (e) => {
    const v = value(e);
    setHell(isHellColor(v) ? v : null);
  };

  $<HTMLSelectElement>("s-keep").onchange = (e) => {
    const keepPhotos = Number(value(e));
    if (!(KEEP_PHOTO_CHOICES as readonly number[]).includes(keepPhotos)) return;
    setSettings({ ...s(), keepPhotos });
    void tidy(keepPhotos, new Set(state.selected ? [state.selected] : [])).then((t) => {
      if (t.photos) toast(`Deleted the ${t.photos === 1 ? "photo" : `${t.photos} photos`} older than the newest ${keepPhotos} and kept the curves.`);
    }, () => {});
  };
  $("free-space").onclick = () => void freeSpace();
  $("clear-all").onclick = () => void clearAll();
  settingsPins = stepper($("s-pins"), () => defaultPins(s(), state.chains), (n) => setSettings({ ...s(), pins: n }));

  for (const [id, field] of [["s-focal", "savedFocal35"], ["s-override", "focalOverride35"]] as const) {
    const input = $<HTMLInputElement>(id);
    input.onchange = () => {
      const v = parseFocal(input.value);
      if (v === "invalid") {
        $("s-error").textContent = FOCAL_ERROR;
        return;
      }
      $("s-error").textContent = "";
      setSettings({ ...s(), [field]: v }, true);
    };
  }
  $<HTMLInputElement>("s-teach").onchange = (e) => {
    const input = e.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = "";
    if (file) void teach(file);
  };
  // Debug mode: whether the browser keeps this site's data (storage.ts, docs/storage.md), and asking it to.
  $("keep-data").onclick = async () => {
    const button = $<HTMLButtonElement>("keep-data");
    button.disabled = true;
    const answer = await askPersist(navigator.storage);
    const storage = await readStorage(navigator.storage, isStandalone(window));
    $("storage").textContent = storageText(storage);
    $("keep-note").textContent = persistText(answer, storage);
    button.disabled = false;
  };
  $("debug-off").onclick = () => {
    setDebug(false);
    toast("Debug mode is off. To turn it on again, open the page with ?debug or scan a debug code.");
  };
  onRefresh(["settings"], update);
  onRefresh(["photos"], updatePhotos);
}
