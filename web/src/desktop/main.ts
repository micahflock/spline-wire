// The desktop page: pair a phone by its QR code, receive its curves, show
// them, copy their points for Fusion and save their files. A photo dropped on
// the page (or picked with its button) is measured here instead (D9), by
// here.ts, which is loaded only then: it brings the measuring engine.
//
// With ?fusion in its address it is the page inside the splinelink add-in's
// palette in Fusion (fusion.ts; docs/fusion-palette.md): one narrow column, its
// own pairing, no clipboard, downloads or measuring here, and each curve that
// arrives goes into the sketch being edited (or waits for Insert).
//
// The logic lives in the modules beside this one and in src/relay/; this file
// wires them to the page and draws. Everything drawn from a curve passes
// through esc(): curves come from the paired phone, which may run another build.

import { deriveKeys } from "../relay/crypto";
import { phonePageUrl, pageRelaySetting, relayAddress, relayOverride, warnOtherRelay } from "../relay/config";
import { deviceName } from "../relay/device";
import { unpack } from "../relay/files";
import { INBOX_KEYS, Inbox } from "../relay/inbox";
import { RelayLink, type LinkStatus } from "../relay/link";
import { pointsTsv, type Curve, type Message } from "../relay/messages";
import { desktopSecret, forgetPairing, pairingUrl, storedSecret } from "../relay/pairing";
import { LocalStore, MemoryStore, readJson, type KeyValueStore } from "../relay/store";
import {
  AUTO_KEY, FusionBridge, InsertLog, PASTE_ADDIN, addinAtLeast, addinHasCorners, autoInsert, fusionMode, markText, waitForSend,
  type FusionStatus, type How, type Inserted,
} from "./fusion";
import { DOWNLOADS, downloadName, type DownloadKind } from "./names";
import { plotSvg } from "./plot";
import { curveDrawing, stripSvg } from "../phone/drawings";
import { chainMarkSvg, type ChainLook } from "../drawing/chain-art";
import {
  chainLabel, chainSpec, defaultPins, loadSettings, presetKey, saveSettings, settingsChainLabel, useChain, withPhoneChain,
} from "../phone/settings";
import { coachSteps } from "./coach";
import { ChainLinkError, fmtMm, hasLink, linkValue, parseLink } from "../pipeline/chainlink";
import { hashWithout } from "../relay/pairing";
import { dxfText } from "../pipeline/dxf";
import { pieces, shape, toggleMark, type Shaped } from "./corners";
import { qrSvg } from "./qr";
import { TEST_CARD, phoneDebugUrl, testCardCode, testCardHtml } from "./test-card";
import { debugFromQuery } from "../phone/settings";
import { Selection } from "./selection";
import { splineSamples } from "./spline";
import { curveScad, curveSvg } from "./copy-as";
import { swapped, swappedFiles } from "./swap";
import { statusLine, type PhoneSeen } from "./status";
import { UnseenTitle } from "./title";
import type { Draft, DraftHost } from "./here";
import type { ChainSpec } from "../core/types";
import { clockTime, exactTime } from "./when";
import { FOCAL_SOURCE, FOCAL_SOURCE_HERE, esc, plural, readNote, readWarning } from "./wording";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const APP = `splinelink ${import.meta.env.APP_VERSION}`;
const BUILD = import.meta.env.BUILD_ID;
// This page is the site's root (index.html); the phone page is phone/ under it.
/** Under the drawing: how to mark a corner (corners.ts). */
const CORNER_HINT = "Step or ledge rounded off? Click the point at its corner to make it sharp.";
const SITE_ROOT = new URL("./", location.href).href;
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform);
/** Fusion's own add-ins folder, where it finds the splinelink add-in when it starts (decision O5,
 * revised 2026-12-02: copied there, not pointed at with +). Installs from before Fusion dropped
 * "360" from its name keep the old folder name; newer ones may use "Autodesk Fusion". */
const ADDIN_FOLDER = {
  win: ["%APPDATA%\\Autodesk\\Autodesk Fusion 360\\API\\AddIns", "%APPDATA%\\Autodesk\\Autodesk Fusion\\API\\AddIns"],
  mac: ["~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns", "~/Library/Application Support/Autodesk/Autodesk Fusion/API/AddIns"],
} as const;
/** Which system's steps the add-in's section shows: this computer's, until switched. */
let addinMac = IS_MAC;

/** The splinelink add-in: how to install it, under Copy points. The zip is fusion/splinelink,
 * put on the site by `npm run assets`, with a splinelink/ folder inside. */
function addinHelp(): string {
  const mac = addinMac;
  const [path, other] = ADDIN_FOLDER[mac ? "mac" : "win"];
  const folder = `<span class="path"><code>${esc(path)}</code><button type="button" class="btn small" data-act="copy-path" data-path="${esc(path)}">Copy</button></span>`;
  const steps = mac ? [
    `<a href="splinelink-fusion-addin.zip" download>Download the add-in</a>. Safari unzips it into a <b>splinelink</b> folder in Downloads (with another browser, double-click the zip).`,
    `In Finder: <b>Go</b> → <b>Go to Folder…</b> (<kbd>⇧⌘G</kbd>), paste ${folder} and press <b>Return</b> to open Fusion's add-ins folder.`,
    `Drag the <b>splinelink</b> folder into that folder.`,
  ] : [
    `<a href="splinelink-fusion-addin.zip" download>Download the add-in</a>.`,
    `Press <kbd>Win</kbd>+<kbd>R</kbd>, paste ${folder} and press <b>Enter</b> to open Fusion's add-ins folder.`,
    `Double-click the downloaded zip to open it, and drag the <b>splinelink</b> folder inside it into the add-ins folder.`,
  ];
  steps.push(`Restart Fusion. The splinelink icon is on the <b>Solid</b> and <b>Sketch</b> toolbars: select it to pair directly with your phone. Or use <b>Insert</b> → <b>Paste from splinelink</b> to put in the points copied from this page.`);
  return `<details class="addin"${addinOpen ? " open" : ""}><summary>Fusion Add-in</summary>
  <ol>${steps.map((s) => `<li>${s}</li>`).join("")}</ol>
  <p>Folder not found? Your Fusion may name it <code>${esc(other)}</code>. Fusion shows its folder in <b>Preferences</b> → <b>General</b> → <b>API</b>.</p>
  <p>No logo after the restart? <b>Utilities</b> → <b>Add-Ins</b>: select <b>splinelink</b>, tick <b>Run on Startup</b>, click <b>Run</b>.</p>
  <button type="button" class="btn small plain" data-act="addin-os">Steps for ${mac ? "Windows" : "Mac"}</button>
</details>`;
}
/** Other programs than Fusion (docs/cad-targets.md, docs/cad-import.md): the add-ons' downloads and
 * the import steps in short, as /start/ has them. Closed until opened, like the Fusion add-in's. */
function otherProgramsHelp(): string {
  return `<details class="others"${othersOpen ? " open" : ""}><summary>Other programs</summary>
  <ul>
    <li><b>Onshape:</b> <a href="splinelink-onshape.fs" download>download the splinelink curve feature</a>. In a document,
      make a Feature Studio, replace its text with the file's and commit. Then in a Part Studio: <b>Custom features</b> →
      <b>splinelink curve</b>, a plane, <b>Copy points</b> here and paste into <b>Points</b>.</li>
    <li><b>FreeCAD:</b> <a href="splinelink-freecad-addon.zip" download>download the add-on</a> and put its <b>splinelink</b>
      folder in FreeCAD's <b>Mod</b> folder (in FreeCAD's Python console, <code>App.getUserAppDataDir()</code> shows where), then
      restart FreeCAD. <b>Copy points</b> here, then <b>Edit</b> → <b>Paste from splinelink</b>.</li>
    <li><b>Blender</b> 4.2 or later: <a href="splinelink-blender-extension.zip" download>download the extension</a> and drag the
      zip onto Blender's window. <b>Copy points</b> here, then <b>Add</b> → <b>Curve</b> → <b>splinelink curve</b>.</li>
    <li><b>Inkscape</b> and other drawing programs: <b>Copy as SVG</b>, then <b>Edit</b> → <b>Paste</b>. Or <b>Save as</b> SVG 1:1.</li>
    <li><b>OpenSCAD:</b> <b>Copy as OpenSCAD</b> and paste it into your file.</li>
    <li><b>SOLIDWORKS:</b> <b>Save as</b> DXF. Select a plane, <b>Insert</b> → <b>DXF/DWG</b>, import as a 2D sketch in millimeters.</li>
    <li><b>AutoCAD:</b> open the DXF, or <b>INSERT</b> it as a block. <b>NX:</b> <b>File</b> → <b>Import</b> → <b>AutoCAD DXF/DWG</b>.
      <b>Creo:</b> in a sketch, <b>Get Data</b> → <b>File System</b>, scale 1. The DXF is in mm and says so.</li>
  </ul>
  <p><a href="start/#other">More on each</a></p>
</details>`;
}
/** Whether the other programs' section is open. */
let othersOpen = false;

/** Whether the add-in's section is open: kept when the curve's side is drawn again. */
let addinOpen = false;

/** Where "a phone has paired" is remembered, so the big QR code does not come back on every visit. */
const PHONE_KEY = "phone";

/** In Fusion's palette (?fusion). */
const FUSION = fusionMode(location.search);
/** The phone's star (phone/index.html): outlined until set, then filled yellow (style.css). */
const SWAP_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 9c4-5 12-5 16 0M4 15c4 5 12 5 16 0"/><path d="M17 5l3 4-4 1M7 19l-3-4 4-1"/></svg>`;
const STAR_SVG = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.8l2.7 5.9 6.4.7-4.8 4.3 1.4 6.3L12 16.8 6.3 20l1.4-6.3L2.9 9.4l6.4-.7z" stroke-linejoin="round"/></svg>`;
/** The chain presets (chains.json), read for the chains drawn: the header's, and each curve's (lookOf). */
let presets: Promise<Record<string, ChainSpec>> | null = null;
/** What Undo and Reset change on a curve: its corner marks and whether its side is swapped here. */
interface Edit { marks: [number, number][]; swapped: boolean }
/** Per curve, the states before each change made on this page, the latest last. Not kept across visits. */
const undos = new Map<string, Edit[]>();
/** Watches the drawing's box: the drawing is drawn again to its shape (fitPlot). */
const plotBox = new ResizeObserver(() => fitPlot());
/** What the header's chain was last drawn as (renderChainMark). */
let markDrawn = "";
let chains: Record<string, ChainSpec> = {};
const UNDO = IS_MAC ? "⌘Z" : "Ctrl+Z";

// Its own prefix: a phone page open in the same browser (testing on one
// computer) keeps its own pairing apart from this one, and so does the Fusion
// mode (its palette is a pairing of its own).
const PREFIX = FUSION ? "splinelink-fusion:" : "splinelink-desktop:";
const persistent = storageWorks();
const store: KeyValueStore = persistent ? new LocalStore(PREFIX) : new MemoryStore();
const relaySetting = pageRelaySetting();
const relayUrl = relayAddress(relaySetting);
const selection = new Selection();
const unseen = new UnseenTitle("splinelink");

let secret = desktopSecret(store);
let link: RelayLink | null = null;
let inbox: Inbox;
let linkStatus: LinkStatus = { state: "off", peers: 0 };
let retryAt = 0;
/** The phone in the room now, from its hello. */
let phoneHere: PhoneSeen | null = null;
/** The coach and the Into CAD panel at the first curve (coach.ts; for UI review/FLOW.md): never in Fusion. */
const COACH = !FUSION;
/** What the phone has said this visit, for the coach: whether it said its chain, and its camera open now. */
let phoneSaidChain = false;
let phoneCamera = false;
/** The Into CAD panel is shown until dismissed, or a first Copy points or download (kept). */
const INTO_CAD_KEY = "into-cad-done";
let flashId: string | null = null;
/** Downloads of the curve on show; their blob: addresses are freed when they are made again or it changes. */
let downloadUrls: string[] = [];
/** fillDownloads calls made: only the latest one's downloads are shown. */
let downloadsGen = 0;
/** A photo being measured on this computer, not yet added to the list; one at a time. */
let draft: Draft | null = null;
/** Whether the draft, rather than a curve, is on show. */
let showingDraft = false;
/** The curve whose name is being edited in its heading, if any. */
let renaming: string | null = null;
/** The add-in, once adsk has appeared (Fusion mode). */
let bridge: FusionBridge | null = null;
let fusionStatus: FusionStatus | null = null;
/** Why the page can't insert, for the person; null when it can. */
let fusionProblem: string | null = null;
const marks = new InsertLog(store);

/** here.ts and what it imports (the core client, the editor): loaded on the first photo. */
const here = () => import("./here");
// For the end-to-end tests and a look from the console: desktop.engine() loads
// the measuring code (here.ts, and the engine worker when asked to load or measure)
// and returns its engine; desktop.timings() each measurement's time.
Object.assign(window, {
  desktop: {
    engine: async () => (await here()).engine(SITE_ROOT),
    timings: async () => (await here()).timings,
  },
});

if (FUSION) {
  document.body.classList.add("fusion");
  $("pick-label").hidden = true;
  // The add-in pushes how each insert ended (palette.sendInfoToHTML). Fusion wants a string back.
  Object.assign(window, { fusionJavaScriptHandler: { handle: (a: string, d: string) => bridge?.handle(a, d) ?? "OK" } });
}
$("storage-note").hidden = persistent;
$("relay-note").hidden = relayUrl !== null;
if (relayOverride(relaySetting)?.warn) warnOtherRelay(relayUrl!);
$("build").textContent = `${APP} · build ${BUILD}`;
$("relay-name").textContent = relayUrl ? `relay ${new URL(relayUrl).host}` : "no relay";

await connect();
selection.keepIn(ids());
renderAll();
if (FUSION) void startFusion();
else void renderChainMark();
void loadPresets().then(() => { renderList(); renderMain(); renderTestCard(); }, () => {});
renderSiteLinks();
if (hasLink(location.hash)) void readCard(location.hash);
addEventListener("hashchange", () => { if (hasLink(location.hash)) void readCard(location.hash); });

// ---- calibrated chains (work queue item 14) ----------------------------------

/** A chain card's link in this page's address (#cal=…): Measure a photo uses its chain, as the
 * phone page does. */
async function readCard(hash: string): Promise<void> {
  history.replaceState(history.state, "", location.pathname + location.search + hashWithout(hash, "cal"));
  try {
    const all = await loadPresets();
    const next = useChain(loadSettings(store), { ...parseLink(hash, all), via: "card", at: Date.now() }, all);
    saveSettings(store, next);
    void renderChainMark();
    toast(`${settingsChainLabel(next, all).replace(" · ", " set up · ")}: Measure a photo uses it.`, 8000);
  } catch (e) {
    toast(e instanceof ChainLinkError ? e.message : `Chain card: ${(e as Error).message}`, 8000);
  }
}

/** The phone's chain for new photos (its card link, or null): Measure a photo uses it too. Taken
 * when it changes, so a chain chosen here stays until the phone's changes again. */
async function phoneChainArrived(link: string | null): Promise<void> {
  const KEY = "phone-chain";
  if ((store.get(KEY) ?? "") === (link ?? "")) return;
  try {
    const all = await loadPresets();
    const card = link === null ? null : parseLink(link, all);
    // Kept as this build writes it, not as it came: it goes into the pairing code (pairUrl), and nothing a phone
    // sends may add parameters there.
    const value = card ? linkValue(card, all) : "";
    if ((store.get(KEY) ?? "") === value) return;
    const next = withPhoneChain(loadSettings(store), card, all);
    store.set(KEY, value);
    saveSettings(store, next);
    void renderChainMark();
    renderPairing();                // its code carries the phone's chain
    if (link !== null) toast(`The phone's chain, ${settingsChainLabel(next, all).replace(" · from the phone", "")}: Measure a photo uses it.`, 6000);
  } catch (e) {
    // A chain this build cannot read (a newer phone's preset): Measure a photo keeps its own.
    console.warn("the phone's chain:", (e as Error).message);
  }
}

/** The footer's links to /start/, /print/, /buy/ and /privacy/, never in the Fusion palette (a tool panel). */
function renderSiteLinks(): void {
  const show = !FUSION;
  for (const id of ["foot-start", "foot-print", "foot-buy", "foot-privacy"]) $(id).hidden = !show;
}

/** Debug mode only: a chain card on the screen, to scan without printing one (test-card.ts). */
function renderTestCard(): void {
  if (FUSION || debugFromQuery(location.search) !== true) return;
  const side = $("card-side");
  side.innerHTML = testCardHtml(TEST_CARD.pitch, TEST_CARD.halfWidth, chains, phoneDebugUrl(SITE_ROOT));
  side.hidden = false;
  const pitch = $<HTMLInputElement>("card-pitch"), hw = $<HTMLInputElement>("card-hw");
  const redraw = () => { side.querySelector("[data-card-code]")!.innerHTML = testCardCode(pitch.value, hw.value, chains); };
  pitch.addEventListener("input", redraw);
  hw.addEventListener("input", redraw);
}

// ---- the chain in the header ------------------------------------------------

function loadPresets(): Promise<Record<string, ChainSpec>> {
  presets ??= fetch(new URL("chains.json", SITE_ROOT)).then(async (r) => {
    if (!r.ok) throw new Error(`chains.json: HTTP ${r.status}`);
    return chains = (await r.json()) as Record<string, ChainSpec>;
  }).catch((e: Error) => {
    presets = null;                // the drawings go without their chains; the next call tries again
    throw e;
  });
  return presets;
}

/** The chain in the header: the newest curve's (from the phone or measured here), its style and its
 * pin count; before any, the chain Measure a photo uses. It runs from the wordmark to the link's pill,
 * wrapping back there in rows, as the phone's strip does (phone/drawings.ts stripSvg). */
async function renderChainMark(): Promise<void> {
  if (FUSION) return;
  try {
    const all = await loadPresets(), s = loadSettings(store);
    if (!Object.keys(all).length) return;
    const newest = inbox.curves[0];
    const look = newest ? lookOf(newest) : null;
    const [spec, pins] = look ? [look, newest!.chain.n_pins]
      : [chainSpec(all, s.chain, defaultPins(s, all), s.shade), defaultPins(s, all)];
    const box = $("chain-mark");
    const width = Math.floor(box.clientWidth);
    const key = `${JSON.stringify(spec)}|${pins}|${width}`;
    if (key === markDrawn || width < 40) return;
    markDrawn = key;
    box.innerHTML = stripSvg(spec, Math.max(2, Math.min(pins, 200)), width);
  } catch {
    /* the header goes without its drawing */
  }
}
if (!FUSION) new ResizeObserver(() => void renderChainMark()).observe($("chain-mark"));

/** The chain a curve was measured with, by its name (the phone sends the preset's name, chainLabel), with the
 * curve's own pitch and width; null for a chain this build does not know, or before the presets are in.
 * The curve does not say which colours its chain is printed in: drawn as the presets print them. */
function lookOf(c: Curve): ChainLook | null {
  const key = Object.keys(chains).find((k) => chainLabel(k) === c.chain.name);
  return key ? { ...chains[key]!, pitch_mm: c.chain.pitch_mm, half_width_mm: c.chain.half_width_mm } : null;
}

// ---- the relay ------------------------------------------------------------

/** Join the pairing's room (again, after unpairing). */
async function connect(): Promise<void> {
  link?.stop();
  link = null;
  phoneHere = null;
  // The list first: the page shows its curves and measures photos without a relay.
  loadInbox();
  let keys;
  try {
    keys = await deriveKeys(secret);
  } catch (e) {
    // No Web Crypto: an address that is not https or localhost (http://192.168.…), where browsers leave
    // crypto.subtle out. The rest of the page works; pairing can't.
    console.warn("pairing:", (e as Error).message);
    const note = $("relay-note");
    note.textContent = window.isSecureContext
      ? `Pairing doesn't work in this browser: ${(e as Error).message}.`
      : "Pairing needs a secure address: open this page at https://… (or http://localhost) to pair a phone. Measuring a photo here still works.";
    note.hidden = false;
    return;
  }
  // Only the current link speaks: a frame the old one was still opening when it
  // stopped must not mark the new pairing as paired.
  const next: RelayLink | null = relayUrl
    ? new RelayLink({ relayUrl, keys, role: "desktop", events: {
        status: (s) => void (link === next && onStatus(s)),
        message: (m) => void (link === next && onMessage(m)),
      } })
    : null;
  link = next;
  link?.start();
}

/** The inbox reads its list from the store, so a new one keeps every curve. */
function loadInbox(): void {
  inbox = new Inbox(store, { send: (m) => link?.send(m) ?? Promise.resolve(false) }, {
    arrived, removed: removedOnPhone, edited: editedOnPhone,
    unstored: (c) => toast(`This browser's storage for the site is full: ${title(c)} could not be kept. Delete curves you no longer need; the phone sends it again.`, 10000),
  });
}

function onStatus(s: LinkStatus): void {
  const before = linkStatus;
  linkStatus = s;
  const had = phoneHere !== null;
  if (s.state !== "open" || s.peers < 1) {
    phoneHere = null;
    phoneCamera = false;
  }
  if (had && !phoneHere) renderCoach();
  if (s.state === "waiting") retryAt = Date.now() + (s.retryInMs ?? 0);
  // Say hello whenever a phone may have appeared: its outbox sends what it holds on hearing it.
  if (s.state === "open" && (before.state !== "open" || s.peers > before.peers)) {
    void link?.send({ type: "hello", role: "desktop", device: FUSION ? "Fusion" : deviceName(navigator.userAgent), app: `${APP} (${BUILD})` });
  }
  renderStatus();
}

function onMessage(m: Message): void {
  if (m.type === "hello" && m.role === "phone") {
    phoneHere = { device: m.device, app: m.app };
    rememberPhone(m.device);
    renderStatus();
    renderCoach();
  }
  inbox.onMessage(m);
  if (m.type === "chain") {
    phoneSaidChain = true;
    void phoneChainArrived(m.link).then(renderCoach);
  }
  if (m.type === "activity") {
    phoneCamera = m.camera === "open";
    renderCoach();
  }
  // A phone that says all it holds hears all this computer holds: stars set and curves deleted here while it was away.
  if (m.type === "state" && m.full) void link?.send(inbox.fullState());
}

function arrived(curve: Curve, updated: boolean): void {
  if (!phoneHere) phoneHere = { device: "" };
  rememberPhone(phoneHere.device);
  if (updated) {
    changedOnPhone(curve);
    return;
  }
  // A photo being measured here is the person's own pick: a curve arriving does not take its place.
  const shown = !showingDraft && selection.arrived(curve.id, Date.now());
  unseen.arrived(document.hidden);
  document.title = unseen.title;
  flashId = curve.id;
  renderList();
  renderPairing();
  if (shown) renderMain();
  renderStatus();
  marks.keepOnly(ids());
  if (FUSION && bridge && autoInsert(store)) {
    void insertCurve(curve, "auto");
    return;
  }
  toast(shown ? `New curve: ${title(curve)}` : `New curve: ${title(curve)}, at the top of the list`);
}

/** A newer revision of a curve in the list: the person changed it on the phone (a pin, the side). */
function changedOnPhone(curve: Curve): void {
  undos.delete(curve.id);                 // a new revision: its side is the phone's again
  flashId = curve.id;
  renderList();
  if (current()?.id === curve.id) renderMain();
  if (FUSION) {
    const mark = marks.get(curve.id);
    if (mark?.state === "inserted") {
      // The sketch keeps what was inserted; this revision is not in it.
      marks.forget(curve.id);
      renderMark(curve.id);
      toast(`Changed on the phone: ${title(curve)}. ${mark.sketch} has the earlier curve; Insert puts this one in.`, 6000);
      return;
    }
    if (bridge && autoInsert(store) && mark?.state !== "inserting") {
      void insertCurve(curve, "auto");
      return;
    }
  }
  toast(`Changed on the phone: ${title(curve)}`);
}

/** The phone deleted these. */
function removedOnPhone(curves: Curve[]): void {
  marks.keepOnly(ids());
  selection.keepIn(ids());
  renderAll();
  // Their names went with them (the inbox forgets a deleted curve's name): the photos' names.
  toast(curves.length === 1 ? `Deleted on the phone: ${curves[0]!.photo}` : `${curves.length} curves deleted on the phone`);
}

function editedOnPhone(ids: string[]): void {
  for (const id of ids) undos.delete(id);  // its corners changed there
  renderList();
  if (!renaming) renderMain();
}

/** What a curve is called: the person's name for it, else its photo's. */
function title(c: Curve): string {
  return inbox.nameOf(c.id) || c.photo;
}

/** The name beside the star, in the drawing's corner: only a name the person gave (the photo's is in the
 * readout). Clicked, it renames, as on the phone. */
function nameChipHtml(c: Curve): string {
  const name = inbox.nameOf(c.id);
  return name ? `<span class="nm named" data-act="rename" role="button" tabindex="0" aria-label="Rename ${esc(name)}"
    title="${inbox.isLocal(c.id) ? "Click to rename" : "Click to rename, here and on the phone"}">${esc(name)}</span>` : "";
}

function renameInputHtml(c: Curve): string {
  return `<input id="rename-input" class="rename" value="${esc(inbox.nameOf(c.id))}" maxlength="100" aria-label="Name of the curve" placeholder="Name this curve">`;
}

function startRename(): void {
  const c = current();
  if (!c) return;
  renaming = c.id;
  renderMain();
  const input = document.querySelector<HTMLInputElement>("#rename-input");
  input?.focus();
  input?.select();
}

/** Enter or leaving the field keeps the name; Escape does not. An empty name leaves the curve unnamed.
 * The chip and the list's tile change in place, and when a press elsewhere
 * ended the edit, only once it is released: the corner's row reflows, and the
 * press's click must still reach what was pressed. */
function endRename(keep: boolean): void {
  const id = renaming;
  const input = document.querySelector<HTMLInputElement>("#rename-input");
  const c = inbox.curves.find((x) => x.id === id);
  renaming = null;
  if (!id || !c || !input) return;
  if (keep) inbox.setName(id, input.value);
  const tile = $("list").querySelector(`[data-id="${CSS.escape(id)}"]`);
  if (tile) {
    tile.querySelector(".tl")?.remove();
    tile.insertAdjacentHTML("beforeend", tileTopHtml(c));
    tile.setAttribute("aria-label", tileLabel(c));
  }
  if (!pressing) {
    showName(c, input);
    return;
  }
  // On release, or soon at the latest (a press the browser took over, to scroll, never ends in a pointerup).
  const show = () => {
    clearTimeout(late);
    removeEventListener("pointerup", soon);
    showName(c, input);
  };
  const soon = () => setTimeout(show);
  const late = setTimeout(show, 1500);
  addEventListener("pointerup", soon, { once: true });
}

/** Whether a mouse button or finger is down. */
let pressing = false;
addEventListener("pointerdown", () => (pressing = true), true);
addEventListener("pointerup", () => (pressing = false), true);

/** The name's chip again in place of the field. */
function showName(c: Curve, input: HTMLInputElement): void {
  if (!input.isConnected) return;                // the view was drawn again meanwhile
  input.insertAdjacentHTML("afterend", nameChipHtml(c));
  input.remove();
  document.querySelector(".view")?.setAttribute("aria-label", title(c));
  void fillDownloads(shown(c));                  // their names follow the curve's
  if (document.activeElement === document.body) {
    document.querySelector<HTMLElement>('.view [data-act="rename"], .view [data-act="star"]')?.focus();
  }
}

/** The star, as on the phone: starring opens the name field beside it; un-starring clears the name. */
function toggleStar(): void {
  const c = current();
  if (!c) return;
  const on = !inbox.isStarred(c.id);
  inbox.setStar(c.id, on);
  if (!on) inbox.setName(c.id, "");
  renderList();
  if (on) startRename();
  else renderMain();
}

// ---- Fusion (?fusion) -----------------------------------------------------

/** Wait for adsk, then keep the add-in's status (the sketch being edited) fresh. */
async function startFusion(): Promise<void> {
  const send = await waitForSend(window as { adsk?: { fusionSendData?: unknown } }, 5000);
  if (!send) {
    fusionProblem = "This page belongs in Fusion's splinelink palette. Open it there: the splinelink logo on the Solid or Sketch toolbar.";
    renderFusion();
    return;
  }
  bridge = new FusionBridge(send, onInserted);
  await refreshStatus();
  renderMain();
  setInterval(() => void (!document.hidden && refreshStatus()), 2000);
}

async function refreshStatus(): Promise<void> {
  if (!bridge) return;
  try {
    const s = await bridge.status();
    const changed = s.sketch !== fusionStatus?.sketch || s.addin !== fusionStatus?.addin || fusionProblem !== null;
    fusionStatus = s;
    fusionProblem = null;
    if (changed) renderFusion();
  } catch (e) {
    fusionStatus = null;
    fusionProblem = (e as Error).message;
    renderFusion();
  }
}

async function insertCurve(c: Curve, how: How): Promise<void> {
  if (!bridge) {
    toast(fusionProblem ?? "Fusion isn't answering.");
    return;
  }
  marks.set(c.id, { state: "inserting" });
  renderMark(c.id);
  try {
    // A new sketch is named after the photo with its extension cut off (palette.py
    // sketch_name): a person's name gets a final dot, so all of it is kept.
    const named = inbox.nameOf(c.id);
    const s = shapedOf(c);
    if (s.corners.length && fusionStatus && !addinHasCorners(fusionStatus.addin)) {
      toast("This add-in ignores sharp corners and puts in one smooth spline. Download the current add-in from splinelink.com.", 7000);
    }
    const shaped = { ...c, points_mm: s.points, corners: s.corners };
    if (await bridge.insert(named ? { ...shaped, photo: `${named}.` } : shaped, how) === "no-sketch") {
      marks.set(c.id, { state: "waiting" });
      toast(`New curve: ${title(c)}. Open a sketch and press Insert to put it there.`, 5000);
    }
  } catch (e) {
    const error = (e as Error).message;
    marks.set(c.id, { state: "failed", error, cancelled: false });
    toast(`Not inserted: ${error}`, 6000);
  }
  renderMark(c.id);
}

function onInserted(r: Inserted): void {
  marks.set(r.id, r.ok ? { state: "inserted", sketch: r.sketch, at: new Date().toISOString() }
    : { state: "failed", error: r.error, cancelled: r.cancelled });
  renderMark(r.id);
  if (r.ok) toast(`${plural(r.points, "point")} into ${r.sketch}. ${UNDO} undoes it.`, 5000);
  else if (!r.cancelled) toast(`Not inserted: ${r.error}`, 6000);
  void refreshStatus();
}

function renderMark(id: string): void {
  renderList();
  if (current()?.id === id) renderMain();
}

function renderFusion(): void {
  if (!FUSION) return;
  $("fusion-note").hidden = !fusionProblem;
  $("fusion-note").textContent = fusionProblem ?? "";
  $("fusion-bar").hidden = !bridge;
  const sketch = fusionStatus?.sketch ?? null;
  $("fusion-sketch").textContent = sketch ? `Editing ${sketch}` : "No sketch open: new curves wait here";
  $<HTMLInputElement>("auto-insert").checked = autoInsert(store);
  const button = document.querySelector<HTMLButtonElement>('[data-act="insert"]');
  if (button) {
    button.disabled = !bridge;
    button.querySelector("span")!.textContent = insertLabel();
  }
  for (const el of document.querySelectorAll<HTMLElement>(".paste, .paste-hint")) el.hidden = !canPaste();
  const hint = $("insert-hint");
  if (hint && !markText(marks.get(current()?.id ?? ""))) hint.textContent = insertHint();
  $("addin-name").textContent = fusionStatus ? `add-in ${fusionStatus.addin}` : "";
}

function insertLabel(): string {
  return fusionStatus?.sketch ? `Insert into ${fusionStatus.sketch}` : "Insert into a new sketch…";
}

function insertHint(): string {
  return fusionStatus?.sketch ? `One undo step (${UNDO}).` : "Fusion asks for a plane or face (XY if you pick none).";
}

function fusionOutHtml(c: Curve): string {
  const said = markText(marks.get(c.id));
  return `<div class="out">
      <button type="button" class="copy" data-act="insert"${bridge ? "" : " disabled"}><span>${esc(insertLabel())}</span></button>
      <div class="then" id="insert-hint">${esc(said || insertHint())}</div>
      <button type="button" class="btn paste" data-act="paste"${canPaste() ? "" : " hidden"}>Paste points</button>
      <div class="then paste-hint"${canPaste() ? "" : " hidden"}>The points on the clipboard, from Copy points.</div>
    </div>`;
}

/** Whether the add-in takes the palette's Paste points (PASTE_ADDIN on). */
function canPaste(): boolean {
  return !!bridge && !!fusionStatus && addinAtLeast(fusionStatus.addin, PASTE_ADDIN);
}

/** Paste points, in the palette: the add-in's Paste from splinelink on the clipboard. */
async function pastePoints(): Promise<void> {
  try {
    await bridge!.paste();
  } catch (e) {
    toast(`Not pasted: ${(e as Error).message}`, 6000);
  }
}

function rememberPhone(device: string): void {
  const had = lastPhone();
  store.set(PHONE_KEY, JSON.stringify({ device: device || had?.device || "", at: new Date().toISOString() }));
  if (!had) renderAll();
}

/** The phone that last said hello or sent a curve on this pairing; null before any has. */
function lastPhone(): { device: string; at: string } | null {
  return readJson<{ device: string; at: string } | null>(store, PHONE_KEY, null);
}

function paired(): boolean {
  return lastPhone() !== null;
}

function ids(): string[] {
  return inbox.curves.map((c) => c.id);
}

/** The curve on show, as shown (its side swapped here, if it was); null when there is none, or the draft is on show. */
function current(): Curve | null {
  if (showingDraft) return null;
  const c = inbox.curves.find((x) => x.id === selection.id);
  return c ? shown(c) : null;
}

/** A curve as the page shows and gives it out: on the other side of the chain when the person swapped it here (swap.ts). */
function shown(c: Curve): Curve {
  return inbox.isSwapped(c.id) ? swapped(c) ?? c : c;
}

// ---- Undo, Reset (the sharp corners and the side, per curve) ----------------


function editOf(id: string): Edit {
  return { marks: inbox.cornersOf(id), swapped: inbox.isSwapped(id) };
}

function applyEdit(id: string, e: Edit): void {
  inbox.setCorners(id, e.marks);
  inbox.setSwapped(id, e.swapped);
}

/** Before a change to a curve: its state, for Undo. */
function remember(id: string): void {
  const list = undos.get(id) ?? [];
  list.push(editOf(id));
  if (list.length > 100) list.shift();
  undos.set(id, list);
}

function undo(): void {
  const c = current();
  const was = c && undos.get(c.id)?.pop();
  if (!c || !was) return;
  applyEdit(c.id, was);
  renderList();
  renderMain();
  toast("Undone.");
}

/** Reset: the curve as it arrived, smooth and on its measured side. Undo brings the changes back. */
function reset(): void {
  const c = current();
  if (!c || !canReset(c.id)) return;
  remember(c.id);
  applyEdit(c.id, { marks: [], swapped: false });
  renderList();
  renderMain();
  toast("Reset: no sharp corners, the side as measured.");
}

function canReset(id: string): boolean {
  return inbox.cornersOf(id).length > 0 || inbox.isSwapped(id);
}

/** Swap side: the object on the other side of the chain. */
function swapSide(): void {
  const c = current();
  if (!c) return;
  const raw = inbox.curves.find((x) => x.id === c.id)!;
  if (!swapped(raw)) {
    toast("This curve's other side can't be worked out here: swap it on the phone.");
    return;
  }
  remember(c.id);
  inbox.setSwapped(c.id, !inbox.isSwapped(c.id));
  const mark = FUSION ? marks.get(c.id) : undefined;
  if (mark?.state === "inserted") {
    // The sketch keeps what was inserted, the other side.
    marks.forget(c.id);
    toast(`${mark.sketch} has the other side; Insert puts this one in.`, 6000);
  }
  renderList();
  renderMain();
}

// ---- drawing --------------------------------------------------------------

function renderAll(): void {
  renderStatus();
  renderList();
  renderPairing();
  renderMain();
}

function renderStatus(): void {
  if (!link) {
    $("lamp").className = "lamp bad";
    $("link-text").textContent = "No relay";
    $("link-wait").textContent = "";
    $("retry").hidden = true;
    return;
  }
  const line = statusLine(linkStatus, phoneHere, retryAt - Date.now());
  $("lamp").className = `lamp ${line.lamp}`;
  if ($("link-text").textContent !== line.text) $("link-text").textContent = line.text;
  $("link-wait").textContent = line.countdown ?? "";
  $("link-state").title = phoneHere?.app ? `The phone runs ${phoneHere.app}` : "";
  $("retry").hidden = !line.retry;
}

function renderList(): void {
  const list = $("list");
  const focused = (document.activeElement as HTMLElement | null)?.dataset?.id;
  const draftItem = draft ? `<li><button type="button" class="tile draft" data-draft aria-current="${showingDraft}"
      title="${esc(`${draft.name} · ${draft.state}`)}" aria-label="${esc(`${draft.name}, not added: ${draft.state}`)}">
      <span class="wait" aria-hidden="true">…</span><span class="badge unadded">not added</span></button></li>` : "";
  list.innerHTML = draftItem + inbox.curves.map((raw) => {
    const c = shown(raw);
    return `<li><button type="button" class="tile${c.id === flashId ? " flash" : ""}" data-id="${esc(c.id)}"
      aria-current="${!showingDraft && c.id === selection.id}" aria-label="${esc(tileLabel(c))}"
      title="${esc(`${c.photo} · ${exactTime(Date.parse(c.measured_at))}`)}">
      ${curveDrawing({ pins: c.pins_mm, spline: c.points_mm }, 1, { pad: 8, look: lookOf(c) })}${tileTopHtml(c)}${c.warnings.length ? `<span class="dot chk"></span>` : ""}${FUSION ? markTag(c.id) : ""}
    </button></li>`;
  }).join("");
  if (flashId) {
    const id = flashId;
    flashId = null;
    setTimeout(() => list.querySelector(`[data-id="${CSS.escape(id)}"]`)?.classList.remove("flash"), 1800);
  }
  $("count").textContent = inbox.curves.length ? String(inbox.curves.length) : "";
  $("none").hidden = inbox.curves.length > 0 || !!draft;
  if (focused) list.querySelector<HTMLElement>(`[data-id="${CSS.escape(focused)}"]`)?.focus();
  void renderChainMark();               // the newest curve's chain
}

/** A tile's star and name, over its top left, when set (the phone's history tiles). */
function tileTopHtml(c: Curve): string {
  const star = inbox.isStarred(c.id), name = inbox.nameOf(c.id);
  if (!star && !name) return "";
  return `<span class="tl">${star ? STAR_SVG : ""}${name ? `<span>${esc(name)}</span>` : ""}</span>`;
}

/** What a tile says to a screen reader: the tile shows only the drawing. */
function tileLabel(c: Curve): string {
  const w = c.warnings.length;
  return `${title(c)}${inbox.isStarred(c.id) ? ", starred" : ""}, ${clockTime(Date.parse(c.measured_at), Date.now())}, ${w ? plural(w, "warning") : "OK"}`;
}

/** In Fusion: where the curve went, in a word or two. */
function markTag(id: string): string {
  const m = marks.get(id);
  if (!m) return "";
  const [cls, text] = m.state === "inserted" ? ["tag-in", m.sketch]
    : m.state === "inserting" ? ["tag-in", "inserting…"]
    : ["tag-wait", m.state === "waiting" ? "waiting" : "not inserted"];
  return `<span class="badge ${cls}" title="${esc(markText(m))}">${esc(text)}</span>`;
}

/** The pairing code's address: with the paired phone's chain (its card's link, kept as "phone-chain"),
 * so a phone that has lost its chains (a private tab, a wiped Safari) gets it back by pairing again. */
function pairUrl(): string {
  return pairingUrl(phonePageUrl(SITE_ROOT, location.search, relaySetting), secret, store.get("phone-chain") || null);
}

function renderPairing(): void {
  const side = $("pair-side");
  const url = pairUrl();
  const phone = lastPhone();
  if (!paired() && inbox.curves.length === 0 && !showingDraft) {
    side.innerHTML = "";            // the welcome in the middle shows the code
    return;
  }
  // Open until a phone has paired, then folded away; a person's own open or close is kept while that holds.
  const was = side.querySelector("details");
  const open = was && side.dataset.paired === String(paired()) ? was.open : !paired();
  side.dataset.paired = String(paired());
  side.innerHTML = `<details class="pair"${open ? " open" : ""}>
    <summary>${paired() ? "Pair another phone" : "Pair a phone"}</summary>
    <div class="body">
      ${phone?.device ? `<p>Paired with ${esc(phone.device)}.</p>` : ""}
      ${qrSvg(url, "QR code: the phone page, paired with this computer")}
      <p>Scan with the phone's Camera app. Any number of phones can pair.</p>
      <div class="url" data-pair-link>${esc(url)}</div>
      <div class="row">${FUSION ? "" : `<button type="button" class="btn small" data-act="copy-link">Copy link</button>`}
        ${paired() ? `<button type="button" class="btn small plain" data-act="unpair">Unpair…</button>` : ""}</div>
    </div>
  </details>`;
}

function renderMain(): void {
  const main = $("main");
  for (const u of downloadUrls) URL.revokeObjectURL(u);
  downloadUrls = [];
  downloadsGen++;
  if (showingDraft && draft) {
    main.classList.remove("empty");
    main.replaceChildren(draft.root);
    draft.shown();
    return;
  }
  const c = current();
  main.classList.toggle("empty", !c);
  if (!c) {
    main.innerHTML = paired() ? (COACH ? coachHtml() : waitingHtml()) : welcomeHtml();
    return;
  }
  main.innerHTML = curveHtml(c);
  plotBox.disconnect();
  const box = main.querySelector<HTMLElement>(".plot");
  if (box) {
    fitPlot();
    plotBox.observe(box);
  }
  if (!FUSION) void fillDownloads(c);
}

function welcomeHtml(): string {
  const link = pairUrl();
  if (FUSION) {
    return `<section class="welcome" aria-labelledby="welcome-title">
    ${qrSvg(link, "QR code: the phone page, paired with Fusion")}
    <div><h2 id="welcome-title">Pair your phone</h2>
      <ol><li>Scan this code with the phone's Camera app and open the page.</li>
        <li>Open a sketch here, and photograph the chain on the phone.</li>
        <li>The curve goes into the sketch as one undo step.</li></ol>
      <p class="then">Done once per phone. The phone stays paired with the splinelink website too, if it is: each curve goes to both.</p>
      <div class="url" data-pair-link>${esc(link)}</div>
    </div>
  </section>`;
  }
  return `<section class="welcome" aria-labelledby="welcome-title">
    ${qrSvg(link, "QR code: the phone page, paired with this computer")}
    <div><h2 id="welcome-title">Pair your phone</h2>
      <ol><li>Scan this code with the phone's Camera app and open the page.</li>
        <li>Photograph the chain with the phone. It measures the curve and sends it here.</li>
        <li><b>Copy points</b>, then in Fusion: <b>Insert</b> → <b>Paste from splinelink</b>.</li></ol>
      <p class="then">Done once per phone. The phone and this computer need not be on the same network.</p>
      <div class="url" data-pair-link>${esc(link)}</div>
      <button type="button" class="btn small" data-act="copy-link">Copy link</button>
    </div>
  </section>`;
}

/** The coach, drawn again when the phone says something it ticks from (only while it is on show). */
function renderCoach(): void {
  if (COACH && !current() && !showingDraft && paired()) renderMain();
}

function coachHtml(): string {
  const stored = store.get("phone-chain") || null;
  let chain: { pitch_mm: number } | null | undefined = phoneSaidChain ? null : undefined;
  if (stored && Object.keys(chains).length) {
    try {
      chain = { pitch_mm: parseLink(stored, chains).pitch_mm };
    } catch {
      chain = undefined;                    // a chain this build cannot read
    }
  }
  const steps = coachSteps({
    phone: { device: phoneHere?.device || lastPhone()?.device || "", here: phoneHere !== null },
    chain,
    presetPitch: chains[presetKey(chains, loadSettings(store).chain)]?.pitch_mm ?? 13,
    camera: phoneCamera,
  });
  return `<section class="welcome coach" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Your first curve</h2>
      <ol class="steps">${steps.map((st) => `<li class="${st.state}" data-step="${st.key}"${st.state === "now" ? ` aria-current="step"` : ""}>
        <span class="mk" aria-hidden="true">${st.state === "done" ? "✓" : ""}</span><span class="lg">${esc(st.label)}</span><span class="tx">${esc(st.text)}</span></li>`).join("")}</ol>
      <p class="then">Curves measured while this page is closed arrive when it is next open.</p></div>
  </section>`;
}

/** At the first curve, above Copy points: how it gets into CAD, the add-in first (FLOW.md). */
function intoCadHtml(): string {
  return `<div class="into-cad" role="region" aria-labelledby="into-cad-title">
    <div class="head"><b id="into-cad-title">Into CAD</b><button type="button" class="btn small plain" data-act="into-cad-done">Done</button></div>
    <p>For Fusion, install the splinelink add-in once. Then <b>Copy points</b> here and <b>Insert</b> → <b>Paste from splinelink</b> there,
      or pair its palette with the phone and each curve goes straight into the open sketch.</p>
    <a class="btn small" href="splinelink-fusion-addin.zip" download>Download the add-in</a>
    ${addinHelp()}
    ${otherProgramsHelp()}
  </div>`;
}

/** `redraw`: at once (Done, Copy points); a download leaves the panel until the next drawing, which
 * would revoke its file's address while the browser is still saving it. */
function intoCadDone(redraw = true): void {
  if (!COACH || store.get(INTO_CAD_KEY)) return;
  store.set(INTO_CAD_KEY, "1");
  if (redraw) renderMain();
}

function waitingHtml(): string {
  if (FUSION) {
    return `<section class="welcome waiting" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Waiting for a curve</h2>
      <p>Open a sketch, then measure the chain on the paired phone: the curve goes into the sketch.</p>
      <p class="then">With no sketch open, curves wait here for Insert. Curves measured while Fusion is closed arrive when the palette is next open.</p></div>
  </section>`;
  }
  return `<section class="welcome waiting" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Waiting for a curve</h2>
      <p>Measure the chain on the paired phone. Each curve appears here and stays until you delete it.</p>
      <p class="then">Curves measured while this page is closed arrive when it is next open.</p></div>
  </section>`;
}

/** The curve with the corners marked on it made sharp (corners.ts). */
function shapedOf(c: Curve): Shaped {
  return shape(c.points_mm, c.pins_mm, c.chain.half_width_mm, inbox.cornersOf(c.id));
}

/** The curve's drawing in mm and its size; with `aspect` (the box's width over its height), the grid fills the box. */
function plotOf(c: Curve, aspect?: number): { svg: string; size: string } {
  const s = shapedOf(c);
  const splines = pieces(s).map((p) => splineSamples(p));
  const spline = splines.flat();
  const xs = [...spline, ...c.pins_mm].map((p) => p[0]);
  const ys = [...spline, ...c.pins_mm].map((p) => p[1]);
  const size = `${Math.round(Math.max(...xs) - Math.min(...xs))} × ${Math.round(Math.max(...ys) - Math.min(...ys))} mm`;
  const sharp = s.corners.length ? `, ${plural(s.corners.length, "sharp corner")}` : "";
  const svg = plotSvg(s.points, c.pins_mm, spline, `The measured curve, ${plural(s.points.length, "point")}${sharp}, ${size}, on a millimetre grid`, {
    pieces: splines, targets: c.points_mm, replaced: s.replaced,
    corners: s.corners.map((i, j) => ({ at: s.points[i]!, source: s.zones[j]!.source })),
  }, lookOf(c), aspect);
  return { svg, size };
}

/** The drawing on show drawn again to its box's shape, so the grid leaves no blank either side (on show and on resize). */
function fitPlot(): void {
  const box = document.querySelector<HTMLElement>("#main .plot");
  const c = current();
  if (!box || !c || box.clientWidth < 10 || box.clientHeight < 10) return;
  const aspect = box.clientWidth / box.clientHeight;
  if (box.dataset.aspect === aspect.toFixed(3) && box.dataset.drawn === c.id) return;
  box.dataset.aspect = aspect.toFixed(3);
  box.dataset.drawn = c.id;
  box.querySelector(":scope > svg")?.remove();
  box.insertAdjacentHTML("afterbegin", plotOf(c, aspect).svg);
}

function curveHtml(c: Curve): string {
  const t = Date.parse(c.measured_at);
  const mine = inbox.isLocal(c.id);
  const d = c.diagnostics;
  const s = shapedOf(c);
  const look = lookOf(c);
  const { svg: plot, size } = plotOf(c);
  const found = c.chain.n_pins - d.missing_pins;
  const check = c.warnings.length > 0;
  const starred = inbox.isStarred(c.id);
  const swappedHere = inbox.isSwapped(c.id);
  const canSwap = swapped(inbox.curves.find((x) => x.id === c.id) ?? c) !== null;
  const focalFrom = d.focal_source === "exif" ? "" : (mine ? FOCAL_SOURCE_HERE : FOCAL_SOURCE)[d.focal_source] ?? d.focal_source;
  // One list, each thing once: the measurement, then the chain, then where the curve came from.
  const rows: [string, string, string, boolean][] = [
    ["Pins", `${found}<small>/${c.chain.n_pins}</small>`, d.missing_pins ? `${d.missing_pins} missing` : "all found", d.missing_pins > 0],
    ...(s.corners.length ? [["Sharp corners", String(s.corners.length), "", false] as [string, string, string, boolean]] : []),
    ["Tilt", `${d.tilt_deg.toFixed(1)}<small>°</small>`, "camera to table", false],
    ["Link error", `${d.link_residual_rms_mm.toFixed(3)}<small> mm</small>`, `rms · max ${d.link_residual_max_mm.toFixed(3)} mm`,
      // Python warns above 5% of the pitch (pipeline.py).
      d.link_residual_max_mm > 0.05 * c.chain.pitch_mm],
    ["Focal length", `${+d.focal_35mm.toFixed(1)}<small> mm</small>`, `35 mm equiv.${focalFrom ? ` · ${focalFrom}` : ""}`, d.focal_source === "estimated"],
    ["Chain", esc(c.chain.name), "", false],
    ["Link length", `${c.chain.pitch_mm}<small> mm</small>`, calibrated(c, "pitch_mm").replace(/^, /, ""), false],
    ["Pin to edge", `${c.chain.half_width_mm}<small> mm</small>`, calibrated(c, "half_width_mm").replace(/^, /, ""), false],
    ["Photo", esc(c.photo), "", false],
    ["Measured", esc(exactTime(t)), mine ? "on this computer" : "", false],
    ...(debugFromQuery(location.search) === true ? [["Id", esc(c.id), "", false] as [string, string, string, boolean]] : []),
  ];
  const notes = [...c.warnings.map((w) => readWarning(w, mine)), ...c.notes.map(readNote)]
    .map((r) => `<div class="note ${r.level}"><b>${esc(r.title)}</b>${esc(r.text)}</div>`).join("");
  return `<section class="view" aria-label="${esc(title(c))}">
    <div class="plot${check ? " chk" : ""}">${plot}
      <div class="fl tl">
        <button type="button" class="star" data-act="star" aria-pressed="${starred}" aria-label="Favourite"
          title="${starred ? "Unstar (clears the name)" : "Star and name it"}${mine ? "" : ", here and on the phone"}">${STAR_SVG}</button>
        ${renaming === c.id ? renameInputHtml(c) : nameChipHtml(c)}
      </div>
      <div class="fl tr"><time class="time" datetime="${esc(c.measured_at)}" title="${esc(exactTime(t))}">${esc(clockTime(t, Date.now()))}</time>${check
        ? `<span class="tag chk" title="${plural(c.warnings.length, "warning")}">CHECK</span>` : `<span class="tag ok">OK</span>`}</div>
      <div class="fl bl">
        <button type="button" class="swap" data-act="swap" aria-pressed="${swappedHere}"${canSwap ? "" : " disabled"}
          title="${canSwap ? (swappedHere ? "Swapped here; the phone keeps its side. Click to swap back." : "Put the curve on the other side of the chain. Here only: the phone keeps its side.")
            : "This curve's other side can't be worked out here: swap it on the phone"}">${SWAP_SVG}Swap side</button>
      </div>
    </div>
    <div class="tools">
      <button type="button" class="btn" data-act="undo"${undos.get(c.id)?.length ? "" : " disabled"} title="Undo the last sharp corner, swap or reset${FUSION ? "" : ` (${UNDO})`}">Undo</button>
      <button type="button" class="btn" data-act="reset"${canReset(c.id) ? "" : " disabled"} title="No sharp corners, the side as measured">Reset</button>
      <span class="spacer"></span>
      <button type="button" class="btn plain del" data-act="delete">Delete…</button>
    </div>
    <div class="legend" aria-hidden="true">
      <span>${look ? `<span class="chain-art">${chainMarkSvg(look, 1)}</span>` : `<svg viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="none" stroke="var(--plot-ink)" stroke-opacity=".6"/></svg>`}Pin of the chain</span>
      <span><svg viewBox="0 0 14 14"><circle cx="7" cy="7" r="3.5" fill="var(--curve)"/></svg>Point on the object's edge</span>
      <span><svg viewBox="0 0 14 14"><line x1="1" y1="7" x2="13" y2="7" stroke="var(--curve)" stroke-width="2.5"/></svg>Spline through the points</span>
      <span><svg viewBox="0 0 14 14"><rect x="3.5" y="3.5" width="7" height="7" transform="rotate(45 7 7)" fill="var(--ink)"/></svg>Sharp corner</span>
    </div>
    <p class="corner-hint">${CORNER_HINT}</p>
  </section>
  <aside class="read" aria-label="Measurement">
    <div class="sec"><span>Curve · mm</span><span class="mono">${esc(size)}</span></div>
    <div class="scroll">
      <table class="spec"><tbody>${rows.map(([k, v, sub, warn]) =>
        `<tr${warn ? ` class="warn"` : ""}><th scope="row">${k}</th><td>${v}${sub ? `<small>${esc(sub)}</small>` : ""}</td></tr>`).join("")}</tbody></table>
      ${notes ? `<div class="notes">${notes}</div>` : ""}
    </div>
    ${FUSION ? fusionOutHtml(c) : `<div class="out">
      ${COACH && !store.get(INTO_CAD_KEY) ? intoCadHtml() : ""}
      <button type="button" class="copy" data-act="copy"><span>Copy points</span><kbd>${IS_MAC ? "⌘ C" : "Ctrl C"}</kbd></button>
      <div class="then">then in Fusion: <b>Insert</b> → <b>Paste from splinelink</b></div>
      <div class="copy-as"><span>Copy as</span>
        <button type="button" class="btn small" data-act="copy-svg" title="The curve as an SVG path, 1:1 in mm: paste into Inkscape or another drawing program">SVG</button>
        <button type="button" class="btn small" data-act="copy-scad" title="The points and the curve as OpenSCAD lists, with a module that draws the curve">OpenSCAD</button></div>
      ${COACH && !store.get(INTO_CAD_KEY) ? "" : addinHelp() + otherProgramsHelp()}
      <div class="exp" id="exp"><span class="lg">Save as …</span></div>
    </div>`}
  </aside>`;
}

/** The downloads, made here from the curve's points (as swap.ts makes a swapped curve's), never the phone's
 * files: a file from the network opened in a tab of this site (an SVG with a script) would run as the site. Only
 * the phone's JSON, its whole measurement document, comes from the phone, and every file is served as bytes to
 * save (application/octet-stream), not to show. With sharp corners, the files of points are made with the
 * corners; the SVG and the Fusion CSV have one smooth spline, so they go. A curve swapped here has no JSON:
 * it is the phone's measurement of the other side. */
async function fillDownloads(c: Curve): Promise<void> {
  const gen = ++downloadsGen;
  const swappedHere = inbox.isSwapped(c.id);
  const texts: Partial<Record<DownloadKind, string>> = swappedFiles(c);
  if (!swappedHere && c.files?.json) {
    const { json } = await unpack({ json: c.files.json });
    if (json !== undefined) texts.json = json;
  }
  const s = shapedOf(c);
  texts.tsv = pointsTsv(s.points, s.corners);
  if (s.corners.length) {
    texts.dxf = dxfText(s.points, s.corners);
    texts.csv = pointsTsv(s.points, s.corners).replaceAll("\t", ",").replaceAll("\n", "\r\n");
    delete texts.svg;
    delete texts.fusion_csv;
  }
  // Another curve is on show by now, or a newer call (a rename) is making these again.
  if (gen !== downloadsGen || selection.id !== c.id || !$("exp")) return;
  for (const u of downloadUrls) URL.revokeObjectURL(u);
  downloadUrls = [];
  const links = DOWNLOADS.filter((d) => texts[d.kind] !== undefined).map((d) => {
    const url = URL.createObjectURL(new Blob([texts[d.kind]!], { type: "application/octet-stream" }));
    downloadUrls.push(url);
    const name = downloadName(d.kind, c.photo, inbox.nameOf(c.id));
    return `<a class="btn" href="${url}" download="${esc(name)}" data-kind="${d.kind}" title="${esc(name)}">${d.label}</a>`;
  });
  const notes = [
    swappedHere ? "Swapped here, so no JSON: it is the phone's measurement of the other side." : "",
    s.corners.length ? "Sharp corners, so no SVG or Fusion CSV: they hold one smooth spline." : "",
    !swappedHere && !c.files?.json && !inbox.isLocal(c.id) ? "The phone sent this curve without its JSON file (too long for one message): the other files are made here from the points." : "",
  ].filter(Boolean).map((n) => `<span>${n}</span>`).join("");
  $("exp").innerHTML = `<span class="lg">Save as</span><div class="keys">${links.join("")}</div>${notes}`;
}

// ---- actions --------------------------------------------------------------

function pick(id: string, focus = false): void {
  const changed = selection.id !== id || showingDraft;
  showingDraft = false;
  selection.pick(id, Date.now());          // a click on the curve on show holds it too
  if (!changed) return;
  renderList();
  renderMain();
  if (focus) $("list").querySelector<HTMLElement>(`[data-id="${CSS.escape(id)}"]`)?.focus();
}

/** The text a copy now puts on the clipboard, for the copy event when the Clipboard API is refused. */
let copying: string | null = null;

async function copyPoints(): Promise<void> {
  const c = current();
  if (!c) return;
  const s = shapedOf(c);
  const ok = await putOnClipboard(pointsTsv(s.points, s.corners));
  const sharp = s.corners.length ? ` and ${plural(s.corners.length, "sharp corner")}` : "";
  toast(ok ? `Copied ${plural(s.points.length, "point")}${sharp}. In Fusion: Insert → Paste from splinelink.`
    : "Couldn't copy. Use Save as TSV instead.");
  if (ok) intoCadDone();
}

/** Copy as SVG or OpenSCAD (copy-as.ts): the curve the page draws, for programs that paste those. */
async function copyAs(kind: "svg" | "scad"): Promise<void> {
  const c = current();
  if (!c) return;
  const s = shapedOf(c);
  const name = inbox.nameOf(c.id);
  const ok = kind === "svg" ? await putOnClipboard(curveSvg(s.points, s.corners, name), true)
    : await putOnClipboard(curveScad(s.points, s.corners, name));
  toast(!ok ? "Couldn't copy. Use Save as instead."
    : kind === "scad" ? "Copied the curve as OpenSCAD: its points, and the curve as a list. Paste it into your .scad file."
    : svgTypeOnClipboard() ? "Copied the curve as SVG, 1:1 in mm. In Inkscape: Edit → Paste."
    : "Copied the SVG as text: drawing programs may not paste it from this browser. Save as SVG 1:1 instead, or copy from Chrome or Edge.");
  if (ok) intoCadDone();
}

/** Whether this browser can put image/svg+xml on the clipboard (Chromium can: e2e/desktop.spec.ts). */
function svgTypeOnClipboard(): boolean {
  const item = typeof ClipboardItem === "undefined" ? undefined
    : (ClipboardItem as unknown as { supports?: (type: string) => boolean });
  return !!item?.supports?.("image/svg+xml");
}

/** `text` onto the clipboard; with `svg`, also as image/svg+xml where the browser offers it: Inkscape
 * pastes that type as a path, and pastes nothing from text alone (Inkscape 1.2 on Linux, 2026-12-11). */
async function putOnClipboard(text: string, svg = false): Promise<boolean> {
  try {
    if (svg && svgTypeOnClipboard()) {
      await navigator.clipboard.write([new ClipboardItem({
        "text/plain": new Blob([text], { type: "text/plain" }),
        "image/svg+xml": new Blob([text], { type: "image/svg+xml" }),
      })]);
    } else {
      await navigator.clipboard.writeText(text);
    }
    return true;
  } catch {
    // No Clipboard API (a page served over plain http on the network): the old way, through the copy event below.
    copying = text;
    try {
      return document.execCommand("copy");
    } finally {
      copying = null;
    }
  }
}

function clipboardOf(c: Curve): string {
  const s = shapedOf(c);
  return pointsTsv(s.points, s.corners);
}

/** A click on a point of the drawing: a sharp corner there, or a smooth curve again. */
function toggleCorner(i: number): void {
  const c = current();
  if (!c || !Number.isInteger(i)) return;
  const marks = inbox.cornersOf(c.id);
  const before = shapedOf(c).corners.length;
  const next = toggleMark(c.points_mm, shapedOf(c), marks, i);
  if (JSON.stringify(next) !== JSON.stringify(marks)) remember(c.id);
  inbox.setCorners(c.id, next);
  renderMain();
  const after = shapedOf(c).corners.length;
  if (after !== before) toast(after > before ? "Sharp corner. Click it again to make the curve smooth there." : "Smooth again there.");
}

/** The add-in's section: the other system's steps. */
function switchAddinOs(button: HTMLElement): void {
  addinMac = !addinMac;
  addinOpen = true;
  button.closest(".addin")!.outerHTML = addinHelp();
}

async function copyPath(path: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(path);
    toast(addinMac ? "Folder copied. Paste it in Go to Folder." : "Folder copied. Paste it in Win+R's box.");
  } catch {
    toast("Couldn't copy the folder. Select it and copy it by hand.");
  }
}

async function copyLink(): Promise<void> {
  const text = pairUrl();
  try {
    await navigator.clipboard.writeText(text);
    toast("Link copied. Open it on the phone.");
  } catch {
    toast("Couldn't copy the link. Select it and copy it by hand.");
  }
}

// ---- measuring here (D9) ---------------------------------------------------

/** Measure a photo on this computer. One at a time: a new photo replaces one not yet added. */
async function measureHere(files: File[]): Promise<void> {
  const file = files[0];
  if (!file) return;
  let mod: typeof import("./here");
  try {
    mod = await here();
  } catch (e) {
    toast(`Couldn't load the measuring code: ${(e as Error).message}`);
    return;
  }
  if (files.length > 1) toast(`One photo at a time: measuring ${file.name}.`);
  else if (draft) toast(`${draft.name} was not added; measuring ${file.name} instead.`);
  draft?.close();
  draft = mod.openDraft(file, draftHost);
  showingDraft = true;
  renderList();
  renderPairing();
  renderMain();
}

const draftHost: DraftHost = {
  siteRoot: SITE_ROOT,
  store,
  toast: (m) => toast(m),
  add(curve) {
    draft = null;
    showingDraft = false;
    inbox.addLocal(curve);
    selection.pick(curve.id, Date.now());
    flashId = curve.id;
    renderList();
    renderPairing();
    renderMain();
    toast(`Added ${curve.photo}.`);
  },
  discard() {
    draft = null;
    showingDraft = false;
    selection.keepIn(ids());
    renderList();
    renderPairing();
    renderMain();
  },
  changed() {
    renderList();
  },
  chainChanged: () => void renderChainMark(),
};

function showDraft(): void {
  if (!draft || showingDraft) return;
  showingDraft = true;
  renderList();
  renderMain();
}

async function remove(): Promise<void> {
  const c = current();
  if (!c) return;
  const sure = await confirmBox(`Delete ${title(c)}?`, inbox.isLocal(c.id)
    ? "Its points and files go from this computer. Save the files first if you need them."
    : "Its points and files go from this computer, and the photo goes from the phone too (when the phone's page next opens). Save the files first if you need them.",
    "Delete");
  if (!sure) return;
  const at = ids().indexOf(c.id);
  const was = title(c);                        // before remove: it takes the person's name for the curve with it
  inbox.remove(c.id);
  marks.keepOnly(ids());
  selection.keepIn(ids(), at);
  renderList();
  renderPairing();
  renderMain();
  const next = selection.id && $("list").querySelector<HTMLElement>(`[data-id="${CSS.escape(selection.id)}"]`);
  (next || $("main")).focus();
  toast(`Deleted ${was}`);
}

async function unpair(): Promise<void> {
  const sure = await confirmBox("Unpair every phone?",
    "This computer gets a new pairing code. Phones paired with the old one can't send curves here until they scan the new code. The curves already here stay.",
    "Unpair");
  if (!sure) return;
  forgetPairing(store);
  store.remove(PHONE_KEY);
  store.remove("phone-chain");               // the old phone's chain stays out of the new code
  secret = desktopSecret(store);
  await connect();
  renderAll();
  toast("Unpaired. Scan the new code with the phone to pair it again.");
}

function confirmBox(title: string, body: string, yes: string): Promise<boolean> {
  const d = $<HTMLDialogElement>("confirm");
  // One question at a time (showModal throws on an open dialog): a second, asked meanwhile, is declined.
  if (d.open) return Promise.resolve(false);
  $("confirm-title").textContent = title;
  $("confirm-body").textContent = body;
  $("confirm-yes").textContent = yes;
  d.returnValue = "";
  d.showModal();
  return new Promise((resolve) => d.addEventListener("close", () => resolve(d.returnValue === "yes"), { once: true }));
}

/** ", calibrated" after a curve's pitch or half width when it is not its preset's (a calibrated chain, item 14). */
function calibrated(c: Curve, field: "pitch_mm" | "half_width_mm"): string {
  const key = Object.keys(chains).find((k) => chainLabel(k) === c.chain.name);
  return key && fmtMm(chains[key]![field]) !== fmtMm(c.chain[field]) ? ", calibrated" : "";
}

function toast(message: string, ms = 3200): void {
  const t = $("toast");
  t.textContent = message;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}
let toastTimer: ReturnType<typeof setTimeout> | undefined;

function storageWorks(): boolean {
  try {
    const k = "splinelink-desktop:probe";
    localStorage.setItem(k, "1");
    localStorage.removeItem(k);
    return true;
  } catch {
    return false;
  }
}

// ---- events ---------------------------------------------------------------

document.addEventListener("click", (ev) => {
  if ((ev.target as Element).closest("#exp a[data-kind]")) intoCadDone(false);
  const t = (ev.target as Element).closest<HTMLElement>("[data-id], [data-act], [data-draft]");
  if (!t) return;
  if (t.dataset.id) return pick(t.dataset.id);
  if (t.hasAttribute("data-draft")) return showDraft();
  const act = t.dataset.act;
  if (act === "copy") void copyPoints();
  else if (act === "copy-svg") void copyAs("svg");
  else if (act === "copy-scad") void copyAs("scad");
  else if (act === "into-cad-done") intoCadDone();
  else if (act === "copy-link") void copyLink();
  else if (act === "delete") void remove();
  else if (act === "star") toggleStar();
  else if (act === "rename") startRename();
  else if (act === "unpair") void unpair();
  else if (act === "insert" && current()) void insertCurve(current()!, "ask");
  else if (act === "paste" && canPaste()) void pastePoints();
  else if (act === "corner") toggleCorner(Number(t.dataset.i));
  else if (act === "swap") swapSide();
  else if (act === "undo") undo();
  else if (act === "reset") reset();
  else if (act === "copy-path") void copyPath(t.dataset.path ?? "");
  else if (act === "addin-os") switchAddinOs(t);
});
// The add-in's and other programs' sections remember being open, so drawing the curve's side again does not close them.
document.addEventListener("toggle", (ev) => {
  const el = ev.target as Element;
  if (el.classList?.contains("others")) othersOpen = (el as HTMLDetailsElement).open;
  else if (el.classList?.contains("addin")) addinOpen = (el as HTMLDetailsElement).open;
}, true);
// The name's chip renames from the keyboard too (a span, so a click on it is not a button's).
document.addEventListener("keydown", (ev) => {
  const t = ev.target as HTMLElement;
  if (t.dataset?.act === "rename" && (ev.key === "Enter" || ev.key === " ")) {
    ev.preventDefault();
    startRename();
  }
});

$<HTMLInputElement>("pick").addEventListener("change", (ev) => {
  const input = ev.target as HTMLInputElement;
  const files = [...(input.files ?? [])];
  input.value = "";                         // the same photo can be picked again
  void measureHere(files);
});

// A photo dragged anywhere onto the page is measured here. Only drags that
// carry files count, and the browser must not open the photo in the tab.
let dragDepth = 0;
const carriesFiles = (ev: DragEvent) => !!ev.dataTransfer && [...ev.dataTransfer.types].includes("Files");
document.addEventListener("dragenter", (ev) => {
  if (!carriesFiles(ev) || FUSION) return;
  ev.preventDefault();
  dragDepth++;
  $("drop-hint").hidden = false;
});
document.addEventListener("dragover", (ev) => {
  if (!carriesFiles(ev)) return;
  ev.preventDefault();
  ev.dataTransfer!.dropEffect = FUSION ? "none" : "copy";
});
document.addEventListener("dragleave", (ev) => {
  if (!carriesFiles(ev) || FUSION) return;
  if (--dragDepth <= 0) {
    dragDepth = 0;
    $("drop-hint").hidden = true;
  }
});
document.addEventListener("drop", (ev) => {
  if (!carriesFiles(ev)) return;
  ev.preventDefault();
  dragDepth = 0;
  $("drop-hint").hidden = true;
  if (FUSION) toast("Measure photos on the phone, or on the splinelink website on a computer.");
  else void measureHere([...ev.dataTransfer!.files]);
});
window.addEventListener("resize", () => draft?.refit());

$("retry").addEventListener("click", () => link?.retryNow());
$<HTMLInputElement>("auto-insert").addEventListener("change", (ev) => {
  store.set(AUTO_KEY, (ev.target as HTMLInputElement).checked ? "on" : "off");
  renderFusion();
});

// The name being edited: Enter keeps it, Escape does not, leaving the field keeps it.
document.addEventListener("keydown", (ev) => {
  if ((ev.target as HTMLElement).id !== "rename-input") return;
  if (ev.key === "Enter" || ev.key === "Escape") {
    ev.preventDefault();
    endRename(ev.key === "Enter");
  }
});
document.addEventListener("focusout", (ev) => {
  if ((ev.target as HTMLElement).id === "rename-input" && renaming) endRename(true);
});

// Arrow keys move through the tiles, a row up or down, a tile left or right; Delete deletes.
$("list").addEventListener("keydown", (ev) => {
  const at = ids().indexOf((ev.target as HTMLElement).dataset.id ?? "");
  if (at < 0) return;
  const tiles = [...$("list").querySelectorAll<HTMLElement>(".tile")];
  const top = tiles[0]?.offsetTop ?? 0;
  const across = Math.max(1, tiles.filter((x) => x.offsetTop === top).length);
  const to = { ArrowRight: at + 1, ArrowLeft: at - 1, ArrowDown: at + across, ArrowUp: at - across, Home: 0, End: ids().length - 1 }[ev.key];
  if (to !== undefined) {
    ev.preventDefault();
    const id = ids()[Math.max(0, Math.min(ids().length - 1, to))];
    if (id) pick(id, true);
  } else if (ev.key === "Delete") {
    ev.preventDefault();
    pick(ids()[at]!);                     // the focused curve, which Tab may have reached without showing it
    void remove();
  }
});

// Ctrl+C (⌘C) with nothing selected in the page copies the curve's points, as in today's app.
function nothingSelected(): boolean {
  const el = document.activeElement;
  const typing = el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || (el as HTMLElement | null)?.isContentEditable;
  return !typing && !String(getSelection() ?? "") && !$<HTMLDialogElement>("confirm").open;
}
document.addEventListener("keydown", (ev) => {
  if (!FUSION && (ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && ev.key.toLowerCase() === "c" && nothingSelected() && current()) {
    ev.preventDefault();
    void copyPoints();
  }
  // Ctrl+Z (⌘Z): Undo on the curve on show. Not in Fusion, where it undoes in the sketch.
  if (!FUSION && (ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && ev.key.toLowerCase() === "z" && nothingSelected() && current()
    && undos.get(current()!.id)?.length) {
    ev.preventDefault();
    undo();
  }
});
document.addEventListener("copy", (ev) => {
  // Edit > Copy with nothing selected, and copyPoints' fallback.
  const text = copying ?? (nothingSelected() ? (current() && clipboardOf(current()!)) : null);
  if (!text || !ev.clipboardData) return;
  ev.clipboardData.setData("text/plain", text);
  ev.preventDefault();
});

// Back on the network or back to the tab: try the relay now, not at the end of a 30 s wait.
window.addEventListener("online", () => link?.retryNow());
document.addEventListener("visibilitychange", () => {
  if (document.hidden) return;
  link?.retryNow();
  unseen.seen();
  document.title = unseen.title;
});

// The retry countdown.
setInterval(() => {
  if (linkStatus.state === "waiting") renderStatus();
}, 1000);

// Another tab of this page unpaired, received or deleted: follow it, so the
// two never disagree and neither writes back a list the other has changed.
window.addEventListener("storage", (ev) => {
  if (!ev.key?.startsWith(PREFIX)) return;
  const key = ev.key.slice(PREFIX.length);
  if (key === "pairing") {
    // Only a new secret: between the other tab's forget and its new one there is none,
    // and making one here would start a second pairing.
    const now = storedSecret(store);
    if (!now || now === secret) return;
    secret = now;
    void connect().then(renderAll);
    return;
  }
  // Another tab's settings that this one only draws: drawn again from the store.
  if (key === "phone-chain") return renderPairing();
  if (key === INTO_CAD_KEY) return renderMain();
  if (key === AUTO_KEY) return renderFusion();
  // Any of the inbox's keys (its stars, names, corners, swaps and deletions too, not only its list):
  // otherwise this tab's next save writes its old copy over the other tab's change.
  if (!INBOX_KEYS.includes(key) && key !== PHONE_KEY) return;
  const shown = selection.id;
  loadInbox();
  selection.keepIn(ids());
  renderList();
  renderPairing();
  if (selection.id !== shown || !current()) renderMain();
});

