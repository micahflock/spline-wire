// The page's middle (#main): the curve on show, drawn in mm with its star, name, time, tag and Swap side in the
// drawing's corners (as the phone's expanded view), Undo, Reset and Delete under it, and its readout and exports
// beside it (in Fusion, Insert): Copy points, the hints and exports of the CAD programs picked on the Setup page
// (cad.ts shownExports, D37), and More exports, with every one; else the photo being measured here (here.ts's
// draft), the coach, the welcome with the pairing code, or waiting for a curve.

import { pointsTsv, type Curve } from "../relay/messages";
import { unpack } from "../relay/files";
import { dxfText } from "../pipeline/dxf";
import { chainMarkSvg } from "../drawing/chain-art";
import { loadSettings, presetKey } from "../phone/settings";
import { $ } from "../ui/dom";
import { html, nothing, ref, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { readPick, shownExports, type ExportKey } from "./cad";
import { coachSteps } from "./coach";
import { pieces } from "./corners";
import { copyAs, copyPoints } from "./clipboard";
import { remove, reset, swapSide, toggleCorner, undo } from "./curve-edits";
import { fusionOut } from "./fusion-ui";
import { intoCad, programHint } from "./help";
import { DOWNLOADS, downloadName, type DownloadKind } from "./names";
import { plotSvg } from "./plot";
import { qrSvg } from "./qr";
import { splineSamples } from "./spline";
import { swappedFiles } from "./swap";
import {
  CAD_KEY, COACH, DEBUG, FUSION, IS_MAC, UNDO, calibrated, current, edits, intoCadDone, intoCadOpen, lastPhone, lookOf,
  otherSide, page, pairUrl, paired, phoneChain, refresh, shapedOf, store, title,
} from "./state";
import { STAR_SVG, SWAP_SVG } from "./svg";
import { clockTime, exactTime } from "./when";
import { FOCAL_SOURCE, FOCAL_SOURCE_HERE, plural, readNote, readWarning } from "./wording";

/** Under the drawing: how to mark a corner (corners.ts). */
const CORNER_HINT = "Step or ledge rounded off? Click the point at its corner to make it sharp.";

/** The draft last put on show: told when it is shown again (its sizes may have changed). */
let draftOnShow: HTMLElement | null = null;

export function renderMain(): void {
  const main = $("main");
  const draft = page.showingDraft ? page.draft : null;
  const c = draft ? null : current();
  main.classList.toggle("empty", !draft && !c);
  render(draft ? draft.root : c ? curveView(c) : paired() ? (COACH ? coachView() : waitingView()) : FUSION ? welcomeView() : emptyView(), main);
  if ((draft?.root ?? null) !== draftOnShow) {
    draftOnShow = draft?.root ?? null;
    draft?.shown();
  }
  if (c && fitPlot()) render(curveView(c), main);
  if (c && !FUSION) wantDownloads(c);
  else dropDownloads();
}

// ---- the drawing --------------------------------------------------------------------

/** The drawing's box, width over height (3 decimals), last measured: the grid fills it. */
let aspect: number | undefined;
/** The drawing is made again to its box's shape when the box changes (a resized window). */
const plotBox = new ResizeObserver(() => renderMain());
const observePlot = (el?: Element) => {
  plotBox.disconnect();
  if (el) plotBox.observe(el);
};

/** Whether the drawing's box has a new shape since it was drawn. */
function fitPlot(): boolean {
  const box = document.querySelector<HTMLElement>("#main .plot");
  if (!box || box.clientWidth < 10 || box.clientHeight < 10) return false;
  const a = Number((box.clientWidth / box.clientHeight).toFixed(3));
  if (a === aspect) return false;
  aspect = a;
  return true;
}

let plotMemo: { c: Curve; marks: string; aspect?: number; chains: object; svg: string; size: string } | null = null;

/** The curve's drawing in mm and its size; with `aspect` (the box's width over its height), the grid fills the box.
 * Made again only when the curve, its corners, the box's shape or the chains change. */
function plotOf(c: Curve): { svg: string; size: string } {
  const marks = JSON.stringify(page.inbox.cornersOf(c.id));
  const m = plotMemo;
  if (m?.c === c && m.marks === marks && m.aspect === aspect && m.chains === page.chains) return m;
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
  plotMemo = { c, marks, aspect, chains: page.chains, svg, size };
  return plotMemo;
}

/** A click on the drawing: on one of its points (plot.ts draws them with data-act="corner"), a sharp corner there. */
function onPlotClick(ev: Event): void {
  const hit = (ev.target as Element).closest<SVGElement>('[data-act="corner"]');
  if (hit) toggleCorner(Number(hit.dataset.i));
}

// ---- the curve ------------------------------------------------------------------------

type Row = [label: string, value: TemplateResult | string, sub: string, warn: boolean];

function curveView(c: Curve): TemplateResult {
  const t = Date.parse(c.measured_at);
  const { inbox } = page;
  const mine = inbox.isLocal(c.id);
  const d = c.diagnostics;
  const s = shapedOf(c);
  const look = lookOf(c);
  const { svg: plot, size } = plotOf(c);
  const found = c.chain.n_pins - d.missing_pins;
  const check = c.warnings.length > 0;
  const starred = inbox.isStarred(c.id);
  const name = inbox.nameOf(c.id);
  const swappedHere = inbox.isSwapped(c.id);
  const canSwap = otherSide(inbox.curves.find((x) => x.id === c.id) ?? c) !== null;
  const focalFrom = d.focal_source === "exif" ? "" : (mine ? FOCAL_SOURCE_HERE : FOCAL_SOURCE)[d.focal_source] ?? d.focal_source;
  // One list, each thing once: the measurement, then the chain, then where the curve came from.
  const rows: Row[] = [
    ["Pins", html`${found}<small>/${c.chain.n_pins}</small>`, d.missing_pins ? `${d.missing_pins} missing` : "all found", d.missing_pins > 0],
    ...(s.corners.length ? [["Sharp corners", String(s.corners.length), "", false] as Row] : []),
    ["Tilt", html`${d.tilt_deg.toFixed(1)}<small>°</small>`, "camera to table", false],
    ["Link error", html`${d.link_residual_rms_mm.toFixed(3)}<small> mm</small>`, `rms · max ${d.link_residual_max_mm.toFixed(3)} mm`,
      // Python warns above 5% of the pitch (pipeline.py).
      d.link_residual_max_mm > 0.05 * c.chain.pitch_mm],
    ["Focal length", html`${+d.focal_35mm.toFixed(1)}<small> mm</small>`, `35 mm equiv.${focalFrom ? ` · ${focalFrom}` : ""}`, d.focal_source === "estimated"],
    ["Chain", c.chain.name, "", false],
    ["Link length", html`${c.chain.pitch_mm}<small> mm</small>`, calibrated(c, "pitch_mm").replace(/^, /, ""), false],
    ["Pin to edge", html`${c.chain.half_width_mm}<small> mm</small>`, calibrated(c, "half_width_mm").replace(/^, /, ""), false],
    ["Photo", c.photo, "", false],
    ["Measured", exactTime(t), mine ? "on this computer" : "", false],
    ...(DEBUG ? [["Id", c.id, "", false] as Row] : []),
  ];
  const notes = [...c.warnings.map((w) => readWarning(w, mine)), ...c.notes.map(readNote)];
  return html`<section class="view" aria-label=${title(c)}>
    <div class=${check ? "plot chk" : "plot"} ${ref(observePlot)} @click=${onPlotClick}>${unsafeSVG(plot)}
      <div class="fl tl">
        <button type="button" class="star" data-act="star" aria-pressed=${String(starred)} aria-label="Favourite"
          title=${`${starred ? "Unstar (clears the name)" : "Star and name it"}${mine ? "" : ", here and on the phone"}`}
          @click=${toggleStar}>${unsafeSVG(STAR_SVG)}</button>
        ${page.renaming === c.id ? html`<input id="rename-input" class="rename" value=${name} maxlength="100" aria-label="Name of the curve"
            placeholder="Name this curve" @keydown=${onRenameKey} @blur=${(ev: Event) => endRename(true, ev.target as HTMLInputElement)}>`
          : name ? html`<span class="nm named" data-act="rename" role="button" tabindex="0" aria-label=${`Rename ${name}`}
            title=${mine ? "Click to rename" : "Click to rename, here and on the phone"} @click=${startRename} @keydown=${onChipKey}>${name}</span>`
          : nothing}
      </div>
      <div class="fl tr"><time class="time" datetime=${c.measured_at} title=${exactTime(t)}>${clockTime(t, Date.now())}</time>${check
        ? html`<span class="tag chk" title=${plural(c.warnings.length, "warning")}>CHECK</span>` : html`<span class="tag ok">OK</span>`}</div>
      <div class="fl bl">
        <button type="button" class="swap" data-act="swap" aria-pressed=${String(swappedHere)} ?disabled=${!canSwap}
          title=${canSwap ? (swappedHere ? "Swapped here; the phone keeps its side. Click to swap back." : "Put the curve on the other side of the chain. Here only: the phone keeps its side.")
            : "This curve's other side can't be worked out here: swap it on the phone"} @click=${swapSide}>${unsafeSVG(SWAP_SVG)}Swap side</button>
      </div>
    </div>
    <div class="tools">
      <button type="button" class="btn" data-act="undo" ?disabled=${!edits.canUndo(c.id)}
        title=${`Undo the last sharp corner, swap or reset${FUSION ? "" : ` (${UNDO})`}`} @click=${undo}>Undo</button>
      <button type="button" class="btn" data-act="reset" ?disabled=${!edits.canReset(c.id)} title="No sharp corners, the side as measured" @click=${reset}>Reset</button>
      <span class="spacer"></span>
      <button type="button" class="btn plain del" data-act="delete" @click=${() => void remove()}>Delete…</button>
    </div>
    <div class="legend" aria-hidden="true">
      <span>${look ? html`<span class="chain-art">${unsafeSVG(chainMarkSvg(look, 1))}</span>`
        : html`<svg viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="none" stroke="var(--plot-ink)" stroke-opacity=".6"/></svg>`}Pin of the chain</span>
      <span><svg viewBox="0 0 14 14"><circle cx="7" cy="7" r="3.5" fill="var(--curve)"/></svg>Point on the object's edge</span>
      <span><svg viewBox="0 0 14 14"><line x1="1" y1="7" x2="13" y2="7" stroke="var(--curve)" stroke-width="2.5"/></svg>Spline through the points</span>
      <span><svg viewBox="0 0 14 14"><rect x="3.5" y="3.5" width="7" height="7" transform="rotate(45 7 7)" fill="var(--ink)"/></svg>Sharp corner</span>
    </div>
    <p class="corner-hint">${CORNER_HINT}</p>
  </section>
  <aside class="read" aria-label="Measurement">
    <div class="sec"><span>Curve · mm</span><span class="mono">${size}</span></div>
    <div class="scroll">
      <table class="spec"><tbody>${rows.map(([k, v, sub, warn]) =>
        html`<tr class=${warn ? "warn" : nothing}><th scope="row">${k}</th><td>${v}${sub ? html`<small>${sub}</small>` : nothing}</td></tr>`)}</tbody></table>
      ${notes.length ? html`<div class="notes">${notes.map((r) => html`<div class="note ${r.level}"><b>${r.title}</b>${r.text}</div>`)}</div>` : nothing}
    </div>
    ${FUSION ? fusionOut(c) : exportsView(c)}
  </aside>`;
}

// ---- the exports ----------------------------------------------------------------------------

/** Each Copy as: its key's words beside the curve, its words in More exports' Copy as row, its title and what it copies. */
const COPY_AS = {
  "copy-svg": { label: "Copy as SVG", short: "SVG", kind: "svg",
    title: "The curve as an SVG path, 1:1 in mm: paste into Inkscape or another drawing program" },
  "copy-scad": { label: "Copy as OpenSCAD", short: "OpenSCAD", kind: "scad",
    title: "The points and the curve as OpenSCAD lists, with a module that draws the curve" },
} as const;

const copyAsKey = (key: keyof typeof COPY_AS, short = false) => {
  const k = COPY_AS[key];
  return html`<button type="button" class="btn small" data-act=${key} title=${k.title} @click=${() => void copyAs(k.kind)}>${short ? k.short : k.label}</button>`;
};

/** Whether More exports is open: kept across redraws and curves, closed at first. */
let moreOpen = false;

/** Beside the curve, top to bottom: Into CAD at the first curve, Copy points, each picked program's hint, the other
 * exports the pick uses (the DXF and SVG always), and More exports with every one (D37). */
function exportsView(c: Curve): TemplateResult {
  const pick = readPick(store.get(CAD_KEY));
  const links = madeFor(c)?.links ?? [];
  // A download not made yet (or not made at all: sharp corners drop the SVG) has no key.
  const key = (e: ExportKey) => {
    if (e === "copy-svg" || e === "copy-scad") return copyAsKey(e);
    const l = links.find((x) => x.kind === e);
    return l ? downloadLink(l) : nothing;
  };
  const shown = shownExports(pick).filter((e) => e !== "copy-points").map(key).filter((k) => k !== nothing);
  return html`<div class="out">
    ${intoCadOpen() ? intoCad() : nothing}
    <button type="button" class="copy" data-act="copy" @click=${() => void copyPoints()}><span>Copy points</span><kbd>${IS_MAC ? "⌘ C" : "Ctrl C"}</kbd></button>
    ${pick.length ? html`<ul class="hints">${pick.map((k) => html`<li data-hint=${k}>${programHint(k)}</li>`)}</ul>` : nothing}
    ${shown.length ? html`<div class="keys main-exp">${shown}</div>` : nothing}
    <details class="more-exp" .open=${moreOpen} @toggle=${(ev: Event) => (moreOpen = (ev.target as HTMLDetailsElement).open)}>
      <summary>More exports</summary>
      <div class="copy-as"><span>Copy as</span>${copyAsKey("copy-svg", true)}${copyAsKey("copy-scad", true)}</div>
      ${downloadsView(c)}
    </details>
  </div>`;
}

// ---- the name and the star -------------------------------------------------------------

/** Whether a mouse button or finger is down. */
let pressing = false;
addEventListener("pointerdown", () => (pressing = true), true);
addEventListener("pointerup", () => (pressing = false), true);
/** A rename ended by a press elsewhere, waiting for its release. */
let ending = false;

function startRename(): void {
  const c = current();
  if (!c) return;
  page.renaming = c.id;
  renderMain();
  const input = document.querySelector<HTMLInputElement>("#rename-input");
  input?.focus();
  input?.select();
}

/** The name's chip renames from the keyboard too (a span, so a click on it is not a button's). */
function onChipKey(ev: KeyboardEvent): void {
  if (ev.key !== "Enter" && ev.key !== " ") return;
  ev.preventDefault();
  startRename();
}

/** The name being edited: Enter keeps it, Escape does not (leaving the field keeps it). */
function onRenameKey(ev: KeyboardEvent): void {
  if (ev.key !== "Enter" && ev.key !== "Escape") return;
  ev.preventDefault();
  endRename(ev.key === "Enter", ev.target as HTMLInputElement);
}

/** An empty name leaves the curve unnamed. When a press elsewhere ended the edit, the chip takes the field's place
 * only once it is released: the corner's row reflows, and the press's click must still reach what was pressed. */
function endRename(keep: boolean, input: HTMLInputElement): void {
  const id = page.renaming;
  if (!id || ending) return;
  if (keep) page.inbox.setName(id, input.value);
  const done = () => {
    ending = false;
    if (page.renaming !== id) return;
    page.renaming = null;
    refresh();
    // The field had the focus: the chip (or the star, for no name) takes it.
    if (document.activeElement === document.body) {
      document.querySelector<HTMLElement>('.view [data-act="rename"], .view [data-act="star"]')?.focus();
    }
  };
  if (!pressing) {
    done();
    return;
  }
  // Nothing is drawn again before then: the list's tile and the downloads change with the chip (the downloads'
  // keys would reflow the side too).
  ending = true;
  // On release, or soon at the latest (a press the browser took over, to scroll, never ends in a pointerup).
  const show = () => {
    clearTimeout(late);
    removeEventListener("pointerup", soon);
    done();
  };
  const soon = () => setTimeout(show);
  const late = setTimeout(show, 1500);
  addEventListener("pointerup", soon, { once: true });
}

/** The star, as on the phone: starring opens the name field beside it; un-starring clears the name. */
function toggleStar(): void {
  const c = current();
  if (!c) return;
  const on = !page.inbox.isStarred(c.id);
  page.inbox.setStar(c.id, on);
  if (!on) page.inbox.setName(c.id, "");
  refresh();
  if (on) startRename();
}

// ---- the downloads ------------------------------------------------------------------------

interface Made { c: Curve; key: string; links: { kind: DownloadKind; label: string; url: string; name: string }[]; notes: string[] }

/** The downloads of the curve on show; their blob: addresses are freed when they are made again or it goes. */
let downloads: Made | null = null;
/** The downloads being made (they wait for the phone's JSON to unpack): a later request replaces it. */
let making: { c: Curve; key: string } | null = null;

/** What the files depend on, besides the curve: its side, its corners and its name. */
const downloadsKey = (c: Curve) =>
  JSON.stringify([page.inbox.isSwapped(c.id), page.inbox.cornersOf(c.id), page.inbox.nameOf(c.id)]);

/** The curve's downloads as they are now, or null while they are being made. */
const madeFor = (c: Curve): Made | null => (downloads?.c === c && downloads.key === downloadsKey(c) ? downloads : null);

const downloadLink = (l: Made["links"][number]) =>
  html`<a class="btn" href=${l.url} download=${l.name} data-kind=${l.kind} title=${l.name} @click=${intoCadDone}>${l.label}</a>`;

/** Every download, in More exports. */
function downloadsView(c: Curve): TemplateResult {
  const d = madeFor(c);
  return html`<div class="exp" id="exp">${d ? html`<span class="lg">Save as</span><div class="keys">${d.links.map(downloadLink)}</div>${
      d.notes.map((n) => html`<span>${n}</span>`)}` : html`<span class="lg">Save as …</span>`}</div>`;
}

function wantDownloads(c: Curve): void {
  const key = downloadsKey(c);
  if ((downloads?.c === c && downloads.key === key) || (making?.c === c && making.key === key)) return;
  const job = making = { c, key };
  makeDownloads(c).then((made) => {
    if (making !== job) return;           // another curve is on show by now, or a newer change (a rename) makes them again
    making = null;
    dropDownloads();
    downloads = { c, key, ...made };
    renderMain();
  }, (e: Error) => {
    if (making === job) making = null;
    console.warn("downloads:", e.message);
  });
}

function dropDownloads(): void {
  making = null;
  for (const l of downloads?.links ?? []) URL.revokeObjectURL(l.url);
  downloads = null;
}

/** The downloads, made here from the curve's points (as swap.ts makes a swapped curve's), never the phone's
 * files: a file from the network opened in a tab of this site (an SVG with a script) would run as the site. Only
 * the phone's JSON, its whole measurement document, comes from the phone, and every file is served as bytes to
 * save (application/octet-stream), not to show. With sharp corners, the files of points are made with the
 * corners; the SVG and the Fusion CSV have one smooth spline, so they go. A curve swapped here has no JSON:
 * it is the phone's measurement of the other side. */
async function makeDownloads(c: Curve): Promise<Pick<Made, "links" | "notes">> {
  const { inbox } = page;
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
  const links = DOWNLOADS.filter((d) => texts[d.kind] !== undefined).map((d) => ({
    kind: d.kind, label: d.label, name: downloadName(d.kind, c.photo, inbox.nameOf(c.id)),
    url: URL.createObjectURL(new Blob([texts[d.kind]!], { type: "application/octet-stream" })),
  }));
  const notes = [
    swappedHere ? "Swapped here, so no JSON: it is the phone's measurement of the other side." : "",
    s.corners.length ? "Sharp corners, so no SVG or Fusion CSV: they hold one smooth spline." : "",
    !swappedHere && !c.files?.json && !inbox.isLocal(c.id) ? "The phone sent this curve without its JSON file (too long for one message): the other files are made here from the points." : "",
  ].filter(Boolean);
  return { links, notes };
}

// ---- before a curve -----------------------------------------------------------------------

/** In Fusion's palette, before a phone has paired: its pairing code. (On the website the Setup page has it, D37.) */
function welcomeView(): TemplateResult {
  const link = pairUrl();
  return html`<section class="welcome" aria-labelledby="welcome-title">
    ${unsafeSVG(qrSvg(link, "QR code: the phone page, paired with Fusion"))}
    <div><h2 id="welcome-title">Pair your phone</h2>
      <ol><li>Scan this code with the phone's Camera app and open the page.</li>
        <li>Open a sketch here, and photograph the chain on the phone.</li>
        <li>The curve goes into the sketch as one undo step.</li></ol>
      <p class="then">Done once per phone. The phone stays paired with the splinelink website too, if it is: each curve goes to both.</p>
      <div class="url" data-pair-link>${link}</div>
    </div>
  </section>`;
}

/** On the website with no phone and no curve, once the Setup page is closed: the pairing code is beside the list. */
function emptyView(): TemplateResult {
  return html`<section class="welcome waiting" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">No curves yet</h2>
      <p>Pair a phone with the code beside the list, then measure the chain with it. Or drop a photo here to measure it on this computer.</p>
      <p class="then">Settings, at the bottom of the page, has the rest of the setup.</p></div>
  </section>`;
}

/** Between pairing and the first curve: the steps, ticked from what the phone says (coach.ts). */
function coachView(): TemplateResult {
  const { chains } = page;
  const steps = coachSteps({
    phone: { device: page.phoneHere?.device || lastPhone()?.device || "", here: page.phoneHere !== null },
    chain: phoneChain(),
    presetPitch: chains[presetKey(chains, loadSettings(store).chain)]?.pitch_mm ?? 13,
    camera: page.phoneCamera,
  });
  return html`<section class="welcome coach" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Your first curve</h2>
      <ol class="steps">${steps.map((st) => html`<li class=${st.state} data-step=${st.key} aria-current=${st.state === "now" ? "step" : nothing}>
        <span class="mk" aria-hidden="true">${st.state === "done" ? "✓" : ""}</span><span class="lg">${st.label}</span><span class="tx">${st.text}</span></li>`)}</ol>
      <p class="then">Curves measured while this page is closed arrive when it is next open.</p></div>
  </section>`;
}

function waitingView(): TemplateResult {
  return FUSION ? html`<section class="welcome waiting" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Waiting for a curve</h2>
      <p>Open a sketch, then measure the chain on the paired phone: the curve goes into the sketch.</p>
      <p class="then">With no sketch open, curves wait here for Insert. Curves measured while Fusion is closed arrive when the palette is next open.</p></div>
  </section>` : html`<section class="welcome waiting" aria-labelledby="welcome-title">
    <div><h2 id="welcome-title">Waiting for a curve</h2>
      <p>Measure the chain on the paired phone. Each curve appears here and stays until you delete it.</p>
      <p class="then">Curves measured while this page is closed arrive when it is next open.</p></div>
  </section>`;
}
