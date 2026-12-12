// /print/: the model files (public/models/files.json, written by npm run assets from models/) and the
// calibration calculator (calibrate.ts), which ends in a chain card's link and QR code, Print a card,
// and on a phone Use this chain, which opens the phone page with the link as a card's code would.

import type { ChainSpec } from "../pipeline/types";
import { qrSvg } from "../desktop/qr";
import { esc } from "../desktop/wording";
import { calibrate, cardLink, type CalipersText, type Design, type Field } from "./calibrate";
import { FILAMENTS, coloursFor, coloursText } from "../phone/colours";

/** The preset the guide prints (data/chain-snap.yaml). */
const BASE = "snap";
const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const FIELDS: Field[] = ["rims", "outside", "inside", "widths"];
const input = (f: Field) => $<HTMLInputElement | HTMLTextAreaElement>(`c-${f}`);
const rimSel = $<HTMLSelectElement>("c-rim"), linkSel = $<HTMLSelectElement>("c-link");
for (const [sel, chosen] of [[rimSel, "white"], [linkSel, "black"]] as const) {
  sel.replaceChildren(...Object.entries(FILAMENTS).map(([k, f]) => new Option(f.label, k, false, k === chosen)));
}

$("build").textContent = `splinelink ${import.meta.env.APP_VERSION} · build ${import.meta.env.BUILD_ID}`;

interface FileList { files: { file: string; bytes: number; what: string }[]; license: string }

async function renderFiles(): Promise<void> {
  const list = $("file-list");
  try {
    const r = await fetch(new URL("../models/files.json", location.href));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const got = (await r.json()) as FileList;
    list.innerHTML = got.files.map((f) => `<li>
      <a class="btn" href="../models/${encodeURIComponent(f.file)}" download>${esc(f.file)}</a>
      <span class="mono small">${Math.round(f.bytes / 1024)} KB · STEP</span>
      <span class="what">${esc(f.what)}</span></li>`).join("");
  } catch (e) {
    list.innerHTML = `<li class="small">The file list didn't load (${esc((e as Error).message)}): reload the page.</li>`;
  }
}

let design: Design | null = null;
let presets: Record<string, { pitch_mm: number; half_width_mm: number }> = {};

async function loadDesign(): Promise<void> {
  const r = await fetch(new URL("../chains.json", location.href));
  if (!r.ok) throw new Error(`chains.json: HTTP ${r.status}`);
  const chains = (await r.json()) as Record<string, ChainSpec>;
  const snap = chains[BASE];
  if (!snap) throw new Error(`chains.json has no ${BASE} chain`);
  presets = Object.fromEntries(Object.entries(chains).map(([k, c]) => [k, { pitch_mm: c.pitch_mm, half_width_mm: c.half_width_mm }]));
  design = { base: BASE, pitch_mm: snap.pitch_mm, half_width_mm: snap.half_width_mm, rim_mm: snap.fiducial_mm };
}

const mm = (x: number) => `${x.toFixed(2)} mm`;

function render(): void {
  const out = $("calc-out"), card = $("print-card");
  for (const f of FIELDS) input(f).closest(".field")!.classList.remove("bad");
  card.innerHTML = "";
  if (!design) {
    out.innerHTML = `<p class="error">The chain's design didn't load: reload the page.</p>`;
    return;
  }
  const typed = Object.fromEntries(FIELDS.map((f) => [f, input(f).value])) as unknown as CalipersText;
  if (typed.outside.trim() === "" && typed.inside.trim() === "" && typed.widths.trim() === "") {
    out.innerHTML = `<p class="waiting">Type the spans: the pitch and your chain's card appear here.</p>`;
    return;
  }
  const r = calibrate(typed, design);
  if (!r.ok) {
    input(r.field).closest(".field")!.classList.add("bad");
    out.innerHTML = `<p class="error" role="alert">${esc(r.error)}</p>`;
    return;
  }
  const colours = coloursFor(rimSel.value, linkSel.value);
  const scan = cardLink(r, design, presets, undefined, colours);
  const here = cardLink(r, design, presets, new URL("../phone/", location.href).href, colours);
  const half = r.half_width_mm !== undefined
    ? `${mm(r.half_width_mm)} <span class="small">(${r.widths!.n} width${r.widths!.n === 1 ? "" : "s"}, spread ${mm(r.widths!.spread_mm)})</span>`
    : `<span class="small">the design's ${mm(design.half_width_mm)} (no widths typed)</span>`;
  const rows = [
    `<tr><th>Pitch</th><td class="mono">${mm(r.pitch_mm)} <span class="small">(${r.pitch_raw_mm.toFixed(3)})</span></td></tr>`,
    `<tr><th>Half width</th><td class="mono">${half}</td></tr>`,
    ...(r.rim_mm !== undefined ? [`<tr><th>Rims across</th><td class="mono">${mm(r.rim_mm)} <span class="small">(design ${mm(design.rim_mm)})</span></td></tr>`] : []),
    `<tr><th>Colours</th><td>${esc(coloursText(colours))}</td></tr>`,
  ];
  if (colours.weak) {
    r.notes.push(`${FILAMENTS[rimSel.value]!.label} rims on ${FILAMENTS[linkSel.value]!.label.toLowerCase()} links are hard to tell apart in a photo: rims of a colour further from the links' are safer.`);
  }
  const notes = r.notes.length > 0 ? `<ul class="notes">${r.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : "";
  if ("error" in scan || "error" in here) {
    out.innerHTML = `<table class="kv">${rows.join("")}</table>${notes}<p class="error" role="alert">${esc("error" in scan ? scan.error : (here as { error: string }).error)}</p>`;
    return;
  }
  const label = `QR code: a chain card, snap-fit chain, pitch ${r.pitch_mm.toFixed(2)} mm`;
  out.innerHTML = `<div class="result">
    <div class="numbers"><table class="kv">${rows.join("")}</table>${notes}
      <div class="acts">
        <button type="button" class="btn cap for-screen" id="print-btn">Print a card</button>
        <a class="btn cap for-phone" id="use-chain" href="${esc(here.url)}">Use this chain on this phone</a>
      </div>
      <p class="small for-screen">Scan the code with your phone's camera to set the tool up for this chain, or print it as a card to keep with the chain.</p>
    </div>
    <div class="code for-screen">${qrSvg(scan.url, label)}<div class="url" data-card-link>${esc(scan.url)}</div></div>
  </div>`;
  $("print-btn").onclick = () => window.print();
  card.innerHTML = `${qrSvg(scan.url, label)}<div>
    <div class="title">Snap-fit chain</div>
    <div class="num">pitch ${r.pitch_mm.toFixed(2)} mm</div>
    <div class="num">half width ${(r.half_width_mm ?? design.half_width_mm).toFixed(2)} mm</div>
    ${colours.shade !== "light" || colours.channel !== "luma" ? `<div class="num">${esc(coloursText(colours))}</div>` : ""}
    <p>Scan with your phone's camera: the tool opens set up for this chain.</p></div>`;
}

for (const f of FIELDS) input(f).addEventListener("input", render);
for (const sel of [rimSel, linkSel]) sel.addEventListener("change", render);
$("calc").addEventListener("submit", (e) => e.preventDefault());
void renderFiles();
loadDesign().then(render, (e: Error) => {
  console.warn(e.message);
  render();
});
