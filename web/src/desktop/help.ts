// Into CAD: how to install the Fusion add-in (this computer's system's steps, or the other's), the other programs'
// add-ons and import steps (docs/cad-targets.md, docs/cad-import.md, as /start/ has them) for the Setup page's CAD
// settings, the Into CAD panel above Copy points at the first curve (FLOW.md), and each picked program's one-line
// hint beside the exports (programHint, D37).

import { html, type TemplateResult } from "../ui/html";
import { programName, type ProgramKey } from "./cad";
import { IS_MAC, intoCadDone, refresh, toast } from "./state";

/** Fusion's own add-ins folder, where it finds the splinelink add-in when it starts (decision O5,
 * revised 2026-12-02: copied there, not pointed at with +). Installs from before Fusion dropped
 * "360" from its name keep the old folder name; newer ones may use "Autodesk Fusion". */
const ADDIN_FOLDER = {
  win: ["%APPDATA%\\Autodesk\\Autodesk Fusion 360\\API\\AddIns", "%APPDATA%\\Autodesk\\Autodesk Fusion\\API\\AddIns"],
  mac: ["~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns", "~/Library/Application Support/Autodesk/Autodesk Fusion/API/AddIns"],
} as const;

/** Which system's steps the add-in's section shows: this computer's, until switched. */
let addinMac = IS_MAC;
// Whether the two sections are open: they move (into the Into CAD panel and out of it) and come back with the
// curve's view after the welcome, so the page keeps it rather than their elements.
let addinOpen = false;
let othersOpen = false;

const toggled = (set: (open: boolean) => void) => (ev: Event) => set((ev.target as HTMLDetailsElement).open);

/** The splinelink add-in: how to install it. The zip is fusion/splinelink, put on the site by `npm run assets`,
 * with a splinelink/ folder inside. */
export function addinHelp(): TemplateResult {
  const mac = addinMac;
  const [path, other] = ADDIN_FOLDER[mac ? "mac" : "win"];
  const folder = html`<span class="path"><code>${path}</code><button type="button" class="btn small" data-act="copy-path"
    @click=${() => void copyPath(path)}>Copy</button></span>`;
  const download = html`<a href="splinelink-fusion-addin.zip" download>Download the add-in</a>`;
  const steps = mac ? html`
    <li>${download}. Safari unzips it into a <b>splinelink</b> folder in Downloads (with another browser, double-click the zip).</li>
    <li>In Finder: <b>Go</b> → <b>Go to Folder…</b> (<kbd>⇧⌘G</kbd>), paste ${folder} and press <b>Return</b> to open Fusion's add-ins folder.</li>
    <li>Drag the <b>splinelink</b> folder into that folder.</li>` : html`
    <li>${download}.</li>
    <li>Press <kbd>Win</kbd>+<kbd>R</kbd>, paste ${folder} and press <b>Enter</b> to open Fusion's add-ins folder.</li>
    <li>Double-click the downloaded zip to open it, and drag the <b>splinelink</b> folder inside it into the add-ins folder.</li>`;
  return html`<details class="addin" data-prog="fusion" .open=${addinOpen} @toggle=${toggled((o) => (addinOpen = o))}><summary>Fusion Add-in</summary>
  <ol>${steps}
    <li>Restart Fusion. The splinelink icon is on the <b>Solid</b> and <b>Sketch</b> toolbars: select it to pair directly with your phone. Or use <b>Insert</b> → <b>Paste from splinelink</b> to put in the points copied from this page.</li></ol>
  <p>Folder not found? Your Fusion may name it <code>${other}</code>. Fusion shows its folder in <b>Preferences</b> → <b>General</b> → <b>API</b>.</p>
  <p>No logo after the restart? <b>Utilities</b> → <b>Add-Ins</b>: select <b>splinelink</b>, tick <b>Run on Startup</b>, click <b>Run</b>.</p>
  <button type="button" class="btn small plain" data-act="addin-os" @click=${() => { addinMac = !addinMac; refresh(); }}>Steps for ${mac ? "Windows" : "Mac"}</button>
</details>`;
}

async function copyPath(path: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(path);
    toast(addinMac ? "Folder copied. Paste it in Go to Folder." : "Folder copied. Paste it in Win+R's box.");
  } catch {
    toast("Couldn't copy the folder. Select it and copy it by hand.");
  }
}

/** What each program other than Fusion needs, from download to paste: the add-ons' downloads and the import steps in
 * short (as /start/ has them). `lead` is how the Other programs list names it. */
const OTHERS: Record<Exclude<ProgramKey, "fusion">, { lead: TemplateResult; body: () => TemplateResult }> = {
  onshape: { lead: html`<b>Onshape:</b>`, body: () => html`<a href="splinelink-onshape.fs" download>download the splinelink curve feature</a>. In a document,
      make a Feature Studio, replace its text with the file's and commit. Then in a Part Studio: <b>Custom features</b> →
      <b>splinelink curve</b>, a plane, <b>Copy points</b> here and paste into <b>Points</b>.` },
  freecad: { lead: html`<b>FreeCAD:</b>`, body: () => html`<a href="splinelink-freecad-addon.zip" download>download the add-on</a> and put its <b>splinelink</b>
      folder in FreeCAD's <b>Mod</b> folder (in FreeCAD's Python console, <code>App.getUserAppDataDir()</code> shows where), then
      restart FreeCAD. <b>Copy points</b> here, then <b>Edit</b> → <b>Paste from splinelink</b>.` },
  blender: { lead: html`<b>Blender</b> 4.2 or later:`, body: () => html`<a href="splinelink-blender-extension.zip" download>download the extension</a> and drag the
      zip onto Blender's window. <b>Copy points</b> here, then <b>Add</b> → <b>Curve</b> → <b>splinelink curve</b>.` },
  inkscape: { lead: html`<b>Inkscape</b> and other drawing programs:`, body: () => html`<b>Copy as SVG</b>, then <b>Edit</b> → <b>Paste</b>. Or <b>Save as</b> SVG 1:1.` },
  openscad: { lead: html`<b>OpenSCAD:</b>`, body: () => html`<b>Copy as OpenSCAD</b> and paste it into your file.` },
  solidworks: { lead: html`<b>SOLIDWORKS:</b>`, body: () => html`<b>Save as</b> DXF. Select a plane, <b>Insert</b> → <b>DXF/DWG</b>, import as a 2D sketch in millimeters.` },
  autocad: { lead: html`<b>AutoCAD:</b>`, body: () => html`open the DXF, or <b>INSERT</b> it as a block.` },
  nx: { lead: html`<b>NX:</b>`, body: () => html`<b>File</b> → <b>Import</b> → <b>AutoCAD DXF/DWG</b>.` },
  creo: { lead: html`<b>Creo:</b>`, body: () => html`in a sketch, <b>Get Data</b> → <b>File System</b>, scale 1.` },
};
const DXF_IN_MM = "The DXF is in mm and says so.";

/** Other programs than Fusion: the add-ons' downloads and the import steps in short. Closed until opened, like the
 * Fusion add-in's. */
export function otherProgramsHelp(): TemplateResult {
  const item = (k: keyof typeof OTHERS) => html`${OTHERS[k].lead} ${OTHERS[k].body()}`;
  return html`<details class="others" .open=${othersOpen} @toggle=${toggled((o) => (othersOpen = o))}><summary>Other programs</summary>
  <ul>
    ${(["onshape", "freecad", "blender", "inkscape", "openscad", "solidworks"] as const).map((k) => html`<li>${item(k)}</li>`)}
    <li>${item("autocad")} ${item("nx")}
      ${item("creo")} ${DXF_IN_MM}</li>
  </ul>
  <p><a href="start/#other">More on each</a></p>
</details>`;
}

/** Each picked program's steps open on the Setup page (setup-view.ts), by program. */
const programOpen: Partial<Record<ProgramKey, boolean>> = {};

/** A program's steps open, as picking one with an add-on does on the Setup page. */
export function openProgramHelp(key: ProgramKey): void {
  if (key === "fusion") addinOpen = true;
  else programOpen[key] = true;
}

/** One program's steps, for the Setup page's CAD settings: Fusion's add-in, or another's download and import. */
export function programHelp(key: ProgramKey): TemplateResult {
  if (key === "fusion") return addinHelp();
  const other = OTHERS[key];
  return html`<details class="prog" data-prog=${key} .open=${programOpen[key] ?? false}
    @toggle=${toggled((o) => (programOpen[key] = o))}><summary>${programName(key)}</summary>
  <p>${other.body()}${["autocad", "nx", "creo"].includes(key) ? ` ${DXF_IN_MM}` : ""}</p>
</details>`;
}

/** At the first curve, above Copy points: how it gets into CAD, the add-in first (FLOW.md). */
export function intoCad(): TemplateResult {
  return html`<div class="into-cad" role="region" aria-labelledby="into-cad-title">
    <div class="head"><b id="into-cad-title">Into CAD</b><button type="button" class="btn small plain" data-act="into-cad-done"
      @click=${intoCadDone}>Done</button></div>
    <p>For Fusion, install the splinelink add-in once. Then <b>Copy points</b> here and <b>Insert</b> → <b>Paste from splinelink</b> there,
      or pair its palette with the phone and each curve goes straight into the open sketch.</p>
    <a class="btn small" href="splinelink-fusion-addin.zip" download>Download the add-in</a>
    ${addinHelp()}
    ${otherProgramsHelp()}
  </div>`;
}

/** Each picked program's hint beside the exports (curve-view.ts, D37): from the export it uses (cad.ts HINT_USES) to
 * the curve in the program. */
const HINTS: Record<ProgramKey, () => TemplateResult> = {
  fusion: () => html`<b>Copy points</b>, then in Fusion: <b>Insert</b> → <b>Paste from splinelink</b>. Or pair the splinelink add-in with your
    phone and each curve goes straight into the open sketch.`,
  freecad: () => html`<b>Copy points</b>, then in FreeCAD: <b>Edit</b> → <b>Paste from splinelink</b>.`,
  blender: () => html`<b>Copy points</b>, then in Blender: <b>Add</b> → <b>Curve</b> → <b>splinelink curve</b>.`,
  onshape: () => html`<b>Copy points</b>, then in Onshape: <b>Custom features</b> → <b>splinelink curve</b>, and paste into <b>Points</b>.`,
  solidworks: () => html`Save the <b>DXF</b>, then in SOLIDWORKS: select a plane, <b>Insert</b> → <b>DXF/DWG</b>, and import it as a 2D sketch in millimeters.`,
  autocad: () => html`Save the <b>DXF</b>, then in AutoCAD: open it, or <b>INSERT</b> it as a block.`,
  nx: () => html`Save the <b>DXF</b>, then in NX: <b>File</b> → <b>Import</b> → <b>AutoCAD DXF/DWG</b>.`,
  creo: () => html`Save the <b>DXF</b>, then in Creo: in a sketch, <b>Get Data</b> → <b>File System</b>, scale 1.`,
  inkscape: () => html`<b>Copy as SVG</b>, then in Inkscape: <b>Edit</b> → <b>Paste</b>.`,
  openscad: () => html`<b>Copy as OpenSCAD</b>, then paste it into your file.`,
};

/** A picked program's hint beside the exports. */
export function programHint(key: ProgramKey): TemplateResult {
  return HINTS[key]();
}
