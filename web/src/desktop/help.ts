// Into CAD: each picked program's steps in the CAD column (setup-view.ts), what to do once (the Fusion add-in for this
// computer's system or the other's, and the other programs' add-ons) and with each curve (docs/cad-targets.md,
// docs/cad-import.md); the Into CAD panel above Copy points at the first curve, offering the CAD pick while nothing is
// picked (FLOW.md); and each picked program's line beside the exports (programHint), the same words as in its steps.

import { html, type TemplateResult } from "../ui/html";
import { programName, type ProgramKey } from "./cad";
import { cadChips } from "./cad-pick";
import { fold } from "./fold";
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

/** Installing the splinelink add-in. The zip is fusion/splinelink, put on the site by `npm run assets`, with a
 * splinelink/ folder inside. */
function addinSteps(): TemplateResult {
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
  return html`<ol>${steps}
    <li>Restart Fusion. The splinelink icon is on the <b>Solid</b> and <b>Sketch</b> toolbars.</li></ol>
  <button type="button" class="btn small" data-act="addin-os" @click=${() => { addinMac = !addinMac; refresh(); }}>Steps for ${mac ? "Windows" : "Mac"}</button>
  <p>Folder not found? Your Fusion may name it <code>${other}</code>. Fusion shows its folder in <b>Preferences</b> → <b>General</b> → <b>API</b>.</p>
  <p>No icon after the restart? <b>Utilities</b> → <b>Add-Ins</b>: select <b>splinelink</b>, tick <b>Run on Startup</b>, click <b>Run</b>.</p>`;
}

async function copyPath(path: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(path);
    toast(addinMac ? "Folder copied. Paste it in Go to Folder." : "Folder copied. Paste it in Win+R's box.");
  } catch {
    toast("Couldn't copy the folder. Select it and copy it by hand.");
  }
}

/** What each program with an add-on of ours needs once, from download to restart (as /start/ has it). */
const ONCE: Partial<Record<ProgramKey, () => TemplateResult>> = {
  fusion: addinSteps,
  onshape: () => html`<ol><li><a href="splinelink-onshape.fs" download>Download the curve feature</a>.</li>
    <li>In a document, make a Feature Studio, replace its text with the file's, and commit.</li></ol>`,
  freecad: () => html`<ol><li><a href="splinelink-freecad-addon.zip" download>Download the add-on</a>.</li>
    <li>Put its <b>splinelink</b> folder in FreeCAD's <b>Mod</b> folder. In FreeCAD's Python console, <code>App.getUserAppDataDir()</code> shows where that is.</li>
    <li>Restart FreeCAD.</li></ol>`,
  blender: () => html`<ol><li><a href="splinelink-blender-extension.zip" download>Download the extension</a>.</li>
    <li>Drag the zip onto Blender's window.</li></ol>`,
};

/** One picked program's heading in the CAD column: what to do once, where there is an add-on, and with each curve. */
export function programHelp(key: ProgramKey): TemplateResult {
  const once = ONCE[key], each = html`<p>${HINTS[key]()}</p>`;
  return fold(`cad-${key}`, programName(key), once ? html`<h4 class="lg">Once</h4>${once()}<h4 class="lg">Each curve</h4>${each}` : each);
}

/** At the first curve, above Copy points, while nothing is picked: the CAD pick, as in the CAD column (FLOW.md). A
 * pick ends it; one with an add-on goes down to its install steps there (setup-view.ts). */
export function intoCad(): TemplateResult {
  return html`<div class="into-cad" role="region" aria-labelledby="into-cad-title">
    <div class="head"><b id="into-cad-title">Into CAD</b><button type="button" class="btn small plain" data-act="into-cad-done"
      @click=${intoCadDone}>Done</button></div>
    <p>Pick the software you'll use. It decides which export buttons you see.</p>
    ${cadChips([])}
  </div>`;
}

/** What to do with each curve, beside the exports (curve-view.ts) and in the program's steps: from the export it uses (cad.ts HINT_USES) to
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
