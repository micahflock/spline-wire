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
    <li>${download}. Safari unzips the download into a <b>splinelink</b> folder in Downloads. With another browser, double-click the zip to unzip it.</li>
    <li>In Finder, choose <b>Go</b> → <b>Go to Folder…</b> (<kbd>⇧⌘G</kbd>). Paste ${folder} and press <b>Return</b> to open Fusion's add-ins folder.</li>
    <li>Drag the <b>splinelink</b> folder into that folder.</li>` : html`
    <li>${download}.</li>
    <li>Press <kbd>Win</kbd>+<kbd>R</kbd>. Paste ${folder} and press <b>Enter</b> to open Fusion's add-ins folder.</li>
    <li>Double-click the downloaded zip to open it, and drag the <b>splinelink</b> folder inside it into the add-ins folder.</li>`;
  return html`<ol>${steps}
    <li>Restart Fusion. The splinelink icon appears on the <b>Solid</b> and <b>Sketch</b> toolbars.</li></ol>
  <button type="button" class="btn small" data-act="addin-os" @click=${() => { addinMac = !addinMac; refresh(); }}>Steps for ${mac ? "Windows" : "Mac"}</button>
  <p>If that folder isn't there, your version of Fusion may use <code>${other}</code> instead. To check, open <b>Preferences</b> → <b>General</b> → <b>API</b> in Fusion.</p>
  <p>If the icon doesn't appear after the restart, open <b>Utilities</b> → <b>Add-Ins</b>. Select <b>splinelink</b>, check <b>Run on Startup</b>, and click <b>Run</b>.</p>`;
}

async function copyPath(path: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(path);
    toast(addinMac ? "Folder path copied. Paste the path into Go to Folder." : "Folder path copied. Paste the path into the Win+R box.");
  } catch {
    toast("The folder path couldn't be copied. Select the path and copy it by hand.");
  }
}

/** What each program with an add-on of ours needs once, from download to restart. */
const ONCE: Partial<Record<ProgramKey, () => TemplateResult>> = {
  fusion: addinSteps,
  onshape: () => html`<ol><li><a href="splinelink-onshape.fs" download>Download the curve feature</a>.</li>
    <li>In an Onshape document, create a Feature Studio. Replace the text in the Feature Studio with the contents of the file, then commit.</li></ol>`,
  freecad: () => html`<ol><li><a href="splinelink-freecad-addon.zip" download>Download the add-on</a>.</li>
    <li>Unzip the download and copy the <b>splinelink</b> folder into FreeCAD's <b>Mod</b> folder. To find the <b>Mod</b> folder, run
      <code>App.getUserAppDataDir()</code> in FreeCAD's Python console. <b>Mod</b> is inside the folder that appears. If
      there is no <b>Mod</b> folder, create one.</li>
    <li>Restart FreeCAD.</li></ol>`,
  blender: () => html`<ol><li><a href="splinelink-blender-extension.zip" download>Download the extension</a>.</li>
    <li>Drag the zip onto the Blender window.</li></ol>`,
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
    <p>Pick the CAD software you use. Your choice sets which export buttons appear.</p>
    ${cadChips([])}
  </div>`;
}

/** What to do with each curve, beside the exports (curve-view.ts) and in the program's steps: from the export it uses (cad.ts HINT_USES) to
 * the curve in the program. */
const HINTS: Record<ProgramKey, () => TemplateResult> = {
  fusion: () => html`Click <b>Copy points</b>. In Fusion, choose <b>Insert</b> → <b>Paste from splinelink</b>. You can also pair the splinelink
    add-in with your phone, and each curve goes straight into the open sketch.`,
  freecad: () => html`Click <b>Copy points</b>. In FreeCAD, choose <b>Edit</b> → <b>Paste from splinelink</b>.`,
  blender: () => html`Click <b>Copy points</b>. In Blender, choose <b>Add</b> → <b>Curve</b> → <b>splinelink curve</b>.`,
  onshape: () => html`Click <b>Copy points</b>. In Onshape, choose <b>Custom features</b> → <b>splinelink curve</b>, and paste the points into <b>Points</b>.`,
  solidworks: () => html`Save the <b>DXF</b>. In SOLIDWORKS, select a plane, choose <b>Insert</b> → <b>DXF/DWG</b>, and import the file as a 2D sketch in millimeters.`,
  autocad: () => html`Save the <b>DXF</b>. In AutoCAD, open the file, or use <b>INSERT</b> to add the file as a block.`,
  nx: () => html`Save the <b>DXF</b>. In NX, choose <b>File</b> → <b>Import</b> → <b>AutoCAD DXF/DWG</b>, and import the file.`,
  creo: () => html`Save the <b>DXF</b>. In Creo, open a sketch, choose <b>Get Data</b> → <b>File System</b>, and import the file at a scale of 1.`,
  inkscape: () => html`Click <b>Copy as SVG</b>. In Inkscape, choose <b>Edit</b> → <b>Paste</b>.`,
  openscad: () => html`Click <b>Copy as OpenSCAD</b>. In OpenSCAD, paste the curve into your file.`,
};

/** A picked program's hint beside the exports. */
export function programHint(key: ProgramKey): TemplateResult {
  return HINTS[key]();
}
