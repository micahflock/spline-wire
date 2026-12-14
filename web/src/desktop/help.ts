// Into CAD, under Copy points: how to install the Fusion add-in (this computer's system's steps, or the other's),
// the other programs' add-ons and import steps (docs/cad-targets.md, docs/cad-import.md, as /start/ has them), and
// the Into CAD panel above them at the first curve (FLOW.md).

import { html, type TemplateResult } from "../ui/html";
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
  return html`<details class="addin" .open=${addinOpen} @toggle=${toggled((o) => (addinOpen = o))}><summary>Fusion Add-in</summary>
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

/** Other programs than Fusion: the add-ons' downloads and the import steps in short. Closed until opened, like the
 * Fusion add-in's. */
export function otherProgramsHelp(): TemplateResult {
  return html`<details class="others" .open=${othersOpen} @toggle=${toggled((o) => (othersOpen = o))}><summary>Other programs</summary>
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
