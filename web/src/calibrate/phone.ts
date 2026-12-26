// /phone/calibrate/ on a phone (D37): the wizard, ending with the measured chain saved in the phone page's own
// settings and made the active chain ("Calibrated · pitch … mm" on the setup card), and Done back to the phone page.
// Inside the phone page's scope (/phone/), so a Home Screen app keeps it in its own storage. The pins in the chain start
// at the count picked on /print/ (its link's `#pins=`), else at the phone's own, and are saved with the chain.

import type { Calibration } from "../phone/calibration";
import { defaultPins, loadSettings, saveSettings, useChain } from "../phone/settings";
import { MAX_PINS } from "../pipeline/chainlink";
import type { Calibrated, Design } from "../print/calibrate";
import { readPins } from "../print/length";
import { LocalStore } from "../relay/store";
import { PHONE_PREFIX } from "../relay/stores";
import { $ } from "../ui/dom";
import { html, type TemplateResult } from "../ui/html";
import { loadPresets, measuredLink, type Presets } from "./design";
import { resultNumbers, resultPitch, runWizard } from "./view";

let presets: Presets | null = null;
const store = new LocalStore(PHONE_PREFIX);

let pins = 0;

/** What is saved: once, however often the result is drawn again. `chains`: the phone's before it. */
let saved: { r: Calibrated; pins: number; chains: Calibration[]; kept: boolean } | null = null;

function result(r: Calibrated, design: Design, back: TemplateResult): TemplateResult {
  if (saved?.r !== r || saved.pins !== pins) {
    const now = Date.now(), s = loadSettings(store);
    // Its pins changed on the result: the same chain, in place of the one just saved.
    const chains = saved?.r === r ? saved.chains : s.chains;
    const kept = saveSettings(store, useChain({ ...s, chains }, { ...measuredLink(r, pins), via: "calibrated", at: now }, presets!.chains, now));
    saved = { r, pins, chains, kept };
  }
  return html`<div class="res"><div>${resultPitch(r)}
    ${saved.kept ? html`<h2 tabindex="-1">Saved on this phone</h2>
    <p>New photos use this calibration and pin count.</p>` : html`<h2 tabindex="-1">The calibration couldn't be saved</h2>
    <p>This browser isn't saving anything for this site, possibly because this is a private window. Open this page in a normal
      window and calibrate the chain again, or note the pitch and enter it in Settings on the phone page.</p>`}
    ${resultNumbers(r, design)}
    <a class="btn cap" href="../" data-act="done">Done</a>${back}</div></div>`;
}

const draw = () => runWizard({ root: $("wizard"), design: () => presets?.design ?? null, pins: { get: () => pins, set: (n) => { pins = n; } }, result });
loadPresets(new URL("../../chains.json", location.href)).then((p) => {
  presets = p;
  pins = readPins(new URLSearchParams(location.hash.slice(1)).get("pins") ?? "") ?? Math.min(MAX_PINS, defaultPins(loadSettings(store), p.chains));
  draw();
}, (e: Error) => {
  console.warn(e.message);
  draw();
});
