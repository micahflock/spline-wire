// /phone/calibrate/ on a phone (D37): the wizard, ending with the measured chain saved in the phone page's own
// settings and made the active chain ("Calibrated · pitch … mm" on the setup card), and Done back to the phone page.
// Inside the phone page's scope (/phone/), so a Home Screen app keeps it in its own storage.

import { loadSettings, saveSettings, useChain } from "../phone/settings";
import type { Calibrated, Design } from "../print/calibrate";
import { LocalStore } from "../relay/store";
import { PHONE_PREFIX } from "../relay/stores";
import { $ } from "../ui/dom";
import { html, type TemplateResult } from "../ui/html";
import { loadPresets, measuredLink, type Presets } from "./design";
import { resultNumbers, resultPitch, runWizard } from "./view";

let presets: Presets | null = null;
const store = new LocalStore(PHONE_PREFIX);

/** Saved once, however often the result is drawn again. */
let saved: Calibrated | null = null;

function result(r: Calibrated, design: Design, back: TemplateResult): TemplateResult {
  if (saved !== r) {
    const now = Date.now(), s = loadSettings(store);
    // The chain just measured is as long as it was: useChain alone would put its pins back to the design's.
    saveSettings(store, { ...useChain(s, { ...measuredLink(r), via: "calibrated", at: now }, presets!.chains, now), pins: s.pins });
    saved = r;
  }
  return html`<div class="res"><div>${resultPitch(r)}
    <h2 tabindex="-1">Saved on this phone</h2>
    <p>New photos use this calibration.</p>
    ${resultNumbers(r, design)}
    <a class="btn cap" href="../" data-act="done">Done</a>${back}</div></div>`;
}

const draw = () => runWizard({ root: $("wizard"), design: () => presets?.design ?? null, result });
loadPresets(new URL("../../chains.json", location.href)).then((p) => {
  presets = p;
  draw();
}, (e: Error) => {
  console.warn(e.message);
  draw();
});
