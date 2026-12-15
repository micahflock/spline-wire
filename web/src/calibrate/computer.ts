// /calibrate/ on a computer (D37): the wizard, ending in a QR code that pairs the phone with this computer and sends
// it the measured chain in one scan (the pairing code's `use=`, relay/pairing.ts), and Print a card (a chain card's
// own `#cal=` code, which sets the chain without pairing: a printed card must not carry this computer's pairing).
// It reads and writes the desktop page's storage (same origin), so its code pairs with this computer's tool page,
// and the tool page's own code carries the chain too until the phone reports it.

import { linkUrl, linkValue, PHONE_PAGE } from "../pipeline/chainlink";
import { pageRelaySetting, phonePageUrl } from "../relay/config";
import { desktopSecret, pairingUrl } from "../relay/pairing";
import { LocalStore, MemoryStore, type KeyValueStore } from "../relay/store";
import { DESKTOP_PREFIX, HAVE_CHAIN_KEY, USE_CHAIN_KEY } from "../relay/stores";
import { qrSvg } from "../desktop/qr";
import type { Calibrated, Design } from "../print/calibrate";
import { $ } from "../ui/dom";
import { html, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { loadPresets, measuredLink, type Presets } from "./design";
import { resultNumbers, runWizard } from "./view";

const SITE_ROOT = new URL("../", location.href).href;

function desktopStore(): KeyValueStore | null {
  try {
    const s = new LocalStore(DESKTOP_PREFIX);
    s.set("probe", "1");
    s.remove("probe");
    return s;
  } catch {
    return null;
  }
}

const store = desktopStore();
let presets: Presets | null = null;

function result(r: Calibrated, design: Design): TemplateResult {
  const all = presets!.chains;
  const link = measuredLink(r);
  let value: string, card: string;
  try {
    value = linkValue(link, all);
    card = linkUrl(link, all, PHONE_PAGE);
  } catch (e) {
    return html`<h2 tabindex="-1">${(e as Error).message}</h2>`;
  }
  if (store) {
    store.set(USE_CHAIN_KEY, value);
    store.set(HAVE_CHAIN_KEY, "1");
  }
  const pair = pairingUrl(phonePageUrl(SITE_ROOT, location.search, pageRelaySetting()), desktopSecret(store ?? new MemoryStore()), null, value);
  const label = `QR code: pairs the phone with this computer and sends it this chain, pitch ${r.pitch_mm.toFixed(2)} mm`;
  printCard(r, design, card);
  return html`<h2 tabindex="-1">Your chain: pitch ${r.pitch_mm.toFixed(2)} mm. Scan this code with your phone to pair it and send it this chain.</h2>
    <div class="result">
      <div class="code">${unsafeSVG(qrSvg(pair, label))}<div class="url" data-pair-link>${pair}</div></div>
      <div class="numbers">${resultNumbers(r, design)}
        ${store ? nothing : html`<p class="small">This browser isn't keeping anything for this site, so this code pairs with this page only.</p>`}
        <div class="acts"><button type="button" class="btn" data-act="print" @click=${() => window.print()}>Print a card</button></div></div>
    </div>`;
}

/** What Print a card prints: the chain card (its own code), as /print/ printed it. */
function printCard(r: Calibrated, design: Design, card: string): void {
  render(html`${unsafeSVG(qrSvg(card, `QR code: a chain card, snap-fit chain, pitch ${r.pitch_mm.toFixed(2)} mm`))}<div>
    <div class="title">Snap-fit chain</div>
    <div class="num">pitch ${r.pitch_mm.toFixed(2)} mm</div>
    <div class="num">half width ${(r.half_width_mm ?? design.half_width_mm).toFixed(2)} mm</div>
    <p>Scan with your phone's camera: the tool opens set up for this chain.</p></div>`, $("print-card"));
}

$("build").textContent = `splinelink ${import.meta.env.APP_VERSION} · build ${import.meta.env.BUILD_ID}`;
const draw = () => runWizard({ root: $("wizard"), design: () => presets?.design ?? null, result });
loadPresets(new URL("../chains.json", location.href)).then((p) => {
  presets = p;
  draw();
}, (e: Error) => {
  console.warn(e.message);
  draw();
});
