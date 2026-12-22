// The wizard on a computer, on /print/ (D37, D39; /calibrate/ leads there): it ends in a QR code that pairs the phone
// with this computer and sends it the measured chain in one scan (the pairing code's `use=`, relay/pairing.ts), and
// Print a card (a chain card's own `#cal=` code, which sets the chain without pairing: a printed card must not carry
// this computer's pairing). It reads and writes the desktop page's storage (same origin), so its code pairs with this
// computer's tool page, and the tool page's own code carries the chain too until the phone reports it.

import { typedErrorText } from "../phone/card-error";
import { ChainLinkError, linkUrl, linkValue, PHONE_PAGE } from "../pipeline/chainlink";
import { pageRelaySetting, phonePageUrl } from "../relay/config";
import { desktopSecret, pairingUrl } from "../relay/pairing";
import { LocalStore, MemoryStore, type KeyValueStore } from "../relay/store";
import { DESKTOP_PREFIX, USE_CHAIN_KEY } from "../relay/stores";
import { qrSvg } from "../desktop/qr";
import type { Calibrated, Design } from "../print/calibrate";
import { $ } from "../ui/dom";
import { html, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { BASE, measuredLink, type Presets } from "./design";
import { resultNumbers, resultPitch, runWizard } from "./view";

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
const memory = new MemoryStore();
let presets: Presets | null = null;
/** The pins picked on the page (src/print/main.ts). */
let pinsPicked = () => 0;

function result(r: Calibrated, design: Design, back: TemplateResult): TemplateResult {
  const all = presets!.chains;
  const pins = pinsPicked(), other = pins === all[BASE]!.n_pins ? undefined : pins;
  const link = measuredLink(r, other);
  let value: string, card: string;
  try {
    value = linkValue(link, all);
    card = linkUrl(link, all, PHONE_PAGE);
  } catch (e) {
    return html`<div class="res"><h2 tabindex="-1">${e instanceof ChainLinkError ? typedErrorText(e, BASE, all) : (e as Error).message}</h2>${back}</div>`;
  }
  store?.set(USE_CHAIN_KEY, value);
  const pair = pairingUrl(phonePageUrl(SITE_ROOT, location.search, pageRelaySetting()), desktopSecret(store ?? memory), null, value);
  printCard(r, design, card, other);
  return html`<div class="res">
    <div class="code">${unsafeSVG(qrSvg(pair, `QR code: pairs the phone with this computer and loads this chain's measurements, pitch ${r.pitch_mm.toFixed(2)} mm`))}
      <div data-pair-link hidden>${pair}</div></div>
    <div>${resultPitch(r)}
      <h2 tabindex="-1">Scan this code with your phone</h2>
      <p>The code pairs the phone with this computer and loads your chain's measurements.</p>
      ${resultNumbers(r, design, pins)}
      ${store ? nothing : html`<p class="small">This browser isn't saving anything for this site, so the pairing is lost when you close this page.</p>`}
      <div class="keys"><button type="button" class="btn" data-act="print" @click=${printNow}>Print a card</button>${back}</div>
      <p class="small">Keep the card with the chain so you can set up another phone later.</p></div>
  </div>`;
}

/** Print a card: the card alone (calibrate.css); the page itself still prints as it is. */
function printNow(): void {
  const body = document.body;
  body.classList.add("card-only");
  addEventListener("afterprint", () => body.classList.remove("card-only"), { once: true });
  window.print();
}

/** What Print a card prints: the chain card (its own code). `pins`: the chain's, when not the design's own. */
function printCard(r: Calibrated, design: Design, card: string, pins?: number): void {
  render(html`${unsafeSVG(qrSvg(card, `QR code: a chain card, snap-fit chain, pitch ${r.pitch_mm.toFixed(2)} mm`))}<div>
    <div class="title">Snap-fit chain${pins !== undefined ? `, ${pins} pins` : ""}</div>
    <div class="num">pitch ${r.pitch_mm.toFixed(2)} mm</div>
    <div class="num">half width ${(r.half_width_mm ?? design.half_width_mm).toFixed(2)} mm</div>
    <p>Scan this code with your phone's camera to open splinelink with this chain's measurements.</p></div>`, $("print-card"));
}

/** Run the wizard in `root`, with what Print a card prints in #print-card. `loaded`: chains.json's presets, null if
 * they didn't load; `pins`: the count picked on the page, which the code carries. Gives what draws it again when that changes. */
export function startCalibrating(root: HTMLElement, loaded: Presets | null, pins: () => number): () => void {
  presets = loaded;
  pinsPicked = pins;
  return runWizard({ root, design: () => presets?.design ?? null, result });
}
