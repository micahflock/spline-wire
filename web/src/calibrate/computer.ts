// The wizard on a computer, on /print/ (D37, D39; /calibrate/ leads there): it ends in a QR code that pairs the phone
// with this computer and sends it the measured chain in one scan (the pairing code's `use=`, relay/pairing.ts), and
// Print a card (a chain card's own `#cal=` code, which sets the chain without pairing: a printed card must not carry
// this computer's pairing). Both codes carry the pins in the chain. It reads and writes the desktop page's storage (same origin), so its code pairs with this
// computer's tool page, and the tool page's own code carries the chain too until the phone reports it. The tool page's
// Measure a photo uses the chain from then on as well.

import type { Calibration } from "../phone/calibration";
import { typedErrorText } from "../phone/card-error";
import { loadSettings, saveSettings, useChain } from "../phone/settings";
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
import { resultNumbers, resultPitch, runWizard, type PinCount } from "./view";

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

/** What is kept: once, however often the result is drawn again. `chains`: the computer's before it. */
let saved: { r: Calibrated; pins: number; chains: Calibration[] } | null = null;

/** The measured chain, kept for the pairing code (`use=`), and made the one that Measure a photo uses on this computer,
 * as phone.ts makes it the phone's. */
function keep(r: Calibrated, pins: number, value: string): void {
  if (!store || (saved?.r === r && saved.pins === pins)) return;
  const all = presets!.chains, now = Date.now(), s = loadSettings(store);
  // Its pins changed on the result: the same chain, in place of the one just kept.
  const chains = saved?.r === r ? saved.chains : s.chains;
  saveSettings(store, useChain({ ...s, chains }, { ...measuredLink(r, pins), via: "calibrated", at: now }, all, now));
  store.set(USE_CHAIN_KEY, value);           // after the settings: other tabs draw both again on this one (desktop/link.ts otherTab)
  saved = { r, pins, chains };
}

function result(r: Calibrated, design: Design, back: TemplateResult, pins: number): TemplateResult {
  const all = presets!.chains, link = measuredLink(r, pins);
  let value: string, card: string;
  try {
    value = linkValue(link, all);
    card = linkUrl(link, all, PHONE_PAGE);
  } catch (e) {
    return html`<div class="res"><h2 tabindex="-1">${e instanceof ChainLinkError ? typedErrorText(e, BASE, all) : (e as Error).message}</h2>${back}</div>`;
  }
  keep(r, pins, value);
  const pair = pairingUrl(phonePageUrl(SITE_ROOT, location.search, pageRelaySetting()), desktopSecret(store ?? memory), null, value);
  printCard(r, design, card, pins);
  return html`<div class="res">
    <div class="code">${unsafeSVG(qrSvg(pair, `QR code: pairs the phone with this computer and loads this chain's measurements, pitch ${r.pitch_mm.toFixed(2)} mm, ${pins} pins`))}
      <div data-pair-link hidden>${pair}</div></div>
    <div>${resultPitch(r)}
      <h2 tabindex="-1">Scan this code with your phone</h2>
      <p>The code pairs the phone with this computer and loads your chain's measurements and pin count.</p>
      ${resultNumbers(r, design)}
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

/** What Print a card prints: the chain card (its own code). */
function printCard(r: Calibrated, design: Design, card: string, pins: number): void {
  render(html`${unsafeSVG(qrSvg(card, `QR code: a chain card, snap-fit chain, pitch ${r.pitch_mm.toFixed(2)} mm`))}<div>
    <div class="title">Snap-fit chain, ${pins} pins</div>
    <div class="num">pitch ${r.pitch_mm.toFixed(2)} mm</div>
    <div class="num">half width ${(r.half_width_mm ?? design.half_width_mm).toFixed(2)} mm</div>
    <p>Scan this code with your phone's camera to open splinelink with this chain's measurements.</p></div>`, $("print-card"));
}

/** Run the wizard in `root`, with what Print a card prints in #print-card. `loaded`: chains.json's presets, null if
 * they didn't load; `pins`: the count picked on the page, which the wizard shows and can change. Gives what draws it again when that changes. */
export function startCalibrating(root: HTMLElement, loaded: Presets | null, pins: PinCount): () => void {
  presets = loaded;
  return runWizard({ root, design: () => presets?.design ?? null, pins, result: (r, design, back) => result(r, design, back, pins.get()) });
}
