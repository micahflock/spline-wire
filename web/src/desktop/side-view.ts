// Around the list: the link's status in the header, the newest curve's chain across the header, the pairing box
// under the list (in Fusion's palette, once a phone has paired or a curve is here; before, its welcome shows the code), and in debug mode
// a chain card to scan off the screen (test-card.ts).

import { stripSvg } from "../phone/drawings";
import { chainSpec, defaultPins, loadSettings } from "../phone/settings";
import { $ } from "../ui/dom";
import { html, nothing, render, unsafeSVG } from "../ui/html";
import { copyLink } from "./clipboard";
import { unpair } from "./link";
import { qrSvg } from "./qr";
import { DEBUG, FUSION, SITE_ROOT, lastPhone, loadPresets, lookOf, page, pairUrl, paired, store } from "./state";
import { statusLine } from "./status";
import { TEST_CARD, phoneDebugUrl, testCardView } from "./test-card";

export function renderStatus(): void {
  if (!page.link) {
    $("lamp").className = "lamp bad";
    $("link-text").textContent = "No relay";
    $("link-wait").textContent = "";
    $("retry").hidden = true;
    return;
  }
  const line = statusLine(page.linkStatus, page.phoneHere, page.retryAt - Date.now());
  $("lamp").className = `lamp ${line.lamp}`;
  // Only when it changes: it is the page's status, read out by screen readers.
  if ($("link-text").textContent !== line.text) $("link-text").textContent = line.text;
  $("link-wait").textContent = line.countdown ?? "";
  $("link-state").title = page.phoneHere?.app ? `The phone runs ${page.phoneHere.app}` : "";
  $("retry").hidden = !line.retry;
}

/** Whether the pairing box is open: open until a phone has paired, then folded away; a person's own open or close
 * is kept while that holds. `for`: whether a phone had paired when it was set; undefined while there is no box. */
const pairBox: { open: boolean; for?: boolean } = { open: false };

export function renderPairing(): void {
  const side = $("pair-side");
  const now = paired();
  if (FUSION && !now && page.inbox.curves.length === 0 && !page.showingDraft) {
    pairBox.for = undefined;
    render(nothing, side);            // the palette's welcome in the middle shows the code
    return;
  }
  if (pairBox.for !== now) Object.assign(pairBox, { open: !now, for: now });
  const url = pairUrl();
  const phone = lastPhone();
  render(html`<details class="pair" .open=${pairBox.open} @toggle=${(ev: Event) => (pairBox.open = (ev.target as HTMLDetailsElement).open)}>
    <summary>${now ? "Pair another phone" : "Pair a phone"}</summary>
    <div class="body">
      ${phone?.device ? html`<p>Paired with ${phone.device}.</p>` : nothing}
      ${unsafeSVG(qrSvg(url, "QR code: the phone page, paired with this computer"))}
      <p>Scan with the phone's Camera app. Any number of phones can pair.</p>
      <div class="url" data-pair-link>${url}</div>
      <div class="row">${FUSION ? nothing : html`<button type="button" class="btn small" data-act="copy-link" @click=${() => void copyLink()}>Copy link</button>`}
        ${now ? html`<button type="button" class="btn small plain" data-act="unpair" @click=${() => void unpair()}>Unpair…</button>` : nothing}</div>
    </div>
  </details>`, side);
}

/** What the header's chain was last drawn as. */
let markDrawn = "";

/** The chain in the header: the newest curve's (from the phone or measured here), its style and its
 * pin count; before any, the chain Measure a photo uses. It runs from the wordmark to the link's pill,
 * wrapping back there in rows, as the phone's strip does (phone/drawings.ts stripSvg). */
export async function renderChainMark(): Promise<void> {
  if (FUSION) return;
  try {
    const all = await loadPresets(), s = loadSettings(store);
    if (!Object.keys(all).length) return;
    const newest = page.inbox.curves[0];
    const look = newest ? lookOf(newest) : null;
    const [spec, pins] = look ? [look, newest!.chain.n_pins]
      : [chainSpec(all, s.chain, defaultPins(s, all), s.shade), defaultPins(s, all)];
    const box = $("chain-mark");
    const width = Math.floor(box.clientWidth);
    const key = `${JSON.stringify(spec)}|${pins}|${width}`;
    if (key === markDrawn || width < 40) return;
    markDrawn = key;
    box.innerHTML = stripSvg(spec, Math.max(2, Math.min(pins, 200)), width);
  } catch {
    /* the header goes without its drawing */
  }
}

/** Debug mode only: a chain card on the screen, to scan without printing one (test-card.ts). Drawn once the
 * presets are in, and again as its numbers are typed. */
export function renderTestCard(pitch = TEST_CARD.pitch, halfWidth = TEST_CARD.halfWidth): void {
  if (FUSION || !DEBUG) return;
  const side = $("card-side");
  render(testCardView(pitch, halfWidth, page.chains, phoneDebugUrl(SITE_ROOT), renderTestCard), side);
  side.hidden = false;
}
