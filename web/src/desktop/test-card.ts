// A chain card on the screen, for testing cards without a printer (debug mode
// only: the desktop page with ?debug). The phone scans it off the monitor as
// it would a printed card (open-items.md item 4, chain cards). The numbers
// start at the owner's chain (pitch 12.94, half width 4.44: open-items.md
// item 2) and can be changed; the link is checked as a card's is. Under it, the
// phone page's debug link as a second code: the Home Screen app opens at the
// phone page with nothing in its address, and its Scan key reads this code to
// turn debug mode on (camera/qr.ts debugMeaning).

import { ChainLinkError, linkUrl, type PresetNumbers } from "../pipeline/chainlink";
import { qrSvg } from "./qr";
import { typedErrorText } from "../phone/card-error";
import { html, type TemplateResult, unsafeSVG } from "../ui/html";

export const TEST_CARD = { base: "snap", pitch: "12.94", halfWidth: "4.44" };

/** The card's link for typed numbers, or the reason it cannot be made. An empty
 * half width is left out of the link (the preset's is used). */
export function testCardLink(base: string, pitch: string, halfWidth: string, presets: PresetNumbers):
    { url: string } | { error: string } {
  const p = Number(pitch.trim().replace(",", "."));
  const h = halfWidth.trim() === "" ? undefined : Number(halfWidth.trim().replace(",", "."));
  if (!Number.isFinite(p) || (h !== undefined && !Number.isFinite(h))) return { error: "Enter the pitch in millimeters, and the half width if you have it." };
  try {
    return { url: linkUrl({ base, pitch_mm: p, ...(h === undefined ? {} : { half_width_mm: h }) }, presets) };
  } catch (e) {
    if (e instanceof ChainLinkError) return { error: typedErrorText(e, base, presets) };
    throw e;
  }
}

/** The QR code and its link, or why there is none: drawn again as the numbers are typed. */
export function testCardCode(pitch: string, halfWidth: string, presets: PresetNumbers): TemplateResult {
  const r = testCardLink(TEST_CARD.base, pitch, halfWidth, presets);
  return "url" in r
    ? html`${unsafeSVG(qrSvg(r.url, `QR code: a chain card, snap-fit chain, pitch ${pitch} mm`))}<div class="url" data-card-link>${r.url}</div>`
    : html`<p class="card-error" role="alert">${r.error}</p>`;
}

/** The phone page's debug link under the site's root (`<origin>/phone/?debug` on the site). */
export function phoneDebugUrl(siteRoot: string): string {
  return new URL("phone/?debug", siteRoot).href;
}

/** The panel: the two numbers, the QR code and its link; then the phone page's debug code (phoneDebugUrl).
 * `typed` is called with both numbers as either is typed: draw the panel again with them (the fields keep
 * what is typed, and their focus). */
export function testCardView(pitch: string, halfWidth: string, presets: PresetNumbers, debugUrl: string,
    typed: (pitch: string, halfWidth: string) => void): TemplateResult {
  const input = (ev: Event) => {
    const box = (ev.target as HTMLElement).closest(".card-nums")!;
    typed(box.querySelector<HTMLInputElement>("#card-pitch")!.value, box.querySelector<HTMLInputElement>("#card-hw")!.value);
  };
  return html`<details class="pair" open>
    <summary>Test chain card · debug</summary>
    <div class="body">
      <div class="row card-nums">
        <label>Pitch, mm <input id="card-pitch" class="mono" inputmode="decimal" size="6" value=${pitch} @input=${input}></label>
        <label>Half width <input id="card-hw" class="mono" inputmode="decimal" size="6" value=${halfWidth} @input=${input}></label>
      </div>
      <div data-card-code>${testCardCode(pitch, halfWidth, presets)}</div>
      <p>Scan this code from the screen, as you would a printed card, with the phone's camera app or the Scan button on the phone page.</p>
      <div data-debug-code>
        <h3>Phone debug mode</h3>
        ${unsafeSVG(qrSvg(debugUrl, "QR code: phone debug mode"))}<div class="url" data-debug-link>${debugUrl}</div>
        <p>Scan this code with the Scan button on the phone page to turn on debug mode. On the Home Screen, splinelink has no address bar for ?debug.</p>
      </div>
    </div>
  </details>`;
}
