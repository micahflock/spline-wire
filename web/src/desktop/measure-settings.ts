// The settings of Measure a photo: the chain style, the colours, the pins, and the focal length for photos without
// one. They are the phone page's own (phone/settings.ts), kept in this page's store. While a photo is open they are
// beside it (here.ts), where changing one measures it again; with none open they are under Advanced in the Chain
// and Phone columns (setup-view.ts), for the next photo. Never both at once.

import type { ChainSpec } from "../core/types";
import { calLabel, findChain, photoCalibration, type PhotoCalibration } from "../phone/calibration";
import { NAMED, OTHER, OTHER_LABEL, named, namedKey } from "../phone/colours";
import { CHANNEL_TEXT, GRAY_CHANNELS, SHADE_TEXT, chainLabel, defaultPins, loadSettings, newPhotoChain, parseFocal, parsePins, saveSettings,
  useChain, type GrayChannel, type Settings, type Shade } from "../phone/settings";
import { html, live, noChange, nothing, type TemplateResult } from "../ui/html";
import { page, refresh, store } from "./state";

/** The chains to choose from: the presets, then the calibrated ones, by the value their option has. `cal`: the
 * calibrated chain an open photo is measured with, which may have left the list since. */
export function chainChoices(s: Settings, chains: Record<string, ChainSpec>, now?: { base: string; cal: PhotoCalibration }): [value: string, label: string][] {
  const out: [string, string][] = Object.keys(chains).map((k) => [k, chainLabel(k)]);
  for (const c of s.chains) {
    if (c.base in chains) out.push([`cal:${photoCalibration(c, chains).key}`, calLabel(c, chains)]);
  }
  if (now && !out.some(([v]) => v === `cal:${now.cal.key}`)) out.push([`cal:${now.cal.key}`, calLabel({ base: now.base, ...now.cal }, chains)]);
  return out;
}

/** The settings with the chain of that option chosen: a calibrated one with its numbers and the colours it gives. */
export function withChain(s: Settings, value: string, chains: Record<string, ChainSpec>): Settings {
  const c = value.startsWith("cal:") ? findChain(s.chains, value.slice(4), chains) : undefined;
  return c ? useChain(s, c, chains) : { ...s, chain: value, cal: null, pins: null };
}

export const FOCAL_ERROR = "A focal length is a number of millimetres between 5 and 500 (35 mm equivalent), or empty.";

// ---- the fields under Advanced ------------------------------------------------------------------------------------

/** Other chosen in Colours: Colors and Channel stay shown. */
let otherOpen = false;
let focalError = false;

const change = (fn: (value: string) => void) => (ev: Event) => fn((ev.target as HTMLInputElement | HTMLSelectElement).value);

function save(next: Partial<Settings>): void {
  saveSettings(store, { ...loadSettings(store), ...next });
  refresh();
}

const select = (field: string, label: string, choices: readonly (readonly [string, string])[], chosen: string, fn: (value: string) => void) =>
  html`<tr><th scope="row">${label}</th><td><select data-set=${field} aria-label=${label} @change=${change(fn)}>${choices.map(([v, t]) =>
    html`<option value=${v} .selected=${live(v === chosen)}>${t}</option>`)}</select></td></tr>`;

const besidePhoto = html`<p class="quiet">Beside the photo you're measuring.</p>`;

/** The chain's, in the Chain column. */
export function chainFields(): TemplateResult {
  if (page.draft) return besidePhoto;
  const { chains } = page;
  if (!Object.keys(chains).length) return html`<p class="quiet">Loading…</p>`;
  const s = loadSettings(store);
  const { chain, cal } = newPhotoChain(s, chains);
  const colours = otherOpen ? OTHER : namedKey(s);
  return html`<p class="quiet">For photos you measure on this computer.</p>
    <table class="rows"><tbody>
      ${select("chain", "Chain style", chainChoices(s, chains), cal ? `cal:${cal.key}` : chain,
        (v) => save(withChain(loadSettings(store), v, chains)))}
      ${select("colours", "Colours", [...NAMED.map((n) => [n.key, n.label] as const), [OTHER, OTHER_LABEL]], colours, (v) => {
        const n = named(v);
        otherOpen = !n;
        save(n ? { shade: n.shade, channel: n.channel } : {});
      })}
      ${colours === OTHER ? html`${select("shade", "Colors", Object.entries(SHADE_TEXT), s.shade, (v) => save({ shade: v as Shade }))}
        ${select("channel", "Channel", GRAY_CHANNELS.map((c) => [c, CHANNEL_TEXT[c]] as const), s.channel, (v) => save({ channel: v as GrayChannel }))}` : nothing}
      <tr><th scope="row">Pins</th><td><input type="number" data-set="pins" min="3" max="999" aria-label="Pins in the chain"
        .value=${live(String(defaultPins(s, chains)))} @change=${change((v) => {
          const pins = parsePins(v);
          save(pins === "invalid" ? {} : { pins });
        })}></td></tr>
    </tbody></table>`;
}

/** The focal length's row, in the Phone column's Advanced. */
export function focalRow(): TemplateResult {
  const label = "Focal length for photos measured on this computer that have none, mm (35 mm equiv.)";
  return html`<tr><th scope="row">${label}</th><td>${page.draft ? "beside the photo" : html`<input data-set="focal" inputmode="decimal"
    placeholder="none" aria-label=${label} .value=${focalError ? noChange : live(loadSettings(store).savedFocal35?.toString() ?? "")} @change=${change((v) => {
      const focal = parseFocal(v);
      focalError = focal === "invalid";
      save(focal === "invalid" ? {} : { savedFocal35: focal });
    })}>`}</td></tr>
    ${focalError && !page.draft ? html`<tr><td colspan="2" class="bad-text" role="alert">${FOCAL_ERROR}</td></tr>` : nothing}`;
}
