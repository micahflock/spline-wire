// The setup card (setup.ts): while nothing has been measured, what the phone still needs. Waits for the stored
// photos, so a returning visit doesn't flash it.

import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render } from "../ui/html";
import { linked } from "./link";
import { SETUP_NEXT, setupRows, showSetup, type SetupRow } from "./setup";
import { activeChain, presetKey } from "./settings";
import { onRefresh, paired, presetsIn, state } from "./state";

/** Type a pitch: Settings' pitch field, scrolled to. */
function typePitch(): void {
  const pitch = $<HTMLInputElement>("s-cal-pitch");
  pitch.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
  pitch.focus({ preventScroll: true });
}

export const setupRow = (r: SetupRow) => html`<li class=${r.done ? "done" : r.optional ? "opt" : "todo"} data-row=${r.key}><span
  class="lg">${r.label}</span><span class="tx">${r.text}</span><span class="mk">${r.done ? "✓" : r.optional ? "OPTIONAL" : ""}</span>${r.action
  ? html`<button type="button" class="btn" data-act=${r.action.id} @click=${typePitch}>${r.action.label}</button>` : nothing}</li>`;

function update(): void {
  const box = $("setup");
  box.hidden = !state.recordsLoaded || !presetsIn() || !showSetup(state.order.length);
  if (box.hidden) return;
  const { settings, chains, pairings, computers } = state;
  render(setupRows({
    cal: activeChain(settings, chains) ?? null,
    presetPitch: chains[presetKey(chains, settings.chain)]?.pitch_mm ?? 0,
    computer: paired() ? { name: pairings.map((e) => e.name ?? "").filter(Boolean).join(" + "), linked: computers.some(linked) } : null,
  }).map(setupRow), $("setup-rows"));
  $("setup-next").textContent = SETUP_NEXT;
}

export function mountSetup(): void {
  onRefresh(["photos", "pairing", "settings"], update);
}
