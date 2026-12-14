// The setup card (setup.ts): while nothing has been measured, what the phone still needs. Waits for the stored
// photos, so a returning visit doesn't flash it.

import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render } from "../ui/html";
import { savedFocal } from "./lenses";
import { linked } from "./link";
import { SETUP_NEXT, setupRows, showSetup, type SetupAction, type SetupRow } from "./setup";
import { activeChain } from "./settings";
import { onRefresh, paired, presetsIn, state } from "./state";

/** Set its colours: Settings' Colours menu, scrolled to. */
function setColours(e: Event): void {
  e.preventDefault();
  const colours = $<HTMLSelectElement>("s-colours");
  colours.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
  colours.focus({ preventScroll: true });
}

/** Choose photo: Settings' Teach from a photo, whose toasts say what came of it. */
const teach = (): void => $("s-teach").click();

const action = (a: SetupAction) => a.id === "measure-chain"
  ? html`<a class="btn" data-act=${a.id} href=${a.href}>${a.label}</a>`
  : html`<button type="button" class="btn" data-act=${a.id} @click=${teach}>${a.label}</button>`;

export const setupRow = (r: SetupRow) => html`<li class=${r.done ? "done" : r.optional ? "opt" : "todo"} data-row=${r.key}><span
  class="lg">${r.label}</span><span class="tx">${r.text}</span><span class="mk">${r.done ? "✓" : r.optional ? "OPTIONAL" : ""}</span>${r.action
  ? action(r.action) : nothing}${r.hint
  ? html`<a class="setup-hint" data-hint=${r.hint.id} href="#s-colours" @click=${setColours}>${r.hint.label}</a>` : nothing}</li>`;

function update(): void {
  const box = $("setup");
  box.hidden = !state.recordsLoaded || !presetsIn() || !showSetup(state.order.length);
  if (box.hidden) return;
  const { settings, chains, pairings, computers } = state;
  render(setupRows({
    computer: paired() ? { name: pairings.map((e) => e.name ?? "").filter(Boolean).join(" + "), linked: computers.some(linked) } : null,
    cal: activeChain(settings, chains) ?? null,
    focal: savedFocal(settings),
  }).map(setupRow), $("setup-rows"));
  $("setup-next").textContent = SETUP_NEXT;
}

export function mountSetup(): void {
  onRefresh(["photos", "pairing", "settings"], update);
}
