// The setup card (setup.ts): while nothing has been measured, what the phone still needs. Waits for the stored photos,
// so that a returning visit doesn't flash it, and for the opening (intro.ts) to be past.

import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render } from "../ui/html";
import { introShown } from "./intro";
import { savedFocal } from "./lenses";
import { linked } from "./link";
import { SETUP_NEXT, setupRows, showSetup, type SetupRow } from "./setup";
import { activeChain } from "./settings";
import { onRefresh, paired, presetsIn, state } from "./state";

/** Set its colours: Settings' Colours menu, scrolled to. */
function setColours(e: Event): void {
  e.preventDefault();
  const colours = $<HTMLSelectElement>("s-colours");
  colours.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
  colours.focus({ preventScroll: true });
}

/** Choose photo: Settings' photo from the camera app, whose toasts say what came of it. */
const teach = (): void => $("s-teach").click();

export const setupRow = (r: SetupRow) => html`<li class=${r.done ? "done" : r.next ? "todo next" : "todo"} data-row=${r.key}><span
  class="lg">${r.label}</span><span class="tx">${r.title ? html`<b>${r.title}</b>` : nothing}${r.text}</span><span class="mk">${r.done ? "✓" : ""}</span>${r.action
  ? html`<button type="button" class="btn" data-act=${r.action.id} @click=${teach}>${r.action.label}</button>` : nothing}${
  (r.asks ?? []).map((q) => html`<span class="ask">${q.map((p) => typeof p === "string" ? p : html`<a data-link=${p.id} href=${p.href}
    @click=${p.id === "colours" ? setColours : nothing}>${p.label}</a>`)}</span>`)}</li>`;

function update(): void {
  const box = $("setup");
  box.hidden = !state.recordsLoaded || !presetsIn() || introShown() || !showSetup(state.order.length);
  if (box.hidden) return;
  const { settings, chains, pairings, computers } = state;
  const cal = activeChain(settings, chains) ?? null;
  render(setupRows({
    computer: paired() ? { name: pairings.map((e) => e.name ?? "").filter(Boolean).join(" + "), linked: computers.some(linked) } : null,
    cal,
    focal: savedFocal(settings),
  }).map(setupRow), $("setup-rows"));
  $("setup-next").textContent = SETUP_NEXT;
  $("setup-next").hidden = !cal;
}

export function mountSetup(): void {
  onRefresh(["photos", "pairing", "settings"], update);
}
