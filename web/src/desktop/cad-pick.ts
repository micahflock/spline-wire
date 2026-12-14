// The CAD pick as keys (cad.ts, D37): the programs as chips that stay pressed once picked, and picking one. The
// Setup page's CAD card and settings (setup-view.ts) and the Into CAD panel at the first curve (help.ts) both
// offer it.

import { html, type TemplateResult } from "../ui/html";
import { PROGRAMS, readPick, togglePick, writePick, type ProgramKey } from "./cad";
import { CAD_KEY, refresh, store } from "./state";

/** The programs picked, as stored. */
export const cadPick = (): ProgramKey[] => readPick(store.get(CAD_KEY));

let showSteps: (key: ProgramKey) => void = () => {};

/** What a program just picked does: open its install or import steps on the Setup page (setup-view.ts says how, and
 * says it here because it imports help.ts, which offers the pick too). */
export function onPicked(fn: (key: ProgramKey) => void): void {
  showSteps = fn;
}

/** The programs as keys that stay pressed once picked. */
export function cadChips(picked: readonly ProgramKey[]): TemplateResult {
  return html`<div class="chips" role="group" aria-label="CAD software">${PROGRAMS.map((p) => html`<button type="button" class="chip"
    data-prog=${p.key} aria-pressed=${String(picked.includes(p.key))} @click=${() => pickProgram(p.key)}>${p.name}</button>`)}</div>`;
}

/** Pick a program, or unpick it; one just picked then opens its steps (onPicked). */
function pickProgram(key: ProgramKey): void {
  const before = cadPick();
  const next = togglePick(before, key);
  store.set(CAD_KEY, writePick(next));
  refresh();
  if (next.includes(key) && !before.includes(key)) showSteps(key);
}
