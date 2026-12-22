// A heading in the settings that opens on a click (setup-view.ts, help.ts). The page is drawn again on every change,
// so which ones are open is kept here, not by their elements.

import { html, type TemplateResult } from "../ui/html";

const open = new Set<string>();

/** Open one, as picking a CAD program does its steps. The next drawing shows it. */
export function openFold(id: string): void {
  open.add(id);
}

/** `quiet`: the ones few people need (Advanced), said more softly. */
export function fold(id: string, title: string, body: TemplateResult, quiet = false): TemplateResult {
  return html`<details class=${quiet ? "fold quiet" : "fold"} data-fold=${id} .open=${open.has(id)}
    @toggle=${(ev: Event) => void ((ev.target as HTMLDetailsElement).open ? open.add(id) : open.delete(id))}>
    <summary>${title}</summary><div class="in">${body}</div></details>`;
}
