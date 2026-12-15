// The calibration wizard's steps, drawn (wizard.ts the logic): "Step <n> of 4", the drawing of where the jaws go,
// today's label and hint, the field, and Back, Skip (steps 3 and 4) and Next. The result is the page's own
// (computer.ts, phone.ts).

import type { Calibrated, Design } from "../print/calibrate";
import { reducedMotion } from "../ui/dom";
import { html, live, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { jawsSvg } from "./jaws";
import { STEPS, WIZARD_INTRO, WIZARD_TITLE, back, next, skip, startWizard, typeIn, type WizardState } from "./wizard";

export interface WizardPage {
  /** Where the wizard is drawn. */
  root: HTMLElement;
  /** The chain's design (the snap-fit preset), once chains.json is in; null if it could not be read. */
  design: () => Design | null;
  /** The result screen. */
  result: (r: Calibrated, design: Design) => TemplateResult;
}

/** Run the wizard in `page.root`. */
export function runWizard(page: WizardPage): void {
  let w = startWizard();
  const set = (next: WizardState, focus = true) => {
    const moved = next.step !== w.step;
    w = next;
    draw();
    if (moved && focus) {
      page.root.querySelector<HTMLElement>("[data-field], [data-result] h2")?.focus({ preventScroll: true });
      page.root.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
    }
  };
  const go = (f: (w: WizardState, d: Design) => WizardState) => {
    const d = page.design();
    if (d) set(f(w, d));
  };

  const draw = () => {
    const design = page.design();
    const head = html`<h1>${WIZARD_TITLE}</h1><p class="lede">${WIZARD_INTRO}</p>`;
    if (!design) {
      render(html`${head}<p class="error" role="alert">The chain's design didn't load: reload the page.</p>`, page.root);
      return;
    }
    if (w.result) {
      render(html`${head}<section class="wizard" data-result>${page.result(w.result, design)}
        <div class="nav"><button type="button" class="btn" data-act="back" @click=${() => set(back(w))}>Back</button></div></section>`, page.root);
      return;
    }
    const s = STEPS[w.step]!;
    const id = `w-${s.field}`;
    const onInput = (ev: Event) => set(typeIn(w, (ev.target as HTMLInputElement | HTMLTextAreaElement).value), false);
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Enter" && !s.multiline) {
        ev.preventDefault();
        go(next);
      }
    };
    const field = s.multiline
      ? html`<textarea id=${id} data-field=${s.field} rows="3" inputmode=${s.inputmode} placeholder=${s.placeholder} autocomplete="off"
          aria-invalid=${w.error ? "true" : "false"} aria-describedby=${`${id}-hint`} .value=${live(w.typed[s.field])} @input=${onInput}></textarea>`
      : html`<input id=${id} data-field=${s.field} inputmode=${s.inputmode} placeholder=${s.placeholder} autocomplete="off"
          aria-invalid=${w.error ? "true" : "false"} aria-describedby=${`${id}-hint`} .value=${live(w.typed[s.field])} @input=${onInput} @keydown=${onKey}>`;
    render(html`${head}<section class="wizard" data-step=${w.step + 1}>
      <p class="count">Step ${w.step + 1} of ${STEPS.length}</p>
      ${unsafeSVG(jawsSvg(s.field, s.hint))}
      <div class=${w.error ? "field bad" : "field"}>
        <label for=${id}>${s.label}${s.opt ? html` <span class="opt">${s.opt}</span>` : nothing}</label>
        ${field}
        <p class="hint" id=${`${id}-hint`}>${s.hint}</p>
        ${w.error ? html`<p class="error" role="alert">${w.error}</p>` : nothing}
      </div>
      <div class="nav">
        ${w.step > 0 ? html`<button type="button" class="btn" data-act="back" @click=${() => set(back(w))}>Back</button>` : nothing}
        <span class="spacer"></span>
        ${s.skippable ? html`<button type="button" class="btn" data-act="skip" @click=${() => go(skip)}>Skip</button>` : nothing}
        <button type="button" class="btn cap" data-act="next" @click=${() => go(next)}>Next</button>
      </div>
    </section>`, page.root);
  };
  draw();
}

/** The numbers and the notes worth a second look, as /print/'s calculator showed them. */
export function resultNumbers(r: Calibrated, design: Design): TemplateResult {
  const mm = (x: number) => `${x.toFixed(2)} mm`;
  return html`<table class="kv"><tbody>
      <tr><th>Pitch</th><td class="mono">${mm(r.pitch_mm)} <span class="small">(${r.pitch_raw_mm.toFixed(3)})</span></td></tr>
      <tr><th>Half width</th><td class="mono">${r.half_width_mm !== undefined
        ? html`${mm(r.half_width_mm)} <span class="small">(${r.widths!.n} width${r.widths!.n === 1 ? "" : "s"}, spread ${mm(r.widths!.spread_mm)})</span>`
        : html`<span class="small">the design's ${mm(design.half_width_mm)} (no widths typed)</span>`}</td></tr>
      ${r.rim_mm !== undefined ? html`<tr><th>Rims across</th><td class="mono">${mm(r.rim_mm)} <span class="small">(design ${mm(design.rim_mm)})</span></td></tr>` : nothing}
    </tbody></table>
    ${r.notes.length ? html`<ul class="notes">${r.notes.map((n) => html`<li>${n}</li>`)}</ul>` : nothing}`;
}
