// The calibration wizard's steps, drawn (wizard.ts the logic): the bar of steps, the calipers on the chain (jaws.ts),
// the reading's field, on the first step the rims between the jaws, and beside them the pitch as it is typed, on a
// scale 2% either side of the design's. The result's keys are the page's own (computer.ts, phone.ts).

import { readMm, readWidths, type Calibrated, type Design } from "../print/calibrate";
import { reducedMotion } from "../ui/dom";
import { html, live, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { jawsSvg } from "./jaws";
import { STEPS, back, countRims, halfSoFar, next, pitchSoFar, rimsOf, skip, startWizard, typeIn, type WizardState } from "./wizard";

export interface WizardPage {
  /** Where the wizard is drawn. */
  root: HTMLElement;
  /** The chain's design (the snap-fit preset), once chains.json is in; null if it could not be read. */
  design: () => Design | null;
  /** The result screen: what it saves or shows, under and beside the pitch. */
  result: (r: Calibrated, design: Design, back: TemplateResult) => TemplateResult;
}

/** The scale's ends: the most a card's pitch may be off the design's. */
const SCALE = 0.02;

const mm = (x: number) => x.toFixed(2);

/** The pitch so far and where it is on the scale. */
function pitchRead(pitch: number | null, design: Design): TemplateResult {
  const off = pitch === null ? null : pitch / design.pitch_mm - 1;
  const at = off === null ? 50 : Math.max(1, Math.min(99, 50 + (off / SCALE) * 50));
  return html`<span class="lg">Pitch so far</span><b data-pitch>${pitch === null ? "–" : `${mm(pitch)} mm`}</b>
    <div class=${off !== null && Math.abs(off) > SCALE ? "gauge bad" : "gauge"} aria-hidden="true">${off === null ? nothing : html`<i style=${`left:${at.toFixed(1)}%`}></i>`}</div>
    <div class="ends" aria-hidden="true"><span>−2%</span><span>${mm(design.pitch_mm)}</span><span>+2%</span></div>`;
}

/** Run the wizard in `page.root`. Gives what draws it again, for a result that shows something changed outside it. */
export function runWizard(page: WizardPage): () => void {
  let w = startWizard();
  const set = (to: WizardState, focus = true) => {
    const moved = to.step !== w.step;
    w = to;
    draw();
    if (moved && focus) {
      page.root.querySelector<HTMLElement>("[data-field], [data-result] h2")?.focus({ preventScroll: true });
      const top = page.root.getBoundingClientRect().top;
      if (top < 0 || top > innerHeight / 2) page.root.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
    }
  };
  const go = (f: (w: WizardState, d: Design) => WizardState) => {
    const d = page.design();
    if (d) set(f(w, d));
  };

  const draw = () => {
    const design = page.design();
    if (!design) {
      render(html`<p class="error" role="alert">The chain's design couldn't be loaded. Reload the page.</p>`, page.root);
      return;
    }
    const bar = html`<ol class="bar">${STEPS.map((s, i) => html`<li class=${i === w.step ? "on" : i < w.step ? "done" : ""}
      aria-current=${i === w.step ? "step" : nothing}>${s.tab}</li>`)}</ol>`;
    const backKey = (cls = "btn") => html`<button type="button" class=${cls} data-act="back" @click=${() => set(back(w))}>Back</button>`;
    if (w.result) {
      render(html`${bar}<section class="wizard" data-result>${page.result(w.result, design, backKey("btn plain"))}</section>`, page.root);
      return;
    }
    const s = STEPS[w.step]!, id = `w-${s.field}`;
    const typed = w.typed[s.field], widths = readWidths(w.typed.widths).values;
    const reading = s.field === "widths" ? widths.at(-1) ?? null : readMm(typed);
    const onInput = (ev: Event) => set(typeIn(w, (ev.target as HTMLInputElement | HTMLTextAreaElement).value), false);
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        go(next);
      }
    };
    const invalid = w.error ? "true" : "false";
    const field = s.multiline
      ? html`<textarea id=${id} data-field=${s.field} rows="3" inputmode="decimal" autocomplete="off" aria-invalid=${invalid}
          aria-describedby=${`${id}-hint`} .value=${live(typed)} @input=${onInput}></textarea>`
      : html`<input id=${id} data-field=${s.field} inputmode="decimal" autocomplete="off" aria-invalid=${invalid}
          aria-describedby=${`${id}-hint`} .value=${live(typed)} @input=${onInput} @keydown=${onKey}>`;
    const rims = (by: 1 | -1, label: string, sign: string) =>
      html`<button type="button" data-rims=${sign === "+" ? "more" : "fewer"} aria-label=${label} @click=${() => set(countRims(w, by), false)}>${sign}</button>`;
    render(html`${bar}<section class="wizard" data-step=${w.step + 1}>
      <div class="draw">${unsafeSVG(jawsSvg(s.field, s.hint, rimsOf(w), reading !== null && Number.isFinite(reading) ? reading : null))}</div>
      <div class="in">
        <div class=${w.error ? "field bad" : "field"}>
          <label for=${id}>${s.label}, mm</label>
          <p class="hint small" id=${`${id}-hint`}>${s.hint}</p>
          ${field}
          ${w.error ? html`<p class="error" role="alert">${w.error}</p>` : nothing}
          ${s.field === "outside" ? html`<div class="rims" role="group" aria-label="Rims between the jaws"><span>Rims between the jaws</span><b
            data-count>${rimsOf(w)}</b>${rims(1, "One rim more", "+")}${rims(-1, "One rim fewer", "−")}</div>` : nothing}
        </div>
        <div class="read">${s.field === "widths" ? html`<span class="lg">Half width</span><b>${mm(halfSoFar(w, design))} mm</b><span
          class="small">${widths.length ? "Half the average width." : "The design's half width, until you enter a measurement."}</span>` : pitchRead(pitchSoFar(w, design), design)}</div>
      </div>
      <div class="nav">
        ${w.step > 0 ? backKey() : nothing}
        <span class="spacer"></span>
        ${s.skippable ? html`<button type="button" class="btn" data-act="skip" @click=${() => go(skip)}>Skip</button>` : nothing}
        <button type="button" class="btn cap" data-act="next" @click=${() => go(next)}>Next</button>
      </div>
    </section>`, page.root);
  };
  draw();
  return draw;
}

/** The pitch, large. */
export const resultPitch = (r: Calibrated): TemplateResult =>
  html`<span class="lg">Your chain's pitch</span><div class="n" data-result-pitch>${mm(r.pitch_mm)} mm</div>`;

/** The other numbers, and what is worth a second look. `pins`: the count the result's code sets, if it sets one. */
export function resultNumbers(r: Calibrated, design: Design, pins?: number): TemplateResult {
  const off = (r.pitch_mm / design.pitch_mm - 1) * 100;
  return html`<table class="kv"><tbody>
      <tr><th scope="row">Half width</th><td>${r.half_width_mm !== undefined ? `${mm(r.half_width_mm)} mm` : html`${mm(design.half_width_mm)} mm<small>from the design</small>`}</td></tr>
      ${pins !== undefined ? html`<tr><th scope="row">Pins</th><td data-result-pins>${pins}</td></tr>` : nothing}
      <tr><th scope="row">Difference from the design pitch</th><td>${off < 0 ? "−" : off > 0 ? "+" : ""}${Math.abs(off).toFixed(1)}%</td></tr>
    </tbody></table>
    ${r.notes.length ? html`<ul class="notes">${r.notes.map((n) => html`<li>${n}</li>`)}</ul>` : nothing}`;
}
