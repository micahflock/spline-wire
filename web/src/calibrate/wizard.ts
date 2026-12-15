// The calibration wizard (D37; for UI review/FLOW.md, First-run setup): the calculator's measurements
// (src/print/calibrate.ts), one a step, camera-free. On a computer it is /calibrate/, on a phone /phone/calibrate/;
// both draw the same steps (view.ts) and differ only in what the result does (computer.ts, phone.ts).
//
// Pure: the steps, moving between them, and the result.

import { calibrate, type Calibrated, type CalipersText, type Design, type Field } from "../print/calibrate";

export interface Step {
  field: Field;
  /** Today's label and hint on /print/, word for word. */
  label: string;
  /** Shown after the label, as /print/ marked them. */
  opt?: "recommended" | "optional";
  hint: string;
  placeholder: string;
  /** Skip clears the field and goes on: steps 3 and 4. */
  skippable: boolean;
  inputmode: "numeric" | "decimal";
  multiline?: boolean;
}

export const STEPS: readonly Step[] = [
  { field: "rims", label: "Rims spanned", hint: "Lay the chain straight and span several rims: 10 is good.", placeholder: "10",
    skippable: false, inputmode: "numeric" },
  { field: "outside", label: "Outside span, mm", hint: "Outer jaws: from the outer edge of the first rim to the outer edge of the last.",
    placeholder: "125.16", skippable: false, inputmode: "decimal" },
  { field: "inside", label: "Inside span, mm", opt: "recommended",
    hint: "Inner jaws, between the facing edges of the same two rims. With both spans the rims' size drops out.", placeholder: "107.74",
    skippable: true, inputmode: "decimal" },
  { field: "widths", label: "Widths across the chain, mm", opt: "optional",
    hint: "Outer jaws across the chain at its widest (the sleeve or the head) at several joints, one per line. Gives the half width, where the chain touches the object.",
    placeholder: "8.89\n8.91\n8.87", skippable: true, inputmode: "decimal", multiline: true },
];

export const WIZARD_TITLE = "Measure your chain";
export const WIZARD_INTRO = "The pitch, the distance from one pin to the next, is the one number the measurement depends on, and a printer gets it slightly wrong. Measure it once with calipers.";

export interface WizardState {
  /** 0 to 3: the step on show; 4: the result. */
  step: number;
  typed: CalipersText;
  /** The problem with what was typed, on the step whose field it is. */
  error: string | null;
  result: Calibrated | null;
}

export function startWizard(): WizardState {
  return { step: 0, typed: { rims: "10", outside: "", inside: "", widths: "" }, error: null, result: null };
}

export const stepOf = (field: Field): number => STEPS.findIndex((s) => s.field === field);

/** What was typed up to and including step `upTo`, the later fields blank: what the calculator can judge so far. */
function typedTo(typed: CalipersText, upTo: number): CalipersText {
  const out = { ...typed };
  for (const s of STEPS.slice(upTo + 1)) out[s.field] = "";
  return out;
}

/** The field on show changed. */
export function typeIn(w: WizardState, text: string): WizardState {
  const field = STEPS[w.step]?.field;
  return field ? { ...w, typed: { ...w.typed, [field]: text }, error: null } : w;
}

/** Next: on, if what is typed so far holds; else the problem, on the step it is about (an earlier one, such as a
 * miscounted rim the spans give away, is gone back to). After the last step, the result. */
export function next(w: WizardState, design: Design): WizardState {
  if (w.step >= STEPS.length) return w;
  const last = w.step === STEPS.length - 1;
  const r = calibrate(typedTo(w.typed, w.step), design);
  if (!r.ok) {
    const at = stepOf(r.field);
    // A blank field after this step is not this step's problem (the outside span before it is typed).
    if (at <= w.step) return { ...w, step: at, error: r.error, result: null };
  }
  if (!last) return { ...w, step: w.step + 1, error: null };
  return r.ok ? { ...w, step: STEPS.length, error: null, result: r } : w;
}

/** Skip (steps 3 and 4): the field cleared, then on as Next. */
export function skip(w: WizardState, design: Design): WizardState {
  const s = STEPS[w.step];
  if (!s?.skippable) return w;
  return next({ ...w, typed: { ...w.typed, [s.field]: "" } }, design);
}

/** Back a step; from the result, to the last step. */
export function back(w: WizardState): WizardState {
  return w.step === 0 ? w : { ...w, step: w.step - 1, error: null, result: null };
}
