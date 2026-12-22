// The coach (for UI review/FLOW.md, "The coach ticks live"): once a phone has paired and before the
// first curve, the desktop's main area says what to do next on the phone, ticking each step from
// what the phone tells it: its hello (the phone's page is open), its chain message (a card's link or
// a typed pitch, else the design's numbers) and its activity message (the camera open). On the
// ordinary page (D34); never in the Fusion palette.
//
// Pure: the page passes in what it knows (main.ts, coachHtml).

import { fmtMm } from "../pipeline/chainlink";

export interface CoachInput {
  /** The paired phone's name ("" if it hasn't said) and whether its page is open now. */
  phone: { device: string; here: boolean };
  /** The phone's chain: its calibrated pitch, null for the design's numbers, undefined while unknown. */
  chain: { pitch_mm: number } | null | undefined;
  /** The preset's pitch, mm, for the design's numbers. */
  presetPitch: number;
  /** The camera view is open on the phone now. */
  camera: boolean;
}

export type StepState = "done" | "now" | "todo";

export interface CoachStep {
  key: "phone" | "chain" | "photo" | "curve";
  label: string;
  state: StepState;
  text: string;
}

export function coachSteps(i: CoachInput): CoachStep[] {
  const name = i.phone.device || "the phone";
  const phone: CoachStep = i.phone.here
    ? { key: "phone", label: "Phone", state: "done", text: `Paired with ${name}. The splinelink page is open on the phone.` }
    : { key: "phone", label: "Phone", state: "todo", text: `Paired with ${name}. On the phone, open the splinelink page that appeared when you scanned the code.` };
  const chain: CoachStep = i.chain
    ? { key: "chain", label: "Chain", state: "done", text: `Calibrated · pitch ${fmtMm(i.chain.pitch_mm)} mm.` }
    : i.chain === null
      ? { key: "chain", label: "Chain", state: "todo",
        text: `The phone doesn't have your chain's calibration yet, so splinelink is using the design pitch of ${fmtMm(i.presetPitch)} mm. Scan the chain's card with the phone, or enter the pitch in the phone's settings.` }
      : { key: "chain", label: "Chain", state: "todo", text: "The phone hasn't reported which chain it uses yet." };
  const photo: CoachStep = i.camera
    ? { key: "photo", label: "Photo", state: "todo", text: "Hold the phone over the chain at a slight angle. The phone takes the photo automatically." }
    : { key: "photo", label: "Photo", state: "todo", text: "Wrap the chain around the object. Lift the chain off, lay it flat, and tap Scan on the phone." };
  const curve: CoachStep = { key: "curve", label: "Curve", state: "todo", text: "Your curve appears here, ready to bring into CAD." };
  const steps = [phone, chain, photo, curve];
  // What to do now: the photo while the camera is open (the chain is advice, not a gate), else the first step not done.
  const now = i.camera ? photo : steps.find((s) => s.state !== "done");
  if (now) now.state = "now";
  return steps;
}
