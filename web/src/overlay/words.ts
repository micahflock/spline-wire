// What the camera view says, in a few words a person can act on while holding
// the phone. One line at a time: the coach puts the most important problem
// first, and fixing it often fixes the rest.

import type { CoachState, Problem } from "./types";

export interface Say {
  /** Large, a few words. */
  title: string;
  /** Smaller, optional: why, or how. */
  detail: string;
}

export const PROBLEM_WORDS: Record<Problem, Say> = {
  "no-chain": { title: "Point camera at chain", detail: "" },
  "pins-missing": { title: "Fiducial tracking lost: check for glare", detail: "Or a shadow hides some dots, or part of the chain is out of view." },
  "at-edge": { title: "Keep the chain away from the edges", detail: "Move back a little, or center it." },
  "too-far": { title: "Move closer", detail: "Let the chain fill more of the view." },
  "tilted": { title: "Tilt the phone flatter over the chain", detail: "Look straight down on it." },
  "moving": { title: "Hold still", detail: "" },
  "blurred": { title: "Too blurry", detail: "Hold steadier, or add light: in a dim room any movement smears. Or move back a little to let it focus." },
  "glare": { title: "Light glare: move the phone aside", detail: "The light shines back from the pins right below it. Keep the chain in view." },
};

/** The glare's detail while the arrow over the chain shows the way. */
export const GLARE_ARROW_DETAIL = "Move the phone the way the arrow points, still aiming at the chain.";

/** The tilt's detail while the arrow over the chain shows the way. */
export const ARROW_DETAIL = "Move the phone the way the arrow points.";

export interface SayContext {
  /** The measuring engine has loaded: before that nothing is analysed. */
  engineReady: boolean;
}

/** The message for a coach state. */
export function sayFor(state: CoachState, ctx: SayContext): Say {
  if (!ctx.engineReady) return { title: "Getting the measuring engine ready…", detail: "You can take the photo with the button meanwhile." };
  switch (state.phase) {
    case "capture":
    case "captured":
      return { title: "Taking the photo…", detail: "Keep still for a moment." };
    case "steady":
      return { title: "Hold still…", detail: !state.straighter ? "" : state.arrow ? "Straighter is better: follow the arrow." : "Straighter over the chain is better still." };
    case "searching":
      return PROBLEM_WORDS["no-chain"];
    case "adjusting":
      // A problem is shown only once it has lasted (coach.ts PROBLEM_MS): until then, nothing new to say.
      if (!state.problems[0]) return { title: "Hold still…", detail: "" };
      if (state.problems[0] === "tilted" && state.arrow) return { title: PROBLEM_WORDS.tilted.title, detail: ARROW_DETAIL };
      if (state.problems[0] === "glare" && state.arrow) return { title: PROBLEM_WORDS.glare.title, detail: GLARE_ARROW_DETAIL };
      return PROBLEM_WORDS[state.problems[0]];
  }
}

/** "11/13", pins found of the chain's (shown top right, the found number green): "0/13" before a chain is seen,
 *  nothing before the first frame is read. */
export function pinsText(state: CoachState): string {
  if (state.pinsExpected <= 0) return "";
  return `${state.phase === "searching" ? 0 : state.pinsFound}/${state.pinsExpected}`;
}
