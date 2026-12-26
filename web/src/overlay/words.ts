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

export const PROBLEM_WORDS: Record<Exclude<Problem, "pins-fewer" | "pins-extra">, Say> = {
  "no-chain": { title: "Point the camera at the chain", detail: "" },
  "pins-missing": { title: "Some rims can't be read", detail: "Shade the chain with your hand to block glare, and keep the whole chain in view." },
  "at-edge": { title: "Keep the chain away from the edges", detail: "Move back a little, or center it." },
  "too-far": { title: "Move closer", detail: "Let the chain fill more of the view." },
  "tilted": { title: "Tilted too far", detail: "Hold the phone a little flatter." },
  "moving": { title: "Hold still", detail: "" },
  "blurred": { title: "Too blurry", detail: "Hold the phone steadier, or move back a little so the camera can focus." },
  "glare": { title: "Glare from the phone's light", detail: "Move the phone to one side, or turn the light off." },
};

/** The count in view is steady and not the one set (coach.ts): which to change, or what else it can be. Pins is
 * on the page under the view, which a tap round the picture closes. */
export function countWords(found: number, set: number): Say {
  const change = `If the chain has ${found} pins, tap outside the picture and set Pins to ${found}.`;
  return { title: `${found} pins found, but Pins is set to ${set}`,
    detail: `${change} ${found < set ? "Otherwise, shade the chain with your hand to block glare." : "Otherwise, move the chain away from anything beside its ends."}` };
}

/** The glare's detail while the arrow over the chain shows the way. */
export const GLARE_ARROW_DETAIL = "Move the phone the way the arrow points, and keep the camera aimed at the chain.";

/** The tilt's detail while the arrow over the chain shows the way. */
export const ARROW_DETAIL = "Move the phone the way the arrow points.";

export interface SayContext {
  /** The measuring engine has loaded: before that nothing is analysed. */
  engineReady: boolean;
}

/** The message for a coach state. */
export function sayFor(state: CoachState, ctx: SayContext): Say {
  if (!ctx.engineReady) return { title: "Getting the measuring engine ready…", detail: "You can already take a photo with the button." };
  switch (state.phase) {
    case "capture":
    case "captured":
      return { title: "Taking the photo…", detail: "Keep still for a moment." };
    case "steady":
      return { title: "Hold still…", detail: "" };
    case "searching":
      return PROBLEM_WORDS["no-chain"];
    case "adjusting":
      // A problem is shown only once it has lasted (coach.ts PROBLEM_MS): until then, nothing new to say.
      if (!state.problems[0]) return { title: "Hold still…", detail: "" };
      if (state.problems[0] === "tilted" && state.arrow) return { title: PROBLEM_WORDS.tilted.title, detail: ARROW_DETAIL };
      if (state.problems[0] === "glare" && state.arrow) return { title: PROBLEM_WORDS.glare.title, detail: GLARE_ARROW_DETAIL };
      if (state.problems[0] === "pins-fewer" || state.problems[0] === "pins-extra") return countWords(state.pinsFound, state.pinsExpected);
      return PROBLEM_WORDS[state.problems[0]];
  }
}

/** "11/13", pins found of the chain's (shown top right, the found number green): "0/13" before a chain is seen,
 *  nothing before the first frame is read. */
export function pinsText(state: CoachState): string {
  if (state.pinsExpected <= 0) return "";
  return `${state.phase === "searching" ? 0 : state.pinsFound}/${state.pinsExpected}`;
}
