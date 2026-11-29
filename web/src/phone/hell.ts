// HELL MODE, the phone page's hidden look (after sketchworx's): black and one colour, red unless another is
// picked, with the hints and explanations gone, for people who know the page. Typing 666 as the pins turns it on
// (and off again; the pin count stays as it was); while it is on, Settings shows a colour menu with Off in it.
// Its look is all in hell.css, under html.hell; the colour is the one variable --hell.

import type { Settings } from "./settings";

/** The pin count that turns HELL MODE on or off instead of being used. */
export const HELL_PINS = 666;

/** The colours on offer: one bold colour on black (sketchworx's accents). */
export const HELL_COLORS = {
  red: "#ff1f1f",
  green: "#1fff3c",
  pink: "#ff2fb4",
  orange: "#ff7a0f",
  yellow: "#ffe81f",
  blue: "#2f7dff",
  purple: "#a53fff",
  white: "#ffffff",
} as const;
export type HellColor = keyof typeof HELL_COLORS;

export function isHellColor(v: unknown): v is HellColor {
  return typeof v === "string" && Object.prototype.hasOwnProperty.call(HELL_COLORS, v);
}

/** Settings with HELL MODE on in `color`, or off (null). On, the live camera shows only the chain;
 * off, a chain-only view goes back to the default, grey (outside debug mode the menu hides it). */
export function withHell(s: Settings, color: HellColor | null): Settings {
  if (color) return { ...s, hell: color, liveView: s.hell ? s.liveView : "chain" };
  return { ...s, hell: null, liveView: s.liveView === "chain" && !s.debug ? "grey" : s.liveView };
}

/** The page in HELL MODE's look, or back in its own. */
export function applyHell(root: HTMLElement, color: HellColor | null): void {
  root.classList.toggle("hell", !!color);
  if (color) root.style.setProperty("--hell", HELL_COLORS[color]);
  else root.style.removeProperty("--hell");
}
