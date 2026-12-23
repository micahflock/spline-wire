// The wizard's drawings (D37, D39): the snap-fit chain laid straight, seen from above and drawn to its own
// proportions (drawing/chain-art.ts), and the calipers on it where they go: the faces that touch in orange, the
// screen showing what is typed. They follow the number of rims between the jaws. Fixed colours whatever the page's
// theme, since they show a printed chain and steel.
//
// Pure: an SVG string per step.

import type { Point } from "../core/types";
import { chainArt } from "../drawing/chain-art";
import { HERO_CHAIN } from "../opening/motion";
import type { Reading } from "./wizard";

const W = 480, H = 176;
const PITCH = HERO_CHAIN.pitch_mm, RIM = HERO_CHAIN.fiducial_mm / 2;
const STEEL = "#e4e4e1", LINE = 'stroke="#55554f" stroke-width="1"', TOUCH = 'stroke="#ff5a14" stroke-width="3.5"';
/** More rims than this and their numbers run into each other. */
const NUMBERED = 16;

const f = (n: number) => (Math.round(n * 10) / 10).toString();
const straight = (n: number, s: number, x0: number, y: number) => Array.from({ length: n }, (_, k): Point => [x0 + k * PITCH * s, y]);

const chain = (n: number, s: number, x0: number, y: number) =>
  `<g style="--ca-link:#1e1e1e;--ca-low:#3b3b3b;--ca-mark:#fff">${chainArt(HERO_CHAIN, straight(n, s, x0, y), s)}</g>`;

/** The calipers' screen, with a reading in mm on it. */
function screen(x: number, y: number, reading: number | null): string {
  return `<rect x="${f(x)}" y="${f(y)}" width="74" height="26" rx="2" fill="#b9c4ac" ${LINE}/>`
    + `<text x="${f(x + 68)}" y="${f(y + 18)}" text-anchor="end" font-size="14" fill="#151515">${(reading ?? 0).toFixed(2)}</text>`;
}

/** Where the jaws' faces are for a span, in mm from the first pin: on the rims' outer edges, or on their facing ones. */
export function jawsAt(field: "outside" | "inside", rims: number): [number, number] {
  const last = (rims - 1) * PITCH;
  return field === "outside" ? [-RIM, last + RIM] : [RIM, last - RIM];
}

/** The calipers along the chain: the big jaws outside the end rims, or the small ones between them. */
function span(field: "outside" | "inside", rims: number, reading: number | null): string {
  const big = field === "outside", s = Math.min(2.75, 330 / ((rims - 1) * PITCH + 2 * RIM)), y = 132;
  const x0 = 200 - ((rims - 1) * PITCH * s) / 2, [a, b] = jawsAt(field, rims).map((x) => x0 + x * s) as [number, number];
  // The big jaws reach past the rims' middle; the small ones' points stop just past it.
  const tip = y + (big ? RIM * s + 4 : 3), wide = big ? 18 : 10, shoulder = big ? 88 : 96, face = big ? 2 * RIM * s + 6 : 12;
  const jaw = (x: number, out: 1 | -1) => `<path d="M${f(x)} 36V${f(tip)}H${f(x + out * 5)}L${f(x + out * wide)} ${shoulder}V36Z" fill="${STEEL}" ${LINE}/>`
    + `<path d="M${f(x)} ${f(tip - face)}V${f(tip)}" ${TOUCH}/>`;
  const left = big ? a - 18 : a, head = b - (big ? 0 : 10);
  return `<rect x="${f(left)}" y="26" width="${f(470 - left)}" height="20" fill="${STEEL}" ${LINE}/>${chain(rims, s, x0, y)}`
    + jaw(a, big ? -1 : 1) + jaw(b, big ? 1 : -1)
    + `<rect x="${f(head)}" y="16" width="92" height="40" rx="3" fill="#d0d0cb" ${LINE}/>${screen(head + 9, 23, reading)}`
    + (rims <= NUMBERED ? straight(rims, s, x0, y).map(([x], i) => `<text x="${f(x)}" y="166" text-anchor="middle" font-size="11" fill="#33332f">${i + 1}</text>`).join("") : "");
}

/** The big jaws across the chain at a joint, where it is widest. */
function across(reading: number | null): string {
  const s = 7.5, y = 88, x = 180, r = HERO_CHAIN.half_width_mm * s;
  const jaw = (way: 1 | -1) => `<path d="M388 ${f(y + way * r)}H${x - 14}V${f(y + way * (r + 7))}L${x + 30} ${f(y + way * (r + 20))}H388Z" fill="${STEEL}" ${LINE}/>`;
  return `${chain(5, s, x - 2 * PITCH * s, y)}<rect x="376" y="4" width="20" height="168" fill="${STEEL}" ${LINE}/>${jaw(-1)}${jaw(1)}`
    + `<path d="M${x - 14} ${f(y - r)}H${x + 34}M${x - 14} ${f(y + r)}H${x + 34}" ${TOUCH}/>${screen(400, 75, reading)}`;
}

/** The drawing for a step: `rims` between the jaws, `reading` what is typed (null for none); `label` is its accessible name. */
export function jawsSvg(field: Reading, label: string, rims: number, reading: number | null): string {
  return `<svg class="jaws" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">${field === "widths" ? across(reading) : span(field, rims, reading)}</svg>`;
}
