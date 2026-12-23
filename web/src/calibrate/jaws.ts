// The wizard's drawings (D37, D39): the snap-fit chain seen from above, drawn to its link's own outline, and the
// calipers (calipers.ts) on it where they go: the faces that touch in orange, the display showing what is typed, blank
// until then. Both are drawn to scale, in mm. The calipers keep one size, so that their display can be read: with more
// rims than fit beside it, the chain and the opening are drawn smaller. Fixed colours whatever the page's theme, since
// they show a printed chain and steel.
//
// Pure: an SVG string per step.

import { HERO_CHAIN } from "../opening/motion";
import { calipers, CALIPERS_DEFS, JAWS } from "./calipers";
import type { Reading } from "./wizard";

const W = 480, H = 192;
const PITCH = HERO_CHAIN.pitch_mm, RIM = HERO_CHAIN.fiducial_mm / 2, HOLE = HERO_CHAIN.ring_inner_mm / 2;
/** More rims than this and their numbers run into each other. */
const NUMBERED = 16;
/** The room left of the calipers and right of their wheel, mm. */
const MARGIN = 4.5;

const f = (n: number) => (Math.round(n * 100) / 100).toString();

/** The link from above (models/snap-link.stl.gz), mm: x from its head to the next one, y down. Its arm's top is level
 * with the head, then steps down steeply, across, to the sleeve under the next head; the corner beside it is open. */
const ARM = { top: "M0 -2.5H4.27L8.42 1.66L8.34 2.5H0Z", slope: "M4.27 -2.5H7.64L11.5 1.36L10.14 1.46L8.42 1.66Z", foot: "M8.42 1.66L10.14 1.46L11.5 1.36V2.5H8.34Z" };

const CHAIN_DEFS = `<linearGradient id="cal-rim" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".55" stop-color="#f4f4f1"/><stop offset="1" stop-color="#d5d5cf"/></linearGradient>`
  + `<linearGradient id="cal-hole" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#151517"/><stop offset=".3" stop-color="#28282b"/><stop offset="1" stop-color="#36363a"/></linearGradient>`
  + `<g id="cal-arm" stroke="#5d5d61" stroke-width=".1" stroke-linejoin="round"><path d="${ARM.top}" fill="#2f2f32"/><path d="${ARM.slope}" fill="#1d1d20"/><path d="${ARM.foot}" fill="#121214"/></g>`
  + `<g id="cal-head-top"><circle r="${RIM}" fill="url(#cal-rim)" stroke="#77776f" stroke-width=".14"/><circle r="${HOLE}" fill="url(#cal-hole)" stroke="#8f8f88" stroke-width=".14"/></g>`;

/** `n` pins of the chain laid straight from the point (x, y), to the right or, turned, down the picture. In mm. */
function chain(n: number, x: number, y: number, turned = false): string {
  const at = Array.from({ length: n }, (_, k) => (turned ? [x, y + k * PITCH] : [x + k * PITCH, y]) as [number, number]);
  const each = (id: string, pins: typeof at, turn = "") => pins.map(([a, b]) => `<use href="#${id}" transform="translate(${f(a)} ${f(b)})${turn}"/>`).join("");
  const [x1, y1] = at.at(-1)!;
  // The chain is 13 mm tall, so its shadow falls well clear of it.
  return `<g transform="translate(1.7 2.5)" opacity=".4" filter="url(#cal-soft)"><path d="M${f(x)} ${f(y)}L${f(x1)} ${f(y1)}" stroke="#000" stroke-width="5"/>`
    + `${at.map(([a, b]) => `<circle cx="${f(a)}" cy="${f(b)}" r="${RIM}"/>`).join("")}</g>`
    + each("cal-arm", at.slice(0, -1), turned ? " rotate(90)" : "") + each("cal-head-top", at);
}

/** Where the jaws' faces are for a span, in mm from the first pin: on the rims' outer edges, or on their facing ones. */
export function jawsAt(field: "outside" | "inside", rims: number): [number, number] {
  const last = (rims - 1) * PITCH;
  return field === "outside" ? [-RIM, last + RIM] : [RIM, last - RIM];
}

/** The stretches of the jaws that touch, orange. `y`: the middle of the contact. */
const touch = (faces: readonly [number, number], y: number, half: number, width: number) => {
  const d = faces.map((x) => `M${f(x)} ${f(y - half)}V${f(y + half)}`).join("");
  return `<g fill="none" stroke="#ff5a14" stroke-linecap="round"><path d="${d}" stroke-width="${f(3 * width)}" opacity=".28"/><path d="${d}" stroke-width="${f(width)}"/></g>`;
};

/** The calipers along the chain: the large jaws outside the end rims below the beam, or the small ones between them above it. */
function span(field: "outside" | "inside", rims: number, reading: number | null): string {
  const large = field === "outside", [a, b] = jawsAt(field, rims);
  // The calipers' size: what 10 rims leave room for. A longer opening is drawn as long as that one.
  const [a10, b10] = jawsAt("outside", 10), room = b10 - a10;
  const c = W / (room + JAWS.left + JAWS.right + 2 * MARGIN), k = Math.min(1, room / (b - a)), open = (b - a) * k;
  // The middle of the chain, from the beam's top edge, and the calipers' own place in the picture.
  const y = large ? 50 : -17.6, top = large ? 23 : 30.5, x0 = JAWS.left + MARGIN, face = large ? 0 : JAWS.small;
  const numbers = rims <= NUMBERED ? Array.from({ length: rims }, (_, i) =>
    `<text x="${f((x0 + face + (i * PITCH - a) * k) * c)}" y="${f((top + (large ? 60.7 : -24.6)) * c)}">${i + 1}</text>`).join("") : "";
  return `<g transform="scale(${f(c)}) translate(${f(x0)} ${f(top)})"><g transform="translate(${f(face - a * k)} ${y}) scale(${k.toFixed(4)})">${chain(rims, 0, 0)}</g>`
    + `${calipers(open, reading, k)}${touch([face, face + open], y, large ? 3.6 : 2.2, 1)}</g>`
    + `<g data-part="rims" text-anchor="middle" font-size="11" font-weight="500" fill="#33332f">${numbers}</g>`;
}

/** The large jaws across the chain at a joint, where it is widest: nearer, the chain running under the beam. */
function across(reading: number | null): string {
  const c = 2.8, x0 = 35, top = 10.2, y = 49;
  return `<g transform="scale(${c}) translate(${x0} ${top})">${chain(7, RIM, y - 5 * PITCH, true)}${calipers(2 * HERO_CHAIN.half_width_mm, reading)}`
    + `${touch([0, 2 * HERO_CHAIN.half_width_mm], y, 3.6, 0.9)}</g>`;
}

/** The drawing for a step: `rims` between the jaws, `reading` what is typed (null for none); `label` is its accessible name. */
export function jawsSvg(field: Reading, label: string, rims: number, reading: number | null): string {
  return `<svg class="jaws" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}"><defs>${CALIPERS_DEFS}${CHAIN_DEFS}</defs>`
    + `${field === "widths" ? across(reading) : span(field, rims, reading)}</svg>`;
}
