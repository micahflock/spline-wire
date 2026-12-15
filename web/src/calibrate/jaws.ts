// The wizard's drawings (D37): a straight chain seen from above, black links with a white rim on each head (the
// chain the wizard assumes), and where the caliper jaws go for each step. Drawn to the chain's own proportions (the
// snap-fit link: 13 mm pitch, rims about 6.5 mm across, about 8.9 mm across the chain), fixed colours whatever the
// page's theme, since they show the chain as it is printed.
//
// Pure: an SVG string per step.

import type { Field } from "../print/calibrate";

const W = 420, H = 128;
/** Pixels a millimetre, and the chain's numbers in mm. */
const K = 2.6, PITCH = 13 * K, RIM = 6.5 * K, HEAD = 8.9 * K;
const RIMS = 10;
const X0 = (W - (RIMS - 1) * PITCH) / 2, Y = 68;
const JAW = "#ff5a14";               // the orange the pages measure in (--cap), fixed here as the chain's colours are
const TEXT = "currentColor";

const xs = Array.from({ length: RIMS }, (_, i) => X0 + i * PITCH);

function chain(): string {
  const bar = `<line x1="${xs[0]}" y1="${Y}" x2="${xs.at(-1)}" y2="${Y}" stroke="#3b3b3b" stroke-width="${HEAD * 0.62}" stroke-linecap="round"/>`;
  const heads = xs.map((x) => `<circle cx="${x}" cy="${Y}" r="${HEAD / 2}" fill="#1e1e1e"/>`
    + `<circle cx="${x}" cy="${Y}" r="${RIM / 2 - 1.3}" fill="none" stroke="#fff" stroke-width="2.6"/>`).join("");
  return bar + heads;
}

/** A jaw: a bar across the chain at `x`, from `from` to `to`. */
function jawV(x: number, from: number, to: number): string {
  return `<line x1="${x}" y1="${from}" x2="${x}" y2="${to}" stroke="${JAW}" stroke-width="3"/>`;
}

function dimension(x1: number, x2: number, y: number, label: string): string {
  const a = 5;
  return `<g stroke="${TEXT}" fill="none" stroke-width="1"><line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}"/>`
    + `<path d="M${x1 + a} ${y - a}L${x1} ${y}L${x1 + a} ${y + a}M${x2 - a} ${y - a}L${x2} ${y}L${x2 - a} ${y + a}"/></g>`
    + `<text x="${(x1 + x2) / 2}" y="${y - 7}" text-anchor="middle" fill="${TEXT}" font-size="12" font-family="var(--f-data)">${label}</text>`;
}

function rimNumbers(): string {
  return xs.map((x, i) => `<text x="${x}" y="${Y + HEAD / 2 + 16}" text-anchor="middle" fill="${TEXT}" font-size="11" font-family="var(--f-data)">${i + 1}</text>`).join("");
}

/** The drawing for a step's field, ten rims whatever was typed; `label` is its accessible name. */
export function jawsSvg(field: Field, label: string): string {
  const top = Y - HEAD / 2 - 14, bottom = Y + HEAD / 2 + 4;
  let marks = "";
  switch (field) {
    case "rims":
      marks = rimNumbers() + dimension(xs[0]!, xs.at(-1)!, top - 6, "10 rims");
      break;
    case "outside": {
      const [a, b] = [xs[0]! - RIM / 2, xs.at(-1)! + RIM / 2];
      marks = jawV(a, top, bottom) + jawV(b, top, bottom) + dimension(a, b, top - 6, "outside span");
      break;
    }
    case "inside": {
      const [a, b] = [xs[0]! + RIM / 2, xs.at(-1)! - RIM / 2];
      marks = jawV(a, top + 8, Y) + jawV(b, top + 8, Y) + dimension(a, b, top - 6, "inside span");
      break;
    }
    case "widths": {
      const x = xs[4]!, [a, b] = [Y - HEAD / 2, Y + HEAD / 2];
      marks = `<line x1="${x - 34}" y1="${a}" x2="${x + 34}" y2="${a}" stroke="${JAW}" stroke-width="3"/>`
        + `<line x1="${x - 34}" y1="${b}" x2="${x + 34}" y2="${b}" stroke="${JAW}" stroke-width="3"/>`
        + `<g stroke="${TEXT}" fill="none" stroke-width="1"><line x1="${x + 44}" y1="${a}" x2="${x + 44}" y2="${b}"/></g>`
        + `<text x="${x + 50}" y="${Y + 4}" fill="${TEXT}" font-size="12" font-family="var(--f-data)">width</text>`;
      break;
    }
  }
  return `<svg class="jaws" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">${chain()}${marks}</svg>`;
}
