// The demo beside the page's opening words, on a first visit (setup-view.ts): five things calipers can't measure, a
// shoulder, a dashboard, a canoe's gunwale, a forearm and a moulding, each in four pictures: the chain pressed along
// it, lifted off, photographed with the curve found, and the curve in a sketch with the part made from it, the
// thing itself faded and grey behind.
//
// Everything is drawn in mm at the snap-fit chain's own size: its pins walk the thing's edge a pitch apart, half a
// width off it, as the real one would lie. Pure but for startHero, which runs it.

import type { Point } from "../core/types";
import { chainArt, type ChainLook } from "../drawing/chain-art";

/** The snap-fit chain (data/chain-snap.yaml), written here so the demo is drawn before the presets are in. */
export const HERO_CHAIN = { pitch_mm: 13, half_width_mm: 4.39, contact: "round", fiducial: "ring", fiducial_mm: 8.79, ring_inner_mm: 7.07 } as const satisfies ChainLook;
export const HERO_PINS = 13;

const f = (n: number) => (Math.round(n * 10) / 10).toString();
const xy = (p: Point) => `${f(p[0])} ${f(p[1])}`;

// ---- lines through points -----------------------------------------------------------------------------------------

/** A smooth path through the points (Catmull-Rom, as cubic Béziers). */
function smooth(p: readonly Point[]): string {
  let d = `M${xy(p[0]!)}`;
  for (let i = 0; i < p.length - 1; i++) {
    const b = p[i]!, c = p[i + 1]!, a = p[i - 1] ?? b, e = p[i + 2] ?? c;
    d += `C${xy([b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6])} ${xy([c[0] - (e[0] - b[0]) / 6, c[1] - (e[1] - b[1]) / 6])} ${xy(c)}`;
  }
  return d;
}

/** Points along the same line, `n` for each stretch. */
function dense(p: readonly Point[], n: number): Point[] {
  const out: Point[] = [];
  for (let i = 0; i < p.length - 1; i++) {
    const b = p[i]!, c = p[i + 1]!, a = p[i - 1] ?? b, e = p[i + 2] ?? c;
    const at = (j: 0 | 1, s: number) => 0.5 * (2 * b[j] + (c[j] - a[j]) * s + (2 * a[j] - 5 * b[j] + 4 * c[j] - e[j]) * s * s
      + (3 * b[j] - a[j] - 3 * c[j] + e[j]) * s ** 3);
    for (let k = 0; k < n; k++) out.push([at(0, k / n), at(1, k / n)]);
  }
  return out;
}

/** The line moved `r` to its left as drawn: off the thing, for a line running left to right along its top. */
function offsetBy(p: readonly Point[], r: number): Point[] {
  return p.map((q, i) => {
    const a = p[Math.max(0, i - 1)]!, b = p[Math.min(p.length - 1, i + 1)]!, l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [q[0] + (b[1] - a[1]) / l * r, q[1] - (b[0] - a[0]) / l * r];
  });
}

/** The chain laid along `edge` from x = `from`: its pins, and the point of the edge each touches. */
export function layChain(edge: readonly Point[], from: number): { pins: Point[]; touch: Point[] } {
  const e = dense(edge, 800), line = offsetBy(e, HERO_CHAIN.half_width_mm);
  let i = line.findIndex((p) => p[0] >= from);
  const pins = [line[i]!], touch = [e[i]!];
  while (pins.length < HERO_PINS && ++i < line.length) {
    const last = pins[pins.length - 1]!, p = line[i]!;
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) < HERO_CHAIN.pitch_mm) continue;
    pins.push(p);
    touch.push(e[i]!);
  }
  return { pins, touch };
}

/** A part `r` mm thick that follows the curve. */
function plate(p: readonly Point[], r: number): string {
  const e = dense(p, 40);
  return `M${[...e, ...offsetBy(e, r).reverse()].map(xy).join("L")}Z`;
}

// ---- the things ---------------------------------------------------------------------------------------------------

type Box = readonly [x: number, y: number, w: number, h: number];

interface Thing {
  name: string;
  /** What is made to fit it. */
  makes: string;
  /** The edge the chain is pressed on, from above, left to right, mm, y down. */
  edge: readonly Point[];
  /** Where along it the chain starts, x. */
  from: number;
  view?: Box;
  /** The thing, given its edge as a path. */
  draw(edge: string): string;
  /** The part's outline, from the curve measured. */
  part(curve: readonly Point[]): string;
}

const BODY = "#8792a0", BODY_LINE = "#5e6875", DASH = "#59616a", DASH_LINE = "#33383e", WOOD = "#cbb08a", WOOD_LINE = "#8a7351";
const VIEW: Box = [0, 0, 196, 110];
const line = (d: string, colour: string, width: number) => `<path d="${d}" fill="none" stroke="${colour}" stroke-width="${width}" stroke-linecap="round"/>`;

const GUNWALE: readonly Point[] = [[111, 47], [106, 37], [106, 27], [113, 20], [125, 17], [138, 19], [146, 27], [146, 38], [140, 47]];
const FOREARM: readonly Point[] = [[-12, 36], [16, 27], [42, 25], [70, 29], [96, 37], [120, 45], [140, 48], [158, 46], [178, 40], [200, 37]];

export const THINGS: readonly Thing[] = [
  {
    name: "Shoulder", makes: "armour", from: 41,
    edge: [[33, -8], [35, 8], [44, 20], [60, 27], [80, 30], [100, 31], [118, 34], [133, 42], [143, 55], [149, 72], [152, 92], [153, 118]],
    draw: (e) => `<path d="${e}H-6V-8Z" fill="${BODY}"/>` + line("M121 116C122 104 119 94 112 86", BODY_LINE, 1.6)
      + line("M-6 44C14 44 34 42 62 34", BODY_LINE, 1.4) + line(e, BODY_LINE, 1),
    part: (p) => plate(p, 7),
  },
  {
    name: "Dashboard", makes: "a gauge pod", from: 20,
    edge: [[-10, 84], [14, 80], [38, 74], [60, 65], [80, 58], [102, 56], [120, 62], [133, 74], [142, 90], [148, 108], [152, 126]],
    draw: (e) => line("M-6 62L36 -8", "#a9c3cf", 4) + line("M132 104L176 84", DASH_LINE, 9) + line("M160 46L190 116", "#24282d", 9)
      + `<path d="${e}H-10Z" fill="${DASH}"/>` + line(e, DASH_LINE, 1.2) + line("M118 82L128 92M112 88L122 98M106 94L116 104", DASH_LINE, 2.4)
      + line("M-6 98C30 94 60 86 92 76", DASH_LINE, 1.2),
    // The pod's foot along the dashboard, and the gauge's ring on it.
    part: (p) => plate(p, 5) + "M36 45a21 21 0 1 0 42 0a21 21 0 1 0 -42 0ZM41 45a16 16 0 1 1 32 0a16 16 0 1 1 -32 0Z",
  },
  {
    name: "Canoe", makes: "a drink holder", from: 68, view: [-16, -4, 228, 128],
    edge: [[42, 136], [64, 122], [80, 110], [94, 96], [105, 79], [111, 62], ...GUNWALE],
    // The water, the hull in section and its gunwale.
    draw: () => `<path d="M104 92C120 89 132 95 148 92S196 89 232 92V130H84Z" fill="#a9cbdc"/>`
      + `<path d="M42 136L64 122C88 106 110 84 111 47H127C127 84 106 112 78 136Z" fill="#a83a2c" stroke="#74251a" stroke-width="1"/>`
      + `<path d="${smooth(GUNWALE)}Z" fill="#b98a55" stroke="#7a5830" stroke-width="1"/>`,
    // The hook over the gunwale, the cup and the arm between them.
    part: (p) => plate(p, 5) + "M16 28H21V84H77V28H82V90H16ZM82 44H105V53H82Z",
  },
  {
    name: "Forearm", makes: "a brace", from: 18, view: [0, -11, 246, 138], edge: FOREARM,
    draw: () => `<path d="${smooth([...FOREARM, [218, 41], [230, 51], [234, 66], [231, 83], [219, 95], [200, 99], [180, 95], [161, 86], [140, 82],
      [112, 85], [78, 94], [40, 101], [-12, 98]])}Z" fill="${BODY}" stroke="${BODY_LINE}" stroke-width="1.2"/>`
      + line("M232 74C224 72 216 73 210 77M229 87C222 84 214 85 208 88", BODY_LINE, 1.6)
      + `<path d="${smooth([[160, 68], [176, 60], [194, 58], [209, 63], [214, 71], [208, 78], [194, 77], [180, 80]])}" fill="${BODY}" stroke="${BODY_LINE}"`
      + ` stroke-width="1.6" stroke-linecap="round"/>` + line("M12 66C40 61 70 61 98 65", BODY_LINE, 1.2),
    part: (p) => plate(p, 5),
  },
  {
    name: "Moulding", makes: "a matching piece", from: 31,
    edge: [[14, 79], [31, 80], [44, 78], [54, 73], [61, 65], [66, 55], [73, 46], [84, 41], [95, 42], [104, 49], [110, 58], [117, 69], [128, 75],
      [139, 73], [150, 65], [166, 59], [184, 58]],
    draw: (e) => `<path d="${e}V104H14Z" fill="${WOOD}" stroke="${WOOD_LINE}" stroke-width="1"/>`
      + line("M22 92C60 88 120 96 176 88M22 99C70 95 130 101 176 97", "#b3966c", 1),
    part: (p) => `${smooth(p)}V104H${f(p[0]![0])}Z`,
  },
];

// ---- the four pictures --------------------------------------------------------------------------------------------

export const HERO_STEPS = ["Wrap", "Lift off", "Photograph", "Into CAD"] as const;

const curve = (p: readonly Point[]) => `<path d="${smooth(p)}" fill="none" stroke="var(--curve)" stroke-width="2"/>`
  + p.map((q) => `<circle cx="${f(q[0])}" cy="${f(q[1])}" r="2" fill="var(--curve)"/>`).join("");

/** The sketch's grid, 10 mm. */
function grid([x, y, w, h]: Box): string {
  let d = "";
  for (let i = Math.ceil(x / 10) * 10; i <= x + w; i += 10) d += `M${i} ${y}V${y + h}`;
  for (let i = Math.ceil(y / 10) * 10; i <= y + h; i += 10) d += `M${x} ${i}H${x + w}`;
  return `<path d="${d}" stroke="var(--rule)" stroke-width=".5"/>`;
}

/** One thing's four pictures, in HERO_STEPS' order, as SVGs. */
export function heroFrames(t: Thing): string[] {
  const view = t.view ?? VIEW, [x, y, w, h] = view;
  const svg = (inner: string, label: string) => `<svg viewBox="${view.join(" ")}" role="img" aria-label="${label}">${inner}</svg>`;
  const what = t.name.toLowerCase();
  const { pins, touch } = layChain(t.edge, t.from);
  // Lifted off: in the middle of the picture.
  const xs = pins.map((p) => p[0]), ys = pins.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const dx = x + w / 2 - (x0 + x1) / 2, dy = y + h / 2 - (y0 + y1) / 2;
  const moved = (p: readonly Point[]): Point[] => p.map((q) => [q[0] + dx, q[1] + dy]);
  const off = moved(pins), chain = chainArt(HERO_CHAIN, off, 1);
  // The camera's corners round it, and a ring on every pin found.
  const [l, r, u, d] = [x0 + dx - 9, x1 + dx + 9, Math.max(y + 2, y0 + dy - 9), Math.min(y + h - 2, y1 + dy + 9)];
  const corners = `<path d="M${f(l)} ${f(u + 11)}V${f(u)}H${f(l + 11)}M${f(r - 11)} ${f(u)}H${f(r)}V${f(u + 11)}M${f(r)} ${f(d - 11)}V${f(d)}H${f(r - 11)}`
    + `M${f(l + 11)} ${f(d)}H${f(l)}V${f(d - 11)}" fill="none" stroke="var(--cap)" stroke-width="2"/>`;
  const found = off.map((p) => `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="6.4" fill="none" stroke="var(--link)" stroke-width="1.1"/>`).join("");
  const thing = t.draw(smooth(t.edge));
  return [
    svg(thing + chainArt(HERO_CHAIN, pins, 1), `The chain pressed along a ${what}`),
    svg(chain, `The chain lifted off, holding the ${what}'s shape`),
    svg(chain + found + corners + curve(moved(touch)), `The phone's camera over the chain: every pin found, and the ${what}'s curve along it`),
    svg(`${grid(view)}<g class="ghost">${thing}</g><path d="${t.part(touch)}" fill="var(--curve)" fill-opacity=".16" stroke="var(--curve)" stroke-opacity=".55" stroke-width=".9"/>${curve(touch)}`,
      `The ${what}'s curve in a sketch, with ${t.makes} drawn from it over the faded ${what}`),
  ];
}

// ---- running it ---------------------------------------------------------------------------------------------------

/** How long each picture stays. */
const STEP_MS = 1800;

/** Run the demo in `root` (setup-view.ts helloView: the things' keys, the picture, its caption and the steps) until
 * it leaves the page: each thing in turn, or only the one picked. With reduced motion, its last picture, still. */
export function startHero(root: HTMLElement, reduced: boolean): void {
  const part = (s: string) => root.querySelector<HTMLElement>(`[data-hero="${s}"]`)!;
  const keys = [...root.querySelectorAll<HTMLButtonElement>("[data-thing]")], steps = [...part("steps").children];
  const made: string[][] = [];
  const first = reduced ? HERO_STEPS.length - 1 : 0;
  let thing = 0, step = first, picked = false, timer = 0;
  const show = () => {
    const t = THINGS[thing]!;
    part("picture").innerHTML = (made[thing] ??= heroFrames(t))[step]!;
    part("makes").textContent = `${t.name} → ${t.makes}`;
    keys.forEach((k, i) => k.setAttribute("aria-pressed", String(i === thing)));
    steps.forEach((s, i) => { s.className = i === step ? "on" : i < step ? "done" : ""; });
  };
  const run = () => {
    clearInterval(timer);
    show();
    if (reduced) return;
    timer = window.setInterval(() => {
      if (!root.isConnected) return clearInterval(timer);
      step = (step + 1) % HERO_STEPS.length;
      if (step === 0 && !picked) thing = (thing + 1) % THINGS.length;
      show();
    }, STEP_MS);
  };
  keys.forEach((k, i) => k.addEventListener("click", () => {
    [thing, step, picked] = [i, first, true];
    run();
  }));
  run();
}
