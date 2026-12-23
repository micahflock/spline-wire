// The demo drawn flat: one thing, the ukulele, as a shaded SVG that moves as the live one does (motion.ts). It is there
// from the start, and stays where the live one (live.ts) can't run or runs badly (hero.ts).

import type { Point } from "../core/types";
import { HERO_CHAIN, T, mix, moment, type Scene } from "./motion";
import { pathOf, phoneOverlay, svgEl } from "./overlay";
import ukulele from "./scenes/ukulele.json";

const HALF = HERO_CHAIN.half_width_mm;
// Seen flat, so a little nearer and higher up than the live one's camera.
const SCENE: Scene = { ...(ukulele as unknown as Scene), look: [14, 36] };
const NEARER = 0.94;

const DEFS = `<linearGradient id="d-koa" x1="0" y1="0" x2="0.25" y2="1"><stop offset="0" stop-color="#dba35c"/><stop offset=".55" stop-color="#c0813f"/><stop offset="1" stop-color="#96592a"/></linearGradient>
<radialGradient id="d-hole"><stop offset="0" stop-color="#1a0d07"/><stop offset=".8" stop-color="#2b170d"/><stop offset="1" stop-color="#4a2917"/></radialGradient>
<linearGradient id="d-table" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#efede8"/><stop offset="1" stop-color="#d3d0c9"/></linearGradient>
<radialGradient id="d-head" cx=".36" cy=".3" r=".8"><stop offset="0" stop-color="#4b4d52"/><stop offset=".6" stop-color="#222327"/><stop offset="1" stop-color="#111214"/></radialGradient>
<linearGradient id="d-arm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3a3c41"/><stop offset="1" stop-color="#121316"/></linearGradient>
<pattern id="d-mm" width="50" height="50" patternUnits="userSpaceOnUse"><path d="M10 0V50M20 0V50M30 0V50M40 0V50M0 10H50M0 20H50M0 30H50M0 40H50" stroke="#ccd3de" stroke-width=".4"/><path d="M0 0H50V50H0Z" fill="none" stroke="#b3bccb" stroke-width=".7"/></pattern>`;

const flip = (p: Point): Point => [p[0], -p[1]];
const move = (e: Element, p: Point, more = "") => e.setAttribute("transform", `translate(${p[0]} ${p[1]})${more}`);
const show = (e: Element, k: number) => {
  e.setAttribute("opacity", String(k));
  e.setAttribute("visibility", k > 0 ? "visible" : "hidden");
};
const blend = (a: number[], b: number[], k: number) => `rgb(${a.map((v, i) => Math.round(mix(v, b[i]!, k))).join()})`;

/** The ukulele from above; the light comes from the upper left, so shadows fall to the lower right. */
function drawUkulele(svg: SVGElement): SVGElement {
  const uke = svgEl("g", {}, svg), body = pathOf(SCENE.foot!.map(flip), true);
  for (const [d, o] of [[14, 0.07], [10, 0.09], [6, 0.12], [3, 0.16]]) svgEl("path", { d: body, transform: `translate(${d} ${d})`, opacity: o! }, uke);
  svgEl("rect", { x: 228, y: -12, width: 260, height: 38, opacity: 0.16 }, uke);
  svgEl("path", { d: body, fill: "url(#d-koa)" }, uke);
  const wood = svgEl("g", { "clip-path": "url(#d-body)", fill: "none" }, uke);
  let seed = 11;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 70; i++) {
    const y = -88 + rnd() * 176, x = -20 + rnd() * 120, a = rnd() * 4 - 2;
    svgEl("path", { d: `M${x} ${y}c40 ${a} 70 ${-a} ${90 + rnd() * 120} ${a}`, stroke: rnd() > 0.35 ? "#6e3d18" : "#f0c080", "stroke-width": 0.4 + rnd() * 1.6, opacity: 0.1 + rnd() * 0.22 }, wood);
  }
  for (const [stroke, w, o] of [["#5b3216", 13, 0.25], ["#5b3216", 7, 0.22], ["#f3e8cd", 5, 1], ["#8b5a30", 1.2, 1]] as const) svgEl("path", { d: body, stroke, "stroke-width": w, opacity: o }, wood);
  svgEl("circle", { cx: 152, cy: 0, r: 27.5, fill: "none", stroke: "#f3e8cd", "stroke-width": 2.2 }, uke);
  svgEl("circle", { cx: 152, cy: 0, r: 23, fill: "url(#d-hole)" }, uke);
  svgEl("rect", { x: 61, y: -27, width: 16, height: 60, rx: 4, opacity: 0.25 }, uke);
  svgEl("rect", { x: 58, y: -30, width: 16, height: 60, rx: 4, fill: "#2f1b12" }, uke);
  svgEl("rect", { x: 65, y: -22, width: 2.4, height: 44, fill: "#f4efe2" }, uke);
  svgEl("rect", { x: 183, y: -16, width: 300, height: 38, opacity: 0.22 }, uke);
  svgEl("rect", { x: 181, y: -19, width: 300, height: 38, fill: "#33201a" }, uke);
  for (let x = 192, gap = 9.2; x < 440; x += gap, gap *= 1.059) svgEl("path", { d: `M${x} -19V19`, stroke: "#d9d9d4", "stroke-width": 1.3 }, uke);
  for (const y of [-13.5, -4.5, 4.5, 13.5]) {
    svgEl("path", { d: `M66 ${y * 1.05 + 1.6}L480 ${y * 0.8 + 1.6}`, stroke: "#000", "stroke-width": 0.8, opacity: 0.25 }, uke);
    svgEl("path", { d: `M66 ${y * 1.05}L480 ${y * 0.8}`, stroke: "#faf8f0", "stroke-width": 0.9 }, uke);
  }
  return uke;
}

/** The chain: every link's shadow, then the arms, then the heads and rims. */
function drawChain(svg: SVGElement): { group: SVGElement; pose(pins: readonly Point[], z: number): void } {
  const group = svgEl("g", {}, svg), line = { fill: "none", stroke: "#000", "stroke-linecap": "round", "stroke-linejoin": "round" };
  const near = svgEl("path", { ...line, "stroke-width": 8 }, group), soft = svgEl("path", { ...line, "stroke-width": 12, opacity: 0.12 }, group);
  const arms = SCENE.pins.slice(1).map(() => {
    const g = svgEl("g", {}, group);
    svgEl("rect", { x: 0, y: -2.6, width: HERO_CHAIN.pitch_mm, height: 5.2, fill: "url(#d-arm)" }, g);
    svgEl("path", { d: "M4.2 -2.6L8.3 2.6", stroke: "#5b5e65", "stroke-width": 0.5 }, g);
    return g;
  });
  const heads = SCENE.pins.map(() => {
    const g = svgEl("g", {}, group);
    svgEl("circle", { r: HALF + 0.25, fill: "#0c0d0f" }, g);
    svgEl("circle", { r: HALF - 0.45, fill: "url(#d-head)", stroke: "#f6f6f2", "stroke-width": 0.95 }, g);
    svgEl("path", { d: "M-3.9 1.4A4.1 4.1 0 0 0 3.2 2.6", fill: "none", stroke: "#b9b9b3", "stroke-width": 0.5 }, g);
    return g;
  });
  return {
    group,
    pose(pins, z) {
      const p = pins.map(flip), d = pathOf(p), lift = 1.6 + z * 0.55;
      near.setAttribute("d", d);
      soft.setAttribute("d", d);
      near.setAttribute("opacity", String(0.3 - z * 0.008));
      move(near, [lift, lift]);
      move(soft, [lift * 1.7, lift * 1.7]);
      heads.forEach((g, i) => move(g, p[i]!));
      arms.forEach((g, i) => move(g, p[i]!, ` rotate(${Math.atan2(p[i + 1]![1] - p[i]![1], p[i + 1]![0] - p[i]![0]) * 180 / Math.PI})`));
    },
  };
}

/** Draw it into `box`; call what comes back with the second of the shot to show. */
export function drawnDemo(box: Element): (t: number) => void {
  const svg = svgEl("svg", { "aria-hidden": "true" }, box), all = { x: -2000, y: -2000, width: 4000, height: 4000 };
  svgEl("defs", {}, svg).innerHTML = `${DEFS}<clipPath id="d-body"><path d="${pathOf(SCENE.foot!.map(flip), true)}"/></clipPath>`;
  svgEl("rect", { ...all, fill: "url(#d-table)" }, svg);
  const uke = drawUkulele(svg);
  // The sketch: its grid, the part swept up from its outline, the curve and its points.
  const paper = svgEl("g", {}, svg);
  svgEl("rect", { ...all, fill: "#f5f6f9" }, paper);
  svgEl("rect", { ...all, fill: "url(#d-mm)" }, paper);
  const outline = { d: pathOf(SCENE.part!.map(flip), true) }, N = 14, part = svgEl("g", {}, svg);
  const cast = svgEl("path", { ...outline, opacity: 0.16 }, part), sides = Array.from({ length: N }, () => svgEl("path", outline, part)), face = svgEl("path", outline, part);
  const sketch = svgEl("g", {}, svg);
  svgEl("path", { d: pathOf(SCENE.curve.map(flip)), fill: "none", stroke: "#2456f0", "stroke-width": 2, "stroke-linecap": "round" }, sketch);
  for (const p of SCENE.touch) svgEl("circle", { cx: p[0], cy: -p[1], r: 2.4, fill: "#2456f0" }, sketch);
  const chain = drawChain(svg), phone = phoneOverlay(box);

  return (t) => {
    const m = moment(SCENE, t), late = t >= T.sketch, w = m.width * NEARER, h = w * 9 / 16, x = m.centre[0] - w / 2, y = -m.centre[1] - h / 2;
    svg.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
    show(uke, late ? m.fit : 1);
    for (const e of [paper, sketch]) show(e, late ? 1 - m.fit : m.sketch);
    // At the end the next round's chain comes in, where it will start.
    show(chain.group, late ? m.out : 1 - m.sketch);
    chain.pose(late ? moment(SCENE, 0).pins : m.pins, m.z);
    show(part, late && m.up > 0 ? 1 - m.out : 0);
    const tall = SCENE.height * m.up, raised = (k: number): Point => [-0.12 * tall * k, -0.36 * tall * k];
    sides.forEach((e, i) => {
      move(e, raised(i / N));
      e.setAttribute("fill", blend([98, 124, 196], [196, 62, 8], m.fit));
    });
    move(face, raised(1));
    face.setAttribute("fill", blend([158, 181, 240], [255, 104, 40], m.fit));
    move(cast, [tall * 0.3, tall * 0.3]);
    move(sketch, raised(1));
    phone(SCENE, m, (q) => [(q[0] - x) / w * 160, (-q[1] - y) / h * 90]);
  };
}
