// The demo as drawings: a shaded SVG for each thing (things.ts) that moves as the shot says (motion.ts).

import type { Point } from "../core/types";
import { HERO_CHAIN, HERO_PINS, T, clamp, ease, mix, moment } from "./motion";
import { pathOf, phoneOverlay, set, svgEl } from "./overlay";
import { DRAW, strips, type Drawing, type ThingKey } from "./things";

const HALF = HERO_CHAIN.half_width_mm, BLUE = "#2456f0";
const ALL = { x: -3000, y: -3000, width: 6000, height: 6000 };

/** What the drawings share, in an SVG of its own: what a hidden drawing defines may count for nothing in the others. */
const DEFS = `<linearGradient id="d-table" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#efede8"/><stop offset="1" stop-color="#d3d0c9"/></linearGradient>
<radialGradient id="d-head" cx=".36" cy=".3" r=".8"><stop offset="0" stop-color="#4b4d52"/><stop offset=".6" stop-color="#222327"/><stop offset="1" stop-color="#111214"/></radialGradient>
<linearGradient id="d-arm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3a3c41"/><stop offset="1" stop-color="#121316"/></linearGradient>`;

/** The sketch's paper: a line every 10 mm, a stronger one every 50. Lines, not a pattern, which browsers draw as a tile
 * whose size they round to pixels, so that its lines jitter while the view zooms. */
const GRID = 400;
const lines = (step: number, but = 0) => {
  let d = "";
  for (let v = -GRID; v <= GRID; v += step) if (!but || v % but) d += `M${v} ${-GRID}V${GRID}M${-GRID} ${v}H${GRID}`;
  return d;
};

const move = (e: Element, p: Point, more = "") => set(e, "transform", `translate(${p[0]} ${p[1]})${more}`);
const show = (e: Element, k: number) => {
  set(e, "opacity", String(k));
  set(e, "visibility", k > 0 ? "visible" : "hidden");
};
const blend = (a: number[], b: number[], k: number) => `rgb(${a.map((v, i) => Math.round(mix(v, b[i]!, k))).join()})`;

const SHADES = 12;
/** A closed line, its first point again at the end, running clockwise in the picture, or the other way for a hole. */
function clockwise(ring: readonly Point[], on: boolean): Point[] {
  const p = [...ring, ring[0]!], area = p.slice(1).reduce((sum, b, i) => sum + p[i]![0] * b[1] - b[0] * p[i]![1], 0);
  return area > 0 === on ? p : p.reverse();
}

/** The chain: its links' shadow on the table, then the arms, then the heads and rims. */
function drawChain(svg: SVGElement): { group: SVGElement; pose(pins: readonly Point[], z: number, table: number): string } {
  const group = svgEl("g", {}, svg), line = { fill: "none", stroke: "#000", "stroke-linecap": "round", "stroke-linejoin": "round" };
  const near = svgEl("path", { ...line, "stroke-width": 8 }, group), soft = svgEl("path", { ...line, "stroke-width": 12 }, group);
  const arms = Array.from({ length: HERO_PINS - 1 }, () => {
    const g = svgEl("g", {}, group);
    svgEl("rect", { x: 0, y: -2.6, width: HERO_CHAIN.pitch_mm, height: 5.2, fill: "url(#d-arm)" }, g);
    svgEl("path", { d: "M4.2 -2.6L8.3 2.6", stroke: "#5b5e65", "stroke-width": 0.5 }, g);
    return g;
  });
  const heads = Array.from({ length: HERO_PINS }, () => {
    const g = svgEl("g", {}, group);
    svgEl("circle", { r: HALF + 0.25, fill: "#0c0d0f" }, g);
    svgEl("circle", { r: HALF - 0.45, fill: "url(#d-head)", stroke: "#f6f6f2", "stroke-width": 0.95 }, g);
    svgEl("path", { d: "M-3.9 1.4A4.1 4.1 0 0 0 3.2 2.6", fill: "none", stroke: "#b9b9b3", "stroke-width": 0.5 }, g);
    return g;
  });
  return {
    group,
    pose(p, z, table) {
      const d = pathOf(p), lift = 1.6 + z * 0.55;
      set(near, "d", d);
      set(soft, "d", d);
      show(near, (0.3 - z * 0.008) * table);
      show(soft, 0.12 * table);
      move(near, [lift, lift]);
      move(soft, [lift * 1.7, lift * 1.7]);
      heads.forEach((g, i) => move(g, p[i]!));
      arms.forEach((g, i) => move(g, p[i]!, ` rotate(${Math.atan2(p[i + 1]![1] - p[i]![1], p[i + 1]![0] - p[i]![0]) * 180 / Math.PI})`));
      return d;
    },
  };
}

/** One thing's shot in an SVG of its own. `alone`: its end leads back to its start; else another thing's is laid over it.
 *
 * What fades is one group at one opacity, never its pieces each at their own: through those, half faded, one would see
 * what they cover. */
function drawShot(box: Element, key: ThingKey): { layer: HTMLElement; draw(t: number, alone: boolean): void } {
  const layer = box.appendChild(document.createElement("div")), svg = svgEl("svg", { "aria-hidden": "true" }, layer), it: Drawing = DRAW[key](), s = it.scene;
  if (it.under) svgEl("defs", {}, svg).innerHTML = `<clipPath id="d-under-${key}"><path d="${it.under}"/></clipPath>`;
  svgEl("rect", { ...ALL, fill: "url(#d-table)" }, svg);
  const loops = s.part.map((ring, i) => clockwise(ring.map(it.flip), i === 0)), outline = { d: loops.map((ring) => pathOf(ring)).join(""), "fill-rule": "evenodd" };

  const thing = svgEl("g", {}, svg);
  it.back(thing);
  // The shadows on a thing in its own shape: the chain's, and the part's.
  const round = { fill: "none", stroke: "#000", "stroke-linecap": "round", "stroke-linejoin": "round" }, under: Record<string, string> = it.under ? { "clip-path": `url(#d-under-${key})` } : {};
  const cling = svgEl("g", under, thing), clings = [[10, 9, 0.3], [24, 12, 0.14]].map(([d, w, o]) => svgEl("path", { ...round, transform: it.behindBy(d!), "stroke-width": w!, opacity: o! }, cling));
  const contact = svgEl("g", under, thing);
  for (const [d, w] of [[5, 5], [13, 11]] as const) svgEl("path", { ...outline, ...round, fill: "#000", transform: it.behindBy(s.height + d), "stroke-width": w, opacity: 0.15 }, contact);
  const front = svgEl("g", { id: `d-front-${key}` }, thing);
  it.front?.(front);

  const paper = svgEl("g", {}, svg);
  svgEl("rect", { ...ALL, fill: "#f5f6f9" }, paper);
  svgEl("path", { class: "grid", d: lines(10, 50), stroke: "#ccd3de", "stroke-width": 0.4 }, paper);
  svgEl("path", { d: lines(50), stroke: "#b3bccb", "stroke-width": 0.7 }, paper);

  // The part: its face stays in the picture's plane, on the curve and level with the thing's front, and it grows away
  // from the eye. Its walls are in SHADES paths, from the darkest to the lightest; the thing's front covers their far side.
  const part = svgEl("g", {}, svg), cast = svgEl("path", outline, part), walls = Array.from({ length: SHADES }, () => svgEl("path", { "stroke-width": 0.35 }, part));
  const cover = svgEl("use", { href: `#d-front-${key}` }, part), face = svgEl("path", outline, part);
  svgEl("path", { ...outline, fill: "none", stroke: "#fff", "stroke-width": 0.7, opacity: 0.35 }, part);
  let built = -1;
  const build = (tall: number) => {
    if (tall === built) return;
    built = tall;
    const d = walls.map(() => "");
    if (tall > 0) for (const ring of loops) for (const w of strips(ring, it.behind, 0, tall)) d[Math.round((w.light + 1) / 2 * (SHADES - 1))] += pathOf(w.quad, true);
    walls.forEach((e, i) => set(e, "d", d[i]!));
  };

  const chain = drawChain(svg);
  // One line from the photo to the sketch, from left to right: it is drawn along the chain, and stays as the photo turns
  // into paper.
  const found = s.curve.map(it.flip), trace = svgEl("g", {}, svg), dots = svgEl("g", {}, trace);
  const curve = svgEl("path", { class: "found", d: pathOf(s.over ? found.reverse() : found), fill: "none", stroke: BLUE, "stroke-width": 1.9, "stroke-linecap": "round", pathLength: 1 }, trace);
  for (const p of s.touch) svgEl("circle", { cx: it.flip(p)[0], cy: it.flip(p)[1], r: 2.4, fill: BLUE }, dots);
  const phone = phoneOverlay(layer);

  return {
    layer,
    draw(t, alone) {
      const m = moment(s, t), late = t >= T.sketch, w = m.width, h = w * 9 / 16, c = it.flip(m.centre), x = c[0] - w / 2, y = c[1] - h / 2;
      set(svg, "viewBox", `${x} ${y} ${w} ${h}`);
      // A thing with a place of its own goes from under the chain as that leaves it for the table. In the end it is there
      // under the paper, which goes.
      const own = !!it.under, gone = own ? ease((t - T.hold - 0.35) / 0.55) : 0, again = alone ? m.out : 0;
      show(thing, late ? (m.fit > 0 ? 1 : 0) : 1 - gone);
      show(paper, late ? 1 - m.fit : m.sketch);
      move(paper, it.flip(m.by));
      show(chain.group, late ? again : 1 - m.sketch);
      const pins = (late ? moment(s, 0) : m).pins.map(it.flip), d = chain.pose(pins, m.z, own ? (late ? 0 : gone) : 1);
      show(cling, own && !late ? clamp(t / T.wrap) ** 2 * (1 - ease((t - T.hold) / 0.5)) : 0);
      for (const e of clings) set(e, "d", d);
      show(contact, own && late ? 1 - again : 0);
      show(trace, late ? 1 - m.fit : clamp(m.curve * 25));
      move(trace, it.flip(m.by));
      set(curve, "stroke-dasharray", late || m.curve >= 1 ? "none" : `${m.curve} 2`);
      show(dots, late ? 1 : m.sketch);
      phone(s, m, (q) => [(it.flip(q)[0] - x) / w * 160, (it.flip(q)[1] - y) / h * 90]);

      const made = late ? m.fill * (1 - again) : 0, tall = s.height * m.up;
      show(part, made);
      if (!made) return;
      build(tall);
      walls.forEach((e, i) => {
        const k = i / (SHADES - 1), c = blend([mix(70, 142, k), mix(94, 167, k), mix(166, 232, k)], [mix(156, 246, k), mix(44, 98, k), mix(2, 34, k)], m.fit);
        set(e, "fill", c);
        set(e, "stroke", c);
      });
      set(face, "fill", blend([158, 181, 240], [255, 104, 40], m.fit));
      show(cover, m.fit);
      show(cast, tall > 0 ? 0.17 * (own ? 1 - m.fit : 1) : 0);
      set(cast, "transform", `translate(${tall * 0.2} ${tall * 0.2}) ${it.behindBy(tall)}`);
    },
  };
}

/** One picture: a thing at a second of its shot. `alone`: the end leads back to this thing's own start. */
export interface Picture { key: ThingKey; t: number; alone?: boolean }

/** Draw them into `box`: call what comes back with the picture to show, and one that comes over it, `k` of the way (at
 * 0 it is only made ready, so that the browser has painted it before it is seen). */
export function drawnDemo(box: Element): (now: Picture, over?: Picture & { k: number }) => void {
  svgEl("defs", {}, svgEl("svg", { "aria-hidden": "true" }, box)).innerHTML = DEFS;
  const shots = new Map<ThingKey, ReturnType<typeof drawShot>>();
  const shot = ({ key, t, alone = false }: Picture) => {
    let s = shots.get(key);
    if (!s) shots.set(key, s = drawShot(box, key));
    s.draw(t, alone);
    return s.layer;
  };
  return (now, over) => {
    const under = shot(now), top = over && over.key !== now.key ? shot(over) : null;
    for (const { layer } of shots.values()) {
      const on = layer === top;
      // By name, not as a style attribute, which the site's security policy refuses; and only where it changes.
      const look = { display: layer === under || on ? "" : "none", zIndex: on ? "1" : "0", opacity: on ? String(over!.k) : "1", willChange: on ? "opacity" : "" };
      for (const k of ["display", "zIndex", "opacity", "willChange"] as const) if (layer.style[k] !== look[k]) layer.style[k] = look[k];
    }
  };
}
