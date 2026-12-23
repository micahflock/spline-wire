// The demo's four things as drawings (drawn.ts moves the chain, the camera and the part over them). Each is drawn once,
// in mm, x right, y down, with the plane the chain lies in as the picture's own: there everything is flat and true to
// scale, so the chain and the part meet the thing's edge exactly. What is behind that plane is drawn by `behind`: the
// ukulele, seen from above, a little down and to the right; the others in perspective, towards a point.

import type { Point } from "../core/types";
import { mix, type Scene } from "./motion";
import { pathOf, svgEl } from "./overlay";
import banister from "./scenes/banister.json";
import dashboard from "./scenes/dashboard.json";
import molding from "./scenes/molding.json";
import ukulele from "./scenes/ukulele.json";

export type ThingKey = "ukulele" | "dashboard" | "banister" | "molding";

export interface Drawing {
  scene: Scene;
  /** A point of the scene (motion.ts) in the picture's mm. */
  flip(p: Point): Point;
  /** A point `depth` mm behind the picture's plane, and the same as a transform. */
  behind(p: Point, depth: number): Point;
  behindBy(depth: number): string;
  /** The thing: what is behind the chain and the part, and its front, which goes over the part's far side. */
  back(g: SVGElement): void;
  front?(g: SVGElement): void;
  /** What a chain on the thing throws its shadow on; none: the table. */
  under?: string;
}

// ---- drawing -------------------------------------------------------------------------------------------------------

const ALL = { x: -3000, y: -3000, width: 6000, height: 6000 };
const f = (n: number) => n.toFixed(1);
const rgb = (hex: string) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
/** `a` to `b`, two hex colours. */
const blend = (a: string, b: string, k: number) => {
  const [p, q] = [rgb(a), rgb(b)];
  return `rgb(${p.map((v, i) => Math.round(mix(v, q[i]!, k))).join()})`;
};
/** The same numbers every time. */
function dice(seed: number): (from: number, to: number) => number {
  let s = seed;
  return (from, to) => mix(from, to, (s = (s * 16807) % 2147483647) / 2147483647);
}
const stops = (...s: [at: number, colour: string, opacity?: number][]) => s.map(([at, c, o]) => `<stop offset="${at}" stop-color="${c}"${o === undefined ? "" : ` stop-opacity="${o}"`}/>`).join("");
/** A gradient from one point of the picture to another. */
const linear = (id: string, a: Point, b: Point, ...s: Parameters<typeof stops>) =>
  `<linearGradient id="d-${id}" gradientUnits="userSpaceOnUse" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}">${stops(...s)}</linearGradient>`;
const radial = (id: string, c: Point, r: number, ...s: Parameters<typeof stops>) =>
  `<radialGradient id="d-${id}" gradientUnits="userSpaceOnUse" cx="${c[0]}" cy="${c[1]}" r="${r}">${stops(...s)}</radialGradient>`;
const defs = (g: SVGElement, inner: string) => { svgEl("defs", {}, g).innerHTML = inner; };
const line = (d: string, stroke: string, width: number, opacity = 1) => ({ d, fill: "none", stroke, "stroke-width": width, opacity, "stroke-linecap": "round", "stroke-linejoin": "round" });

/** The line moved `r` to its right: into the thing, for its edge from left to right. */
function inset(p: readonly Point[], r: number): Point[] {
  return p.map((q, i) => {
    const a = p[Math.max(0, i - 1)]!, b = p[Math.min(p.length - 1, i + 1)]!, l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [q[0] - (b[1] - a[1]) / l * r, q[1] + (b[0] - a[0]) / l * r];
  });
}

/** Perspective: `far` mm from the eye to the picture's plane, everything behind it drawn towards the point `to`. */
function perspective(to: Point, far: number): Pick<Drawing, "behind" | "behindBy"> {
  const s = (depth: number) => far / (far + depth);
  return {
    behind: (p, depth) => [mix(to[0], p[0], s(depth)), mix(to[1], p[1], s(depth))],
    behindBy: (depth) => `translate(${to[0] * (1 - s(depth))} ${to[1] * (1 - s(depth))}) scale(${s(depth)})`,
  };
}

export interface Strip { quad: Point[]; light: number }

/** What is seen of a long thing with `edge` (left to right, or clockwise all round it) as its front end: a strip for each stretch of the edge that
 * faces the eye, with how much light falls on it, -1 to 1. The light comes from the upper left. */
export function strips(edge: readonly Point[], behind: Drawing["behind"], near: number, far: number): Strip[] {
  const out: Strip[] = [];
  for (let i = 0; i < edge.length - 1; i++) {
    const a = edge[i]!, b = edge[i + 1]!, quad = [behind(a, near), behind(b, near), behind(b, far), behind(a, far)];
    const area = quad.reduce((sum, p, j) => sum + p[0] * quad[(j + 1) % 4]![1] - quad[(j + 1) % 4]![0] * p[1], 0);
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]), nx = (b[1] - a[1]) / l, ny = -(b[0] - a[0]) / l;
    if (area < 0) out.push({ quad, light: -0.5 * nx - 0.866 * ny });
  }
  return out;
}
const solidOf = (s: readonly Strip[]) => s.map((q) => pathOf(q.quad, true)).join("");

/** The strips in a paint: `paint` gives the colour for an amount of light. The thin line round each closes the seams. */
function painted(g: SVGElement, s: readonly Strip[], paint: (light: number) => string): void {
  for (const { quad, light } of s) {
    const c = paint(light);
    svgEl("path", { d: pathOf(quad, true), fill: c, stroke: c, "stroke-width": 0.35 }, g);
  }
}

/** Long grain on what is seen of a long thing: streaks from its front end away from the eye. */
function streaks(g: SVGElement, edge: readonly Point[], behind: Drawing["behind"], n: number, deep: number, seed: number, dark: string, light: string): void {
  const at = dice(seed), paths: Record<string, string> = {};
  for (let i = 0; i < n; i++) {
    const k = at(0, edge.length - 2), j = Math.floor(k), p: Point = [mix(edge[j]![0], edge[j + 1]![0], k - j), mix(edge[j]![1], edge[j + 1]![1], k - j)];
    const from = at(0, 1) < 0.4 ? 0 : at(0, deep * 0.6), to = from + at(deep * 0.1, deep * 0.6), key = `${at(0, 1) < 0.7 ? dark : light} ${[0.5, 0.9, 1.5][Math.floor(at(0, 2.99))]} ${[0.1, 0.18][Math.floor(at(0, 1.99))]}`;
    paths[key] = `${paths[key] ?? ""}${pathOf([behind(p, from), behind(p, to)])}`;
  }
  for (const key in paths) {
    const [colour, width, opacity] = key.split(" ");
    svgEl("path", line(paths[key]!, colour!, Number(width), Number(opacity)), g);
  }
}

/** Growth rings on a cut end, round `pith`, inside the shape `clip` names. */
function rings(g: SVGElement, clip: string, pith: Point, from: number, to: number, step: number, seed: number, colour: string): void {
  const at = dice(seed), inside = svgEl("g", { "clip-path": `url(#d-${clip})`, fill: "none", stroke: colour }, g);
  for (let r = from; r < to; r += step * at(0.75, 1.25)) {
    const turn = at(-9, 9);
    svgEl("ellipse", { cx: pith[0], cy: pith[1], rx: f(r * 1.05), ry: f(r * 0.97), transform: `rotate(${f(turn)} ${pith[0]} ${pith[1]})`, "stroke-width": f(at(0.8, 2.1)), opacity: at(0.2, 0.5).toFixed(2) }, inside);
    svgEl("ellipse", { cx: pith[0], cy: pith[1], rx: f(r * 1.05 - 1.5), ry: f(r * 0.97 - 1.5), transform: `rotate(${f(turn)} ${pith[0]} ${pith[1]})`, "stroke-width": 1.6, opacity: 0.09 }, inside);
  }
  let rays = "";
  for (let i = 0; i < 46; i++) {
    const a = at(0, 2 * Math.PI), r = at(from + 8, to), l = at(5, 18);
    rays += `M${f(pith[0] + r * Math.cos(a))} ${f(pith[1] + r * Math.sin(a))}L${f(pith[0] + (r + l) * Math.cos(a))} ${f(pith[1] + (r + l) * Math.sin(a))}`;
  }
  svgEl("path", { d: rays, "stroke-width": 0.35, opacity: 0.3 }, inside);
}

/** The scene's points for a thing whose top is measured (stored turned half round), and its edge from left to right. */
const turned = (p: Point): Point => [-p[0], p[1]];
const across = (s: Scene): Point[] => s.edge.map(turned).reverse();
const sceneOf = (s: unknown, view: Pick<Scene, "width" | "look"> & Partial<Scene>): Scene => ({ ...(s as Scene), ...view });

// ---- the ukulele, from above: the light comes from the upper left, so shadows fall to the lower right ----------------

function drawUkulele(): Drawing {
  const scene = sceneOf(ukulele, { width: 329, look: [14, 27] }), flip = (p: Point): Point => [p[0], -p[1]];
  return {
    scene, flip,
    behind: (p, d) => [p[0] + 0.12 * d, p[1] + 0.36 * d], behindBy: (d) => `translate(${0.12 * d} ${0.36 * d})`,
    back(uke) {
      const body = pathOf((ukulele.body as Point[]).map(flip), true);
      defs(uke, `<linearGradient id="d-koa" x1="0" y1="0" x2="0.25" y2="1">${stops([0, "#dba35c"], [0.55, "#c0813f"], [1, "#96592a"])}</linearGradient>
        <radialGradient id="d-hole">${stops([0, "#1a0d07"], [0.8, "#2b170d"], [1, "#4a2917"])}</radialGradient><clipPath id="d-body"><path d="${body}"/></clipPath>`);
      for (const [d, o] of [[14, 0.07], [10, 0.09], [6, 0.12], [3, 0.16]]) svgEl("path", { d: body, transform: `translate(${d} ${d})`, opacity: o! }, uke);
      svgEl("rect", { x: 228, y: -12, width: 260, height: 38, opacity: 0.16 }, uke);
      svgEl("path", { d: body, fill: "url(#d-koa)" }, uke);
      const wood = svgEl("g", { "clip-path": "url(#d-body)", fill: "none" }, uke), at = dice(11);
      for (let i = 0; i < 70; i++) {
        const y = at(-88, 88), x = at(-20, 100), a = at(-2, 2);
        svgEl("path", { d: `M${f(x)} ${f(y)}c40 ${f(a)} 70 ${f(-a)} ${f(at(90, 210))} ${f(a)}`, stroke: at(0, 1) > 0.35 ? "#6e3d18" : "#f0c080", "stroke-width": f(at(0.4, 2)), opacity: at(0.1, 0.32).toFixed(2) }, wood);
      }
      for (const [stroke, w, o] of [["#5b3216", 13, 0.25], ["#5b3216", 7, 0.22], ["#f3e8cd", 5, 1], ["#8b5a30", 1.2, 1]] as const) svgEl("path", { d: body, stroke, "stroke-width": w, opacity: o }, wood);
      svgEl("circle", { cx: 152, cy: 0, r: 27.5, fill: "none", stroke: "#f3e8cd", "stroke-width": 2.2 }, uke);
      svgEl("circle", { cx: 152, cy: 0, r: 23, fill: "url(#d-hole)" }, uke);
      svgEl("rect", { x: 61, y: -27, width: 16, height: 60, rx: 4, opacity: 0.25 }, uke);
      svgEl("rect", { x: 58, y: -30, width: 16, height: 60, rx: 4, fill: "#2f1b12" }, uke);
      svgEl("rect", { x: 65, y: -22, width: 2.4, height: 44, fill: "#f4efe2" }, uke);
      svgEl("rect", { x: 183, y: -16, width: 300, height: 38, opacity: 0.22 }, uke);
      svgEl("rect", { x: 181, y: -19, width: 300, height: 38, fill: "#33201a" }, uke);
      for (let x = 192, gap = 9.2; x < 440; x += gap, gap *= 1.059) svgEl("path", { d: `M${f(x)} -19V19`, stroke: "#d9d9d4", "stroke-width": 1.3 }, uke);
      for (const y of [-13.5, -4.5, 4.5, 13.5]) {
        svgEl("path", { d: `M66 ${y * 1.05 + 1.6}L480 ${y * 0.8 + 1.6}`, stroke: "#000", "stroke-width": 0.8, opacity: 0.25 }, uke);
        svgEl("path", { d: `M66 ${y * 1.05}L480 ${y * 0.8}`, stroke: "#faf8f0", "stroke-width": 0.9 }, uke);
      }
    },
  };
}

// ---- the banister: the rail's cut end, the rail and its balusters going away to the upper right -----------------------

function drawBanister(): Drawing {
  const scene = sceneOf(banister, { width: 300, look: [-14, 10] }), edge = across(scene), view = perspective([235, -215], 760), { behind } = view;
  const end = pathOf([...edge, [50, 76], [-50, 76]], true), seen = strips(edge, behind, 0, 1700), solid = solidOf(seen);
  return {
    scene, flip: turned, ...view, under: solid,
    back(g) {
      defs(g, `${linear("wall", [-150, -110], [170, 150], [0, "#c6d1cf"], [0.55, "#afbdbb"], [1, "#94a4a3"])}
        ${linear("post", [-17, 0], [17, 0], [0, "#fbfaf6"], [0.7, "#efede6"], [1, "#dedbd2"])}${linear("post-top", [0, 84], [0, 150], [0, "#3c3a36", 0.5], [0.35, "#3c3a36", 0.2], [1, "#3c3a36", 0])}
        ${linear("away", [40, -20], [190, -160], [0, "#2a1506", 0], [1, "#2a1506", 0.38])}`);
      svgEl("rect", { ...ALL, fill: "url(#d-wall)" }, g);
      // A window's light on the wall.
      for (const [a, o] of [[0, 0.1], [5, 0.1]] as const) svgEl("path", { d: `M${-150 + a} -120L${-78 - a} -120L${-28 - a} 140L${-100 + a} 140Z`, fill: "#fff", opacity: o }, g);
      for (let k = 11; k >= 0; k--) {
        const z = 46 + 118 * k, post = svgEl("g", {}, g), side = [[17, 84], [17, 700]].map((p) => p as Point);
        svgEl("path", { d: pathOf([behind(side[0]!, z), behind(side[1]!, z), behind(side[1]!, z + 34), behind(side[0]!, z + 34)], true), fill: blend("#b4b0a6", "#a3aaa8", k / 11) }, post);
        const near = svgEl("g", { transform: view.behindBy(z) }, post);
        svgEl("rect", { x: -17, y: 84, width: 34, height: 620, fill: "url(#d-post)" }, near);
        svgEl("rect", { x: -17, y: 84, width: 34, height: 70, fill: "url(#d-post-top)" }, near);
        svgEl("path", line("M-16.4 86V700", "#fff", 0.8, 0.8), near);
      }
      // The fillet the balusters are nailed to.
      svgEl("path", { d: pathOf([behind([20, 76], 14), behind([20, 88], 14), behind([20, 88], 1700), behind([20, 76], 1700)], true), fill: "#9d998f" }, g);
      svgEl("rect", { x: -20, y: 74, width: 40, height: 14, fill: "#dcd9d0", transform: view.behindBy(14) }, g);
      painted(g, seen, (l) => l > 0.55 ? blend("#c98a48", "#e2ad69", (l - 0.55) / 0.45) : blend("#6f3f18", "#c98a48", Math.max(0, (l + 0.75) / 1.3)));
      streaks(g, edge.slice(8), behind, 120, 900, 5, "#5a2f10", "#f3cd92");
      // The polish: the crest's shine, and less light further off.
      const shine = strips(edge, behind, 0, 1700).filter((s) => s.light > 0.955);
      svgEl("path", { d: solidOf(shine), fill: "#fff1d6", opacity: 0.2 }, g);
      svgEl("path", { d: solid, fill: "url(#d-away)" }, g);
    },
    front(g) {
      defs(g, `<clipPath id="d-end"><path d="${end}"/></clipPath>${radial("cut", [-14, 14], 118, [0, "#efc78e"], [0.6, "#dca867"], [1, "#bf8746"])}`);
      svgEl("path", { d: end, fill: "url(#d-cut)" }, g);
      rings(g, "end", [22, 96], 8, 150, 5.6, 23, "#8a5220");
      const cut = svgEl("g", { "clip-path": "url(#d-end)", fill: "none" }, g);
      svgEl("path", { d: end, stroke: "#6b3c14", "stroke-width": 7, opacity: 0.14 }, cut);
      svgEl("path", { d: end, stroke: "#6b3c14", "stroke-width": 3, opacity: 0.2 }, cut);
      svgEl("path", line(pathOf(edge.slice(4, -4)), "#ffe9c4", 1.6, 0.75), cut);
    },
  };
}

// ---- the molding: a painted length of it on a workbench, its cut end towards the eye ----------------------------------

function drawMolding(): Drawing {
  const scene = sceneOf(molding, { over: true, width: 270, look: [-14, 5] }), edge = across(scene), view = perspective([70, -330], 760), { behind } = view;
  const left = edge[0]!, right = edge[edge.length - 1]!, end = pathOf([...edge, [right[0], 78], [left[0], 78]], true);
  const whole = [[left[0], 78] as Point, ...edge, [right[0], 78] as Point], seen = strips(whole, behind, 0, 1500), solid = solidOf(seen);
  return {
    scene, flip: turned, ...view, under: solid,
    back(g) {
      defs(g, `${linear("bench", [-200, -80], [120, 160], [0, "#cdb08a"], [1, "#b08f66"])}${linear("dim", [0, 40], [30, -150], [0, "#3d3a35", 0], [1, "#3d3a35", 0.3])}`);
      svgEl("rect", { ...ALL, fill: "url(#d-bench)" }, g);
      const at = dice(31);
      let grain = "", seams = "";
      for (let i = 0; i < 150; i++) {
        const p: Point = [at(-420, 420), 78], from = at(-330, 500);
        grain += pathOf([behind(p, from), behind(p, from + at(60, 420))]);
      }
      for (let x = -372; x < 400; x += 96) seams += pathOf([behind([x, 78], -400), behind([x, 78], 1500)]);
      svgEl("path", line(grain, "#7d5a34", 0.6, 0.22), g);
      svgEl("path", line(seams, "#5f4325", 1, 0.55), g);
      // Its shadow on the bench, to the right and in front.
      for (const [d, o] of [[26, 0.08], [19, 0.1], [12, 0.13], [6, 0.18]] as const) {
        const [x, y] = [right[0], 78];
        svgEl("path", { d: pathOf([[left[0] + d, y], [left[0] + d, y + d * 0.45], [x + d, y + d * 0.45], behind([x + d * 1.5, y], 1500), behind([x, y], 1500), [x, y]], true), opacity: o }, g);
      }
      painted(g, seen, (l) => l > 0.5 ? blend("#e4e1d9", "#fffefa", (l - 0.5) / 0.5) : blend("#8f8b84", "#e4e1d9", Math.max(0, (l + 0.6) / 1.1)));
      svgEl("path", { d: solid, fill: "url(#d-dim)" }, g);
    },
    front(g) {
      defs(g, `<clipPath id="d-pine"><path d="${end}"/></clipPath>${linear("saw", [-150, -10], [20, 90], [0, "#f3d7a6"], [0.6, "#e6c086"], [1, "#d3a466"])}`);
      svgEl("path", { d: end, fill: "url(#d-saw)" }, g);
      rings(g, "pine", [-96, 250], 150, 330, 7.5, 41, "#b07a3c");
      const cut = svgEl("g", { "clip-path": "url(#d-pine)", fill: "none" }, g);
      // The saw's marks, a darker rim and the paint's edge.
      let saw = "";
      for (let x = -260; x < 60; x += 5.3) saw += `M${f(x)} 90l46 -120`;
      svgEl("path", { d: saw, stroke: "#8a5a26", "stroke-width": 0.5, opacity: 0.12 }, cut);
      svgEl("path", { d: end, stroke: "#8a5a26", "stroke-width": 6, opacity: 0.14 }, cut);
      svgEl("path", line(pathOf(whole), "#fdfcf8", 2.2), cut);
      svgEl("path", line(pathOf(inset(edge, 1.3)), "#8a5a26", 0.5, 0.5), cut);
    },
  };
}

// ---- the dashboard: the hood over the gauges, from the driver's seat --------------------------------------------------

/** A gauge: its bezel, its scale from lower left to lower right, its needle. */
function gauge(g: SVGElement, c: Point, r: number, marks: readonly string[], needle: number, red = 2): void {
  const on = (a: number, d: number): Point => [c[0] + d * Math.cos(a), c[1] + d * Math.sin(a)], turn = (k: number) => mix(140, 400, k) * Math.PI / 180, n = marks.length - 1;
  svgEl("circle", { cx: c[0], cy: c[1], r, fill: "url(#d-chrome)" }, g);
  svgEl("circle", { cx: c[0], cy: c[1], r: r - 2.2, fill: "#0a0b0c" }, g);
  svgEl("circle", { cx: c[0], cy: c[1], r: r - 3, fill: "url(#d-dial)" }, g);
  let long = "", short = "";
  for (let i = 0; i <= n * 4; i++) {
    const a = turn(i / (n * 4)), d = pathOf([on(a, r - 5), on(a, r - (i % 4 ? 8.5 : 11.5))]);
    if (i % 4) short += d;
    else long += d;
  }
  svgEl("path", { ...line(short, "#c9c9c4", 0.55), "stroke-linecap": "butt" }, g);
  svgEl("path", { ...line(long, "#f7f6f1", 1.15), "stroke-linecap": "butt" }, g);
  if (red < 1) svgEl("path", { ...line(pathOf(Array.from({ length: 12 }, (_, i) => on(turn(mix(red, 1, i / 11)), r - 4.6))), "#ef3b22", 1.8), "stroke-linecap": "butt" }, g);
  marks.forEach((m, i) => {
    const p = on(turn(i / n), r - 16.5);
    svgEl("text", { x: f(p[0]), y: f(p[1] + 1.9), fill: "#efeee8", "font-size": 5.4, "text-anchor": "middle", style: "font-family:var(--f-ui);font-weight:600" }, g).textContent = m;
  });
  const a = turn(needle), side = (d: number, w: number): Point[] => [[on(a, d)[0] - w * Math.sin(a), on(a, d)[1] + w * Math.cos(a)], [on(a, d)[0] + w * Math.sin(a), on(a, d)[1] - w * Math.cos(a)]];
  const [n1, n2] = side(-7, 1.5), [n3, n4] = side(r - 8, 0.4), hand = pathOf([n1!, n2!, n4!, n3!], true);
  svgEl("path", { d: hand, transform: "translate(1.4 1.8)", opacity: 0.5 }, g);
  svgEl("path", { d: hand, fill: "#ff4a26" }, g);
  svgEl("circle", { cx: c[0], cy: c[1], r: 5.4, fill: "url(#d-hub)" }, g);
  // The glass.
  svgEl("path", { d: `M${f(c[0] - r * 0.78)} ${f(c[1] - r * 0.3)}A${f(r * 0.84)} ${f(r * 0.84)} 0 0 1 ${f(c[0] + r * 0.5)} ${f(c[1] - r * 0.67)}A${f(r * 1.3)} ${f(r * 1.3)} 0 0 0 ${f(c[0] - r * 0.78)} ${f(c[1] - r * 0.3)}Z`, fill: "#fff", opacity: 0.09 }, g);
}

function drawDashboard(): Drawing {
  const scene = sceneOf(dashboard, { width: 350, look: [16, 8] }), hood = across(scene), view = perspective([-40, -84], 700), { behind } = view;
  // The hood, and the dashboard going on to both sides of it.
  const first = hood[0]!, last = hood[hood.length - 1]!, edge: Point[] = [[-900, first[1] + 8], ...hood, [900, last[1] + 8]];
  const DEEP = 430, seen = strips(edge, behind, 0, DEEP), solid = solidOf(seen), rear = edge.map((p) => behind(p, DEEP));
  return {
    scene, flip: turned, ...view, under: solid,
    back(g) {
      defs(g, `${linear("sky", [0, -190], [0, -84], [0, "#b9d0dc"], [1, "#edf0ea"])}${linear("ground", [0, -84], [0, -20], [0, "#c9cbc2"], [1, "#a5a69f"])}
        ${linear("bonnet", [0, -58], [0, 40], [0, "#93a9b5"], [0.25, "#748b98"], [1, "#4c5f6b"])}${linear("frit", [0, -40], [0, 34], [0, "#1c1d1e"], [1, "#2c2d2e"])}
        ${linear("haze", [0, 30], [0, -60], [0, "#2f2a23", 0], [0.75, "#2f2a23", 0.16], [1, "#2f2a23", 0.4])}${linear("glare", [60, -110], [150, 20], [0, "#fff", 0.3], [1, "#fff", 0])}`);
      // The road ahead, out of focus: sky, trees, the ground, the car's own hood.
      svgEl("rect", { ...ALL, fill: "url(#d-sky)" }, g);
      const at = dice(17);
      for (const [colour, y, tall, o] of [["#a9b9ac", -90, 9, 0.7], ["#8fa294", -86, 6, 0.8]] as const) {
        let d = "M-400 -80";
        for (let x = -400; x < 400; x += 22) d += `Q${x + 11} ${f(y - at(0.4, 2) * tall)} ${x + 22} ${f(y - at(0, 0.6) * tall)}`;
        svgEl("path", { d: `${d}V-70H-400Z`, fill: colour, opacity: o }, g);
      }
      svgEl("rect", { x: -3000, y: -84, width: 6000, height: 3000, fill: "url(#d-ground)" }, g);
      svgEl("path", { d: "M-330 60C-300 -30 -190 -56 -40 -58S220 -34 260 60Z", fill: "url(#d-bonnet)" }, g);
      svgEl("path", line("M-262 -8C-210 -42 -120 -53 -40 -54S140 -42 190 -10", "#fff", 1.4, 0.35), g);
      svgEl("path", { d: "M70 -200L130 -200L250 60L160 60Z", fill: "url(#d-glare)" }, g);
      // The glass's black border, along the back of the dashboard.
      svgEl("path", line(pathOf(rear), "#1f2021", 9), g);
      svgEl("path", { ...line(pathOf(rear.map((p) => [p[0], p[1] - 6] as Point)), "#1f2021", 1.6, 0.8), "stroke-dasharray": "0 2.6" }, g);
      painted(g, seen, (l) => l > 0.6 ? blend("#a89a86", "#cbbfac", (l - 0.6) / 0.4) : blend("#5f554a", "#a89a86", Math.max(0, (l + 0.4) / 1)));
      svgEl("path", { d: solid, fill: "url(#d-haze)" }, g);
      // The defroster's slot, the seam and its stitches.
      const over = (depth: number) => pathOf(edge.map((p) => behind(p, depth)));
      svgEl("path", line(over(372), "#2b2722", 2.6, 0.75), g);
      svgEl("path", line(over(26), "#4d443a", 0.9, 0.7), g);
      for (const d of [20, 32]) {
        svgEl("path", { ...line(over(d), "#4d443a", 0.9, 0.5), "stroke-dasharray": "2.6 1.7", transform: "translate(.3 .5)" }, g);
        svgEl("path", { ...line(over(d), "#efe5d2", 0.7), "stroke-dasharray": "2.6 1.7" }, g);
      }
    },
    front(g) {
      const LIP = 11, lip = inset(edge, LIP), under = lip.filter((p) => p[0] > -121 && p[0] < 113), a = under[0]!, b = under[under.length - 1]!;
      const well = `${pathOf(under)}L${f(b[0] + 3)} 104Q${f(b[0] + 3)} 114 ${f(b[0] - 8)} 114H${f(a[0] + 8)}Q${f(a[0] - 3)} 114 ${f(a[0] - 3)} 104Z`;
      const C: Point = [-14, 296], R = 180;
      defs(g, `${linear("panel", [0, 60], [0, 150], [0, "#93866f"], [1, "#6f6555"])}${linear("lip", [-160, 0], [170, 60], [0, "#c5b8a4"], [0.45, "#b3a591"], [1, "#857a69"])}
        ${linear("cave", [0, 10], [0, 114], [0, "#0b0b0b"], [0.5, "#1d1c1b"], [1, "#33302c"])}<clipPath id="d-well"><path d="${well}"/></clipPath>
        <linearGradient id="d-chrome" x1="0" y1="0" x2="1" y2="1">${stops([0, "#fdfdfb"], [0.35, "#a5a7a8"], [0.6, "#5d6062"], [1, "#d7d9d9"])}</linearGradient>
        <radialGradient id="d-dial" cy=".42">${stops([0, "#2a2d31"], [0.75, "#15171a"], [1, "#0b0c0e"])}</radialGradient>
        <radialGradient id="d-hub" cx=".35" cy=".3">${stops([0, "#6b6e72"], [0.5, "#26282b"], [1, "#0c0d0e"])}</radialGradient>
        ${radial("wheel", C, R + 14, [(R - 14) / (R + 14), "#101112"], [(R - 5) / (R + 14), "#2c2e31"], [(R + 5) / (R + 14), "#3f4246"], [1, "#131415"])}`);
      svgEl("path", { d: `${pathOf(edge)}V500H-900Z`, fill: "url(#d-panel)" }, g);
      // The air vents in the wings.
      for (const x of [-186, 184]) {
        svgEl("rect", { x: x - 40, y: 110, width: 80, height: 32, rx: 7, fill: "url(#d-chrome)" }, g);
        svgEl("rect", { x: x - 38.4, y: 111.6, width: 76.8, height: 28.8, rx: 5.6, fill: "#141414" }, g);
        for (let y = 116; y < 140; y += 5) svgEl("rect", { x: x - 37, y, width: 74, height: 2.1, rx: 1, fill: "#3b3935" }, g);
      }
      svgEl("path", { d: well, fill: "url(#d-cave)" }, g);
      const inside = svgEl("g", { "clip-path": "url(#d-well)" }, g);
      gauge(inside, [-60, 63], 40, ["0", "1", "2", "3", "4", "5", "6", "7", "8"], 0.12, 0.8);
      gauge(inside, [38, 62], 44, ["0", "20", "40", "60", "80", "100", "120", "140"], 0.36);
      // What the hood keeps dark, and the well's rim.
      for (const [w, o] of [[34, 0.16], [20, 0.2], [9, 0.3]] as const) svgEl("path", line(pathOf(under), "#000", w, o), inside);
      svgEl("path", line(well, "#4a4238", 1.4), g);
      svgEl("path", { d: pathOf([...edge, ...lip.slice().reverse()], true), fill: "url(#d-lip)" }, g);
      svgEl("path", line(pathOf(lip), "#3a332a", 1.2, 0.65), g);
      svgEl("path", line(pathOf(inset(edge, LIP - 2)), "#5c5144", 2.6, 0.3), g);
      svgEl("path", line(pathOf(inset(edge, 1.1)), "#efe6d5", 1.5, 0.7), g);
      // The steering wheel, nearest of all.
      const rim = { cx: C[0], cy: C[1], r: R, fill: "none" };
      for (const [d, o] of [[10, 0.12], [6, 0.18]] as const) svgEl("circle", { ...rim, stroke: "#000", "stroke-width": 28, opacity: o, transform: `translate(${d * 0.7} ${d})` }, g);
      svgEl("circle", { ...rim, stroke: "url(#d-wheel)", "stroke-width": 28 }, g);
      svgEl("circle", { ...rim, r: R + 6.5, stroke: "#8b9096", "stroke-width": 1.8, opacity: 0.35 }, g);
      svgEl("circle", { ...rim, r: R - 7, stroke: "#c9b48e", "stroke-width": 0.8, opacity: 0.75, "stroke-dasharray": "3 2" }, g);
    },
  };
}

export const DRAW: Record<ThingKey, () => Drawing> = { ukulele: drawUkulele, dashboard: drawDashboard, banister: drawBanister, molding: drawMolding };
