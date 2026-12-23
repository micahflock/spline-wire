// The phone's part of the demo, over either version of it: the camera's frame, a ring on every pin found, the curve
// beside them and the shutter's flash. An SVG over the picture, 160 by 90.

import type { Point } from "../core/types";
import { HERO_CHAIN, HERO_PINS, RIM_Z, type Moment, type Scene } from "./motion";

const NS = "http://www.w3.org/2000/svg";
export function svgEl(name: string, attrs: Record<string, string | number> = {}, parent?: Element): SVGElement {
  const e = document.createElementNS(NS, name) as SVGElement;
  for (const k in attrs) e.setAttribute(k, String(attrs[k]));
  parent?.append(e);
  return e;
}
export const pathOf = (p: readonly Point[], close = false) => `M${p.map((q) => `${q[0].toFixed(2)} ${q[1].toFixed(2)}`).join("L")}${close ? "Z" : ""}`;

/** Where a point in mm, `z` over the table, is in the picture. */
export type ToPicture = (p: Point, z: number) => Point;

/** `curve`: whether the curve found is drawn here too; the drawn demo has it in its own picture. */
export function phoneOverlay(box: Element, curve = true): (s: Scene, m: Moment, at: ToPicture) => void {
  const svg = svgEl("svg", { viewBox: "0 0 160 90", "aria-hidden": "true" }, box), g = svgEl("g", { fill: "none" }, svg);
  const frame = svgEl("path", { stroke: "#ff5a14", "stroke-width": 1 }, g);
  const rings = Array.from({ length: HERO_PINS }, () => svgEl("circle", { stroke: "#12a150", "stroke-width": 0.75 }, g));
  const line = curve ? svgEl("path", { stroke: "#2456f0", "stroke-width": 1.2, "stroke-linecap": "round", class: "found" }, g) : null;
  const white = svgEl("rect", { width: 160, height: 90, fill: "#fff" }, svg);
  return (s, m, at) => {
    const on = m.frame > 0 && m.sketch < 1;
    svg.setAttribute("visibility", on ? "visible" : "hidden");
    if (!on) return;
    white.setAttribute("opacity", String(m.flash));
    g.setAttribute("opacity", String(1 - m.sketch));
    const pins = m.pins.map((q) => at(q, RIM_Z)), found = s.curve.map((q) => at([q[0] + m.by[0], q[1] + m.by[1]], RIM_Z));
    const rim = at([m.pins[0]![0] + HERO_CHAIN.half_width_mm, m.pins[0]![1]], RIM_Z), r = Math.abs(rim[0] - pins[0]![0]);
    const x = [...pins, ...found].map((q) => q[0]), y = [...pins, ...found].map((q) => q[1]), wide = 1 + 0.16 * (1 - m.frame);
    const [x0, x1, y0, y1] = [Math.min(...x), Math.max(...x), Math.min(...y), Math.max(...y)];
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, w = ((x1 - x0) / 2 + 8) * wide, h = ((y1 - y0) / 2 + 8) * wide;
    frame.setAttribute("d", [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => `M${cx + i! * w} ${cy + j! * (h - 7)}V${cy + j! * h}H${cx + i! * (w - 7)}`).join(""));
    rings.forEach((c, i) => {
      const k = m.ring(i), p = pins[i]!;
      c.setAttribute("cx", String(p[0]));
      c.setAttribute("cy", String(p[1]));
      c.setAttribute("r", String(r * (1.75 - 0.4 * k)));
      c.setAttribute("opacity", k > 0 ? "1" : "0");
    });
    const n = Math.round(found.length * m.curve);
    line?.setAttribute("d", n > 1 ? pathOf(found.slice(0, n)) : "");
  };
}
