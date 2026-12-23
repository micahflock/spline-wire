// The film's motion in the browser (motion.py's, for the drawn and the live 3D versions). mm; x right, y up.
export const PITCH = 13, HALF = 4.39, RIM_Z = 13.05;
export const ease = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * x * (x * (6 * x - 15) + 10); };
export const mix = (a, b, k) => a + (b - a) * k;
export const mix2 = (a, b, k) => [mix(a[0], b[0], k), mix(a[1], b[1], k)];

export function wrap(s, k) {
  const { pins, pivot, away } = s, n = pins.length - 1, th = [];
  for (let i = 0; i < n; i++) {
    let a = Math.atan2(pins[i + 1][1] - pins[i][1], pins[i + 1][0] - pins[i][0]);
    if (i) a += 2 * Math.PI * Math.round((th[i - 1] - a) / (2 * Math.PI));
    th.push(a);
  }
  const mean = th.reduce((a, b) => a + b) / n, start = pivot ? (th[pivot - 1] + th[pivot]) / 2 : 0;
  const line = [[0, 0]];
  for (let i = 0; i < n; i++) {
    const lag = pivot ? Math.abs(i + 0.5 - pivot) / Math.max(pivot, n - pivot) : i / n;
    const loose = pivot ? start + away * (i < pivot ? 1 : -1) * (0.35 + 0.65 * lag) : th[0] * 0.55 + mean * 0.45 - away;
    const a = loose + (th[i] - loose) * ease((k * 1.75 - 0.25 - lag * 0.75) / 0.75);
    line.push([line[i][0] + PITCH * Math.cos(a), line[i][1] + PITCH * Math.sin(a)]);
  }
  const o = line[pivot], x = pins[pivot][0] - o[0], y = pins[pivot][1] - 26 * (1 - ease(k / 0.35)) - o[1];
  return line.map((p) => [p[0] + x, p[1] + y]);
}

/** Everything at second t: the chain, the camera and how far each part of the story is. */
export function state(s, t) {
  const T = s.times, xs = s.pins.map((p) => p[0]), ys = s.pins.map((p) => p[1]);
  const lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
  const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], near = [mid[0] + s.look[0], mid[1] + s.look[1]];
  const span = Math.max(hi[0] - lo[0] + 34, (hi[1] - lo[1] + 34) * 16 / 9), g = ease((t - T.hold) / (T.slide - T.hold));
  const h = ease((t - T.sketch) / (T.extrude - T.sketch)), late = t >= T.sketch, by = late ? [0, 0] : [s.slide[0] * g, s.slide[1] * g];
  const u = t - T.slide, k = late ? 1 - h : g;
  return {
    pins: wrap(s, Math.min(1, t / T.wrap)).map((p) => [p[0] + by[0], p[1] + by[1]]), z: 16 * Math.sin(Math.PI * g) * (late ? 0 : 1), by, k,
    centre: late ? mix2(near, mid, k) : mix2(near, [mid[0] + s.slide[0], mid[1] + s.slide[1]], g), width: mix(s.width, span, k), tilt: s.tilt * (1 - k), yaw: s.yaw * (1 - k),
    frame: u > 0 ? ease(u / 0.3) : 0, flash: Math.max(0, 1 - Math.abs(u - 0.5) / 0.09) * 0.55, ring: (i) => ease((u - 0.62 - i * 0.04) / 0.16), curve: ease((u - 1.1) / 0.55),
    sketch: ease((t - T.photo) / (T.sketch - T.photo)), up: ease((t - T.sketch - 0.35) / 0.9), fit: ease((t - T.extrude) / (T.fit - T.extrude)), out: ease((t - T.end + 0.45) / 0.45), late,
  };
}

const NS = "http://www.w3.org/2000/svg";
export const el = (name, attrs = {}, parent) => {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent?.append(e);
  return e;
};
export const path = (pts, close = false) => "M" + pts.map((p) => `${p[0].toFixed(2)} ${p[1].toFixed(2)}`).join("L") + (close ? "Z" : "");

/** The phone's part, over either version: its frame, a ring on every pin, the curve and the shutter's flash.
 * `at` takes a point in mm and its height to the picture (160 x 90). */
export function phoneOverlay(parent, s) {
  const g = el("g", { fill: "none" }, parent), frame = el("path", { stroke: "var(--cap)", "stroke-width": 1 }, g);
  const rings = s.pins.map(() => el("circle", { stroke: "var(--link)", "stroke-width": 0.75 }, g));
  const line = el("path", { stroke: "#2456f0", "stroke-width": 1.2, "stroke-linecap": "round" }, g), white = el("rect", { width: 160, height: 90, fill: "#fff", stroke: "none" }, parent);
  return (st, at) => {
    white.setAttribute("opacity", st.flash);
    const on = st.frame > 0 && st.sketch < 1;
    g.setAttribute("opacity", on ? 1 - st.sketch : 0);
    if (!on) return;
    const p = st.pins.map((q) => at(q, RIM_Z)), e = at([st.pins[0][0] + HALF, st.pins[0][1]], RIM_Z), r = Math.abs(e[0] - p[0][0]);
    const c = s.curve.map((q) => at([q[0] + st.by[0], q[1] + st.by[1]], RIM_Z)), all = [...p, ...c];
    const x = all.map((q) => q[0]), y = all.map((q) => q[1]), m = 1 + 0.16 * (1 - st.frame);
    const cx = (Math.min(...x) + Math.max(...x)) / 2, cy = (Math.min(...y) + Math.max(...y)) / 2, w = ((Math.max(...x) - Math.min(...x)) / 2 + 8) * m, h = ((Math.max(...y) - Math.min(...y)) / 2 + 8) * m;
    frame.setAttribute("d", [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => `M${cx + i * w} ${cy + j * (h - 7)}V${cy + j * h}H${cx + i * (w - 7)}`).join(""));
    rings.forEach((ring, i) => {
      const k = st.ring(i);
      ring.setAttribute("cx", p[i][0]); ring.setAttribute("cy", p[i][1]); ring.setAttribute("r", r * (1.75 - 0.4 * k)); ring.setAttribute("opacity", k > 0 ? 1 : 0);
    });
    const n = Math.round(c.length * st.curve);
    line.setAttribute("d", n > 1 ? path(c.slice(0, n)) : "");
  };
}
