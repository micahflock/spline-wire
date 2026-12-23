// The demo drawn flat, as on the site today, but shaded and moving: one SVG, no pictures to load.
import { HALF, el, mix, path, phoneOverlay, state } from "./motion.js";

const DEFS = `<linearGradient id="koa" x1="0" y1="0" x2="0.25" y2="1"><stop offset="0" stop-color="#dba35c"/><stop offset=".55" stop-color="#c0813f"/><stop offset="1" stop-color="#96592a"/></linearGradient>
<radialGradient id="hole"><stop offset="0" stop-color="#1a0d07"/><stop offset=".8" stop-color="#2b170d"/><stop offset="1" stop-color="#4a2917"/></radialGradient>
<linearGradient id="table" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#efede8"/><stop offset="1" stop-color="#d3d0c9"/></linearGradient>
<radialGradient id="head" cx=".36" cy=".3" r=".8"><stop offset="0" stop-color="#4b4d52"/><stop offset=".6" stop-color="#222327"/><stop offset="1" stop-color="#111214"/></radialGradient>
<linearGradient id="arm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3a3c41"/><stop offset="1" stop-color="#121316"/></linearGradient>
<pattern id="mm" width="50" height="50" patternUnits="userSpaceOnUse"><path d="M10 0V50M20 0V50M30 0V50M40 0V50M0 10H50M0 20H50M0 30H50M0 40H50" stroke="#ccd3de" stroke-width=".4"/><path d="M0 0H50V50H0Z" fill="none" stroke="#b3bccb" stroke-width=".7"/></pattern>`;

export function drawn(box, s) {
  const svg = el("svg", { "aria-hidden": "true" });
  box.replaceChildren(svg);
  const f = (p) => [p[0], -p[1]], big = { x: -2000, y: -2000, width: 4000, height: 4000 };
  el("defs", {}, svg).innerHTML = DEFS + `<clipPath id="body"><path d="${path(s.outline.map(f), true)}"/></clipPath>`;
  el("rect", { ...big, fill: "url(#table)" }, svg);

  // the ukulele from above; the light comes from the upper left, so shadows fall to the lower right
  const uke = el("g", {}, svg), body = path(s.outline.map(f), true);
  for (const [d, o] of [[14, 0.07], [10, 0.09], [6, 0.12], [3, 0.16]]) el("path", { d: body, transform: `translate(${d} ${d})`, opacity: o }, uke);
  el("rect", { x: 228, y: -12, width: 260, height: 38, opacity: 0.16 }, uke);
  el("path", { d: body, fill: "url(#koa)" }, uke);
  const wood = el("g", { "clip-path": "url(#body)", fill: "none" }, uke);
  let seed = 11;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 70; i++) {
    const y = -88 + rnd() * 176, x = -20 + rnd() * 120, a = rnd() * 4 - 2;
    el("path", { d: `M${x} ${y}c40 ${a} 70 ${-a} ${90 + rnd() * 120} ${a}`, stroke: rnd() > 0.35 ? "#6e3d18" : "#f0c080", "stroke-width": 0.4 + rnd() * 1.6, opacity: 0.1 + rnd() * 0.22 }, wood);
  }
  el("path", { d: body, stroke: "#5b3216", "stroke-width": 13, opacity: 0.25 }, wood);
  el("path", { d: body, stroke: "#5b3216", "stroke-width": 7, opacity: 0.22 }, wood);
  el("path", { d: body, stroke: "#f3e8cd", "stroke-width": 5 }, wood);
  el("path", { d: body, stroke: "#8b5a30", "stroke-width": 1.2 }, wood);
  el("circle", { cx: 152, cy: 0, r: 27.5, fill: "none", stroke: "#f3e8cd", "stroke-width": 2.2 }, uke);
  el("circle", { cx: 152, cy: 0, r: 23, fill: "url(#hole)" }, uke);
  el("rect", { x: 61, y: -27, width: 16, height: 60, rx: 4, opacity: 0.25 }, uke);
  el("rect", { x: 58, y: -30, width: 16, height: 60, rx: 4, fill: "#2f1b12" }, uke);
  el("rect", { x: 65, y: -22, width: 2.4, height: 44, fill: "#f4efe2" }, uke);
  el("rect", { x: 183, y: -16, width: 300, height: 38, opacity: 0.22 }, uke);
  el("rect", { x: 181, y: -19, width: 300, height: 38, fill: "#33201a" }, uke);
  for (let x = 192, gap = 9.2; x < 440; x += gap, gap *= 1.059) el("path", { d: `M${x} -19V19`, stroke: "#d9d9d4", "stroke-width": 1.3 }, uke);
  for (const y of [-13.5, -4.5, 4.5, 13.5]) {
    el("path", { d: `M66 ${y * 1.05 + 1.6}L480 ${y * 0.8 + 1.6}`, stroke: "#000", "stroke-width": 0.8, opacity: 0.25 }, uke);
    el("path", { d: `M66 ${y * 1.05}L480 ${y * 0.8}`, stroke: "#faf8f0", "stroke-width": 0.9 }, uke);
  }

  // the sketch: grid, the part swept up from its outline, the curve
  const paper = el("g", {}, svg);
  el("rect", { ...big, fill: "#f5f6f9" }, paper);
  el("rect", { ...big, fill: "url(#mm)" }, paper);
  const outline = path(s.part.map(f), true), up = [-0.12, -0.36], part = el("g", {}, svg), N = 14;
  const cast = el("path", { d: outline, opacity: 0.16 }, part), sides = Array.from({ length: N }, () => el("path", { d: outline }, part)), face = el("path", { d: outline }, part);
  const c = s.curve.map(f), line = el("g", {}, svg);
  el("path", { d: path(c), fill: "none", stroke: "#2456f0", "stroke-width": 2, "stroke-linecap": "round" }, line);
  for (const p of s.touch) el("circle", { cx: p[0], cy: -p[1], r: 2.4, fill: "#2456f0" }, line);

  // the chain: every link's shadow, then arms, then heads and rims
  const chain = el("g", {}, svg), shade = el("path", { fill: "none", stroke: "#000", "stroke-width": 8, "stroke-linecap": "round", "stroke-linejoin": "round" }, chain);
  const soft = el("path", { fill: "none", stroke: "#000", "stroke-width": 12, "stroke-linecap": "round", "stroke-linejoin": "round" }, chain);
  const arms = s.pins.slice(1).map(() => {
    const g = el("g", {}, chain);
    el("rect", { x: 0, y: -2.6, width: 13, height: 5.2, fill: "url(#arm)" }, g);
    el("path", { d: "M4.2 -2.6L8.3 2.6", stroke: "#5b5e65", "stroke-width": 0.5 }, g);
    return g;
  });
  const heads = s.pins.map(() => {
    const g = el("g", {}, chain);
    el("circle", { r: HALF + 0.25, fill: "#0c0d0f" }, g);
    el("circle", { r: HALF - 0.45, fill: "url(#head)", stroke: "#f6f6f2", "stroke-width": 0.95 }, g);
    el("path", { d: "M-3.9 1.4A4.1 4.1 0 0 0 3.2 2.6", fill: "none", stroke: "#b9b9b3", "stroke-width": 0.5 }, g);
    return g;
  });
  const flat = el("svg", { viewBox: "0 0 160 90", "aria-hidden": "true" }, box), over = phoneOverlay(flat, s);
  const op = (e, k) => { e.setAttribute("opacity", k); e.setAttribute("visibility", k > 0 ? "visible" : "hidden"); };
  const rgb = (a, b, k) => `rgb(${a.map((v, i) => Math.round(mix(v, b[i], k)))})`;
  return {
    draw(t) {
      const st = state({ ...s, look: [14, 36] }, t), w = st.width * 0.94, h = w * 9 / 16, x = st.centre[0] - w / 2, y = -st.centre[1] - h / 2;
      svg.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
      op(uke, st.late ? st.fit : 1);
      op(paper, st.late ? 1 - st.fit : st.sketch);
      op(line, st.late ? 1 - st.fit : st.sketch);
      op(chain, st.late ? st.out : 1 - st.sketch);
      const p = st.pins.map(f), d = path(p), lift = 1.6 + st.z * 0.55;
      shade.setAttribute("d", d); shade.setAttribute("transform", `translate(${lift} ${lift})`); shade.setAttribute("opacity", 0.3 - st.z * 0.008);
      soft.setAttribute("d", d); soft.setAttribute("transform", `translate(${lift * 1.7} ${lift * 1.7})`); soft.setAttribute("opacity", 0.12);
      heads.forEach((g, i) => g.setAttribute("transform", `translate(${p[i][0]} ${p[i][1]})`));
      arms.forEach((g, i) => g.setAttribute("transform", `translate(${p[i][0]} ${p[i][1]}) rotate(${Math.atan2(p[i + 1][1] - p[i][1], p[i + 1][0] - p[i][0]) * 180 / Math.PI})`));
      op(part, st.late && st.up > 0 ? 1 - st.out : 0);
      const tall = s.height * st.up, by = (k) => `translate(${up[0] * tall * k} ${up[1] * tall * k})`;
      sides.forEach((e, i) => { e.setAttribute("transform", by(i / N)); e.setAttribute("fill", rgb([98, 124, 196], [196, 62, 8], st.fit)); });
      line.setAttribute("transform", by(1));
      face.setAttribute("transform", by(1)); face.setAttribute("fill", rgb([158, 181, 240], [255, 104, 40], st.fit));
      cast.setAttribute("transform", `translate(${tall * 0.3} ${tall * 0.3})`);
      over(st, (q) => [(q[0] - x) / w * 160, (-q[1] - y) / h * 90]);
    },
    stop() {},
  };
}
