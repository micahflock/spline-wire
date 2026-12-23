// Digital calipers, drawn: the common 150 mm kind, a black head with a big display on a steel beam with a black scale.
// Their shape and sizes are those of a real pair (beam 16 mm, large jaws 40 mm, small jaws 21 mm above the beam, the
// head 59 mm long), so the jaws are in the right places for whatever they are drawn on. No maker's name or mark.
//
// Drawn in mm, x right, y down: x = 0 is the fixed large jaw's face, y = 0 the beam's top edge. The light comes from
// the upper left. Fixed colours, since steel looks the same on a dark page. Pure: SVG strings.

/** Where the jaws are, mm. The two faces of a pair are the opening apart: the large ones face each other from x = 0 and
 * x = opening; the small ones face outward, both `small` to the left of that. */
export const JAWS = {
  small: -7.6,
  /** The tips, and how far from them the faces run straight. */
  smallTip: -20.9, smallFace: 9.6,
  largeTip: 56.2, largeFace: 30,
  /** What the calipers take to the left of the fixed face, and to the right of the moving one (the thumb wheel). */
  left: 13.9, right: 71.5,
} as const;

/** How long a beam the calipers have for an opening: the sizes they are sold in, mm. */
const RANGES = [150, 200, 300, 600, 1000, 1500, 2000, 3000];
/** From the scale's last number to the beam's end. */
const BEAM_END = 69;

const f = (n: number) => (Math.round(n * 100) / 100).toString();

// ---- the display ---------------------------------------------------------------------------------------------------

/** A digit's seven segments, as lit: a top, b and c right, d bottom, e and f left, g middle. */
const LIT: Record<string, string> = {
  0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg", "-": "g",
};
const DIGIT = { w: 3.25, h: 8.2, t: 0.84, gap: 0.1, pitch: 4.5 };

function segment(name: string, x: number, y: number): string {
  const { w, h, t, gap } = DIGIT, r = t / 2, half = h / 2 - r;
  const across = (cy: number) => `M${f(x + r + gap)} ${f(cy)}l${r} ${-r}h${f(w - 2 * t - 2 * gap)}l${r} ${r}l${-r} ${r}h${f(2 * t + 2 * gap - w)}Z`;
  const up = (cx: number, top: number) => `M${f(cx)} ${f(top + gap)}l${r} ${r}v${f(half - t - 2 * gap)}l${-r} ${r}l${-r} ${-r}v${f(t + 2 * gap - half)}Z`;
  const L = x + r, R = x + w - r;
  switch (name) {
    case "a": return across(y + r);
    case "g": return across(y + h / 2);
    case "d": return across(y + h - r);
    case "f": return up(L, y + r);
    case "b": return up(R, y + r);
    case "e": return up(L, y + h / 2);
    default: return up(R, y + h / 2);
  }
}

/** What the display shows for a reading: two decimals, or dashes for more than its six digits hold; blank for none. */
export function shown(reading: number | null): string {
  if (reading === null) return "";
  return reading >= 0 && reading < 9999.995 ? reading.toFixed(2) : "----";
}

/** The display's digits, the last one ending at `right`: those lit, over all six unlit. */
function digits(text: string, right: number, y: number): string {
  let lit = "", all = "", x = right - DIGIT.w;
  const dot = (at: number) => `M${f(at - 1.03)} ${f(y + DIGIT.h - 0.85)}h.8v.85h-.8Z`;
  const chars = text.replace(".", "").split("").reverse(), point = text.includes(".");
  for (let i = 0; i < 6; i++, x -= DIGIT.pitch) {
    for (const s of "abcdefg") all += segment(s, x, y);
    for (const s of LIT[chars[i] ?? ""] ?? "") lit += segment(s, x, y);
    if (i === 1 && point) lit += dot(x);
  }
  return `<g transform="translate(${f(Math.tan(0.12) * (y + DIGIT.h))} 0) skewX(${f((-0.12 * 180) / Math.PI)})"><path d="${all}" fill="#2a3338" opacity=".045"/>`
    + `<path d="${lit}" fill="#1d262c"/></g>`;
}

// ---- paint ---------------------------------------------------------------------------------------------------------

const stops = (...s: [at: number, colour: string, opacity?: number][]) =>
  s.map(([at, c, o]) => `<stop offset="${at}" stop-color="${c}"${o === undefined ? "" : ` stop-opacity="${o}"`}/>`).join("");
const down = (id: string, y1: number, y2: number, s: string) =>
  `<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="0" y1="${y1}" x2="0" y2="${y2}">${s}</linearGradient>`;
const along = (id: string, x1: number, x2: number, s: string) =>
  `<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${x1}" y1="0" x2="${x2}" y2="0">${s}</linearGradient>`;

/** Fine lines across the steel, as it is ground: [y, dark or light, strength] in a tile that repeats. */
const GRAIN = [[0.2, 0, 0.1], [0.5, 1, 0.22], [0.95, 0, 0.05], [1.3, 1, 0.12], [1.55, 0, 0.09], [2.1, 1, 0.2], [2.45, 0, 0.06], [2.8, 0, 0.1], [3.2, 1, 0.14], [3.55, 0, 0.07]] as const;

export const CALIPERS_DEFS = down("cal-jaw", -21, 56, stops([0, "#d9dad7"], [0.24, "#eeeeec"], [0.5, "#c3c5c3"], [0.72, "#dcddda"], [0.86, "#c9cac8"], [1, "#e6e6e3"]))
  + down("cal-tip", 46, 56, stops([0, "#f4f4f2"], [1, "#d2d3d0"]))
  + down("cal-beam", 0, 16, stops([0, "#f3f3f1"], [0.07, "#c6c8c6"], [0.1, "#a7a9a8"], [0.88, "#a7a9a8"], [0.92, "#dcddda"], [1, "#9b9d9b"]))
  + down("cal-scale", 1.7, 10.5, stops([0, "#15171b"], [0.12, "#25282d"], [1, "#1f2126"]))
  + down("cal-head", -6.3, 22.5, stops([0, "#4a4d53"], [0.04, "#34373c"], [0.17, "#26282c"], [0.8, "#212327"], [0.83, "#303237"], [1, "#17181b"]))
  + down("cal-pad", 7, 29, stops([0, "#35383d"], [0.5, "#292b2f"], [0.54, "#1c1e21"], [1, "#2b2d31"]))
  + down("cal-lcd", 2.2, 13.4, stops([0, "#a9b3ad"], [0.16, "#bfc8c1"], [1, "#cdd4cc"]))
  + along("cal-knurl", 28.6, 35.5, stops([0, "#6f716f"], [0.22, "#e9e9e6"], [0.45, "#b4b6b4"], [0.75, "#8c8e8c"], [1, "#565856"]))
  + `<radialGradient id="cal-wheel" cx=".36" cy=".3" r=".85">${stops([0, "#f7f7f5"], [0.45, "#c9cbc9"], [1, "#858785"])}</radialGradient>`
  + `<linearGradient id="cal-glass" x1="0" y1="0" x2="1" y2="1">${stops([0, "#fff", 0.34], [0.42, "#fff", 0.1], [0.43, "#fff", 0], [1, "#fff", 0])}</linearGradient>`
  + `<pattern id="cal-grain" patternUnits="userSpaceOnUse" width="60" height="3.8">${GRAIN.map(([y, light, o]) =>
    `<path d="M0 ${y}H60" stroke="${light ? "#fff" : "#4b4f4e"}" stroke-width=".16" opacity="${o * 2}"/>`).join("")}</pattern>`
  + `<filter id="cal-soft" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="1.3"/></filter>`;

const EDGE = 'stroke="#5b5e5d" stroke-width=".22" stroke-linejoin="round"';
/** A steel piece: its paint, its grain, its edge. */
const steel = (d: string, paint = "cal-jaw") => `<path d="${d}" fill="url(#${paint})"/><path d="${d}" fill="url(#cal-grain)" ${EDGE}/>`;
const label = (x: number, y: number, size: number, text: string, more = "") =>
  `<text x="${x}" y="${y}" font-size="${size}" text-anchor="middle" style="font-family:var(--f-ui);font-weight:600" ${more}>${text}</text>`;

// ---- the parts -----------------------------------------------------------------------------------------------------

/** The fixed jaws, the small one above the beam and the large one below it. */
const FIXED = "M-13.9 -4.3H-9.6Q-6.7 -4.3 -6.7 -6.8V-9.9L-7.6 -11.3V-20.9L-4.5 -17.7L-.9 -4.5V-1Q-.9 .8 .9 .8H4Q4.8 .8 5.4 0V16H6.4Q5.6 15.2 4.7 15.2H1.6"
  + "Q-.6 15.2 -.6 17.4V24.4L0 26V56.2L-6.3 50.8L-13.9 20.7Z";
/** The moving ones, x = 0 at the large one's face. */
const SMALL = "M-7.6 -20.9V-11.3L-8.1 -9.9V-6.5Q-8.1 -4.1 -5.4 -4.1V0H-13.9V-3.6L-10.3 -17.7Z";
const LARGE = "M0 56.2V26L.6 24.4V16H15.2L6.7 50.8Z";
/** The head, with the bulge under it for the thumb: an arc of radius 9.2 round this point. */
const BULGE = { x: 49.8, y: 20.9 };
const HEAD = "M2.6 -6.3H57.7Q59.5 -6.3 59.5 -4.5V21.5L58.6 23.6A9.2 9.2 0 0 1 41.9 25.6Q39.6 22.5 34.6 22.5H2.6L.4 17.4V-1.6Z";

/** On each text itself: the pages set a font on every text of a drawing (pages.css), which one on their group loses to. */
const NUMERAL = 'style="font-family:var(--f-ui);font-weight:700;font-style:italic"';

/** The beam's scale: a line every 10 mm, `per` apart in the drawing for each mm, and as many numbers as fit. */
function scale(range: number, per: number, end: number): string {
  const step = [10, 20, 50, 100, 200, 500].find((k) => k * per >= 7.4) ?? 500, tick = 10 * per >= 2.4 ? 10 : step;
  let ticks = "", numbers = "";
  for (let mm = 0; mm <= range; mm += tick) ticks += `M${f(mm * per)} 10.6v-${mm % step === 0 ? 2 : 1.2}`;
  for (let mm = 0; mm <= range; mm += step) numbers += `<text x="${f(mm * per - 0.9)}" y="7.4" text-anchor="end" ${NUMERAL}>${mm}</text>`;
  const last = range * per;
  return `<path d="M-13.9 1.7H${f(end)}V14.1H-13.9Z" fill="url(#cal-scale)"/><path d="M-13.9 10.5H${f(last + 12)}Q${f(last + 22)} 2.6 ${f(last + 32)} 1.7H${f(last + 36)}Q${f(last + 25)} 3.4 ${f(last + 14.5)} 14.1H-13.9Z" fill="#d3dab6"/>`
    + `<path d="${ticks}" stroke="#d3dab6" stroke-width=".85"/><g font-size="3" fill="#dfe5c8">${numbers}`
    + `<text x="${f(last + 5)}" y="7.4" ${NUMERAL}>mm</text></g>`;
}

function beam(open: number, range: number, per: number): string {
  const end = range * per + BEAM_END, screw = (y: number) => `<circle cx="${f(end - 2)}" cy="${y}" r=".95" fill="#8b8d8b" ${EDGE}/><path d="M${f(end - 2.7)} ${y}h1.4" stroke="#444" stroke-width=".3"/>`;
  return `<path d="M${f(end)} 6.4h${f(open)}l2 1.6v1.4H${f(end)}Z" fill="#b9bbb9" ${EDGE}/>`
    + `<path d="M-6 0H${f(end)}V16H-6Z" fill="url(#cal-beam)" ${EDGE}/>`
    + `${steel(FIXED)}<path d="M-13.9 0H${f(end)}V16H-13.9Z" fill="url(#cal-beam)"/><path d="M-13.9 0V16M-.9 0H${f(end)}V16H-.6" fill="none" ${EDGE}/>`
    + scale(range, per, end)
    + `<path d="M${f(end - 4)} 0H${f(end)}V16H${f(end - 4)}Z" fill="url(#cal-jaw)" ${EDGE}/>${screw(3)}${screw(13)}`
    + `<path d="M0 46.3H-5.4Q-6.6 46.3 -6.9 47.6L-6.3 50.8L0 56.2Z" fill="url(#cal-tip)" ${EDGE}/>`;
}

function wheel(): string {
  const [x, y, r] = [66, 21.1, 5.5];
  // Turned metal: the light in two opposite wedges.
  const wedge = (a: number, w: number, o: number) => {
    const at = (t: number) => `${f(x + 4.9 * Math.cos(t))} ${f(y + 4.9 * Math.sin(t))}`;
    return [0, Math.PI].map((t) => `<path d="M${x} ${y}L${at(a + t - w)}A4.9 4.9 0 0 1 ${at(a + t + w)}Z" fill="#fff" opacity="${o}"/>`).join("");
  };
  return `<path d="M58.5 16.4H63.5V23.6H58.5Z" fill="#17181b"/><circle cx="${x}" cy="${y}" r="${r}" fill="url(#cal-wheel)" ${EDGE}/>`
    + `<circle cx="${x}" cy="${y}" r="5.2" fill="none" stroke="#6d6f6d" stroke-width=".6" stroke-dasharray=".28 .26"/>`
    + wedge(-0.95, 0.2, 0.28) + wedge(-0.95, 0.42, 0.22) + wedge(0.62, 0.16, 0.16)
    + `<circle cx="${x}" cy="${y}" r=".5" fill="#8b8d8b"/>`;
}

function lockScrew(): string {
  let knurl = "";
  for (let x = 29.2; x < 35.2; x += 0.62) knurl += `M${f(x)} -11.1V-9.1`;
  return `<path d="M30.7 -8.6H33.4V-6H30.7Z" fill="#3a3c3f"/><path d="M30.7 -7.9H33.4M30.7 -7.1H33.4" stroke="#777a7a" stroke-width=".25"/>`
    + `<rect x="28.6" y="-11.9" width="6.9" height="3.5" rx=".7" fill="url(#cal-knurl)" ${EDGE}/><path d="${knurl}" stroke="#4d504f" stroke-width=".22"/>`;
}

function display(text: string): string {
  return `<rect x="3.2" y="-.5" width="38" height="17.2" rx="1" fill="#0d0e10"/><path d="M3.7 16.3H40.2Q40.8 16.3 40.8 15.6V.3" fill="none" stroke="#54575d" stroke-width=".25"/>`
    + `<g data-reading="${text}"><rect x="6.1" y="2.2" width="32" height="11.2" rx=".5" fill="url(#cal-lcd)"/>${digits(text, 32.7, 3.9)}`
    + `<text x="37.6" y="12.1" text-anchor="end" font-size="2.3" fill="#1d262c" style="font-family:var(--f-ui);font-weight:600;font-style:italic">mm</text>`
    + `<path d="M6.1 2.7Q6.1 2.2 6.6 2.2H37.6Q38.1 2.2 38.1 2.7V3Q22 2.7 6.7 3V13.4Q6.1 13.4 6.1 12.9Z" fill="#000" opacity=".28"/><rect x="6.1" y="2.2" width="32" height="11.2" rx=".5" fill="url(#cal-glass)"/></g>`
    + `<g fill="#c9cbce">${label(15.1, 15.6, 1.6, "ON/OFF")}${label(29, 15.6, 1.6, "ZERO")}${label(29, 1.2, 1.6, "mm/in")}</g>`;
}

const pill = (x: number, y: number, w: number, h: number, colour: string) =>
  `<rect x="${f(x - w / 2 - 0.3)}" y="${f(y - h / 2 - 0.3)}" width="${f(w + 0.6)}" height="${f(h + 0.6)}" rx="${f(h / 2 + 0.3)}" fill="#0b0c0d"/>`
  + `<rect x="${f(x - w / 2)}" y="${f(y - h / 2)}" width="${w}" height="${h}" rx="${f(h / 2)}" fill="${colour}"/>`
  + `<path d="M${f(x - w / 2 + h / 2)} ${f(y - h / 2 + 0.35)}h${f(w - h)}" stroke="#fff" stroke-width=".3" stroke-linecap="round" opacity=".5"/>`;

/** The grip under the head: short ribs round the bulge, and along the head's top. */
function ribs(): string {
  let d = "";
  for (let k = 0; k <= 9; k++) {
    const t = 0.34 + (k * (Math.PI - 0.95)) / 9, [c, s] = [Math.cos(t), Math.sin(t)];
    d += `M${f(BULGE.x + 9 * c)} ${f(BULGE.y + 9 * s)}L${f(BULGE.x + 9.9 * c)} ${f(BULGE.y + 9.9 * s)}`;
  }
  for (let k = 0; k < 5; k++) d += `M${f(45 + 1.5 * k)} -6v-.5`;
  return `<path d="${d}" stroke="#1b1c1f" stroke-width="1" stroke-linecap="round"/>`;
}

function head(text: string): string {
  return ribs()
    + `<path d="${HEAD}" fill="url(#cal-head)" stroke="#0c0d0e" stroke-width=".22"/><path d="M2.8 -6H57.6" stroke="#8a8d93" stroke-width=".25" opacity=".8"/>`
    + `<path d="M.4 -1.6L2.4 -1.9H41.3M.4 17.4L2.4 17.7H41.3" fill="none" stroke="#000" stroke-width=".25" opacity=".55"/>`
    + `<path d="M41.4 -6.3V-3Q41.4 -2.4 42 -2.4H59.5" fill="none" stroke="#0d0e10" stroke-width=".3"/><path d="M41.7 -6V-3.1Q41.7 -2.1 42.3 -2.1H59.3" fill="none" stroke="#6a6d73" stroke-width=".18" opacity=".7"/>`
    + `<path d="M43.4 7.2H57Q57.9 7.2 57.9 8.1V20.6A8 8 0 0 1 42.5 21.2V8.1Q42.5 7.2 43.4 7.2Z" fill="url(#cal-pad)" stroke="#0d0e10" stroke-width=".3"/>`
    + `<path d="M43.2 7.5H57.2" stroke="#7a7d83" stroke-width=".2" opacity=".8"/><path d="M42.6 18.9H57.8" stroke="#0d0e10" stroke-width=".25"/>`
    + `<path d="M48.7 14.6H51.7M49.2 15.4H51.2M49.7 16.2H50.7" stroke="#0d0e10" stroke-width=".45"/>`
    + display(text) + pill(15.1, 19.3, 5.4, 2.3, "#3f9a8c") + pill(29, 19.3, 5.4, 2.3, "#d3dab6") + pill(29, -3.4, 4.6, 1.7, "#3c3f44")
    + `<g fill="#e3e4e6">${label(50.2, 1.6, 3, "DIGITAL")}${label(50.2, 4.7, 3, "CALIPER")}</g>`;
}

/** The calipers, open by `open` mm of the drawing, with `reading` on the display (null: blank). `per`: the drawing's mm
 * for each mm measured, below 1 where a long opening is drawn short; the scale on the beam is drawn to it. */
export function calipers(open: number, reading: number | null, per = 1): string {
  const range = RANGES.find((r) => r >= open / per) ?? RANGES.at(-1)!, end = range * per + BEAM_END;
  const at = `transform="translate(${f(open)} 0)"`;
  const shadow = `<g transform="translate(1.3 2)" opacity=".34" filter="url(#cal-soft)"><path d="${FIXED}"/><path d="M-6 0H${f(end)}V16H-6Z"/><g ${at}><path d="${SMALL}${LARGE}${HEAD}"/><circle cx="66" cy="21.1" r="5.5"/><path d="M28.6 -11.9H35.5V-6H28.6Z"/></g></g>`;
  const moving = `${steel(SMALL)}<path d="M-5.4 -4.2H3V0H-5.4Z" fill="#33363b" ${EDGE}/>${steel(LARGE)}`
    + `<path d="M0 46.3H5.7Q7 46.3 7.2 47.8L6.7 50.8L0 56.2Z" fill="url(#cal-tip)" ${EDGE}/>${lockScrew()}${wheel()}${head(shown(reading))}`;
  return `${shadow}<g data-part="fixed">${beam(open, range, per)}</g><g data-part="moving" ${at}>${moving}</g>`;
}
