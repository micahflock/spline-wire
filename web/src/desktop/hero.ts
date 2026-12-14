// The Setup page's hero on a first run (D37): a condensed version of the landing draft's (for UI review/desktop/
// mockup.html), its drawn demo with it. Thirteen pins of constant curvature wrap a 60.4 mm pipe (the pitch kept
// exact), lift off, the camera's corners close and the pins ring one by one, the curve draws (R 30.2 mm), then a
// sketch window frames it. Drawn, not a video.
//
// heroFrame is pure (a frame's SVG at a time in the loop); startHero runs it, or draws one still frame when the
// person prefers reduced motion.

/** Scale: SVG units a millimetre. */
const S = 3.2;
const PITCH = 13 * S, N = 13, R_OBJ = 30.2 * S, HEAD = 0.4 * PITCH, R_PIN = R_OBJ + HEAD;
const C: [number, number] = [350, 240];
const W = 700, H = 500;
const YB = C[1] + R_PIN;

/** The loop's phases, ms: wrap, lift off, photograph, into CAD. */
export const HERO_PHASES: readonly (readonly [number, number])[] = [[0, 2600], [2600, 4000], [4000, 6200], [6200, 9400]];
export const HERO_STEPS = ["Wrap", "Lift off", "Photograph", "Into CAD"] as const;
export const HERO_LOOP_MS = 10_000;
/** The frame shown with reduced motion: the curve drawn, the chain faded behind it. */
export const HERO_STILL_MS = 8000;

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const clamp = (x: number, a: number, b: number) => Math.max(a, Math.min(b, x));

/** The pins with the chain bent from straight (k = 0) to wrapped on the pipe (k = 1). */
function pinsAt(k: number): [number, number][] {
  const kap = k / R_PIN;
  return Array.from({ length: N }, (_, i) => {
    const j = i - (N - 1) / 2;
    if (kap < 1e-6) return [C[0] + j * PITCH, YB];
    const rho = 1 / kap, phi = 2 * Math.asin(Math.min(1, PITCH / (2 * rho))), a = j * phi;
    return [C[0] + rho * Math.sin(a), YB - rho + rho * Math.cos(a)];
  });
}

const ANG_SPAN = 2 * Math.asin(PITCH / (2 * R_PIN)) * (N - 1) / 2;

function arcPath(r: number, a0: number, a1: number): string {
  let d = "";
  for (let i = 0; i <= 80; i++) {
    const a = a0 + (a1 - a0) * i / 80;
    d += `${i ? "L" : "M"}${(C[0] + r * Math.sin(a)).toFixed(1)} ${(C[1] + r * Math.cos(a)).toFixed(1)}`;
  }
  return d;
}

const CURVE_D = arcPath(R_OBJ, -ANG_SPAN, ANG_SPAN);
const CURVE_PTS = Array.from({ length: N }, (_, i) => {
  const a = -ANG_SPAN + 2 * ANG_SPAN * i / (N - 1);
  return [C[0] + R_OBJ * Math.sin(a), C[1] + R_OBJ * Math.cos(a)] as const;
});

function grid(step: number): string {
  let major = "", minor = "";
  for (let i = 0; i * step <= W; i++) (i % 5 ? (minor += `M${i * step} 0V${H}`) : (major += `M${i * step} 0V${H}`));
  for (let i = 0; i * step <= H; i++) (i % 5 ? (minor += `M0 ${i * step}H${W}`) : (major += `M0 ${i * step}H${W}`));
  return `<path d="${minor}" stroke="var(--grat-2)" stroke-width="1"/><path d="${major}" stroke="var(--grat)" stroke-width="1"/>`;
}
const GRID = grid(13 * S / 2.6);

/** The chain as the pages draw it, simplified: link bars, a head and its rim on every pin, the first `found` ringed. */
function chainSvg(pins: [number, number][], p: number, found: number, opacity: number): string {
  const r = p * 0.4, rim = p * 0.3, w = p * 0.38;
  let g = "";
  for (let i = 0; i < pins.length - 1; i++) {
    const [a, b] = [pins[i]!, pins[i + 1]!];
    g += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="var(--chain-2)" stroke-width="${w}" stroke-linecap="round"/>`;
  }
  pins.forEach(([x, y], i) => {
    g += `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--chain)"/><circle cx="${x}" cy="${y}" r="${rim}" fill="none" stroke="var(--chain-dot)" stroke-width="${p * 0.07}"/>`;
    if (i < found) g += `<circle cx="${x}" cy="${y}" r="${r * 1.35}" fill="none" stroke="var(--link)" stroke-width="${p * 0.07}"/>`;
  });
  return `<g opacity="${opacity}">${g}</g>`;
}

/** Which phase `t` (ms into the loop) is in, and how far through it (0 to 1); -1 between the last phase and the loop's end. */
export function heroPhase(t: number): { phase: number; progress: number } {
  const phase = HERO_PHASES.findIndex(([a, b]) => t >= a && t < b);
  return phase < 0 ? { phase, progress: 1 } : { phase, progress: (t - HERO_PHASES[phase]![0]) / (HERO_PHASES[phase]![1] - HERO_PHASES[phase]![0]) };
}

/** The demo's SVG contents at `t` ms into its loop (viewBox 0 0 700 500). */
export function heroFrame(t: number): string {
  let out = `<rect width="${W}" height="${H}" fill="var(--card)"/>${GRID}`;
  // The pipe, in section, until the chain is lifted off it.
  const objOp = t < 2600 ? 1 : t < 3400 ? 1 - (t - 2600) / 800 : 0;
  if (objOp > 0) {
    out += `<g opacity="${objOp}"><circle cx="${C[0]}" cy="${C[1]}" r="${R_OBJ}" fill="var(--hero-obj)" stroke="var(--hero-obj-edge)" stroke-width="1.5"/>`
      + `<circle cx="${C[0]}" cy="${C[1]}" r="${R_OBJ * 0.78}" fill="var(--card)" stroke="var(--hero-obj-edge)" stroke-width="1.5"/></g>`;
  }
  // The chain: straight, wrapped, then lifted a little.
  const k = t < 400 ? 0 : t < 2400 ? ease((t - 400) / 2000) : 1;
  const lift = t < 2600 ? 0 : t < 3600 ? ease((t - 2600) / 1000) : 1;
  const dy = -lift * 14;
  const pins = pinsAt(k).map(([x, y]) => [x, y + dy] as [number, number]);
  const camT = clamp((t - 4000) / 2200, 0, 1);
  const cadT = clamp((t - 6200) / 3200, 0, 1);
  const found = t > 4400 ? Math.min(N, Math.floor((t - 4400) / 90)) : 0;
  const chainOp = cadT > 0 ? 1 - 0.82 * ease(clamp(cadT * 3, 0, 1)) : 1;
  if (lift > 0) out += `<ellipse cx="${C[0]}" cy="${C[1] + 70}" rx="${150 + 20 * lift}" ry="${40 * lift}" fill="var(--ink)" opacity="${0.05 * lift}"/>`;
  out += chainSvg(pins, PITCH, cadT > 0 ? 0 : found, chainOp);
  // The camera: its corners close in, a flash, the pins counted.
  if (camT > 0 && camT < 1) {
    const m = 30 + (1 - ease(Math.min(1, camT * 2.2))) * 60, L = 40;
    const [x0, y0, x1, y1] = [80 + m, 40 + m * 0.6, 620 - m, 460 - m * 0.6];
    out += `<path d="M${x0} ${y0 + L}V${y0}H${x0 + L}M${x1 - L} ${y0}H${x1}V${y0 + L}M${x1} ${y1 - L}V${y1}H${x1 - L}M${x0 + L} ${y1}H${x0}V${y1 - L}" fill="none" stroke="var(--cap)" stroke-width="4"/>`;
    if (camT > 0.45 && camT < 0.52) out += `<rect width="${W}" height="${H}" fill="#fff" opacity=".7"/>`;
    out += `<text x="${W / 2}" y="${y1 + 26}" text-anchor="middle" font-family="var(--f-data)" font-size="13" fill="var(--link)" letter-spacing="1">${found} / ${N} PINS</text>`;
  }
  // The curve.
  const curveT = clamp((t - 5200) / 1000, 0, 1);
  if (curveT > 0) {
    out += `<g transform="translate(0 ${dy})"><path d="${CURVE_D}" fill="none" stroke="var(--card)" stroke-width="8" stroke-linecap="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${1 - curveT}"/>`
      + `<path d="${CURVE_D}" fill="none" stroke="var(--curve)" stroke-width="3.5" stroke-linecap="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${1 - curveT}"/>`
      + CURVE_PTS.slice(0, Math.ceil(curveT * N)).map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4.5" fill="var(--curve)"/>`).join("") + "</g>";
    if (curveT > 0.7 && cadT < 0.2) {
      out += `<g font-family="var(--f-data)" font-size="14"><line x1="${C[0]}" y1="${C[1] + dy}" x2="${C[0] + R_OBJ * 0.7}" y2="${C[1] + dy - R_OBJ * 0.7}" stroke="var(--curve)" stroke-dasharray="3 3"/>`
        + `<text x="${C[0] + R_OBJ * 0.74}" y="${C[1] + dy - R_OBJ * 0.74}" fill="var(--curve)">R 30.2 mm</text></g>`;
    }
  }
  // Into CAD: a sketch window round the curve.
  if (cadT > 0) {
    const a = ease(clamp(cadT * 2.2, 0, 1));
    const op = cadT > 0.9 ? 1 - (cadT - 0.9) / 0.1 : 1;
    out += `<g opacity="${a * op}"><rect x="60" y="30" width="580" height="440" fill="none" stroke="var(--ink)" stroke-width="2"/>`
      + `<rect x="60" y="30" width="580" height="30" fill="var(--ink)"/>`
      + `<text x="74" y="50" font-family="var(--f-data)" font-size="12" fill="var(--page)" letter-spacing="1">SKETCH1 · INSERT → PASTE FROM SPLINELINK</text>`
      + `<circle cx="616" cy="45" r="6" fill="var(--link)"/>`
      + `<path d="M90 440H170M90 440V360" stroke="var(--bad)" stroke-width="2"/>`
      + `<text x="96" y="430" font-family="var(--f-data)" font-size="10" fill="var(--muted)">13 points · spline · mm</text></g>`;
  }
  return out;
}

/** Run the demo in `svg`, its phase shown on `steps`' children, until `svg` leaves the page. With reduced motion,
 * one still frame. */
export function startHero(svg: SVGSVGElement, steps: HTMLElement, reduced: boolean): void {
  const show = (t: number) => {
    svg.innerHTML = heroFrame(t);
    const { phase, progress } = heroPhase(t);
    [...steps.children].forEach((el, i) => {
      el.classList.toggle("on", i === phase);
      el.classList.toggle("done", phase > i || phase < 0);
      if (i === phase) (el as HTMLElement).style.setProperty("--p", `${Math.round(100 * progress)}%`);
    });
  };
  if (reduced) {
    show(HERO_STILL_MS);
    return;
  }
  const t0 = performance.now();
  const tick = (now: number) => {
    if (!svg.isConnected) return;
    show((now - t0) % HERO_LOOP_MS);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
