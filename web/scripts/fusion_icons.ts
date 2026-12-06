// The Fusion add-in's toolbar icons (fusion/splinewire/resources/), drawn with
// the pages' own chain art (src/drawing/chain-art.ts): the splinewire logo, a
// short bend of the snap-fit chain, on the button that opens the palette, and
// a clipboard with a curve on it for Paste from splinewire. Fusion picks a file
// by size and theme from a command's resource folder: 16x16, 32x32, 64x64,
// each with @2x for high-DPI screens and -dark for the dark theme.
//
// Run from web/ after changing the drawing:  npx vite-node scripts/fusion_icons.ts
// (Chromium through Playwright renders the SVGs.) The PNGs are committed, so
// building the zip (npm run assets) needs neither.

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";
import { chainArt, type ChainLook } from "../src/drawing/chain-art";
import type { Point } from "../src/core/types";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fusion", "splinewire", "resources");

/** The snap-fit link (data/chain-snap.yaml), its rim drawn thicker than it is, so it reads at 16 px. */
const LOOK: ChainLook = { pitch_mm: 13, half_width_mm: 4.39, fiducial: "ring", fiducial_mm: 8.79, ring_inner_mm: 4.6, contact: "round" };

/** The site's chain colours (desktop/style.css), light and dark theme. */
const THEMES = {
  light: { "--ca-link": "#1e1e1e", "--ca-low": "#3b3b3b", "--ca-mark": "#ffffff", ink: "#3b3b3b", paper: "#ffffff", curve: "#2456f0" },
  dark: { "--ca-link": "#e9e9e6", "--ca-low": "#a9a9a5", "--ca-mark": "#111111", ink: "#c9c9c5", paper: "#2a2a2a", curve: "#6f93ff" },
};
type Theme = (typeof THEMES)["light"];

function colours(svg: string, t: Theme): string {
  return svg.replace(/var\((--ca-[a-z-0-9]+)\)/g, (_, v: keyof Theme) => t[v]);
}

function logo(t: Theme): string {
  // Three pins round a 80° bend, the chain drawn 1.25 times its size so that the heads fill the square.
  const k = 1.25, r = 13 * k, h = (40 * Math.PI) / 180;
  const at: Point[] = [[20 - r * Math.cos(h), 25.2], [20, 25.2 - r * Math.sin(h)], [20 + r * Math.cos(h), 25.2]];
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">${colours(chainArt(LOOK, at, k), t)}</svg>`;
}

function paste(t: Theme): string {
  // A clipboard with a curve on it, its points marked as the chain's pins are: what Copy points put there.
  const pts: Point[] = [[11, 30], [15.5, 19.5], [25, 14.5]];
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">`
    + `<rect x="5" y="5" width="30" height="32" rx="3" fill="${t.paper}" stroke="${t.ink}" stroke-width="2.6"/>`
    + `<rect x="13" y="2" width="14" height="6.5" rx="1.6" fill="${t.ink}"/>`
    + `<path d="M11 30 C12.5 22, 17 16, 29 14" fill="none" stroke="${t.curve}" stroke-width="2.8" stroke-linecap="round"/>`
    + pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="2.9" fill="${t["--ca-link"]}"/><circle cx="${x}" cy="${y}" r="1.2" fill="${t["--ca-mark"]}"/>`).join("")
    + `</svg>`;
}

const ICONS: Record<string, (t: Theme) => string> = { splinewire: logo, "paste-from-splinewire": paste };

const browser = await chromium.launch();
const page = await browser.newPage();
for (const [name, draw] of Object.entries(ICONS)) {
  const dir = join(OUT, name);
  mkdirSync(dir, { recursive: true });
  for (const [theme, t] of Object.entries(THEMES)) {
    const svg = draw(t);
    if (theme === "light") writeFileSync(join(dir, "icon.svg"), svg + "\n");
    for (const size of [16, 32, 64]) {
      for (const scale of [1, 2]) {
        const px = size * scale;
        await page.setViewportSize({ width: px, height: px });
        await page.setContent(`<html><body style="margin:0;background:transparent">${svg.replace("<svg ", `<svg width="${px}" height="${px}" `)}</body></html>`);
        const png = await page.screenshot({ omitBackground: true, clip: { x: 0, y: 0, width: px, height: px } });
        const file = `${size}x${size}${theme === "dark" ? "-dark" : ""}${scale === 2 ? "@2x" : ""}.png`;
        writeFileSync(join(dir, file), png);
      }
    }
  }
}
await browser.close();
console.log(`icons -> ${OUT}`);
