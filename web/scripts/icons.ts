// Every icon file, rendered from the master logo in brand/ (brand/README.md):
//
//   npm run icons            (from web/; Chromium through Playwright renders the SVGs)
//
// brand/logo.svg (light) and brand/logo-dark.svg (dark theme) are the source of truth: a new logo is
// dropped in by replacing them, then this is run. It writes:
// - the Fusion add-in's logo button (16x16, 32x32, 64x64, each @2x and -dark, and icon.svg), where
//   Fusion picks a file by size and theme from the command's resource folder;
// - the site's icons in web/public/ (served at the site's root to every page; vite.config.ts links
//   them from each page's <head>): favicon.svg (light and dark in one file, by prefers-color-scheme),
//   favicon.ico (16, 32, 48 px) and apple-touch-icon.png (180 px, opaque);
// - brand/generated/: the Autodesk App Store icon (120 px, opaque and framed, as the store asks;
//   fusion/app_store.py puts it in the bundle) and the iOS app icon (1024 px, opaque);
// - brand/generated/manifest.json: the masters' hashes and every file made from them, which
//   tests/test_brand.py checks, so a master changed without running this fails the tests.
// It also renders the add-in's Paste from Spline Wire icon, which is not the logo: a clipboard with a
// curve on it, drawn below in code.
//
// The PNGs are committed, so building the site or the add-in's zip needs neither this nor Chromium.

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, type Page } from "@playwright/test";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");

/** Every path this reads and writes, from the repo's root. */
const PATHS = {
  logo: "brand/logo.svg",
  logoDark: "brand/logo-dark.svg",
  addinLogo: "fusion/SplineWire/resources/SplineWire",
  addinPaste: "fusion/SplineWire/resources/PasteFromSplineWire",
  web: "web/public",
  generated: "brand/generated",
};

/** The background of the opaque icons (the pages' paper) and the App Store icon's frame. */
const PAPER = "#ffffff";
const FRAME = "#b8b8b4";

const at = (rel: string) => join(ROOT, rel);
const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

/** A master's root <svg> element alone (no XML declaration, doctype or comments round it), without width or height. */
function rootSvg(text: string): string {
  const start = text.indexOf("<svg");
  const end = text.lastIndexOf("</svg>");
  if (start < 0 || end < 0) throw new Error("not an SVG: no <svg> element");
  let svg = text.slice(start, end + "</svg>".length);
  const open = svg.match(/^<svg\b[^>]*>/)![0];
  let tag = open;
  if (!/\bviewBox=/.test(tag)) {
    const w = tag.match(/\swidth="([\d.]+)(px)?"/), h = tag.match(/\sheight="([\d.]+)(px)?"/);
    if (!w || !h) throw new Error("the SVG needs a viewBox (or a width and height in px)");
    tag = tag.replace(/^<svg/, `<svg viewBox="0 0 ${w[1]} ${h[1]}"`);
  }
  tag = tag.replace(/\s(width|height)="[^"]*"/g, "");
  svg = tag + svg.slice(open.length);
  return svg;
}

/** The root element with attributes added to its tag (x, y, width, height, class). */
const withAttrs = (svg: string, attrs: string) => svg.replace(/^<svg /, `<svg ${attrs} `);

/** Every id in the SVG prefixed, so that two drawings can share one file. */
function prefixIds(svg: string, p: string): string {
  const ids = [...svg.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]!);
  for (const id of ids) {
    const e = id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    svg = svg.replace(new RegExp(`(\\sid=")${e}"`, "g"), `$1${p}${id}"`)
      .replace(new RegExp(`#${e}([)"])`, "g"), `#${p}${id}$1`);
  }
  return svg;
}

/** The logo on an opaque square, `pad` of the side clear round it, with a frame of `frame` px if given. */
function onPaper(logo: string, size: number, pad: number, frame = 0): string {
  const p = Math.round(size * pad), s = size - 2 * p;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}">`
    + `<rect width="${size}" height="${size}" fill="${PAPER}"/>`
    + (frame ? `<rect x="${frame / 2}" y="${frame / 2}" width="${size - frame}" height="${size - frame}" fill="none" stroke="${FRAME}" stroke-width="${frame}"/>` : "")
    + withAttrs(logo, `x="${p}" y="${p}" width="${s}" height="${s}"`)
    + `</svg>`;
}

/** Light and dark in one SVG: the dark drawing shown when the browser's theme is dark. */
function bothThemes(light: string, dark: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">`
    + `<style>.d{display:none}@media (prefers-color-scheme:dark){.l{display:none}.d{display:inline}}</style>`
    + withAttrs(prefixIds(light, "l-"), `class="l" width="100" height="100"`)
    + withAttrs(prefixIds(dark, "d-"), `class="d" width="100" height="100"`)
    + `</svg>\n`;
}

/** An SVG drawn at px x px, transparent where it does not draw. */
async function png(page: Page, svg: string, px: number): Promise<Buffer> {
  await page.setViewportSize({ width: px, height: px });
  await page.setContent(`<html><body style="margin:0;background:transparent">${withAttrs(svg, `width="${px}" height="${px}"`)}</body></html>`);
  return page.screenshot({ omitBackground: true, clip: { x: 0, y: 0, width: px, height: px } });
}

/** A .ico holding PNGs (Windows Vista and every browser read PNG entries). */
function ico(images: { px: number; png: Buffer }[]): Buffer {
  const head = Buffer.alloc(6 + 16 * images.length);
  head.writeUInt16LE(0, 0); head.writeUInt16LE(1, 2); head.writeUInt16LE(images.length, 4);
  let offset = head.length;
  images.forEach(({ px, png: data }, i) => {
    const e = 6 + 16 * i;
    head.writeUInt8(px >= 256 ? 0 : px, e); head.writeUInt8(px >= 256 ? 0 : px, e + 1);
    head.writeUInt16LE(1, e + 4); head.writeUInt16LE(32, e + 6);
    head.writeUInt32LE(data.length, e + 8); head.writeUInt32LE(offset, e + 12);
    offset += data.length;
  });
  return Buffer.concat([head, ...images.map((im) => im.png)]);
}

// The Paste from Spline Wire button: a clipboard with a curve on it, its points marked as the chain's
// pins are (what Copy points put there), in the site's colours (desktop/style.css).
const PASTE_THEMES = {
  light: { link: "#1e1e1e", mark: "#ffffff", ink: "#3b3b3b", paper: "#ffffff", curve: "#2456f0" },
  dark: { link: "#e9e9e6", mark: "#111111", ink: "#c9c9c5", paper: "#2a2a2a", curve: "#6f93ff" },
};
function paste(t: (typeof PASTE_THEMES)["light"]): string {
  const pts = [[11, 30], [15.5, 19.5], [25, 14.5]];
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">`
    + `<rect x="5" y="5" width="30" height="32" rx="3" fill="${t.paper}" stroke="${t.ink}" stroke-width="2.6"/>`
    + `<rect x="13" y="2" width="14" height="6.5" rx="1.6" fill="${t.ink}"/>`
    + `<path d="M11 30 C12.5 22, 17 16, 29 14" fill="none" stroke="${t.curve}" stroke-width="2.8" stroke-linecap="round"/>`
    + pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="2.9" fill="${t.link}"/><circle cx="${x}" cy="${y}" r="1.2" fill="${t.mark}"/>`).join("")
    + `</svg>`;
}

const masters = { [PATHS.logo]: readFileSync(at(PATHS.logo), "utf8"), [PATHS.logoDark]: readFileSync(at(PATHS.logoDark), "utf8") };
const light = rootSvg(masters[PATHS.logo]!), dark = rootSvg(masters[PATHS.logoDark]!);

const made: Record<string, string> = {};
function write(rel: string, data: Buffer | string, fromMaster = true): void {
  mkdirSync(dirname(at(rel)), { recursive: true });
  writeFileSync(at(rel), data);
  if (fromMaster) made[rel] = sha256(data);
}

const browser = await chromium.launch();
const page = await browser.newPage();

// The add-in's buttons: Fusion's sizes and themes.
const FUSION_SIZES = [16, 32, 64];
const fusionName = (size: number, theme: string, scale: number) => `${size}x${size}${theme === "dark" ? "-dark" : ""}${scale === 2 ? "@2x" : ""}.png`;
write(`${PATHS.addinLogo}/icon.svg`, masters[PATHS.logo]!);
for (const [folder, draw, fromMaster] of [
  [PATHS.addinLogo, (theme: string) => (theme === "dark" ? dark : light), true],
  [PATHS.addinPaste, (theme: string) => paste(PASTE_THEMES[theme as "light" | "dark"]), false],
] as const) {
  if (!fromMaster) write(`${folder}/icon.svg`, paste(PASTE_THEMES.light) + "\n", false);
  for (const theme of ["light", "dark"]) {
    for (const size of FUSION_SIZES) {
      for (const scale of [1, 2]) write(`${folder}/${fusionName(size, theme, scale)}`, await png(page, draw(theme), size * scale), fromMaster);
    }
  }
}

// The site: every page links these (vite.config.ts).
write(`${PATHS.web}/favicon.svg`, bothThemes(light, dark));
const icoImages = [];
for (const px of [16, 32, 48]) icoImages.push({ px, png: await png(page, light, px) });
write(`${PATHS.web}/favicon.ico`, ico(icoImages));
write(`${PATHS.web}/apple-touch-icon.png`, await png(page, onPaper(light, 180, 0.14), 180));

// For the stores: Autodesk's (framed, 120 px) and the iOS app's (1024 px; iOS rounds the corners itself).
write(`${PATHS.generated}/app-store-icon-120.png`, await png(page, onPaper(light, 120, 0.13, 2), 120));
write(`${PATHS.generated}/app-icon-1024.png`, await png(page, onPaper(light, 1024, 0.16), 1024));

await browser.close();

const manifest = {
  about: "Written by `npm run icons` (web/scripts/icons.ts) from the masters; tests/test_brand.py checks it. Do not edit.",
  masters: Object.fromEntries(Object.entries(masters).map(([k, v]) => [k, sha256(v)])),
  files: Object.fromEntries(Object.entries(made).sort(([a], [b]) => a.localeCompare(b))),
};
writeFileSync(at(`${PATHS.generated}/manifest.json`), JSON.stringify(manifest, null, 2) + "\n");
console.log(`${Object.keys(made).length} files from ${Object.keys(masters).join(", ")}:\n  ${Object.keys(made).join("\n  ")}`);
