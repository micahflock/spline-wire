// The header and footer every small page has (/print/, /buy/, /privacy/, the phone's /phone/calibrate/): the tool's
// name and its chain, the way to the other pages, and the key back to the curves. Written into the pages when they
// are built (vite.config.ts pageShell puts them where a page says <!--header--> and <!--footer-->), so there is one
// source and nothing to wait for. public/404.html, served as it is, repeats them with absolute addresses
// (shell.test.ts checks that it does).

import { chainArt, reachMm } from "../drawing/chain-art";
import type { Point } from "../core/types";
import { HERO_CHAIN, HERO_PINS } from "../opening/motion";

export const CONTACT = "contact@splinelink.com";
export const SOURCE = "https://github.com/micahflock/spline-wire";

export type SmallPage = "print" | "buy" | "privacy" | "phone/calibrate";

/** The whole chain, laid straight. */
function strip(): string {
  const r = reachMm(HERO_CHAIN) + 0.5, at = Array.from({ length: HERO_PINS }, (_, k): Point => [k * HERO_CHAIN.pitch_mm, 0]);
  return `<svg viewBox="${-r} ${-r} ${(HERO_PINS - 1) * HERO_CHAIN.pitch_mm + 2 * r} ${2 * r}" preserveAspectRatio="xMinYMid meet" aria-hidden="true">${
    chainArt(HERO_CHAIN, at, 1)}</svg>`;
}

const link = (here: SmallPage, to: SmallPage, text: string): string =>
  here === to ? `<a href="./" aria-current="page">${text}</a>` : `<a href="../${to}/">${text}</a>`;

export function pageHeader(here: SmallPage): string {
  // On the phone's own wizard the name goes back to the phone page, and there is nowhere else to go.
  const phone = here === "phone/calibrate";
  return `<header class="top">
  <a class="mark" href="../" aria-label="splinelink, ${phone ? "back to the phone page" : "the home page"}">spline<span>·</span>link</a>
  <div class="strip">${strip()}</div>${phone ? "" : `
  <nav aria-label="Pages">${link(here, "print", "Print")}${link(here, "buy", "Buy")}</nav>
  <a class="btn" href="../">Your curves</a>`}
</header>`;
}

export function pageFooter(here: SmallPage, build: string): string {
  const links = here === "phone/calibrate" ? "" : `<nav aria-label="splinelink pages">${link(here, "print", "Print your own")}${
    link(here, "buy", "Buy a chain")}${link(here, "privacy", "Privacy")}<a href="mailto:${CONTACT}">Contact</a><a href="${SOURCE}">Source</a></nav>`;
  return `<footer class="foot">${links}<span id="build">${build}</span></footer>`;
}
