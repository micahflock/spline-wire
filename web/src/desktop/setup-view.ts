// The rest of the page round the tool (setup.ts; D38): the opening words and the demo in the tool's place on a first
// visit, the strip along the tool's bottom edge, and under it the settings in three columns, Chain, Phone and CAD.
// Each setting is here and nowhere else on the site's computer pages. The strip sticks to the top as the columns'
// heading once the page is scrolled to them. In a narrow window the columns are three headings, one open at a time.
// None of it in Fusion's palette.

import { fmtMm } from "../pipeline/chainlink";
import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { hasAddon, type ProgramKey } from "./cad";
import { cadChips, cadPick, onPicked } from "./cad-pick";
import { copyLink } from "./clipboard";
import { fold, openFold } from "./fold";
import { programHelp } from "./help";
import { HERO_STEPS, THINGS, startHero } from "./hero";
import { unpair } from "./link";
import { chainFields, focalRow } from "./measure-settings";
import { qrSvg } from "./qr";
import { cells, chainStep, firstToDo, lensText, phoneStep, showsHello, type Cell, type ColumnKey, type SetupInput } from "./setup";
import { FUSION, chainNow, lastPhone, page, pairUrl, phoneLens, refresh, relayUrl } from "./state";

/** As setup.css has it: below this width the columns are headings that open. */
const narrow = () => matchMedia("(max-width: 820px)").matches;

function input(): SetupInput {
  const phone = lastPhone();
  return { chain: chainNow(), phone: phone && { device: page.phoneHere?.device || phone.device }, lens: phone ? phoneLens() : undefined, cad: cadPick() };
}

export function renderSetup(): void {
  if (FUSION) return;
  const i = input(), all = cells(i);
  const hello = showsHello({ paired: i.phone !== null, curves: page.inbox.curves.length, draft: page.draft !== null });
  document.body.classList.toggle("first-visit", hello);
  render(hello ? helloView() : nothing, $("hello"));
  if (hello) runHero();
  render(html`${all.map(cellView)}<button type="button" class="updown" data-act="updown" @click=${() => go(atSettings() ? 0 : settingsTop())}></button>`, $("strip"));
  flashChanged(all);
  const shown = openColumn === undefined ? firstToDo(all) : openColumn;
  const bodies: Record<ColumnKey, () => TemplateResult> = { chain: () => chainColumn(i), phone: () => phoneColumn(i), cad: () => cadColumn(i) };
  render(all.map((c) => html`<section class=${c.key === shown ? "col open" : "col"} data-col=${c.key} aria-label=${c.label} tabindex="-1">
    <button type="button" class="colh ${c.state}" aria-expanded=${String(c.key === shown)} @click=${() => {
      openColumn = c.key === shown ? null : c.key;
      refresh();
    }}>${mark(c)}<span>${c.label}</span></button>
    <div class="colb">${bodies[c.key]()}</div></section>`), $("columns"));
  sayWhichWay();
}

// ---- the first visit ----------------------------------------------------------------------------------------------

function helloView(): TemplateResult {
  return html`<div class="hero">
    <div><h2 class="hero-title">A ruler for <em>curves</em>.</h2>
      <p class="lede">Trace an irregular shape, like a banister or a handlebar, and bring it into CAD as a reference curve. Then model your
        part against that curve.</p>
      <p>Wrap the chain along the edge you want to measure, lift the chain off, and photograph it with your phone. The phone measures the
        curve and sends it to your computer.</p>
      <p>The website is free to use. You can print the chain yourself or buy one that is already calibrated. There are no accounts, and your
        photos never leave the device they're taken on.</p></div>
    <div class="demo">
      <div class="things" role="group" aria-label="Example">${THINGS.map((t) => html`<button type="button" data-thing=${t.name}>${t.name}</button>`)}</div>
      <div class="pic"><div data-hero="picture"></div><span class="makes" data-hero="makes"></span></div>
      <div class="steps" data-hero="steps" aria-hidden="true">${HERO_STEPS.map((s) => html`<span><b>${s}</b></span>`)}</div>
    </div>
  </div>`;
}

let heroIn: Element | null = null;

/** Start the demo, once for each time it is put on the page: its pictures are its own from then on. */
function runHero(): void {
  const demo = document.querySelector<HTMLElement>("#hello .demo")!;
  if (demo === heroIn) return;
  heroIn = demo;
  startHero(demo, reducedMotion());
}

// ---- the strip ----------------------------------------------------------------------------------------------------

const mark = (c: Cell) => html`<span class="mk" aria-hidden="true">${{ done: "✓", half: "!", todo: "" }[c.state]}</span>`;

function cellView(c: Cell): TemplateResult {
  return html`<button type="button" class="cellb ${c.state}" data-cell=${c.key} aria-label=${`${c.label}: ${c.text}`} @click=${() => showColumn(c.key)}>
    ${mark(c)}<span class="t"><span class="lg">${c.label}</span><span class="v"><span class="wide">${c.text}</span><span class="short">${c.short}</span></span></span></button>`;
}

let said: Record<string, string> | null = null;

/** A cell whose words have just changed (a phone paired, its lens learned) lights up once. */
function flashChanged(all: readonly Cell[]): void {
  if (!Object.keys(page.chains).length) return;                // the presets come a moment after the page: not news
  const before = said;
  said = Object.fromEntries(all.map((c) => [c.key, c.text]));
  if (!before) return;
  for (const c of all) if (before[c.key] !== c.text && c.state !== "todo") light(`[data-cell="${c.key}"]`, "--link", 1600);
}

/** A colour that fades away, where the eye should go. */
function light(where: string, colour: string, ms: number): void {
  if (reducedMotion()) return;
  document.querySelector(where)?.animate([{ backgroundColor: `color-mix(in srgb, var(${colour}) 32%, transparent)` }, { backgroundColor: "transparent" }],
    { duration: ms, easing: "ease-out" });
}

// ---- getting there and back ---------------------------------------------------------------------------------------

/** The column open in a narrow window: undefined until the person opens or closes one (setup.ts firstToDo), null for none. */
let openColumn: ColumnKey | null | undefined;

const go = (top: number) => scrollTo({ top, behavior: reducedMotion() ? "auto" : "smooth" });
const topUnderStrip = (el: Element) => Math.max(0, el.getBoundingClientRect().top + scrollY - $("strip").offsetHeight);
const settingsTop = () => topUnderStrip($("columns"));
const atSettings = () => scrollY > 40 && scrollY > settingsTop() - 80;

/** Back up to the curve or photo on show. */
export function scrollToTool(): void {
  if (!FUSION && scrollY > 0) go(0);
}

function showColumn(key: ColumnKey): void {
  openColumn = key;
  refresh();
  const col = document.querySelector<HTMLElement>(`[data-col="${key}"]`)!;
  col.focus({ preventScroll: true });
  go(narrow() ? topUnderStrip(col) : settingsTop());
  light(`[data-col="${key}"]`, "--curve", 900);         // which of the three, or that it is here already
}

/** The strip's last key: down to the settings, or back up to the curves; not there while the window shows it all. */
function sayWhichWay(): void {
  const key = document.querySelector<HTMLElement>("#strip .updown");
  const up = atSettings();
  if (!key) return;
  key.hidden = !up && document.documentElement.scrollHeight - innerHeight < 40;
  if (key.dataset.up === String(up)) return;
  key.dataset.up = String(up);
  key.innerHTML = up ? "<span>Curves</span> ↑" : "<span>Settings</span> ↓";
  key.setAttribute("aria-label", up ? "Up to the curves" : "Down to the settings");
}

export function wireSetup(): void {
  if (FUSION) return;
  addEventListener("scroll", sayWhichWay, { passive: true });
  addEventListener("resize", sayWhichWay);
}

/** A program just picked, here or in the Into CAD panel (cad-pick.ts): its steps open. One with an add-on to install
 * has them brought into view, wherever it was picked. */
onPicked((key: ProgramKey) => {
  openFold(`cad-${key}`);
  openColumn = "cad";
  refresh();
  if (hasAddon(key)) document.querySelector(`[data-fold="cad-${key}"]`)?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "nearest" });
});

// ---- the columns --------------------------------------------------------------------------------------------------

const step = (key: string, n: number, title: string, body: TemplateResult) =>
  html`<div class="step" data-step=${key}><h3><i>${n}</i>${title}</h3>${body}</div>`;

const rows = (all: readonly (readonly [string, string])[]) =>
  html`<table class="rows"><tbody>${all.map(([k, v]) => html`<tr data-row=${k}><th scope="row">${k}</th><td>${v}</td></tr>`)}</tbody></table>`;

/** The pairing code, and its link for a phone that can't scan it: copied, or shown to copy by hand where copying fails. */
function pairCode(): TemplateResult {
  const url = pairUrl();
  return html`<div class="qr-row">${unsafeSVG(qrSvg(url, "QR code: the phone page, paired with this computer"))}
    <div><p>Scan this code with your phone's camera app, or with the <b>Scan</b> button on the phone page.</p>
      <div class="url" data-pair-link ?hidden=${!page.linkShown}>${url}</div>
      <button type="button" class="btn small" data-act="copy-link" @click=${() => void copyLink()}>Copy link instead</button></div></div>`;
}

const SET_BY = { phone: "the phone", wizard: "calibration on this computer", card: "the chain's card", earlier: "an earlier phone" } as const;

function chainColumn(i: SetupInput): TemplateResult {
  const { chain, phone } = i, to = chainStep(i);
  const get = html`<div class="acts"><a class="btn" href="buy/">Buy a chain</a><a class="btn" href="print/">Print your own</a></div>`;
  return html`
    ${to === "get" ? step("get", 1, "Get a chain", html`${get}
      <p>If you already have a chain, scan the code on its card with your phone. This step is ${phone ? "then marked done" : "marked done once the phone is paired"}.</p>
      <p class="quiet">If you printed your own chain, <a href="print/#calibrate">calibrate it</a> before you use it.</p>`) : nothing}
    ${to === "calibrate" ? step("calibrate", 1, "Calibrate your chain", html`
      <p>The phone is using the design pitch of ${fmtMm(chain!.pitch_mm)} mm. Scan the code on the chain's card with the phone, or calibrate the chain with calipers.</p>
      <div class="acts"><a class="btn" href="print/#calibrate">Calibrate the chain</a></div>
      <p class="quiet">If you don't have a chain yet, <a href="buy/">buy one</a> or <a href="print/">print your own</a>.</p>`) : nothing}
    ${to === "send" ? step("send", 1, "Send the calibration to your phone", pairCode()) : nothing}
    ${chain && chain.from !== "design" ? html`${rows([["Pitch", `${fmtMm(chain.pitch_mm)} mm`], ["Half width", `${fmtMm(chain.half_width_mm)} mm`],
        ["Set by", SET_BY[chain.from]]])}
      <div class="acts more"><a class="btn small" href="print/#calibrate">Calibrate again</a><a class="btn small plain" href="buy/">Buy another</a><a
        class="btn small plain" href="print/">Print another</a></div>` : nothing}
    ${fold("chain-more", "Advanced", chainFields(), true)}`;
}

function phoneColumn(i: SetupInput): TemplateResult {
  const { phone, lens } = i, to = phoneStep(i);
  const its = !lens ? "not known until the phone's page is open" : !lens.known ? "not set" : lens.focal35 === null ? "set" : `${lensText(lens.focal35)} (35 mm equiv.)`;
  return html`
    ${to === "pair" ? step("pair", 2, "Pair your phone", pairCode()) : nothing}
    ${to === "lens" ? step("lens", 2, "Set your phone's lens", html`
      <p>Take any photo with your phone's camera app. Then ${page.inbox.curves.length ? html`tap <b>Choose photo</b> in the splinelink page's <b>Settings</b>`
        : html`tap <b>Choose photo</b> on the splinelink page`} and select that photo. You only need to do this once per phone.</p>`) : nothing}
    ${phone ? html`${rows([["Phone", phone.device || "paired"], ["Phone's page", page.phoneHere ? "open now" : "closed"], ["Lens", its]])}
      ${fold("phone-pair", "Pair another phone", html`<div class="code">${pairCode()}</div>`)}
      ${fold("phone-unpair", "Unpair", html`<p>Every phone paired with this computer will have to scan a new code. Curves already on this computer are kept.</p>
        <button type="button" class="btn small" data-act="unpair" @click=${() => void unpair()}>Unpair…</button>`)}` : nothing}
    ${fold("phone-more", "Advanced", html`<table class="rows"><tbody>${focalRow()}
        <tr data-row="Relay"><th scope="row">Relay</th><td>${relayUrl ? new URL(relayUrl).host : "none"}</td></tr></tbody></table>
      <p class="quiet">The camera, the live view and the stored photos have their settings on the phone's own page.</p>`, true)}`;
}

function cadColumn({ cad }: SetupInput): TemplateResult {
  // The chips stay the same elements as the step goes, so a chip pressed keeps the focus.
  return html`
    <div class=${cad.length ? "picked" : "step"} data-step="cad">${cad.length ? nothing
      : html`<h3><i>3</i>Pick your CAD</h3><p>Your choice sets which export buttons appear beside each curve.</p>`}${cadChips(cad)}</div>
    ${cad.map(programHelp)}
    ${fold("cad-other", "If your CAD isn't listed", html`<p>Most CAD programs can open the <b>DXF</b>, which is in millimeters. SVG, CSV and other formats are under
      <b>More exports</b> beside each curve.</p>`, true)}`;
}
