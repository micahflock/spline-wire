// The Setup page (setup.ts, D37): on a first visit it covers the tool on load, with the hero above its four cards;
// once closed it comes back as Settings, a sheet that slides over the workspace when the person scrolls down
// anywhere on the tool (but over the photo in Measure a photo, where the wheel zooms, or over a list or readout
// that can still scroll down itself) or clicks the Settings tab at the bottom edge. Never in Fusion's palette.

import { fmtMm } from "../pipeline/chainlink";
import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render, unsafeSVG, type TemplateResult } from "../ui/html";
import { PROGRAMS, hasAddon, readPick, togglePick, writePick, type ProgramKey } from "./cad";
import { copyLink } from "./clipboard";
import { openProgramHelp, programHelp } from "./help";
import { HERO_STEPS, startHero } from "./hero";
import { unpair } from "./link";
import { qrSvg } from "./qr";
import { WheelIntent, opensOnLoad, setupCards, showsHero, wheelPixels, type SetupCard, type SetupInput } from "./setup";
import { CAD_KEY, FUSION, HAVE_CHAIN_KEY, SETUP_CLOSED_KEY, lastPhone, page, pairUrl, paired, phoneChain, refresh, store } from "./state";

/** The CAD card shows its programs to pick from: from opening while nothing is picked until Done, or after Change. */
let cadEditing = false;
/** The Setup page slides in (as Settings), rather than being there on load. */
let sliding = false;

const closedOnce = () => store.get(SETUP_CLOSED_KEY) === "1";
const pick = () => readPick(store.get(CAD_KEY));

function input(): SetupInput {
  const phone = lastPhone();
  return {
    haveChain: store.get(HAVE_CHAIN_KEY) === "1",
    phoneChain: phone ? phoneChain() : undefined,
    phone: phone ? { device: phone.device } : null,
    focalKnown: undefined,
    cad: pick(),
  };
}

/** Open the Setup page: on load for a first visit (no slide), else as Settings. */
export function openSetup(slide = true): void {
  if (FUSION || page.setupOpen) return;
  page.setupOpen = true;
  sliding = slide && !reducedMotion();
  cadEditing = pick().length === 0;
  refresh();
  const box = $("setup");
  box.scrollTop = 0;
  box.focus({ preventScroll: true });
}

/** Close it: to the coach if a phone is paired and there are no curves, else to the tool (the middle is drawn from
 * the page's state, curve-view.ts). Remembered, so it no longer opens on load. */
export function closeSetup(): void {
  if (!page.setupOpen) return;
  page.setupOpen = false;
  store.set(SETUP_CLOSED_KEY, "1");
  refresh();
  $("setup-tab").focus({ preventScroll: true });
}

export function renderSetup(): void {
  const box = $("setup"), tab = $("setup-tab");
  tab.hidden = FUSION || page.setupOpen;
  box.hidden = FUSION || !page.setupOpen;
  box.classList.toggle("sliding", sliding);
  // The workspace underneath stays still and out of reach while the page is over it.
  for (const el of document.querySelectorAll<HTMLElement>("body > header, body > .banner, body > .layout, body > footer")) {
    el.inert = page.setupOpen;
  }
  if (box.hidden) {
    render(nothing, box);
    return;
  }
  const i = input();
  const cards = setupCards(i);
  const hero = showsHero(closedOnce());
  render(html`<div class="setup-in">
    <button type="button" class="x" data-act="close-setup" aria-label="Close setup" @click=${closeSetup}>×</button>
    ${hero ? heroView() : nothing}
    <h2 id="setup-title" class="setup-title">${hero ? "Set up" : "Settings"}</h2>
    <ol class="cards">${cards.map((c, n) => cardView(c, n, i))}</ol>
    <div class="groups">
      ${groupChain()}
      ${groupLink()}
      ${groupCalibrate(i)}
      ${groupCad(i.cad)}
    </div>
  </div>`, box);
  const svg = box.querySelector<SVGSVGElement>(".hero svg");
  if (svg && !svg.dataset.started) {
    svg.dataset.started = "1";
    startHero(svg, box.querySelector<HTMLElement>(".hero .steps")!, reducedMotion());
  }
}

function heroView(): TemplateResult {
  return html`<div class="hero">
    <div>
      <div class="eyebrow">Curve capture for CAD</div>
      <h1 class="hero-title">A ruler for <em>curves</em>.</h1>
      <p class="lede">Wrap the chain round anything curved, a pipe, a moulding, a doorknob. Lift it off: it <b>holds the shape</b>.
        Photograph it with your phone, and the curve lands <b>in your CAD sketch</b>, in millimetres. No ruler, no calipers, no tracing.</p>
    </div>
    <div class="demo">
      <svg viewBox="0 0 700 500" role="img" aria-label="The chain wrapping a pipe, photographed, and the curve going into a sketch"></svg>
      <div class="steps" aria-hidden="true">${HERO_STEPS.map((s, n) => html`<span><i>0${n + 1}</i><b>${s}</b></span>`)}</div>
    </div>
  </div>`;
}

function cardView(c: SetupCard, n: number, i: SetupInput): TemplateResult {
  return html`<li class=${c.done ? "card done" : "card"} data-card=${c.key}>
    <div class="head"><span class="no">0${n + 1}</span><b>${c.label}</b><span class="mk" aria-label=${c.done ? "Done" : "Not done"}>${c.done ? "✓" : ""}</span></div>
    <p class="tx">${c.text}</p>
    ${cardBody(c, i)}
  </li>`;
}

function cardBody(c: SetupCard, i: SetupInput): TemplateResult | typeof nothing {
  switch (c.key) {
    case "chain":
      return c.done ? nothing : html`<div class="acts">
        <a class="btn" href="buy/">Buy a chain</a><a class="btn" href="print/">Print your own</a>
        <button type="button" class="btn plain" data-act="have-chain" @click=${haveChain}>I have a chain</button></div>`;
    case "link": {
      if (c.done) return nothing;
      const url = pairUrl();
      return html`${unsafeSVG(qrSvg(url, "QR code: the phone page, paired with this computer"))}
        <div class="url" data-pair-link>${url}</div>
        <button type="button" class="btn small" data-act="copy-link" @click=${() => void copyLink()}>Copy link</button>`;
    }
    case "calibrate":
      return nothing;
    case "cad":
      return cadEditing || !i.cad.length ? html`${cadChips(i.cad)}${i.cad.length
        ? html`<button type="button" class="btn small" data-act="cad-done" @click=${() => { cadEditing = false; refresh(); }}>Done</button>` : nothing}`
        : html`<button type="button" class="btn small" data-act="cad-change" @click=${() => { cadEditing = true; refresh(); }}>Change</button>`;
  }
}

/** The programs as keys that stay pressed once picked. */
function cadChips(picked: readonly ProgramKey[]): TemplateResult {
  return html`<div class="chips" role="group" aria-label="CAD software">${PROGRAMS.map((p) => html`<button type="button" class="chip"
    data-prog=${p.key} aria-pressed=${String(picked.includes(p.key))} @click=${() => pickProgram(p.key)}>${p.name}</button>`)}</div>`;
}

function pickProgram(key: ProgramKey): void {
  const before = pick();
  const next = togglePick(before, key);
  store.set(CAD_KEY, writePick(next));
  const added = next.includes(key) && !before.includes(key);
  if (added) openProgramHelp(key);
  refresh();
  // A program with an add-on: its install steps, open, below.
  if (added && hasAddon(key)) document.querySelector(`#setup .groups [data-prog="${key}"]`)?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "nearest" });
}

function haveChain(): void {
  store.set(HAVE_CHAIN_KEY, "1");
  refresh();
}

// ---- the settings below the cards --------------------------------------------------------------------------------

function groupChain(): TemplateResult {
  return html`<section class="grp" data-grp="chain" aria-labelledby="grp-chain"><h3 id="grp-chain">Chain</h3>
    <ul class="links"><li><a href="buy/">Buy a calibrated chain</a></li><li><a href="print/">Print your own</a></li></ul>
  </section>`;
}

function groupLink(): TemplateResult {
  const phone = lastPhone();
  const url = pairUrl();
  return html`<section class="grp" data-grp="link" aria-labelledby="grp-link"><h3 id="grp-link">Link</h3>
    <p>${phone ? (phone.device ? `Paired · ${phone.device}` : "Paired") : "No phone paired yet."}</p>
    <div class="url" data-pair-link>${url}</div>
    <div class="row"><button type="button" class="btn small" data-act="copy-link" @click=${() => void copyLink()}>Copy link</button>
      ${paired() ? html`<button type="button" class="btn small plain" data-act="unpair" @click=${() => void unpair()}>Unpair…</button>` : nothing}</div>
  </section>`;
}

function groupCalibrate(i: SetupInput): TemplateResult {
  const chain = i.phoneChain ? `Pitch ${fmtMm(i.phoneChain.pitch_mm)} mm` : i.phoneChain === null ? "The design's pitch: not calibrated" : "Not known yet";
  const focal = i.focalKnown ? "Set" : i.focalKnown === false ? "Not set" : "Not known yet";
  return html`<section class="grp" data-grp="calibrate" aria-labelledby="grp-calibrate"><h3 id="grp-calibrate">Calibrate</h3>
    <table class="kv"><tbody>
      <tr><th scope="row">Chain</th><td data-cal="chain">${chain}</td></tr>
      <tr><th scope="row">Focal length</th><td data-cal="focal">${focal}</td></tr>
    </tbody></table>
    <p class="aside">Both are set on the phone, in its Settings.</p>
  </section>`;
}

function groupCad(picked: readonly ProgramKey[]): TemplateResult {
  return html`<section class="grp wide" data-grp="cad" aria-labelledby="grp-cad"><h3 id="grp-cad">CAD</h3>
    ${cadChips(picked)}
    ${picked.length ? html`<div class="progs">${picked.map(programHelp)}</div>` : html`<p class="aside">Pick a program to see how to get curves into it.</p>`}
  </section>`;
}

// ---- opening it ----------------------------------------------------------------------------------------------------

/** Whether something under `el` (or the page itself) can still scroll down: then the wheel is its, not the sheet's. */
function canScrollDown(el: Element | null): boolean {
  for (let e = el; e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
    if (/(auto|scroll|overlay)/.test(getComputedStyle(e).overflowY) && e.scrollHeight - e.clientHeight - e.scrollTop > 1) return true;
  }
  const d = document.scrollingElement;
  return !!d && d.scrollHeight - d.clientHeight - d.scrollTop > 1;
}

const intent = new WheelIntent();

/** The page's events for the Setup page: the tab, the wheel, Escape; and open on load for a first visit. */
export function wireSetup(curves: number): void {
  if (FUSION) return;
  $("setup-tab").addEventListener("click", () => openSetup());
  // Passive and on the document: the photo's own wheel listener (photo/view.ts, zoom) has run by then and said so.
  document.addEventListener("wheel", (ev) => {
    if (page.setupOpen || ev.ctrlKey) return;
    const target = ev.target instanceof Element ? ev.target : null;
    const usable = !ev.defaultPrevented && !target?.closest(".photo-svg, dialog") && !canScrollDown(target);
    if (intent.step(wheelPixels(ev.deltaY, ev.deltaMode, innerHeight), ev.timeStamp, usable)) openSetup();
  }, { passive: true });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && page.setupOpen && !document.querySelector("dialog[open]")) closeSetup();
  });
  if (opensOnLoad(closedOnce(), curves)) openSetup(false);
}
