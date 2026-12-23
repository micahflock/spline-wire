// The opening of a first visit, the same on the computer page (desktop/setup-view.ts) and the phone page
// (phone/intro.ts): the headline, what splinelink is for (D42 has the words) and the demo (hero.ts). Its look: opening.css.

import { reducedMotion } from "../ui/dom";
import { html, type TemplateResult } from "../ui/html";
import { THINGS, startHero } from "./hero";
import { STEPS } from "./motion";

export function openingView(): TemplateResult {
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
      <div class="pic"><div data-hero="picture" role="img" aria-label="The chain is wrapped on an object, lifted off and photographed, and its curve becomes a part that fits the object."></div>
        <span class="makes" data-hero="makes"></span><button type="button" class="hold" data-hero="hold"></button></div>
      <div class="steps" data-hero="steps" aria-hidden="true">${STEPS.map(([s]) => html`<span><b>${s}</b></span>`)}</div>
    </div>
  </div>`;
}

let running: { demo: Element; stop(): void } | null = null;

/** Start the demo of the opening drawn in `box`, once for each time it is put on the page: its pictures are its own
 * from then on. With null the opening has left the page, and the demo stops. */
export function runOpening(box: HTMLElement | null): void {
  const demo = box?.querySelector<HTMLElement>(".demo") ?? null;
  if (demo === (running?.demo ?? null)) return;
  running?.stop();
  running = demo && { demo, stop: startHero(demo, reducedMotion()) };
}
