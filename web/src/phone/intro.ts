// The opening on a phone that has nothing yet (D42): no calibrated chain, no paired computer and no curve. It is the
// computer page's (../opening/), in place of the tool, and ends in the ways to a chain and a button on to setup.
// Someone who scans a chain card or a pairing code has come to set up, and never sees it, whatever becomes of the code.
//
// Continuing is remembered for the visit (sessionStorage): the page reloaded stays at setup.

import { openingView, runOpening } from "../opening/opening";
import { hashParam } from "../relay/pairing";
import { $ } from "../ui/dom";
import { html, nothing, render } from "../ui/html";
import { onRefresh, paired, refresh, state } from "./state";

export interface IntroInput {
  /** The person has gone on to setup, or came with a code. */
  past: boolean;
  /** A chain of the phone's own is in use, from a card, typed or measured (settings.ts cal). */
  chain: boolean;
  paired: boolean;
  /** The curves on the phone, or null until they are read from its storage. */
  curves: number | null;
}

/** Whether the opening is shown; null while the stored curves, which decide it, are still being read. */
export function showsIntro(i: IntroInput): boolean | null {
  if (i.past || i.chain || i.paired) return false;
  return i.curves === null ? null : i.curves === 0;
}

/** The address of a chain card (`#cal=`) or a pairing code (`#pair=`). */
export const isCodeLink = (url: string): boolean =>
  ["cal", "pair"].some((key) => hashParam(new URL(url).hash, key) !== undefined);

const KEY = "splinelink-phone:intro";
let past = false;

function leave(): void {
  past = true;
  try {
    sessionStorage.setItem(KEY, "past");
  } catch { /* no sessionStorage: until the page is reloaded */ }
}

/** The answer is needed before the page's other modules take a code out of the address: main.ts imports this one. */
function arrive(): void {
  try {
    past = sessionStorage.getItem(KEY) !== null;
  } catch { /* as above */ }
  if (isCodeLink(location.href)) leave();
}
arrive();

/** Is the opening on the page, or may it still come: then the setup card waits (setup-view.ts). */
export const introShown = (): boolean => now() !== false;

const now = () => showsIntro({ past, chain: state.settings.cal !== null, paired: paired(), curves: state.recordsLoaded ? state.order.length : null });

function goOn(): void {
  leave();
  refresh("settings");
  scrollTo(0, 0);
  $("setup-title").focus({ preventScroll: true });
}

function update(): void {
  const show = now(), box = $("intro");
  // The class the page comes with (index.html, phone.css) keeps the tool from flashing up before the opening.
  document.documentElement.classList.toggle("intro-wait", show === null);
  document.documentElement.classList.toggle("intro-on", show === true);
  box.hidden = !show;
  render(show ? html`${openingView()}
    <div class="ways"><a class="btn" href="../print/">Print a chain</a><a class="btn" href="../buy/">Buy a chain</a></div>
    <button type="button" class="ck scan" id="intro-on" @click=${goOn}><b>Continue to setup</b></button>` : nothing, box);
  runOpening(show ? box : null);
}

export function mountIntro(): void {
  // A code opened in this tab changes the address only after its `#`: the page isn't loaded again.
  window.addEventListener("hashchange", (e) => {
    if (!isCodeLink(e.newURL)) return;
    leave();
    refresh("settings");
  });
  onRefresh(["photos", "pairing", "settings"], update);
}
