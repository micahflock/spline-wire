// The expanded view: a part of the page, in its flow, shown in place of the page's own content while open
// (no overlay, no scroll of its own: the page scrolls as usual). The photo's box keeps its size while the page
// scrolls (phone.css), so the editor never refits under a finger.
//
// Opening and closing animate with the browser's view transition where it has one (Safari 18, Chrome 111,
// Firefox 144): it snapshots the page before and after and morphs the photo's box and its corner keys between
// the card and the view (their view-transition-names, phone.css), crossfading the rest; the page itself stays
// as it is. The pictures inside the box are not stretched to it (it changes shape, so they would grow past
// both ends): `animatePictures` moves and scales them so the chain goes from where and how big the card shows it
// to where and how big the view does, both snapshots in step. Elsewhere, and with reduced motion, it switches at once.
// Imperative by nature (Web Animations on the transition's pseudo-elements); what the view shows is drawn by
// result-view.ts and photo-edit.ts.

import { $, reducedMotion } from "../ui/dom";
import { cameraView } from "./capture";
import { editor, photoSvg, taps } from "./photo-edit";
import { endRename } from "./result-view";
import { refresh, selectedRecord, state } from "./state";

/** Where the page was scrolled to when the view opened: back there when it closes. */
let scrolledTo = 0;

/** Show the page or the view, as `state.expanded` says now (a transition overtaken by another applies the newest). */
function showExpanded(): void {
  const { expanded } = state;
  $("page").hidden = expanded;
  $("xv").hidden = !expanded;
  $("expand").setAttribute("aria-expanded", String(expanded));
  if (expanded) {
    refresh("photo");
    scrollTo(0, 0);
    editor.frame();
    $<HTMLButtonElement>("collapse").focus({ preventScroll: true });
  } else {
    scrollTo(0, scrolledTo);
    if (!$("result").hidden) $<HTMLButtonElement>("expand").focus({ preventScroll: true });
  }
}

/** The view transition's length and easing: as phone.css gives its groups. */
const VT_MS = 280, VT_EASE = "cubic-bezier(.3, 0, 0, 1)";

/** The picture in the card or in the view (the photo, or the drawing once the photo is deleted). */
function pictureOf(inView: boolean): SVGSVGElement | null {
  if (!inView) return $("card-pic").querySelector("svg");
  return $("x-drawing").hidden ? photoSvg : $("x-drawing").querySelector("svg");
}

/** Where a picture's content is on the screen: its user units (photo px, or mm) to the screen, its centre and size. */
interface Placed { m: DOMMatrix; cx: number; cy: number; w: number; h: number }
function placeOf(el: SVGSVGElement | null): Placed | null {
  const m = el?.getScreenCTM(), b = el?.getBoundingClientRect();
  return m && b?.width && b.height ? { m, cx: b.left + b.width / 2, cy: b.top + b.height / 2, w: b.width, h: b.height } : null;
}

/** The two snapshots of the picture in the morphing box (phone.css keeps each at its own size, clipped to the box).
 * They are moved and scaled so that both show the chain at the same place and size all the way: at the start where
 * the old picture has it, at the end where the new one has it. Its content point at the old picture's centre leads;
 * `r` is how much bigger the new picture draws it. (Both are transformed about their centres, which are the box's.)
 * As they show the same thing in the same place, they are not crossfaded (half see-through, the box's background
 * would show at the edge of the smaller): the one that covers more of the box stays opaque underneath, the other
 * fades over it (in when it is the new one, out when the old). Returns the animations, which the transition's end
 * must cancel: they hold their last frame, and the next transition's snapshots have the same names. */
function animatePictures(from: Placed | null, to: Placed | null): Animation[] {
  const root = document.documentElement, timing = { duration: VT_MS, easing: VT_EASE, fill: "both" as const };
  const OLD = "::view-transition-old(x-photo)", NEW = "::view-transition-new(x-photo)";
  const r = from && to ? to.m.a / from.m.a : NaN;
  if (!from || !to || !Number.isFinite(r) || r < 0.05 || r > 20) {
    return [root.animate({ opacity: [0, 1] }, { ...timing, pseudoElement: NEW })];      // just the new over the old
  }
  const p = new DOMPoint(from.cx, from.cy).matrixTransform(from.m.inverse()).matrixTransform(to.m);
  const dx = p.x - to.cx, dy = p.y - to.cy;
  const moves = [
    root.animate({ transform: ["none", `translate(${dx}px, ${dy}px) scale(${r})`] }, { ...timing, pseudoElement: OLD }),
    root.animate({ transform: [`translate(${-dx / r}px, ${-dy / r}px) scale(${1 / r})`, "none"] }, { ...timing, pseudoElement: NEW }),
  ];
  // How much of the box each covers where it covers least: the old at the end, the new at the start.
  const oldCover = Math.min((from.w * r) / to.w, (from.h * r) / to.h), newCover = Math.min(to.w / r / from.w, to.h / r / from.h);
  const oldUnder = oldCover > newCover;
  root.classList.toggle("vt-old-over", !oldUnder);
  return [...moves, oldUnder ? root.animate({ opacity: [0, 1] }, { ...timing, pseudoElement: NEW })
    : root.animate({ opacity: [1, 0] }, { ...timing, pseudoElement: OLD })];
}

/** The view's settings sliding out from under the photo (new: opening) or back under it (old: closing), fading
 * as they go (phone.css clips them to their place). Made afresh for each transition, like the pictures': as CSS
 * keyframes on the transition's pseudo-elements the slide ran on the first transition only, in Safari. */
function slideSheet(opening: boolean): Animation[] {
  const root = document.documentElement, timing = { duration: VT_MS, easing: VT_EASE, fill: "both" as const };
  const away = { transform: "translateY(-240px)", opacity: 0 }, home = { transform: "none", opacity: 1 };
  return [opening ? root.animate([away, home], { ...timing, pseudoElement: "::view-transition-new(x-sheet)" })
    : root.animate([home, away], { ...timing, pseudoElement: "::view-transition-old(x-sheet)" })];
}

/** showExpanded, animated where the browser can and the person has not asked for less motion. */
function switchView(animate: boolean): void {
  if (!animate || reducedMotion() || !document.startViewTransition) {
    showExpanded();
    return;
  }
  const root = document.documentElement;
  root.classList.add("vt");                       // while it runs (the end-to-end tests wait for it)
  root.classList.toggle("vt-drawing", !!selectedRecord()?.photoDeleted);
  for (const c of ["chk", "bad"]) root.classList.toggle(`vt-${c}`, $("result").classList.contains(c));   // the frame's colour
  const opening = state.expanded, from = placeOf(pictureOf(!opening));     // the picture shown before the switch
  let to: Placed | null = null;
  const t = document.startViewTransition(() => {
    showExpanded();
    to = placeOf(pictureOf(state.expanded));
  });
  let pictures: Animation[] = [];
  void t.ready.then(() => {
    // The page is not snapshotted (phone.css): the one now shown fades in around the moving pieces.
    const page = $(opening ? "xv" : "page").animate({ opacity: [0, 1] }, { duration: VT_MS, easing: VT_EASE });
    pictures = [...animatePictures(from, to), ...slideSheet(opening), page];
  }, () => {});
  void t.finished.finally(() => {
    for (const a of pictures) a.cancel();
    root.classList.remove("vt", "vt-drawing", "vt-old-over", "vt-chk", "vt-bad");
  });
}

export function openExpanded(): void {
  if (state.expanded || !state.selected) return;
  state.expanded = true;
  scrolledTo = scrollY;
  history.pushState({ ...(history.state ?? {}), expanded: true }, "");
  switchView(true);
}

/** Back to the page, where it was. `fromHistory`: the back gesture or key did it; `animate`: false when the
 * browser has already animated it (Safari's swipe back). */
export function closeExpanded(fromHistory = false, animate = true): void {
  if (!state.expanded) return;
  state.expanded = false;
  taps.cancel();
  if (state.renaming?.where === "view") endRename(true);
  if (!fromHistory && history.state?.expanded) history.back();
  switchView(animate);
}

export function mountExpanded(): void {
  // Loaded again with the expanded view open: it starts closed, so its entry in the history goes too. Left there, the
  // next Back would seem to do nothing.
  if (history.state?.expanded) history.back();
  $("expand").onclick = openExpanded;
  $("collapse").onclick = () => closeExpanded();
  addEventListener("popstate", (e: PopStateEvent) => {
    if (state.expanded && !history.state?.expanded) closeExpanded(true, !e.hasUAVisualTransition);
  });
  addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.key === "Escape" && state.expanded && !state.renaming && !cameraView.isOpen) closeExpanded();
  });
}
