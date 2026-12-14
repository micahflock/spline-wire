// The history: past curves as tiles (only the chain and the curve, no photo; its star and name, a dot for Check
// or Failed, a mark for a curve a paired computer hasn't got), the newest TILES and ••• for the rest. Drawn with
// lit-html, keyed by photo id, so a refresh changes only the tiles that changed.

import { $, reducedMotion } from "../ui/dom";
import { html, nothing, render, repeat } from "../ui/html";
import { curveDrawing } from "./drawings";
import { STAR, send } from "./icons";
import { tagOf, titleOf } from "./labels";
import { unsent } from "./link";
import { select } from "./photo-edit";
import type { PhotoRecord } from "./photos";
import { nameOf, starOf } from "./send";
import { lookOf, onRefresh, state } from "./state";
import { visitNote } from "./wording";

/** The history's first tiles; ••• shows the rest. */
export const TILES = 12;
let fullHistory = false;


/** A tile's drawing, made again only when its curve or chain changes. It is kept as the element itself, which the tile
 * shows as it is: with the full history (up to 200 curves), drawing and parsing every tile's SVG on each refresh, or
 * each time ••• shows them again, would cost more than the rest of the page's drawing. */
const drawings = new WeakMap<PhotoRecord, { curve: Curve; key: string; svg: Node }>();
type Curve = Parameters<typeof curveDrawing>[0];
function drawingOf(r: PhotoRecord, c: Curve): Node {
  const key = JSON.stringify(lookOf(r));
  const was = drawings.get(r);
  if (was && was.curve === c && was.key === key) return was.svg;
  const t = document.createElement("template");
  t.innerHTML = curveDrawing(c, 1, { look: lookOf(r) });     // its values are numbers and the chain's preset
  const svg = t.content.firstChild!;
  drawings.set(r, { curve: c, key, svg });
  return svg;
}

/** One tile. `on`: the photo shown on the card; `notSent`: a paired computer hasn't got its curve. */
export function tile(r: PhotoRecord, on: boolean, notSent: boolean, open: (e: Event) => void) {
  const [tag, label] = tagOf(r);
  const c = r.doc?.curve;
  return html`<button type="button" class=${`tile${on ? " on" : ""}${notSent ? " unsent" : ""}`} data-id=${r.id} data-status=${r.status}
    data-photo=${r.photoDeleted ? "deleted" : nothing} aria-label=${`Open ${titleOf(r)}, ${label}${notSent ? ", not sent to the computer" : ""}`}
    @click=${open}>${c && c.pins.length > 1 ? drawingOf(r, c) : html`<span class="wait">${tag === "bad" ? "—" : "…"}</span>`}${
    starOf(r).on ? html`<span class="tl">${STAR}<span>${nameOf(r).text}</span></span>` : nothing}${
    tag === "chk" || tag === "bad" ? html`<span class=${`dot ${tag}`}></span>` : nothing}${
    notSent ? html`<span class="unsent-chip">${send(2.4)}</span>` : nothing}</button>`;
}

const open = (e: Event) => {
  void select((e.currentTarget as HTMLElement).dataset.id!);
  scrollTo({ top: 0, behavior: reducedMotion() ? "auto" : "smooth" });
};

function update(): void {
  const { order, records, visitOnly } = state;
  $("photos-box").hidden = order.length === 0;
  $("visit-note").textContent = visitOnly ? visitNote(visitOnly) : "";
  $("visit-note").hidden = !visitOnly;
  const shown = fullHistory ? order : order.slice(0, TILES);
  render(repeat(shown, (id) => id, (id) => {
    const r = records.get(id)!;
    return tile(r, id === state.selected, unsent(r), open);
  }), $("photos"));
  const more = $("more");
  more.hidden = order.length <= TILES;
  more.setAttribute("aria-expanded", String(fullHistory));
  more.setAttribute("aria-label", fullHistory ? "Show less history" : "Show the full history");
  more.firstElementChild!.textContent = fullHistory ? "▲" : "•••";
}

export function mountHistory(): void {
  $("more").onclick = () => {
    fullHistory = !fullHistory;
    update();
  };
  onRefresh(["photos", "pairing", "settings"], update);
}
