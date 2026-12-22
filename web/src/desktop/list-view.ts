// The list of curves: one tile each, newest first, the curve's drawing with its star and name over it (as the
// phone's history tiles), its Check dot and, in Fusion, where it went; a photo being measured here on top. Arrow
// keys move through the tiles, Delete deletes. Drawn from state with lit-html, keyed by curve: a tile keeps its
// element (its focus, its flash) while the list is drawn again.

import type { Curve } from "../relay/messages";
import { $ } from "../ui/dom";
import { html, nothing, render, repeat, unsafeSVG, type TemplateResult } from "../ui/html";
import { curveDrawing } from "../phone/drawings";
import { pieces } from "./corners";
import { remove } from "./curve-edits";
import { markTag } from "./fusion-ui";
import { splineSamples } from "./spline";
import { FUSION, ids, lookOf, page, refresh, selection, shapedOf, shown, title } from "./state";
import { STAR_SVG } from "./svg";
import { clockTime, exactTime } from "./when";
import { plural } from "./wording";

export interface TileModel {
  id: string;
  /** On show. */
  current: boolean;
  /** Just arrived, changed or added: the tile flashes once. */
  flash: boolean;
  /** What it says to a screen reader: the tile shows only the drawing. */
  label: string;
  /** Its tooltip: the photo and the exact time. */
  tip: string;
  /** The curve's drawing, an SVG string (phone/drawings.ts curveDrawing). */
  drawing: string;
  star: boolean;
  name: string;
  check: boolean;
  /** In Fusion: where it went (fusion-ui.ts markTag). */
  tag?: TemplateResult | string;
}

export interface ListModel {
  /** The photo being measured here, not yet added. */
  draft: { name: string; state: string; current: boolean } | null;
  tiles: TileModel[];
}

export interface ListActions {
  pick(id: string): void;
  showDraft(): void;
  key(ev: KeyboardEvent, id: string): void;
}

/** The list's items. */
export function listView(m: ListModel, on: ListActions): TemplateResult {
  const d = m.draft;
  return html`${d ? html`<li><button type="button" class="tile draft" data-draft aria-current=${String(d.current)}
      title=${`${d.name} · ${d.state}`} aria-label=${`${d.name}, not added: ${d.state}`} @click=${on.showDraft}>
      <span class="wait" aria-hidden="true">…</span><span class="badge unadded">not added</span></button></li>` : nothing}${
    repeat(m.tiles, (t) => t.id, (t) => html`<li><button type="button" class=${t.flash ? "tile flash" : "tile"} data-id=${t.id}
      aria-current=${String(t.current)} aria-label=${t.label} title=${t.tip}
      @click=${() => on.pick(t.id)} @keydown=${(ev: KeyboardEvent) => on.key(ev, t.id)}>
      ${unsafeSVG(t.drawing)}${t.star || t.name ? html`<span class="tl">${t.star ? unsafeSVG(STAR_SVG) : nothing}${
        t.name ? html`<span>${t.name}</span>` : nothing}</span>` : nothing}${t.check ? html`<span class="dot chk"></span>` : nothing}${t.tag ?? nothing}
    </button></li>`)}`;
}

/** Where an arrow key, Home or End moves from tile `at` of `count`, `across` tiles to a row; undefined for other keys. */
export function moveTo(key: string, at: number, count: number, across: number): number | undefined {
  const to = { ArrowRight: at + 1, ArrowLeft: at - 1, ArrowDown: at + across, ArrowUp: at - across, Home: 0, End: count - 1 }[key];
  return to === undefined ? undefined : Math.max(0, Math.min(count - 1, to));
}

// ---- the page's list ---------------------------------------------------------------

/** What a tile shows that takes time to make (its drawing, its times in words), made once per revision of a curve,
 * its side, its corners and the chains, and its clock time once a day. By id and revision: another tab's change reads every
 * curve anew from the store. */
interface Made { swapped: boolean; marks: string; chains: object; drawing: string; tip: string; day: string; clock: string }
const made = new Map<string, Made>();

function tileOf(raw: Curve): TileModel {
  const c = shown(raw);
  const swapped = c !== raw;
  const key = `${raw.id}:${raw.rev ?? 1}`;
  const day = new Date().toDateString();
  let m = made.get(key);
  const marks = JSON.stringify(page.inbox.cornersOf(c.id));
  if (m?.swapped !== swapped || m.marks !== marks || m.chains !== page.chains) {
    // The drawn spline, sharp at its corners, as the big drawing has it (curve-view.ts plotOf).
    const spline = pieces(shapedOf(c)).flatMap((p) => splineSamples(p));
    m = { swapped, marks, chains: page.chains, drawing: curveDrawing({ pins: c.pins_mm, spline }, 1, { pad: 8, look: lookOf(c) }),
      tip: `${c.photo} · ${exactTime(Date.parse(c.measured_at))}`, day: "", clock: "" };
    made.set(key, m);
  }
  if (m.day !== day) Object.assign(m, { day, clock: clockTime(Date.parse(c.measured_at), Date.now()) });
  const w = c.warnings.length, star = page.inbox.isStarred(c.id);
  return {
    id: c.id, current: !page.showingDraft && c.id === selection.id, flash: c.id === page.flash,
    label: `${title(c)}${star ? ", starred" : ""}, ${m.clock}, ${w ? plural(w, "warning") : "OK"}`,
    tip: m.tip, drawing: m.drawing, star, name: page.inbox.nameOf(c.id), check: w > 0,
    ...(FUSION ? { tag: markTag(c.id) } : {}),
  };
}

const actions: ListActions = { pick: (id) => pick(id), showDraft, key: onKey };

export function renderList(): void {
  const { draft, inbox } = page;
  if (made.size > inbox.curves.length + 50) {
    const keep = new Set(inbox.curves.map((c) => `${c.id}:${c.rev ?? 1}`));
    for (const k of made.keys()) if (!keep.has(k)) made.delete(k);
  }
  render(listView({
    draft: draft ? { name: draft.name, state: draft.state, current: page.showingDraft } : null,
    tiles: inbox.curves.map(tileOf),
  }, actions), $("list"));
  $("count").textContent = inbox.curves.length ? String(inbox.curves.length) : "";
  $("none").hidden = inbox.curves.length > 0 || !!draft;
}

/** Show this curve; with `focus`, its tile takes the focus (the arrow keys). */
export function pick(id: string, focus = false): void {
  const changed = selection.id !== id || page.showingDraft;
  page.showingDraft = false;
  selection.pick(id, Date.now());          // a click on the curve on show holds it too
  if (!changed) return;
  refresh();
  if (focus) $("list").querySelector<HTMLElement>(`[data-id="${CSS.escape(id)}"]`)?.focus();
}

function showDraft(): void {
  if (!page.draft || page.showingDraft) return;
  page.showingDraft = true;
  refresh();
}

/** A curve's tile flashes once: it has just arrived, changed or been added. */
export function flashTile(id: string): void {
  page.flash = id;
  setTimeout(() => {
    if (page.flash !== id) return;
    page.flash = null;
    renderList();
  }, 1800);
}

// Arrow keys move through the tiles, a row up or down, a tile left or right; Delete deletes.
function onKey(ev: KeyboardEvent, id: string): void {
  const all = ids(), at = all.indexOf(id);
  if (at < 0) return;
  const shown = [...$("list").querySelectorAll<HTMLElement>(".tile")];
  const top = shown[0]?.offsetTop ?? 0;
  const across = Math.max(1, shown.filter((x) => x.offsetTop === top).length);
  const to = moveTo(ev.key, at, all.length, across);
  if (to !== undefined) {
    ev.preventDefault();
    pick(all[to]!, true);
  } else if (ev.key === "Delete") {
    ev.preventDefault();
    pick(id);                     // the focused curve, which Tab may have reached without showing it
    void remove();
  }
}
