// The working curve: the card (the photo cropped to the chain and the curve, or its drawing once the photo is
// deleted; what went wrong) and the expanded view's title and sheet (the photo's details, the measurement, its
// warnings and notes, where its curve is sent). The card and the view share their corners: the star and the name
// (renamed in place), the time and the tag, Swap side and Send to computer. Both are drawn by `corners`, from one
// template, with their own ids (the card's star, r-name, r-time, r-tag, swap and send; the view's x-star, x-nm,
// x-time, x-tag, x-swap and x-send).

import { $ } from "../ui/dom";
import { html, nothing, render, unsafeSVG } from "../ui/html";
import { stillStepsText } from "./camera-view";
import { cardCrop, cardSvg, clampBox, curveDrawing, fitBox } from "./drawings";
import { closeExpanded, openExpanded } from "./expanded";
import { STAR, SWAP, send as sendIcon } from "./icons";
import { STATUS_WORDS, tagOf, timeOf, titleOf } from "./labels";
import { measurer, persist } from "./library";
import { sendChange, sendNow, sendState } from "./link";
import { measureTimingText } from "./measurer";
import { findPhotoColours, previewUrl, swapSide } from "./photo-edit";
import type { PhotoRecord } from "./photos";
import { curveIdOf, nameOf, setName, setStar, starOf } from "./send";
import { CHANNEL_TEXT } from "./settings";
import { lookOf, onRefresh, photoChainLabel, refresh, selectedRecord, state } from "./state";
import { CONTACT, errorAdvice, errorTitle, failureText, measurementRows, photoFocalText, readRemark } from "./wording";

type Where = "card" | "view";
const IDS = {
  card: { star: "star", name: "r-name", time: "r-time", tag: "r-tag", swap: "swap", send: "send" },
  view: { star: "x-star", name: "x-nm", time: "x-time", tag: "x-tag", swap: "x-swap", send: "x-send" },
} as const;

const CARD_ASPECT = 1.8;

// ---- renaming and starring ----

/** Open the name field beside the star (card or view). */
function startRename(r: PhotoRecord, where: Where): void {
  if (state.renaming) endRename(true);
  state.renaming = { id: r.id, where, text: nameOf(r).text };
  refresh("photo");
  const input = $(IDS[where].name).querySelector("input");
  input?.focus();
  input?.select();
}

/** Enter or leaving the field keeps the name, Escape does not; empty clears it (the curve is
 * then called after its time). The names change in place: a tap that left the field must not lose its target. */
export function endRename(keep: boolean): void {
  const was = state.renaming;
  const r = was ? state.records.get(was.id) : undefined;
  const input = was ? $(IDS[was.where].name).querySelector("input") : null;
  state.renaming = null;
  if (!r || !input) return;
  if (keep && setName(r, input.value)) {
    persist(r);
    const id = curveIdOf(r);
    if (id) sendChange([id]);
    refresh("photos");
  } else refresh("photo");
}

/** A name given is renamed by tapping it: the chip beside the star. Unnamed, it offers nothing (the star names a curve). */
function rename(where: Where): void {
  const r = selectedRecord();
  if (r && nameOf(r).text && state.renaming?.where !== where) startRename(r, where);
}

/** The star: starring opens the name field beside it; un-starring clears the name. */
function toggleStar(where: Where): void {
  const r = selectedRecord();
  if (!r) return;
  const on = !starOf(r).on;
  setStar(r, on);
  if (!on) setName(r, "");
  persist(r);
  const id = curveIdOf(r);
  if (id) sendChange([id]);
  refresh("photos");
  if (on) startRename(r, where);
}

const onEnter = (run: () => void) => (e: KeyboardEvent) => {
  if ((e.key === "Enter" || e.key === " ") && e.target === e.currentTarget) {
    e.preventDefault();
    run();
  }
};

const renameKey = (e: KeyboardEvent) => {
  if (e.key === "Enter" || e.key === "Escape") {
    e.preventDefault();
    e.stopPropagation();             // Escape ends the rename only, not the expanded view too
    endRename(e.key === "Enter");
  }
};

// ---- the corners, the card's and the view's ----


const openFromTag = (e: Event) => {
  e.stopPropagation();
  openExpanded();
};

/** One photo's corners, top left, top right and bottom left, as the card (`card`) or the expanded view shows them. */
function corners(r: PhotoRecord, where: Where, send: { shown: boolean; enabled: boolean }) {
  const ids = IDS[where], title = titleOf(r), name = nameOf(r).text, starred = starOf(r).on;
  const renaming = state.renaming?.id === r.id && state.renaming.where === where;
  // The name, tapped, renames: a button to a screen reader while it is a name and not the field.
  const named = !!name && !renaming;
  const [tag, label] = tagOf(r);
  const failed = tag === "bad", gone = !!r.photoDeleted;
  // Check and Failed on the card open the expanded view, where the photo's warnings and pins are (the owner, 2026-12-02).
  const opens = where === "card" && (tag === "chk" || tag === "bad");
  const field = () => html`<input class="rename" .value=${state.renaming!.text} maxlength="100" placeholder="Name this curve"
    enterkeyhint="done" aria-label="Name of the curve" @keydown=${renameKey} @blur=${() => endRename(true)}>`;
  return {
    tl: html`<button type="button" class="star" id=${ids.star} aria-pressed=${String(starred)}
        aria-label=${starred ? `Unstar ${title}` : `Star ${title}`} @click=${() => toggleStar(where)}>${STAR}</button><span
      class=${named ? "nm named" : "nm"} id=${ids.name} role=${named ? "button" : nothing} tabindex=${named ? 0 : nothing}
        aria-label=${named ? `Rename ${name}` : nothing} @click=${() => rename(where)} @keydown=${onEnter(() => rename(where))}
      >${renaming ? field() : name || nothing}</span>`,
    tr: html`<span class="time mono" id=${ids.time}>${timeOf(r)}</span><span class=${`tag ${tag}${opens ? " opens" : ""}`} id=${ids.tag}
      role=${opens ? "button" : nothing} tabindex=${opens ? 0 : nothing} aria-label=${opens ? `${label}. Open the photo to see why.` : nothing}
      @click=${opens ? openFromTag : nothing} @keydown=${opens ? onEnter(openExpanded) : nothing}>${label}</span>`,
    bl: html`<button type="button" class="swap" id=${ids.swap} aria-label="Swap the curve to the other side of the chain"
        ?hidden=${failed} ?disabled=${gone} @click=${swapSide}>${SWAP} Swap side</button>${where === "card"
      ? html`<button type="button" class="send-key" id="send" ?hidden=${!send.shown} ?disabled=${!send.enabled}
          aria-label="Send to computer" title="Send to computer" @click=${sendNow}>${sendIcon()}</button>`
      : html`<button type="button" class="send-key wide" id="x-send" ?hidden=${!send.shown} ?disabled=${!send.enabled}
          @click=${sendNow}>${sendIcon()} Send to computer</button>`}`,
  };
}

// ---- the card ----

/** The card's picture: the photo cropped to the chain with the curve, or the curve's drawing once the photo is deleted. */
function cardPicture(r: PhotoRecord): string {
  const doc = r.doc, v = doc?.view;
  if (r.photoDeleted || (!r.pixels && !v)) {
    return doc?.curve ? curveDrawing(doc.curve, CARD_ASPECT, { pad: 10, big: true, look: lookOf(r) }) : "";
  }
  const photo = v ? { width: v.width, height: v.height } : r.pixels!;
  const marks = v ? (v.pins.length ? v.pins : v.unused).map((m): [number, number] => [m.x, m.y]) : [];
  const crop = marks.length >= 2 ? cardCrop(marks, v!.r, photo, CARD_ASPECT)
    : clampBox(fitBox([0, 0, photo.width, photo.height], CARD_ASPECT, 0), photo.width, photo.height);
  const href = previewUrl && state.selected === r.id && r.pixels ? previewUrl : null;
  return cardSvg({ href, photo, crop, curve: doc?.ok && v ? v.curve : null });
}

/** What went wrong: a person's error as is, under a plain heading; a bug with its type. Perhaps the chain's colours:
 * Try other colours on this photo (colours.ts). */
function problem(r: PhotoRecord) {
  const doc = r.doc;
  if (r.failure) {
    const f = failureText(r.failure);
    return html`<b>${f.title}</b><div class="raw">${f.text}</div>${f.bug
      ? html`<div class="advice">Try the photo again or take another one. To report the problem, email this text to ${CONTACT}.</div>` : nothing}`;
  }
  if (!doc || doc.ok || !doc.error) return null;
  const fixable = !!doc.view && (doc.view.pins.length + doc.view.unused.length) > 0;
  const advice = errorAdvice(doc.error.problem, fixable);
  const { finding } = state;
  return html`<b>${errorTitle(doc.error.problem)}</b><div class="raw">${doc.error.message}</div>${advice ? html`<div class="advice">${advice}</div>` : nothing}${
    r.photoDeleted ? nothing : html`<div class="acts"><button type="button" class="btn small" id="try-colours" ?disabled=${!!finding}
      @click=${() => void findPhotoColours(r)}>${finding?.id === r.id ? finding.text : "Try other colors"}</button></div>`}`;
}

/** The photo's details, in debug mode: its file, size, focal length, chain, camera and timings. */
function metaOf(r: PhotoRecord): string {
  const info = r.doc?.info;
  const focal = info ? (info.focal_35mm ? `${info.focal_35mm} mm in the file` : "no focal length in the file") : "";
  const size = r.pixels ? `${r.pixels.width}×${r.pixels.height}` : "";
  const via = r.via === "camera" ? (r.camera?.still === "frame" ? `page camera, video frame${r.camera.why ? ` (takePhoto: ${r.camera.why})` : ""}` : "page camera")
    : r.via === "take" ? "system camera" : "library";
  const fov = r.camera?.fov != null ? `live view scale ${r.camera.fov.toFixed(3)}` : "";
  // How long the still took, and where it went (camera-view.ts StillSteps).
  const took = r.via === "camera" && r.camera ? `still ${r.camera.ms} ms${r.camera.steps ? ` (${stillStepsText(r.camera.steps)})` : ""}` : "";
  const channel = r.channel && r.channel !== "luma" ? `${CHANNEL_TEXT[r.channel].toLowerCase()} channel` : "";
  const measured = r.timing ? measureTimingText(r.timing) : "";
  return [r.name, size, focal, photoChainLabel(r), channel, via, fov, took, measured].filter(Boolean).join(" · ");
}

const reading = (x: { title: string; text: string }) => html`<li><b>${x.title}</b>${x.text}</li>`;

function update(): void {
  const r = selectedRecord();
  const card = $("result");
  card.hidden = !r;
  if (!r) {
    closeExpanded();
    return;
  }
  const [tag] = tagOf(r);
  const ok = r.status === "done" && !!r.doc?.ok, busy = measurer.busy(r.id);
  const send = sendState(r);
  const keys = { shown: send.shown && ok && !busy, enabled: ok && !busy && state.sending !== r.id };
  for (const box of [card, $("xv")]) for (const c of ["chk", "bad"]) box.classList.toggle(c, tag === c);
  card.classList.toggle("gone", !!r.photoDeleted);
  render(unsafeSVG(cardPicture(r)), $("card-pic"));
  $("r-status").textContent = STATUS_WORDS[r.status];
  const said = problem(r);
  render(said ?? nothing, $("r-problem"));
  $("r-problem").hidden = !said;
  for (const [where, box] of [["card", card], ["view", $("editor")]] as const) {
    const c = corners(r, where, keys);
    render(c.tl, box.querySelector<HTMLElement>(".fl.tl")!);
    render(c.tr, box.querySelector<HTMLElement>(".fl.tr")!);
    render(c.bl, box.querySelector<HTMLElement>(".fl.bl")!);
  }

  // The expanded view: its title, the photo's details and the sheet.
  $("xv").setAttribute("aria-label", titleOf(r));
  $("x-details").hidden = !state.settings.debug;
  $("r-meta").textContent = metaOf(r);
  const res = r.doc?.result;
  const focalDetail = res && r.focal && res.focal_source === "override" && state.settings.focalOverride35 === null ? photoFocalText(r.focal) : undefined;
  render((res ? measurementRows(res, r.pins, focalDetail) : []).map(([k, val, sub, warn]) =>
    html`<tr class=${warn ? "chk" : ""}><th scope="row">${k}</th><td>${val}${sub ? html`<small>${sub}</small>` : nothing}</td></tr>`), $("numbers"));
  render((res?.warnings ?? []).map((w) => reading(readRemark(w))), $("warnings"));
  render((res?.notes ?? []).map((n) => reading(readRemark(n))), $("notes"));
  $("send-note").textContent = send.note;
}

export function mountResult(): void {
  onRefresh(["photo", "pairing", "settings"], update);
}
