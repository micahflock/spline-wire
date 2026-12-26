// The curve on the clipboard: Copy points (the table Fusion's Paste from splinelink and the other add-ons read),
// Copy as SVG and OpenSCAD (copy-as.ts), Ctrl+C (⌘C) with nothing selected, and the pairing link.

import { pointsTsv } from "../relay/messages";
import { $ } from "../ui/dom";
import { pasteStep } from "./cad";
import { cadPick } from "./cad-pick";
import { curveScad, curveSvg } from "./copy-as";
import { current, intoCadDone, page, pairUrl, refresh, shapedOf, toast } from "./state";
import { plural } from "./wording";

/** The text a copy now puts on the clipboard, for the copy event when the Clipboard API is refused. */
let copying: string | null = null;

/** The curve on show's points, with its sharp corners: the table Paste from splinelink reads. */
function pointsOfShown(): string | null {
  const c = current();
  if (!c) return null;
  const s = shapedOf(c);
  return pointsTsv(s.points, s.corners);
}

export async function copyPoints(): Promise<void> {
  const c = current();
  if (!c) return;
  const s = shapedOf(c);
  const ok = await putOnClipboard(pointsTsv(s.points, s.corners));
  const sharp = s.corners.length ? ` and ${plural(s.corners.length, "sharp corner")}` : "";
  toast(ok ? `Copied ${plural(s.points.length, "point")}${sharp}. ${pasteStep(cadPick())}`.trimEnd()
    : "The points couldn't be copied. Use Save as TSV instead.");
  if (ok) intoCadDone();
}

/** Copy as SVG or OpenSCAD (copy-as.ts): the curve the page draws, for programs that paste those. */
export async function copyAs(kind: "svg" | "scad"): Promise<void> {
  const c = current();
  if (!c) return;
  const s = shapedOf(c);
  const name = page.inbox.nameOf(c.id);
  const ok = kind === "svg" ? await putOnClipboard(curveSvg(s.points, s.corners, name), true)
    : await putOnClipboard(curveScad(s.points, s.corners, name));
  toast(!ok ? "The curve couldn't be copied. Use Save as instead."
    : kind === "scad" ? "Copied the points and the curve as OpenSCAD lists. Paste the lists into your .scad file."
    : svgTypeOnClipboard() ? "Copied the curve as SVG, 1:1 in mm. In Inkscape, choose Edit → Paste."
    : "Copied the SVG as text, which some drawing programs can't paste. Save the curve as SVG 1:1 instead, or copy it from Chrome or Edge.");
  if (ok) intoCadDone();
}

export async function copyLink(): Promise<void> {
  try {
    await navigator.clipboard.writeText(pairUrl());
    toast("Link copied. Open the link on the phone.");
  } catch {
    page.linkShown = true;
    refresh();
    toast("The link couldn't be copied. Copy the link beside the button by hand.");
  }
}

/** Whether this browser can put image/svg+xml on the clipboard (Chromium can: e2e/desktop.spec.ts). */
function svgTypeOnClipboard(): boolean {
  const item = typeof ClipboardItem === "undefined" ? undefined
    : (ClipboardItem as unknown as { supports?: (type: string) => boolean });
  return !!item?.supports?.("image/svg+xml");
}

/** `text` onto the clipboard; with `svg`, also as image/svg+xml where the browser offers it: Inkscape
 * pastes that type as a path, and pastes nothing from text alone (Inkscape 1.2 on Linux, 2026-12-11). */
async function putOnClipboard(text: string, svg = false): Promise<boolean> {
  try {
    if (svg && svgTypeOnClipboard()) {
      await navigator.clipboard.write([new ClipboardItem({
        "text/plain": new Blob([text], { type: "text/plain" }),
        "image/svg+xml": new Blob([text], { type: "image/svg+xml" }),
      })]);
    } else {
      await navigator.clipboard.writeText(text);
    }
    return true;
  } catch {
    // No Clipboard API (a page served over plain http on the network): the old way, through the copy event below.
    copying = text;
    try {
      return document.execCommand("copy");
    } finally {
      copying = null;
    }
  }
}

/** Nothing selected in the page and no field being typed in: Ctrl+C copies the curve's points, Ctrl+Z undoes. */
export function nothingSelected(): boolean {
  const el = document.activeElement;
  const typing = el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || (el as HTMLElement | null)?.isContentEditable;
  return !typing && !String(getSelection() ?? "") && !$<HTMLDialogElement>("confirm").open;
}

/** Edit > Copy with nothing selected, and putOnClipboard's fallback. */
export function wireClipboard(): void {
  document.addEventListener("copy", (ev) => {
    const text = copying ?? (nothingSelected() ? pointsOfShown() : null);
    if (!text || !ev.clipboardData) return;
    ev.clipboardData.setData("text/plain", text);
    ev.preventDefault();
  });
}
