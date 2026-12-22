// The setup card (for UI review/FLOW.md, "First-run setup" → "Phone: the setup card", D37, D39): while the history is
// empty, a card in place of the working curve says what the phone still needs before a first curve. Three rows, each
// done or saying how, in the order to do them, the next one marked: the chain (a card's link, a typed pitch, or
// calibrated here), the computer (paired or not) and the lens (known from a photo of the phone's own camera app, or
// typed in Settings). On the ordinary pages since 2026-12-11 (D34).
//
// Pure: the page passes in what it knows and draws the rows (setup-view.ts). Also whether the phone knows its lens
// (its focal length), which it reports to the computers (link.ts sendFocal), whose Phone column shows it.

import { fmtMm } from "../pipeline/chainlink";
import type { Calibration } from "./calibration";
import { cameraLines, savedFocal, type LensState, type SavedFocal } from "./lenses";

export interface SetupInput {
  /** The calibrated chain in use, or null for the preset's own numbers. */
  cal: Pick<Calibration, "via" | "pitch_mm"> | null;
  /** null when not paired; else the computer's name ("" until its page has said) and whether its page is open. */
  computer: { name: string; linked: boolean } | null;
  /** The focal length for photos without camera data (lenses.ts savedFocal), or null when none is known. */
  focal: SavedFocal | null;
}

/** Links under a row, after the question they answer. */
export interface SetupAsk {
  ask: string;
  links: { id: "buy" | "print" | "calibrate" | "colours"; label: string; href: string }[];
}

export interface SetupRow {
  key: "chain" | "computer" | "focal";
  /** The row's legend. */
  label: string;
  done: boolean;
  /** The first row not done: what to do now. */
  next: boolean;
  /** What to do, large, on the next row. */
  title?: string;
  text: string;
  /** Choose photo: Settings' photo from the camera app. */
  action?: { id: "teach"; label: string };
  asks?: SetupAsk[];
}

/** The card is shown while nothing has been measured yet. */
export function showSetup(photos: number): boolean {
  return photos === 0;
}

export function setupRows(i: SetupInput): SetupRow[] {
  const next = !i.cal ? "chain" : !i.computer ? "computer" : !i.focal ? "focal" : null;
  return [chainRow(i, next === "chain"), computerRow(i, next === "computer"), focalRow(i, next === "focal")];
}

function computerRow({ computer }: SetupInput, next: boolean): SetupRow {
  const row = { key: "computer", label: "Computer", next } as const;
  if (computer) {
    const state = computer.linked ? "Linked" : "Paired";
    return { ...row, done: true, text: computer.name ? `${state} · ${computer.name}` : state };
  }
  return next
    ? { ...row, done: false, title: "Open splinelink.com on your computer", text: "Scan the code it shows, with Scan below or your camera app." }
    : { ...row, done: false, text: "Open splinelink.com on your computer and scan its code." };
}

/** How the chain in use was set, as its row says it. */
const CHAIN_VIA: Record<Calibration["via"], string> = {
  card: "Set from its card",
  typed: "Typed in",
  calibrated: "Calibrated",
  phone: "From the phone",
};

/** The calibration wizard, from the phone page (inside the Home Screen app's scope). */
export const CALIBRATE_HREF = "calibrate/";

function chainRow({ cal }: SetupInput, next: boolean): SetupRow {
  const row = { key: "chain", label: "Chain", next } as const;
  if (cal) return { ...row, done: true, text: `${CHAIN_VIA[cal.via]} · pitch ${fmtMm(cal.pitch_mm)} mm` };
  return {
    ...row, done: false, title: "Scan your chain's card", text: "With Scan below, or your camera app.",
    asks: [
      { ask: "No chain yet?", links: [{ id: "buy", label: "Buy one", href: "../buy/" }, { id: "print", label: "Print one", href: "../print/" }] },
      { ask: "Printed one?", links: [{ id: "calibrate", label: "Calibrate it", href: CALIBRATE_HREF }] },
      { ask: "Not white on black?", links: [{ id: "colours", label: "Set its colours", href: "#s-colours" }] },
    ],
  };
}

function focalRow({ focal }: SetupInput, next: boolean): SetupRow {
  const row = { key: "focal", label: "Lens", next } as const;
  if (focal) {
    // As its toast says it ("Learned 24mm (6.86mm) for iPhone 15."); one typed has no camera.
    const shown = cameraLines(focal.lens ?? { name: "", focal35: focal.focal35, focalMm: null });
    return { ...row, done: true, text: focal.lens ? `${shown.focal} · ${shown.camera}` : shown.focal };
  }
  return {
    ...row, done: false, ...(next ? { title: "Take any photo with your camera app" } : {}),
    text: next ? "Then choose it here. Once per phone." : "Take any photo with your camera app, then choose it here.",
    action: { id: "teach", label: "Choose photo" },
  };
}

/** The phone's focal length as it reports it to the computers (relay message `focal`): null while it knows none. */
export function focalSaid(s: LensState & { savedFocal35: number | null }): number | null {
  return savedFocal(s)?.focal35 ?? null;
}

/** The focal report to the computers (relay message `focal`): each computer hears it on meeting, and all of them
 * again only when it changes. Starts from what the phone knows now (no computer has heard anything yet); the
 * function returned says whether a focal length is news, and remembers it if so. */
export function focalReporter(first: number | null): (now: number | null) => boolean {
  let said = first;
  return (now) => {
    if (now === said) return false;
    said = now;
    return true;
  };
}

/** The line under the rows, once the chain is set: how to measure. */
export const SETUP_NEXT = "Wrap the chain round the object, lift it off, lay it flat, then Scan.";
