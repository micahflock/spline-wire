// The setup card (for UI review/FLOW.md, "First-run setup" → "Phone: the setup card", D37): while the history is
// empty, a card in place of the working curve says what the phone still needs before a first curve. Three rows,
// each either done or saying how: the computer (paired or not; optional, since the phone measures, copies and
// shares alone), the chain (a calibrated chain: a card's link, a typed pitch, or Measure my chain) and the focal
// length (known from a photo of the phone's own camera app, or typed in Settings). On the ordinary pages since
// 2026-12-11 (D34).
//
// Pure: the page passes in what it knows and draws the rows (setup-view.ts). Also whether the phone knows its
// focal length, which it reports to the computers (link.ts sendFocal), whose Phone column shows it.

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

/** A key on a row: Measure my chain (a link to the wizard), Choose photo (Settings' Teach from a photo). */
export type SetupAction = { id: "measure-chain"; label: string; href: string } | { id: "teach"; label: string };

export interface SetupRow {
  key: "computer" | "chain" | "focal";
  /** The row's legend. */
  label: string;
  done: boolean;
  /** Not needed for a first curve: shown as optional, not as missing. */
  optional: boolean;
  text: string;
  action?: SetupAction;
  /** A link under the row: the chain's colours, in Settings. */
  hint?: { id: "colours"; label: string };
}

/** The card is shown while nothing has been measured yet. */
export function showSetup(photos: number): boolean {
  return photos === 0;
}

export function setupRows(i: SetupInput): SetupRow[] {
  return [computerRow(i), chainRow(i), focalRow(i)];
}

function computerRow({ computer }: SetupInput): SetupRow {
  const row = { key: "computer", label: "Computer", optional: true } as const;
  if (computer) {
    const state = computer.linked ? "Linked" : "Paired";
    return { ...row, done: true, text: computer.name ? `${state} · ${computer.name}` : state };
  }
  return { ...row, done: false, text: "Open splinelink.com on a computer and point Scan at its code. Curves then appear there." };
}

/** How the chain in use was set, as its row says it. */
const CHAIN_VIA: Record<Calibration["via"], string> = {
  card: "Set from its card",
  typed: "Typed in",
  calibrated: "Calibrated",
  phone: "From the phone",
};

/** The calibration wizard, from the phone page (built in phase 4; inside the Home Screen app's scope). */
export const CALIBRATE_HREF = "calibrate/";

function chainRow({ cal }: SetupInput): SetupRow {
  const row = { key: "chain", label: "Chain", optional: false } as const;
  if (cal) return { ...row, done: true, text: `${CHAIN_VIA[cal.via]} · pitch ${fmtMm(cal.pitch_mm)} mm` };
  return {
    ...row, done: false,
    text: "Scan your chain's card, or measure a printed chain with calipers.",
    action: { id: "measure-chain", label: "Measure my chain", href: CALIBRATE_HREF },
    hint: { id: "colours", label: "Not white rims on black links? Set its colours." },
  };
}

function focalRow({ focal }: SetupInput): SetupRow {
  const row = { key: "focal", label: "Focal length", optional: false } as const;
  if (focal) {
    // As Teach from a photo's toast says it ("Learned 24mm (6.86mm) for iPhone 15."); one typed has no camera.
    const shown = cameraLines(focal.lens ?? { name: "", focal35: focal.focal35, focalMm: null });
    return { ...row, done: true, text: focal.lens ? `${shown.focal} · ${shown.camera}` : shown.focal };
  }
  return {
    ...row, done: false,
    text: "Take one photo with your phone's own camera app, then choose it here. It tells splinelink your camera's focal length.",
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

/** The line under the rows: what to do next. */
export const SETUP_NEXT = "Wrap the chain round the object, lift it off, lay it flat, then Scan.";
