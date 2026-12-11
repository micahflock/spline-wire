// The setup card (for UI review/FLOW.md, "The phone page's first run"): while the history is
// empty, a card in place of the working curve says what the phone still needs before a first
// curve. Two rows, each either done or saying how: the chain (a card's link or a typed pitch,
// else the design's numbers) and the computer (paired or not; optional, since the phone
// measures, copies and shares alone). Debug mode only until the owner promotes it (D31).
//
// Pure: the page passes in what it knows and draws the rows (main.ts, renderSetup).

import { fmtMm } from "../pipeline/chainlink";
import type { Calibration } from "./calibration";

export interface SetupInput {
  /** The calibrated chain in use, or null for the preset's own numbers. */
  cal: Pick<Calibration, "via" | "pitch_mm"> | null;
  /** The preset's pitch, mm: what a photo is measured with when there is no calibration. */
  presetPitch: number;
  /** null when not paired; else the computer's name ("" until its page has said) and whether its page is open. */
  computer: { name: string; linked: boolean } | null;
}

export interface SetupRow {
  key: "chain" | "computer";
  /** The row's legend. */
  label: string;
  done: boolean;
  /** Not needed for a first curve: shown as optional, not as missing. */
  optional: boolean;
  text: string;
  /** A key on the row: Type a pitch opens Settings, Chain. */
  action?: { id: "type-pitch"; label: string };
}

/** The card is shown while nothing has been measured yet, in debug mode only for now. */
export function showSetup(debug: boolean, photos: number): boolean {
  return debug && photos === 0;
}

export function setupRows(i: SetupInput): SetupRow[] {
  return [chainRow(i), computerRow(i)];
}

function chainRow({ cal, presetPitch }: SetupInput): SetupRow {
  const row = { key: "chain", label: "Chain", optional: false } as const;
  if (cal) {
    const how = cal.via === "typed" ? "Typed in" : cal.via === "phone" ? "From the phone" : "Set from its card";
    return { ...row, done: true, text: `${how} · pitch ${fmtMm(cal.pitch_mm)} mm` };
  }
  return {
    ...row, done: false,
    text: `Using the design's ${fmtMm(presetPitch)} mm pitch. Scan your chain's card, or type its pitch.`,
    action: { id: "type-pitch", label: "Type a pitch" },
  };
}

function computerRow({ computer }: SetupInput): SetupRow {
  const row = { key: "computer", label: "Computer", optional: true } as const;
  if (computer) {
    const state = computer.linked ? "Linked" : "Paired";
    return { ...row, done: true, text: computer.name ? `${state} · ${computer.name}` : state };
  }
  return { ...row, done: false, text: "Open splinewire.com on a computer and point Scan at its code. Curves then appear there." };
}

/** The line under the rows: what to do next. */
export const SETUP_NEXT = "Wrap the chain round the object, lift it off, lay it flat, then Scan.";
