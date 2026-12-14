// The Setup page (first-run setup, D37; for UI review/FLOW.md): one page that is both a first-time visitor's
// setup and, once closed, the tool's Settings. Four cards, Chain, Link, Calibrate and CAD, each with a check mark
// once done, and the detailed settings below them under the same four headings. Closing never needs all four.
//
// Pure: the page passes in what it knows (setup-view.ts draws it).

import { fmtMm } from "../pipeline/chainlink";
import { pickNames, type ProgramKey } from "./cad";

export type CardKey = "chain" | "link" | "calibrate" | "cad";

export interface SetupInput {
  /** "I have a chain" was pressed on this computer. */
  haveChain: boolean;
  /** The paired phone's chain: its calibrated pitch, null for the design's numbers, undefined while unknown. */
  phoneChain: { pitch_mm: number } | null | undefined;
  /** The paired phone (its name, "" if it hasn't said); null before any has paired. */
  phone: { device: string } | null;
  /** Whether the paired phone knows its camera's focal length; undefined while it hasn't said. */
  focalKnown: boolean | undefined;
  /** The CAD programs picked (cad.ts). */
  cad: readonly ProgramKey[];
}

export interface SetupCard {
  key: CardKey;
  label: string;
  done: boolean;
  text: string;
}

export const CARD_LABELS: Record<CardKey, string> = { chain: "Chain", link: "Link", calibrate: "Calibrate", cad: "CAD" };

export function setupCards(i: SetupInput): SetupCard[] {
  return [chainCard(i), linkCard(i), calibrateCard(i), cadCard(i)];
}

function chainCard({ haveChain, phoneChain }: SetupInput): SetupCard {
  const card = { key: "chain", label: CARD_LABELS.chain } as const;
  if (phoneChain) return { ...card, done: true, text: `From the phone · pitch ${fmtMm(phoneChain.pitch_mm)} mm` };
  if (haveChain) return { ...card, done: true, text: "You have a chain. Calibrate it on your phone." };
  return { ...card, done: false, text: "Buy one, or print your own." };
}

function linkCard({ phone }: SetupInput): SetupCard {
  const card = { key: "link", label: CARD_LABELS.link } as const;
  if (phone) return { ...card, done: true, text: phone.device ? `Paired · ${phone.device}` : "Paired" };
  return { ...card, done: false, text: "Scan this code with the phone's Camera app and open the page." };
}

function calibrateCard({ phone, phoneChain, focalKnown }: SetupInput): SetupCard {
  const card = { key: "calibrate", label: CARD_LABELS.calibrate } as const;
  if (!phone) return { ...card, done: false, text: "Pair your phone first." };
  if (phoneChain && focalKnown) return { ...card, done: true, text: `Pitch ${fmtMm(phoneChain.pitch_mm)} mm · focal length set` };
  if (phoneChain) return { ...card, done: false, text: "Chain set. Finish the focal length on your phone." };
  return { ...card, done: false, text: "Finish on your phone." };
}

/** The CAD card's line until something is picked; the Into CAD panel's too (help.ts). */
export const CAD_PICK_TEXT = "Pick the software you'll use. It decides which export buttons you see.";

function cadCard({ cad }: SetupInput): SetupCard {
  const card = { key: "cad", label: CARD_LABELS.cad } as const;
  if (cad.length) return { ...card, done: true, text: pickNames(cad) };
  return { ...card, done: false, text: CAD_PICK_TEXT };
}

/** Whether the Setup page opens when the tool loads: a first visit, until it has been closed once. A visitor
 * with curves already (from before the Setup page existed) is returning too, and goes straight to the tool. */
export function opensOnLoad(closedOnce: boolean, curves: number): boolean {
  return !closedOnce && curves === 0;
}

/** The hero above the cards: on a first run only, never when the page opens as Settings. */
export function showsHero(closedOnce: boolean): boolean {
  return !closedOnce;
}

// ---- scrolling down opens it ----------------------------------------------------------------------------------

/** How far a wheel has to scroll down, in pixels, before the sheet opens: a deliberate scroll, not a touchpad's
 * stray drift. Wheel steps further apart than `gapMs` start counting again. */
export const WHEEL_OPEN_PX = 60;
const WHEEL_GAP_MS = 400;

/** A wheel's deltaY in pixels, whatever its deltaMode (lines count 16 px, pages a window's height). */
export function wheelPixels(deltaY: number, deltaMode: number, pageHeight: number): number {
  return deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * pageHeight : deltaY;
}

/** Counts a run of wheel steps down, over places that can't scroll further down themselves. */
export class WheelIntent {
  private sum = 0;
  private last = -Infinity;

  /** One wheel step (`px` down is positive) at time `now`, ms; true when the run has gone far enough to open the
   * sheet (then it starts again). A step up, or one that something under the pointer used, ends the run. */
  step(px: number, now: number, usable: boolean): boolean {
    if (!usable || px <= 0) {
      this.sum = 0;
      return false;
    }
    if (now - this.last > WHEEL_GAP_MS) this.sum = 0;
    this.last = now;
    this.sum += px;
    if (this.sum < WHEEL_OPEN_PX) return false;
    this.sum = 0;
    return true;
  }
}
