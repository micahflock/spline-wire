// What a person reads when a chain card's link, or a chain's typed numbers, are refused. pipeline/chainlink.ts is a
// port of splinelink/chainlink.py and keeps its messages word for word (one set of test vectors for both), so the
// words for a person are here, by the error's code.

import { fmtMm, HALF_WIDTH_BAND, PITCH_BAND, type ChainLinkError, type ChainLinkErrorCode, type PresetNumbers } from "../pipeline/chainlink";

/** A card made by a newer splinelink: this page is the old one, so reading the card again would not help. */
const NEWER: readonly ChainLinkErrorCode[] = ["version", "unknown_field", "unknown_preset"];

/** A chain card's link that can't be used. `debug`: with the technical reason after it. */
export function cardErrorText(e: ChainLinkError, debug = false): string {
  const text = NEWER.includes(e.code)
    ? "This chain card was made for a newer version of splinelink. Reload the page to update splinelink, then scan the card again."
    : "splinelink couldn't read this chain card. Scan the card again, or enter the pitch in Settings.";
  return debug ? `${text} (${e.message})` : text;
}

/** Numbers typed or measured that no card may carry: which one is out, and what it may be. */
export function typedErrorText(e: ChainLinkError, base: string, presets: PresetNumbers): string {
  const nominal = presets[base];
  if (!nominal || (e.code !== "pitch" && e.code !== "half_width")) return e.message;
  const [what, mm, band] = e.code === "pitch" ? ["pitch", nominal.pitch_mm, PITCH_BAND] as const : ["half width", nominal.half_width_mm, HALF_WIDTH_BAND] as const;
  return `The ${what} must be between ${fmtMm(mm * (1 - band))} and ${fmtMm(mm * (1 + band))} mm, because the design's ${what} is ${fmtMm(mm)} mm. `
    + "Check the number, or measure the chain again.";
}
