// The chain the wizard measures: the snap-fit preset's numbers (the one the print guide prints), from chains.json.

import type { ChainLink } from "../pipeline/chainlink";
import type { ChainSpec } from "../pipeline/types";
import type { Design } from "../print/calibrate";

/** The preset the print guide prints (data/chain-snap.yaml). */
export const BASE = "snap";

export interface Presets {
  design: Design;
  chains: Record<string, ChainSpec>;
}

/** chains.json at `url`, and the design the wizard measures against. */
export async function loadPresets(url: URL): Promise<Presets> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`chains.json: HTTP ${r.status}`);
  const chains = (await r.json()) as Record<string, ChainSpec>;
  const snap = chains[BASE];
  if (!snap) throw new Error(`chains.json has no ${BASE} chain`);
  return { chains, design: { base: BASE, pitch_mm: snap.pitch_mm, half_width_mm: snap.half_width_mm, rim_mm: snap.fiducial_mm } };
}

/** The measured chain as a card's link says it; `pins`: its pin count, when it isn't the preset's own. */
export function measuredLink(r: { pitch_mm: number; half_width_mm?: number }, pins?: number): ChainLink {
  return { base: BASE, pitch_mm: r.pitch_mm, ...(r.half_width_mm !== undefined ? { half_width_mm: r.half_width_mm } : {}),
    ...(pins !== undefined ? { n_pins: pins } : {}) };
}
