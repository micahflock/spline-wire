// The chain measured with the calibration wizard on this computer (D37: USE_CHAIN_KEY, relay/stores.ts): the pairing
// code carries it as `use=` until the phone reports it back as its chain (link.ts phoneChainArrived), and then goes
// back to carrying the phone's own (`chain=`).

import { parseLink, type ChainLink, type PresetNumbers } from "../pipeline/chainlink";

/** Whether the phone's chain (`reported`, its card's link value, or null for a preset's numbers) is the wizard's
 * (`use`): the same base, pitch and half width, a half width left out being the base's, and the pins the wizard gave
 * (changed there since, the phone still has the old count). Parsed, not compared as text: the phone may add its own
 * colours, which don't make it another chain. False when either is missing or can't be read by this build. */
export function reportsUseChain(use: string | null, reported: string | null, presets: PresetNumbers): boolean {
  if (!use || !reported) return false;
  let a: ChainLink, b: ChainLink;
  try {
    a = parseLink(use, presets);
    b = parseLink(reported, presets);
  } catch {
    return false;
  }
  const thousandths = (x: number) => Math.round(x * 1000);
  const halfWidth = (l: ChainLink) => l.half_width_mm ?? presets[l.base]!.half_width_mm;
  return a.base === b.base
    && thousandths(a.pitch_mm) === thousandths(b.pitch_mm)
    && thousandths(halfWidth(a)) === thousandths(halfWidth(b))
    && (a.n_pins === undefined || a.n_pins === (b.n_pins ?? presets[b.base]!.n_pins));
}
