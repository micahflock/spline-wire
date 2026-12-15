// Making and remembering a pairing (web-build.md, step 3).
//
// The desktop page makes the secret once and shows it as a QR code holding
// the phone page's address with the secret in the #fragment. The phone page
// reads it, stores it, and removes it from the address bar. Both remember it,
// so pairing is done once per phone and computer.
//
// One desktop secret pairs any number of phones. "Unpair" on the desktop makes
// a new secret, which cuts every phone off; on a phone it forgets the desktop.

import { isSecret, newSecret } from "./crypto";
import type { KeyValueStore } from "./store";

const KEY = "pairing";
const PARAM = "pair";
/** The paired phone's chain, as its card's link value (pipeline/chainlink.ts), in the desktop's
 * pairing code: a phone that has lost its chains (a private tab, a wiped Safari, a new Home Screen
 * app) gets it back by pairing again. Its own name, not `cal`: a phone that has chains of its own
 * keeps them, where a card's `cal` would replace them (docs/storage.md, mitigation 2). */
const CHAIN_PARAM = "chain";
/** A chain measured on the computer with the calibration wizard (D37), in its pairing code: unlike `chain`, the
 * phone always makes it the active chain, whatever chains it holds. One or the other, never both. */
const USE_PARAM = "use";

export function storedSecret(store: KeyValueStore): string | null {
  const s = store.get(KEY);
  return isSecret(s) ? s : null;
}

/** The desktop's secret, made on first use. */
export function desktopSecret(store: KeyValueStore): string {
  const existing = storedSecret(store);
  if (existing) return existing;
  const secret = newSecret();
  store.set(KEY, secret);
  return secret;
}

export function forgetPairing(store: KeyValueStore): void {
  store.remove(KEY);
}

/** The address the QR code holds. `phonePage` is the phone page's URL without a fragment;
 * `chain`, the paired phone's chain card value, if the computer has one; `use`, a chain measured on this computer
 * that the phone is to use (in place of `chain`). */
export function pairingUrl(phonePage: string, secret: string, chain: string | null = null, use: string | null = null): string {
  const extra = use ? `&${USE_PARAM}=${hashValue(use)}` : chain ? `&${CHAIN_PARAM}=${hashValue(chain)}` : "";
  return `${phonePage.split("#")[0]}#${PARAM}=${secret}${extra}`;
}

/** A value for the fragment: a card's link value as written (its `;` and `=` read on), anything that would end it
 * or start another parameter (`&`, `#`, `%`, spaces) percent-encoded, so a chain can only ever be the chain. */
function hashValue(value: string): string {
  return value.replace(/[^A-Za-z0-9;=.,:_~!*'()/?@$+-]/g, (c) => encodeURIComponent(c));
}

/** The chain a pairing code carries (its card link value), if any. */
export function chainFromHash(hash: string): string | null {
  return valueFromHash(hash, CHAIN_PARAM);
}

/** The chain a pairing code tells the phone to use (the calibration wizard's, `use=`; its card link value), if any. */
export function useFromHash(hash: string): string | null {
  return valueFromHash(hash, USE_PARAM);
}

/** `hash` without the pairing code's own parameters (the secret and the chain that came with it, `chain` or `use`),
 * anything else (a chain card's `cal`) kept for its own reader. */
export function hashWithoutPairing(hash: string): string {
  return [PARAM, CHAIN_PARAM, USE_PARAM].reduce(hashWithout, hash);
}

function valueFromHash(hash: string, key: string): string | null {
  const part = hashParam(hash, key);
  if (!part) return null;
  try {
    return decodeURIComponent(part.slice(key.length + 1)).trim() || null;
  } catch {
    return null;
  }
}

/** The secret in a location.hash, if there is one. */
export function secretFromHash(hash: string): string | null {
  const s = new URLSearchParams(hash.replace(/^#/, "")).get(PARAM);
  return isSecret(s) ? s : null;
}

/** The `key=…` part of `hash`, as written, or undefined. The pairing secret and a chain
 * card's link (`cal`, pipeline/chainlink.ts) share the fragment, `#pair=…&cal=…`, and
 * each reader strips only its own. */
export function hashParam(hash: string, key: string): string | undefined {
  return hash.replace(/^#/, "").split("&").find((p) => p.split("=")[0] === key);
}

/** `hash` without its `key` parameter, the others kept as written ("" if none is left). */
export function hashWithout(hash: string, key: string): string {
  const kept = hash.replace(/^#/, "").split("&").filter((p) => p !== "" && p.split("=")[0] !== key);
  return kept.length ? `#${kept.join("&")}` : "";
}

/** On the phone at page load: take a secret from the address if there is one
 * (a newly scanned code replaces the old pairing), else the stored one.
 * `replaceHash` is given the fragment without the secret (and the chain that came with it, read
 * by the page before: `chain` or `use`), so it is not shared or bookmarked, while anything else there (a chain
 * card's `cal`) stays for its own reader. */
export function phoneSecret(store: KeyValueStore, hash: string, replaceHash: (rest: string) => void): string | null {
  const fromLink = secretFromHash(hash);
  if (fromLink) {
    store.set(KEY, fromLink);
    replaceHash(hashWithoutPairing(hash));
    return fromLink;
  }
  return storedSecret(store);
}
