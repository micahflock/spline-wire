// A QR code seen by the live camera (the desktop page's pairing code): what it
// means for this page. The scanning itself is qr-scan.ts, the decoding
// qr-worker.ts (jsQR).

import { hasLink } from "../pipeline/chainlink";
import { debugFromQuery } from "../phone/settings";
import { chainFromHash, secretFromHash, useFromHash } from "../relay/pairing";

export type CodeMeaning =
  /** `chain`: the paired phone's chain the computer put in its code (relay/pairing.ts), or null; `use`: a chain
   * measured with the computer's calibration wizard, which the phone makes active (D37), or null. One at most. */
  | { kind: "pair"; secret: string; chain: string | null; use: string | null }
  /** A chain card's link (#cal=…, pipeline/chainlink.ts), read wherever the card was made for: it carries only numbers. */
  | { kind: "card"; hash: string }
  /** A pairing code made by another copy of the site (another host or path): not used. */
  | { kind: "elsewhere"; where: string }
  /** Not a pairing code at all. */
  | { kind: "other" };

/** `here` is this phone page's address. A pairing code is the phone page's address
 * with #pair=<secret> (relay/pairing.ts); only one for this very page is used,
 * so a code can never send the phone to another site. */
export function codeMeaning(text: string, here: string): CodeMeaning {
  let url: URL, page: URL;
  try {
    url = new URL(text);
    page = new URL(here);
  } catch {
    return { kind: "other" };
  }
  const secret = secretFromHash(url.hash);
  if (!secret) return hasLink(url.hash) ? { kind: "card", hash: url.hash } : { kind: "other" };
  if (url.origin !== page.origin || url.pathname !== page.pathname) return { kind: "elsewhere", where: url.host + url.pathname };
  return { kind: "pair", secret, chain: chainFromHash(url.hash), use: useFromHash(url.hash) };
}

/** Debug mode asked by a code: true for this phone page's address with `?debug`, false with
 * `?debug=0`, as loading that address would (phone/settings.ts debugFromQuery); null for any
 * other code. The Home Screen app always opens at the phone page with nothing in its address
 * (its manifest), so the Scan key is its way into debug mode (the desktop page's ?debug test card
 * shows the code). Only this very page's address, as for a pairing code: not another site's, nor
 * another page of this one (the desktop page's own ?debug). A fragment may come with it (#pair=,
 * #cal=): codeMeaning reads that part. */
export function debugMeaning(text: string, here: string): boolean | null {
  let url: URL, page: URL;
  try {
    url = new URL(text);
    page = new URL(here);
  } catch {
    return null;
  }
  if (url.origin !== page.origin || url.pathname !== page.pathname) return null;
  return debugFromQuery(url.search);
}

/** The longest part of a code's text the camera's note quotes. */
const QUOTE_CHARS = 60;

/** Why the camera did nothing with a code that is none of the above (codeMeaning "other", and no debug link): a link
 * to this site with nothing in it for the phone, or not one of the site's codes at all, quoted (cut short) so the
 * person sees what was read. */
export function unusedCodeText(text: string, here: string): string {
  try {
    const url = new URL(text), page = new URL(here);
    if (url.origin === page.origin) return `That code is a link to this website (${url.host}${url.pathname}) without a pairing, a chain or a debug setting, so nothing was done.`;
  } catch {
    /* not a link: quoted below */
  }
  const flat = text.replace(/\s+/g, " ").trim();
  const quote = flat.length > QUOTE_CHARS ? `${flat.slice(0, QUOTE_CHARS - 1)}…` : flat;
  return `That isn't a splinelink code, so nothing was done. The code reads “${quote}”.`;
}
