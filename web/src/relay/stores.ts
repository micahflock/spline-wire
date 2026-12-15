// What each page keeps in localStorage, by prefix, for the pages that share a page's storage without loading its code:
// the calibration wizard (D37) writes the desktop page's keys on a computer (/calibrate/) and the phone page's
// settings on a phone (/phone/calibrate/), from the same origin.

/** The desktop page's prefix (the Fusion palette's is its own, splinelink-fusion:). */
export const DESKTOP_PREFIX = "splinelink-desktop:";
export const PHONE_PREFIX = "splinelink-phone:";

/** Desktop: "I have a chain" pressed on the Setup page's Chain card, or a chain measured in the wizard. */
export const HAVE_CHAIN_KEY = "have-chain";
/** Desktop: the chain the wizard measured on this computer (its card's link value), which the pairing code carries
 * as `use=` until the phone reports it back (relay/pairing.ts). */
export const USE_CHAIN_KEY = "use-chain";
