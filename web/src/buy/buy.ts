// /buy/'s checkout: a Stripe payment link, which comes from the build (VITE_BUY_URL, from the repository variable
// BUY_URL in deploy.yml) and has the price, the ship date and the returns on it, so none of them is in this code.
//
// PLACEHOLDER: BUY_URL isn't set yet (docs/open-items.md, 4b). Until it is, the Buy button is off.

/** The checkout's address, or null when the build has none, or one that isn't https. */
export function checkoutHref(built: string | undefined): string | null {
  try {
    const u = new URL((built ?? "").trim());
    return u.protocol === "https:" ? u.href : null;
  } catch {
    return null;
  }
}
