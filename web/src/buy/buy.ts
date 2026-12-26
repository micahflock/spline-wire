// /buy/'s button. The checkout is a Stripe payment link, which comes from the build (VITE_BUY_URL, from the repository
// variable BUY_URL in deploy.yml) and has the price, the ship date and the returns on it, so none of them is in this
// code. Beside the button, how many chains are left (stock.ts).
//
// PLACEHOLDER: BUY_URL isn't set yet (docs/open-items.md, Before launch). Until it is, the Buy button is off.

import { stockLeft, stockText } from "./stock";

/** The checkout's address, or null when the build has none, or one that isn't https. */
export function checkoutHref(built: string | undefined): string | null {
  try {
    const u = new URL((built ?? "").trim());
    return u.protocol === "https:" ? u.href : null;
  } catch {
    return null;
  }
}

/** The button on, leading to the checkout, or off (null). */
function setButton(button: HTMLAnchorElement, href: string | null): void {
  if (href === null) button.removeAttribute("href");
  else button.href = href;
  button.setAttribute("aria-disabled", String(href === null));
}

/** The button on at once when the build has a checkout, whatever the count takes; then the count beside it, asked at
 * `stockUrl`, and the button off again if that is none. */
export async function mountBuy(button: HTMLAnchorElement, stock: HTMLElement, built: string | undefined, stockUrl: string): Promise<void> {
  const href = checkoutHref(built);
  setButton(button, href);
  if (href === null) return;
  const left = await stockLeft(stockUrl);
  if (left === null) return;
  stock.textContent = stockText(left);
  if (left === 0) setButton(button, null);
}
