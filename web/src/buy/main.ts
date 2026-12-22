// /buy/: the checkout's button, on when this build has a checkout (buy.ts); and the card pictured in the box, with the
// code such a card has (an example chain's numbers).

import { qrSvg } from "../desktop/qr";
import { linkUrl, PHONE_PAGE } from "../pipeline/chainlink";
import { $ } from "../ui/dom";
import { checkoutHref } from "./buy";

/** The button on, leading to the checkout, or off (null). */
function setButton(href: string | null): void {
  const button = $<HTMLAnchorElement>("buy-button");
  if (href === null) button.removeAttribute("href");
  else button.href = href;
  button.setAttribute("aria-disabled", String(href === null));
}

setButton(checkoutHref(import.meta.env.VITE_BUY_URL));

const DESIGN = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };
$("card-code").innerHTML = qrSvg(linkUrl({ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44 }, DESIGN, PHONE_PAGE), "QR code on an example card");
