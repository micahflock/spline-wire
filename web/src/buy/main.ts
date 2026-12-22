// /buy/: the checkout's button with the stock count beside it (buy.ts); and the card pictured in the box, with the code
// such a card has (an example chain's numbers).

import { qrSvg } from "../desktop/qr";
import { linkUrl, PHONE_PAGE } from "../pipeline/chainlink";
import { $ } from "../ui/dom";
import { mountBuy } from "./buy";

// The page is at /buy/, the count at /api/stock.
void mountBuy($<HTMLAnchorElement>("buy-button"), $("stock"), import.meta.env.VITE_BUY_URL, new URL("../api/stock", location.href).href);

const DESIGN = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };
$("card-code").innerHTML = qrSvg(linkUrl({ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44 }, DESIGN, PHONE_PAGE), "QR code on an example card");
