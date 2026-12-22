// /buy/: the run's checkout key when this build has one (buy.ts), else that no run is open; and the card pictured in
// the box, with the code such a card has (an example chain's numbers).

import { qrSvg } from "../desktop/qr";
import { linkUrl, PHONE_PAGE } from "../pipeline/chainlink";
import { $ } from "../ui/dom";
import { buyState } from "./buy";

const state = buyState(import.meta.env.VITE_BUY_URL);
if (state.open) $<HTMLAnchorElement>("buy-button").href = state.href;
$("run-open").hidden = !state.open;
$("run-closed").hidden = state.open;

const DESIGN = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };
$("card-code").innerHTML = qrSvg(linkUrl({ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44 }, DESIGN, PHONE_PAGE), "QR code on an example card");
