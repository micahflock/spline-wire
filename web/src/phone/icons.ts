// The phone page's icons in the views drawn with lit-html (phone/index.html has its own static ones).

import { html } from "../ui/html";

/** The star: a favourite, on the card, the expanded view and the tiles. */
export const STAR = html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.8l2.7 5.9 6.4.7-4.8 4.3 1.4 6.3L12 16.8 6.3 20l1.4-6.3L2.9 9.4l6.4-.7z" stroke-linejoin="round"/></svg>`;
export const SWAP = html`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 9c4-5 12-5 16 0M4 15c4 5 12 5 16 0"/><path d="M17 5l3 4-4 1M7 19l-3-4 4-1"/></svg>`;
/** Send to computer; bolder (`stroke` 2.4) as the mark on a tile not sent. */
export const send = (stroke = 2) => html`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width=${stroke} aria-hidden="true"><path d="M12 15V4M7 9l5-5 5 5M4 20h16"/></svg>`;
