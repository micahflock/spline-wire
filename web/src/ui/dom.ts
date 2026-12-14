// What the pages share for finding and building their DOM: `$` and `el` for the elements written in the
// pages' HTML, `esc` for the HTML and SVG still written as strings (the drawings, the print page). The views
// drawn from state use lit-html, from ./html (kept apart so that a page importing only these doesn't carry it).

/** The element with this id. The pages' HTML has it: a missing id is a bug, not a case to handle. */
export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** A new element with these properties and children. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

/** Text made safe to put in HTML or SVG markup, as an element's text or a quoted attribute's value. */
export function esc(s: unknown): string {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

/** Whether the person asked for less motion: then scroll and switch views at once. */
export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
