// lit-html, Lit's templating alone (no components, no shadow DOM), for the views drawn from state:
// `render(html`…${value}…`, container)` escapes every value, and drawing the same container again changes only
// what changed, so focus, an open <details> and what is typed in an input are kept. Rendering is synchronous, as
// the pages' own code was. Re-exported here so that the pages take it from one place, and only the pages that
// import this module carry it (lit-html has top-level side effects, so it is not tree-shaken from a shared module).
// Add a directive here when a view needs one (svg, classMap, ...).

export { html, noChange, nothing, render, type TemplateResult } from "lit-html";
/** A property set from state whenever it differs from the element's own (a menu's choice, a field's text). */
export { live } from "lit-html/directives/live.js";
/** The element itself, given to a callback when it is drawn and when it goes (`ref(fn)`). */
export { ref } from "lit-html/directives/ref.js";
/** A list keyed by id, so that its items' DOM moves with them. */
export { repeat } from "lit-html/directives/repeat.js";
/** The drawings the pages build as SVG strings (chain-art, drawings, plot, qr), whose values are escaped there. */
export { unsafeSVG } from "lit-html/directives/unsafe-svg.js";
