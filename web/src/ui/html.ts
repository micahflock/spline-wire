// lit-html, Lit's templating alone (no components, no shadow DOM), for the views drawn from state:
// `render(html`…${value}…`, container)` escapes every value, and drawing the same container again changes only
// what changed, so focus, an open <details> and what is typed in an input are kept. Rendering is synchronous, as
// the pages' own code was. Re-exported here so that the pages take it from one place, and only the pages that
// import this module carry it (lit-html has top-level side effects, so it is not tree-shaken from a shared module).
// Add a directive here when a view needs one (svg, live, classMap, ...).

export { html, nothing, render } from "lit-html";
/** A list keyed by id, so that its items' DOM moves with them. */
export { repeat } from "lit-html/directives/repeat.js";
/** The drawings the pages build as SVG strings (chain-art, drawings, plot, qr), whose values are escaped there. */
export { unsafeSVG } from "lit-html/directives/unsafe-svg.js";
