// An address that has moved (/start/, /calibrate/): on to where the page says (<html data-to>), with the rest of the
// address it was opened with, so that old links, cards and bookmarks keep working. The page has a plain link for a
// browser without scripts.

/** Where to go from `from`: `to` (relative to it), with its query, and its #… part where `to` has none. */
export function movedTo(to: string, from: string): string {
  const here = new URL(from), there = new URL(to, here);
  there.search = here.search;
  if (!there.hash) there.hash = here.hash;
  return there.href;
}

const to = typeof document === "undefined" ? undefined : document.documentElement.dataset.to;
if (to) location.replace(movedTo(to, location.href));
