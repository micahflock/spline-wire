// Where the pages find the relay and each other. Shared by the desktop and
// phone pages.
//
// The relay's address is baked into the build (VITE_RELAY_URL, set by the
// deploy workflow; relay/README.md, "Deploying"). In development it defaults
// to the dev relay on the page's own host (`cd web/relay && npm run relay`),
// which also works from a phone on the same network.
//
// `?relay=ws://…` on the page's address overrides both, for tests and for
// trying another relay; the desktop passes it on in the pairing link so the
// phone uses the same one. A link from anyone could carry it, and would send
// the pairing's frames (sealed, but with their timing, sizes and the room) to a
// server of their choosing, so it is taken only where a person testing would
// use it: in a development build, on a page served from this computer
// (localhost: `vite preview`, the end-to-end tests), or with `?debug` beside it,
// and then the page says so in a banner that stays (relayOverride's `warn`).
// A page on https takes only a wss:// relay.

export interface RelaySetting {
  /** location.search */
  search: string;
  /** location.hostname */
  hostname: string;
  /** location.protocol ("https:"); absent in older callers: then any ws:/wss: relay. */
  protocol?: string;
  /** import.meta.env.VITE_RELAY_URL */
  built?: string | undefined;
  /** import.meta.env.DEV */
  dev: boolean;
}

export const DEV_RELAY_PORT = 8787;
const PARAM = "relay";
const DEBUG = "debug";

/** The relay `?relay=` asks for, if this page takes it; `warn`: the page must say it uses another relay. */
export function relayOverride(s: RelaySetting): { url: string; warn: boolean } | null {
  const q = new URLSearchParams(s.search);
  const given = q.get(PARAM);
  if (!given || !isRelayUrl(given, s.protocol)) return null;
  if (s.dev || isLocalHost(s.hostname)) return { url: trim(given), warn: false };
  if (debugAsked(q)) return { url: trim(given), warn: true };
  return null;
}

/** The relay's base address, or null when this build has none (a production
 * build made without VITE_RELAY_URL): the page then says so. */
export function relayAddress(s: RelaySetting): string | null {
  const over = relayOverride(s);
  if (over) return over.url;
  if (s.built && isRelayUrl(s.built, s.protocol)) return trim(s.built);
  if (s.dev) return `ws://${s.hostname}:${DEV_RELAY_PORT}`;
  return null;
}

/** The phone page's address, for the pairing link: `phone/` under the site's
 * root, carrying a `?relay=` override along (with `?debug`, when it needed it here). */
export function phonePageUrl(siteRoot: string, search: string, s?: Omit<RelaySetting, "search">): string {
  const url = new URL("phone/", siteRoot);
  const q = new URLSearchParams(search);
  const given = q.get(PARAM);
  const over = s ? relayOverride({ ...s, search }) : given && isRelayUrl(given) ? { url: given, warn: false } : null;
  if (given && over) {
    url.searchParams.set(PARAM, given);
    if (over.warn) url.searchParams.set(DEBUG, "");
  }
  return url.href;
}

/** The setting for the page this runs in. */
export function pageRelaySetting(): RelaySetting {
  return {
    search: location.search,
    hostname: location.hostname,
    protocol: location.protocol,
    built: import.meta.env.VITE_RELAY_URL,
    dev: import.meta.env.DEV,
  };
}

/** A banner across the top of the page, kept: the page talks to a relay other than the site's own. */
export function warnOtherRelay(url: string, doc: Document = document): void {
  const p = doc.createElement("p");
  p.setAttribute("role", "alert");
  p.dataset.relayWarning = "";
  p.textContent = `Testing: this page uses the relay at ${url}, because its address contains ?relay=. Pairings and curves `
    + `go through that relay, not splinelink's. To use splinelink's relay, remove ?relay= from the address.`;
  // Styled here (CSSOM, which the site's content security policy allows): the pages have no style in common.
  Object.assign(p.style, {
    margin: "0", padding: "8px 16px", background: "#b3261e", color: "#fff", font: "13px/1.4 system-ui, sans-serif",
    position: "sticky", top: "0", zIndex: "1000",
  });
  doc.body.prepend(p);
}

function debugAsked(q: URLSearchParams): boolean {
  return q.has(DEBUG) && !["0", "false", "off"].includes(q.get(DEBUG)!.toLowerCase());
}

function isLocalHost(hostname: string): boolean {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]" || hostname === "::1";
}

function isRelayUrl(text: string, pageProtocol?: string): boolean {
  try {
    const u = new URL(text);
    if (pageProtocol === "https:" && u.protocol !== "wss:") return false;
    return (u.protocol === "ws:" || u.protocol === "wss:") && !u.search && !u.hash;
  } catch {
    return false;
  }
}

function trim(url: string): string {
  return url.replace(/\/+$/, "");
}
