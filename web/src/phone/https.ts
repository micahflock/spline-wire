// The page's https:// address, for the camera view's "can't use the camera here" card: browsers give the
// camera only to secure pages, and a site address typed without https:// may open over plain http.
// splinelink.com redirects http to https itself (Cloudflare's Always Use HTTPS, and HSTS: README.md,
// Deploying), so this is the fallback for when that is off.

/** The same page at https://, with the rest of its address (the #… too), or null when there is none to offer:
 * already https, or an address that has no https (an IP address, localhost or a .local name: a development server). */
export function httpsAddress(href: string): string | null {
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return null;
  }
  if (url.protocol !== "http:") return null;
  const host = url.hostname;
  if (host === "localhost" || host.endsWith(".local") || /^[\d.]+$/.test(host) || host.startsWith("[")) return null;
  url.protocol = "https:";
  url.port = "";
  return url.href;
}
