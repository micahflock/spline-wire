// The web app manifests (docs/storage.md, section 3, mitigation 4): the phone page's, phone/manifest.webmanifest
// (added to the Home Screen it opens as an app at /phone/), and the desktop page's, manifest.webmanifest (in the
// Dock or installed by Chrome, at /). Each built page links its own; it parses; it opens its page, with no query
// (?debug) or fragment (#pair=, #cal=), inside its scope; its icons (npm run icons) are served at the sizes it
// says; its colours are its page's; and Chromium reads it without an error under the site's content security
// policy (it fetches a manifest only when asked: CDP's Page.getAppManifest asks).
//
//   npm run e2e -- manifest
import { expect, test } from "@playwright/test";
import { withHeaders } from "./site-headers";

type Manifest = {
  id: string; name: string; short_name: string; start_url: string; scope: string; display: string;
  background_color: string; theme_color: string; icons: { src: string; sizes: string; type: string; purpose?: string }[];
};

/** A PNG's width and height, from its IHDR chunk. */
function pngSize(b: Buffer): string {
  expect(b.subarray(1, 4).toString("latin1")).toBe("PNG");
  return `${b.readUInt32BE(16)}x${b.readUInt32BE(20)}`;
}

const rgb = (hex: string) => `rgb(${[1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16)).join(", ")})`;

for (const { at, file } of [{ at: "phone/", file: "phone/manifest.webmanifest" }, { at: "", file: "manifest.webmanifest" }]) {
  test(`${at || "/"}: its manifest opens it as an app, with the site's icons`, async ({ page, baseURL }) => {
    const violations = await withHeaders(page);
    const home = new URL(at, baseURL);
    // Opened as a pairing code or a chain card would open it, in debug mode: the app still starts at the page.
    await page.goto(`${at}?debug#cal=1;base=snap;p=12.94;h=4.44;k=l`);
    const hrefs = await page.locator('link[rel="manifest"]').evaluateAll((ls) => ls.map((l) => (l as HTMLLinkElement).href));
    expect(hrefs).toEqual([new URL(file, baseURL).href]);
    const res = await page.request.get(hrefs[0]!);
    expect(res.status()).toBe(200);
    expect(res.headers()["content-type"]).toMatch(/^application\/(manifest\+)?json/);
    const m = JSON.parse(await res.text()) as Manifest;

    const start = new URL(m.start_url, hrefs[0]), scope = new URL(m.scope, hrefs[0]);
    expect(start.href).toBe(home.href);                          // the page itself: no ?debug, no #pair= or #cal=
    expect(start.href.startsWith(scope.href)).toBe(true);
    expect(scope.href).toBe(home.href);
    expect(new URL(m.id, start.origin).href).toBe(home.href);
    expect([m.name, m.short_name, m.display]).toEqual(["splinelink", "splinelink", "standalone"]);

    // Its colours are the page's paper in the light scheme (the dark one is the page's theme-color meta).
    expect(await page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe(rgb(m.background_color));
    expect(m.theme_color).toBe(m.background_color);
    expect(await page.locator('meta[name="theme-color"][media="(prefers-color-scheme: light)"]').getAttribute("content")).toBe(m.theme_color);

    // The icons: 192 and 512 px, and a maskable one, each a PNG of the size it says.
    expect(m.icons.map((i) => `${i.sizes} ${i.purpose ?? "any"}`).sort()).toEqual(["192x192 any", "512x512 any", "512x512 maskable"]);
    for (const icon of m.icons) {
      const r = await page.request.get(new URL(icon.src, hrefs[0]).href);
      expect(r.status(), icon.src).toBe(200);
      expect(r.headers()["content-type"], icon.src).toBe(icon.type);
      expect(pngSize(await r.body()), icon.src).toBe(icon.sizes);
    }

    // Chromium's own reading: no errors, the same app, and nothing that would stop an install (no service
    // worker is needed, nor is there one: docs/web-build.md, D29).
    const cdp = await page.context().newCDPSession(page);
    const read = await cdp.send("Page.getAppManifest");
    expect(read.url).toBe(hrefs[0]);
    expect(read.errors).toEqual([]);
    expect(read.manifest).toMatchObject({ id: home.href, startUrl: home.href, scope: home.href, display: "kStandalone" });
    expect((await cdp.send("Page.getInstallabilityErrors")).installabilityErrors).toEqual([]);
    expect(violations).toEqual([]);
  });
}
