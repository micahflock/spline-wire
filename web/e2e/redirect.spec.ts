// splinewire.com redirects to splinelink.com (D35 in docs/web-build.md): every path, 301, to the
// same path and query on the new address (a Cloudflare Redirect Rule, web/README.md, Deploying).
// A redirect is answered by a server, which never sees the #… part of an address; the browser
// keeps it across the redirect (the Fetch standard: a Location without a fragment inherits the
// request's). This is what makes a printed card's https://splinewire.com/phone/#cal=… still set
// up the chain. Here a small server plays splinewire.com (Chromium resolves the name to this
// machine) and answers as the rule does; the site under test plays splinelink.com.

import http from "node:http";
import type { AddressInfo } from "node:net";
import { chromium, devices, expect, test, type Browser } from "@playwright/test";

const NEW = "http://127.0.0.1:4173";            // playwright.config.ts's vite preview
const CARD = "1;base=snap;p=12.94;h=4.44;k=l";

let server: http.Server;
let OLD = "";
let browser: Browser;
const seen: { url: string; location: string }[] = [];

test.beforeAll(async () => {
  server = http.createServer((req, res) => {
    // The rule: concat("https://splinelink.com", http.request.uri.path), query string kept, 301.
    const location = NEW + (req.url ?? "/");
    seen.push({ url: req.url ?? "", location });
    res.writeHead(301, { Location: location }).end();
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const port = (server.address() as AddressInfo).port;
  OLD = `http://splinewire.com:${port}`;
  browser = await chromium.launch({ args: ["--host-resolver-rules=MAP splinewire.com 127.0.0.1"] });
});

test.afterAll(async () => {
  await browser?.close();
  await new Promise((done) => server.close(done));
});

test("an old card's link, https://splinewire.com/phone/#cal=…, opens the new phone page with its chain", async () => {
  const context = await browser.newContext({ ...devices["Pixel 7"] });
  const page = await context.newPage();
  const statuses: number[] = [];
  page.on("response", (r) => { if (r.url().startsWith(OLD)) statuses.push(r.status()); });
  seen.length = 0;
  await page.goto(`${OLD}/phone/#cal=${CARD}`);
  // The old address answered once, with a 301 to the same path, and never saw the fragment.
  expect(statuses).toEqual([301]);
  expect(seen).toEqual([{ url: "/phone/", location: `${NEW}/phone/` }]);
  // The browser is on the new address and the page read the card the fragment carried.
  await expect(page.locator("#toast")).toContainText("pitch 12.94 mm", { timeout: 20_000 });
  expect(new URL(page.url()).origin).toBe(NEW);
  expect(new URL(page.url()).pathname).toBe("/phone/");
  await expect(page.locator('#setup [data-row="chain"] .tx')).toHaveText("Set from its card · pitch 12.94 mm");
  await context.close();
});

test("the path and the query go along, and the fragment with them", async () => {
  const context = await browser.newContext();
  const page = await context.newPage();
  seen.length = 0;
  await page.goto(`${OLD}/print/?from=card#make`);
  expect(seen).toEqual([{ url: "/print/?from=card", location: `${NEW}/print/?from=card` }]);
  expect(page.url()).toBe(`${NEW}/print/?from=card#make`);
  await expect(page.locator("h1").first()).toBeVisible();
  await context.close();
});
