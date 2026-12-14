// The small pages beside the tool: /print/ (the model files, the calibration calculator and the card it
// makes), /buy/ (the run's checkout, or "no run is open"), /start/ (getting started) and /privacy/, their
// footers' links to each other, and the desktop page's footer links to them (never in Fusion).
//
//   npm run e2e -- pages      (after npm run assets)
//
// Screenshots: test-results/pages/.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/pages");
const OWNER = "https://splinelink.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";

test("/print/: the files, the license, and the owner's spans make the owner's card", async ({ page, request }) => {
  await page.setViewportSize({ width: 1100, height: 1400 });
  await page.goto("./print/");
  const files = page.locator("#file-list a");
  await expect(files).toHaveCount(2);
  await expect(files.first()).toHaveText("3DP_Link_Ver_MF_deskew.step");
  for (const href of [await files.first().getAttribute("href"), "models/LICENSE.txt"]) {
    const r = await request.get(new URL(href!, new URL("print/", page.url())).href);
    expect(r.status()).toBe(200);
  }
  expect((await (await request.get("./models/LICENSE.txt")).text())).toContain("CC BY-NC-SA 4.0");

  await page.fill("#c-outside", "125.16");
  await page.fill("#c-inside", "107.74");
  await page.fill("#c-widths", "8.84\n8.86\n8.88\n8.89\n8.90\n8.91\n8.93\n8.90");
  const out = page.locator("#calc-out");
  await expect(out.locator("[data-card-link]")).toHaveText(OWNER);
  await expect(out.locator("svg.qr")).toBeVisible();
  await expect(out).toContainText("12.94 mm");
  await expect(out).toContainText("4.44 mm");
  await expect(page.locator("#print-btn")).toBeVisible();
  await expect(page.locator("#use-chain")).toBeHidden();         // a mouse: scan the screen instead
  await expect(page.locator("#print-card svg.qr")).toHaveCount(1);
  await page.locator("#calibrate").scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(SHOTS, "print-calculator.png"), fullPage: true });
  await page.emulateMedia({ media: "print" });
  await page.screenshot({ path: path.join(SHOTS, "print-card.png") });
  await page.emulateMedia({ media: "screen" });

  // The filaments' colours go in the link: orange rims on off-white links are read dark, through blue.
  await expect(out).toContainText("light rims on dark links");
  await page.selectOption("#c-rim", "orange");
  await page.selectOption("#c-link", "natural");
  await expect(out.locator("[data-card-link]")).toContainText(";shade=dark;ch=b;");
  await expect(out).toContainText("orange rims on white links");
  await expect(page.locator("#print-card")).toContainText("orange rims on white links");
  // Colours too close to tell apart: said, and the card still made.
  await page.selectOption("#c-rim", "white");
  await expect(out.locator(".notes")).toContainText("hard to tell apart");
  await page.selectOption("#c-rim", "white");
  await page.selectOption("#c-link", "black");
  await expect(out.locator("[data-card-link]")).toHaveText(OWNER);

  // A miscounted rim: refused, with the count that fits.
  await page.fill("#c-rims", "11");
  await expect(out.locator('[role="alert"]')).toContainText("Were there 10 rims?");
  await expect(out.locator("svg.qr")).toHaveCount(0);
  await expect(page.locator("#c-rims").locator("xpath=..")).toHaveClass(/bad/);
});

test.describe("on a phone", () => {
  const { defaultBrowserType: _, ...pixel } = devices["Pixel 7"];
  test.use(pixel);
  test("/print/: Use this chain opens the phone page set up for the chain", async ({ page }) => {
    await page.goto("./print/");
    await page.fill("#c-outside", "125.25");
    const use = page.locator("#use-chain");
    await expect(use).toBeVisible();
    await expect(page.locator("#print-btn")).toBeHidden();
    expect(await use.getAttribute("href")).toMatch(/\/phone\/#cal=1;base=snap;p=12\.94;k=m$/);
    await use.click();
    await expect(page).toHaveURL(/\/phone\//);
    await expect(page.locator("body")).toContainText("pitch 12.94");
  });
});

test("/buy/: with no checkout in the build, no run is open", async ({ page }) => {
  await page.goto("./buy/");
  await expect(page.locator("#run-closed")).toBeVisible();
  await expect(page.locator("#run-open")).toBeHidden();
  await expect(page.locator('#run-closed a[href^="mailto:contact@splinelink.com"]')).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS, "buy.png"), fullPage: true });
});

test("/start/ and /privacy/: served, nothing loaded from elsewhere, the add-in's zip there", async ({ page, request, baseURL }) => {
  await page.setViewportSize({ width: 1100, height: 1400 });
  // The privacy page says every page loads only from this site: no request goes elsewhere.
  const origin = new URL(baseURL!).origin, elsewhere: string[] = [];
  page.on("request", (r) => { if (new URL(r.url()).origin !== origin) elsewhere.push(r.url()); });
  for (const [where, title] of [["start", "Get started"], ["privacy", "Privacy"]] as const) {
    await page.goto(`./${where}/`, { waitUntil: "networkidle" });
    await expect(page.locator("h1")).toHaveText(title);
    await expect(page.locator("#build")).toContainText("splinelink");
    await page.screenshot({ path: path.join(SHOTS, `${where}.png`), fullPage: true });
  }
  await expect(page.locator('a[href="mailto:contact@splinelink.com"]')).toHaveCount(1);
  expect(elsewhere).toEqual([]);
  await page.goto("./start/");
  const href = await page.locator('a[href$="splinelink-fusion-addin.zip"]').getAttribute("href");
  expect((await request.get(new URL(href!, page.url()).href)).status()).toBe(200);
});

test("the small pages' footers link to each other", async ({ page }) => {
  const PAGES = ["start", "print", "buy", "privacy"];
  for (const from of PAGES) {
    await page.goto(`./${from}/`);
    const links = page.locator("footer nav.site a");
    await expect(links).toHaveCount(PAGES.length);
    await expect(page.locator('footer nav.site a[aria-current="page"]')).toHaveAttribute("href", "./");
    for (const to of PAGES.filter((p) => p !== from)) {
      await expect(page.locator(`footer nav.site a[href="../${to}/"]`)).toHaveCount(1);
    }
  }
  await page.goto("./start/");
  await page.locator('footer a[href="../privacy/"]').click();
  await expect(page).toHaveURL(/\/privacy\/$/);
  await page.locator('footer a[href="../start/"]').click();
  await expect(page).toHaveURL(/\/start\/$/);
});

test("the desktop page's footer links: on the page, never in ?fusion", async ({ page }) => {
  const FOOT = ["#foot-start", "#foot-print", "#foot-buy", "#foot-privacy"];
  await page.goto("./?fusion");
  await expect(page.locator("body")).toHaveClass(/fusion/);
  for (const id of FOOT) await expect(page.locator(id)).toBeHidden();
  // A returning visitor's page: the Setup page, which covers it on a first visit, has been closed once.
  await page.addInitScript(() => localStorage.setItem("splinelink-desktop:setup-closed", "1"));
  await page.goto("./");
  await expect(page.locator("#chain-mark svg")).toBeVisible();
  for (const id of FOOT) await expect(page.locator(id)).toBeVisible();
  await page.locator("#foot-buy").click();
  await expect(page).toHaveURL(/\/buy\/$/);
  await page.goto("./");
  await page.locator("#foot-start").click();
  await expect(page).toHaveURL(/\/start\/$/);
  await page.goto("./");
  await page.locator("#foot-privacy").click();
  await expect(page).toHaveURL(/\/privacy\/$/);
});

test("every page links the logo's icons (brand/, npm run icons), and each is served", async ({ request, baseURL }) => {
  const TYPES: Record<string, RegExp> = { ico: /image\/(x-icon|vnd\.microsoft\.icon)/, svg: /image\/svg\+xml/, png: /image\/png/ };
  for (const at of ["", "phone/", "print/", "buy/", "start/", "privacy/"]) {
    const url = new URL(at, baseURL).href;
    const html = await (await request.get(url)).text();
    const links = [...html.matchAll(/<link rel="(icon|apple-touch-icon)" href="([^"]+)"/g)].map((m): [string, string] => [m[1]!, m[2]!]);
    expect(links.map(([rel]) => rel).sort(), at || "/").toEqual(["apple-touch-icon", "icon", "icon"]);
    for (const [, href] of links) {
      const r = await request.get(new URL(href, url).href);
      expect(r.status(), `${at || "/"} ${href}`).toBe(200);
      expect(r.headers()["content-type"], href).toMatch(TYPES[href.split(".").pop()!]!);
    }
  }
});
