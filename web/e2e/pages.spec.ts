// The small pages beside the tool: /print/ (the model files and the way to the calibration wizard), /calibrate/
// and /phone/calibrate/ (the wizard, its pairing code and its card), /buy/ (the run's checkout, or "no run is
// open"), /start/ (getting started) and /privacy/, their footers' links to each other, and the desktop page's footer links to them (never in Fusion).
//
//   npm run e2e -- pages      (after npm run assets)
//
// Screenshots: test-results/pages/.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/pages");

test("/print/: the files, the license, and Measure your chain to the wizard; no calculator", async ({ page, request }) => {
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
  await expect(page.locator("input, textarea, select")).toHaveCount(0);   // the calculator is the wizard now
  const measure = page.getByRole("link", { name: "Measure your chain" });
  await expect(measure).toHaveCount(1);                                    // a mouse: the computer's wizard only
  await expect(measure).toHaveAttribute("href", "../calibrate/");
  await page.screenshot({ path: path.join(SHOTS, "print.png"), fullPage: true });
  await measure.click();
  await expect(page).toHaveURL(/\/calibrate\/$/);
  await expect(page.locator("h1")).toHaveText("Measure your chain");
});

test("/calibrate/: one measurement a step, a miscount sent back to its step, and a code that pairs and sends the chain", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 900 });
  await page.goto("./calibrate/");
  const wiz = page.locator("section.wizard");
  const next = wiz.locator('[data-act="next"]'), field = wiz.locator("[data-field]");
  await expect(wiz).toHaveAttribute("data-step", "1");
  await expect(wiz.locator(".count")).toHaveText("Step 1 of 4");
  await expect(field).toHaveValue("10");
  await expect(wiz.locator("svg")).toBeVisible();
  await expect(wiz.locator('[data-act="back"], [data-act="skip"]')).toHaveCount(0);
  await page.screenshot({ path: path.join(SHOTS, "calibrate-1.png") });
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "2");
  await expect(field).toBeFocused();
  // Next with nothing typed: the step says so and stays.
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "2");
  await expect(wiz.locator('[role="alert"]')).toBeVisible();
  await field.fill("125.16");
  await field.press("Enter");
  await expect(wiz).toHaveAttribute("data-step", "3");
  await expect(wiz.locator(".opt")).toHaveText("recommended");
  await field.fill("107.74");
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "4");
  await field.fill("8.84\n8.86\n8.88\n8.89\n8.90\n8.91\n8.93\n8.90");
  await page.screenshot({ path: path.join(SHOTS, "calibrate-4.png") });
  await next.click();
  const result = page.locator("section.wizard[data-result]");
  await expect(result.locator("h2")).toHaveText(
    "Your chain: pitch 12.94 mm. Scan this code with your phone to pair it and send it this chain.");
  await expect(result).toContainText("4.44 mm");
  await expect(result.locator("svg.qr")).toBeVisible();
  // The code pairs with this computer's tool page and carries the chain as use=, not chain=.
  const pair = await result.locator("[data-pair-link]").textContent();
  expect(pair).toMatch(/\/phone\/#pair=[A-Za-z0-9_-]{22}&use=1;base=snap;p=12\.94;h=4\.44;k=l$/);
  const stored = await page.evaluate(() => [localStorage.getItem("splinelink-desktop:use-chain"),
    localStorage.getItem("splinelink-desktop:have-chain"), localStorage.getItem("splinelink-desktop:pairing")]);
  expect(stored[0]).toBe("1;base=snap;p=12.94;h=4.44;k=l");
  expect(stored[1]).toBe("1");
  expect(pair).toContain(`#pair=${stored[2]}&`);
  // Print a card: the chain card's own code, never the pairing.
  await expect(page.locator("#print-card svg.qr")).toHaveCount(1);
  await expect(page.locator("#print-card")).toContainText("pitch 12.94 mm");
  await expect(page.locator('[data-act="print"]')).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS, "calibrate-result.png"), fullPage: true });
  await page.emulateMedia({ media: "print" });
  await page.screenshot({ path: path.join(SHOTS, "calibrate-card.png") });
  await page.emulateMedia({ media: "screen" });

  // Back to the steps, then a miscounted rim: Next on the last step sends it back to step 1, with the count that fits.
  await result.locator('[data-act="back"]').click();
  await expect(wiz).toHaveAttribute("data-step", "4");
  for (let i = 0; i < 3; i++) await wiz.locator('[data-act="back"]').click();
  await expect(wiz).toHaveAttribute("data-step", "1");
  await field.fill("11");
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "2");
  await next.click();
  await next.click();
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "1");
  await expect(wiz.locator('[role="alert"]')).toContainText("Were there 10 rims?");
  await expect(wiz.locator(".field")).toHaveClass(/bad/);
  // Skip clears the step's field and goes on: outside span alone still makes a chain.
  await field.fill("10");
  await next.click();
  await next.click();
  await wiz.locator('[data-act="skip"]').click();
  await expect(wiz).toHaveAttribute("data-step", "4");
  await wiz.locator('[data-act="skip"]').click();
  await expect(result.locator("h2")).toContainText("pitch 12.");
});

test.describe("on a phone", () => {
  const { defaultBrowserType: _, ...pixel } = devices["Pixel 7"];
  test.use(pixel);
  test("/print/'s Measure your chain is the phone's wizard, which makes the chain the phone's own: Calibrated", async ({ page }) => {
    await page.goto("./print/");
    const measure = page.getByRole("link", { name: "Measure your chain" });
    await expect(measure).toHaveCount(1);
    await expect(measure).toHaveAttribute("href", "../phone/calibrate/");
    await measure.tap();
    await expect(page).toHaveURL(/\/phone\/calibrate\/$/);
    const wiz = page.locator("section.wizard"), next = wiz.locator('[data-act="next"]'), field = wiz.locator("[data-field]");
    await expect(field).toHaveAttribute("inputmode", "numeric");
    await next.tap();
    await expect(field).toHaveAttribute("inputmode", "decimal");
    await field.fill("125.25");
    await next.tap();
    await wiz.locator('[data-act="skip"]').tap();
    await wiz.locator('[data-act="skip"]').tap();
    const result = page.locator("section.wizard[data-result]");
    await expect(result.locator("h2")).toHaveText("Saved. splinelink now measures with this chain.");
    await page.screenshot({ path: path.join(SHOTS, "calibrate-phone.png"), fullPage: true });
    await result.getByRole("link", { name: "Done" }).tap();
    await expect(page).toHaveURL(/\/phone\/$/);
    const chain = page.locator('#setup [data-row="chain"]');
    await expect(chain).toHaveClass("done");
    await expect(chain.locator(".tx")).toHaveText("Calibrated · pitch 12.94 mm");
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
  for (const at of ["", "phone/", "print/", "calibrate/", "phone/calibrate/", "buy/", "start/", "privacy/"]) {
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
