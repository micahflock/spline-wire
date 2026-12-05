// The small pages beside the tool: /print/ (the model files, the calibration calculator and the card it
// makes) and /buy/ (the run's checkout, or "no run is open"), and the desktop page's footer links to
// them, in debug mode only for now.
//
//   npm run e2e -- pages      (after npm run assets)
//
// Screenshots: test-results/pages/.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/pages");
const OWNER = "https://splinewire.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";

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
  await expect(page.locator('#run-closed a[href^="mailto:contact@splinewire.com"]')).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS, "buy.png"), fullPage: true });
});

test("the desktop page's footer links: only with ?debug", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator("#chain-mark svg")).toBeVisible();
  await expect(page.locator("#foot-print")).toBeHidden();
  await page.goto("./?debug");
  await expect(page.locator("#foot-print")).toBeVisible();
  await page.locator("#foot-buy").click();
  await expect(page).toHaveURL(/\/buy\/$/);
});
