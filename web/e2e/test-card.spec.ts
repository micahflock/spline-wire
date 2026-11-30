// The desktop page's test chain card (debug mode only, src/desktop/test-card.ts):
// with ?debug the owner's chain card is drawn under the pairing, to scan off
// the screen; it follows the numbers typed; without ?debug it is not there.
//
//   npm run e2e -- test-card      (after npm run assets)
//
// Screenshot: test-results/test-card/card.png.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/test-card");
const OWNER = "https://micahflock.github.io/spline-wire/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";

test("with ?debug: the owner's chain card, redrawn as the numbers change", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("./?debug");
  const card = page.locator("#card-side");
  await expect(card).toBeVisible();
  await expect(card.locator("[data-card-link]")).toHaveText(OWNER);
  await expect(card.locator("svg.qr")).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS, "card.png") });

  await card.locator("#card-pitch").fill("12.98");
  await expect(card.locator("[data-card-link]")).toContainText(";p=12.98;h=4.44;");
  await card.locator("#card-hw").fill("44.4");
  await expect(card.locator('[role="alert"]')).toBeVisible();
  await expect(card.locator("svg.qr")).toHaveCount(0);
});

test("without ?debug: no test card", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator("#chain-mark svg")).toBeVisible();     // the presets are in
  await expect(page.locator("#card-side")).toBeHidden();
});
