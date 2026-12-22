// The desktop page's test chain card (debug mode only, src/desktop/test-card.ts):
// with ?debug the owner's chain card is drawn under the pairing, to scan off
// the screen; it follows the numbers typed; under it the phone page's debug
// link as a second code; without ?debug it is not there.
//
//   npm run e2e -- test-card      (after npm run assets)
//
// Screenshot: test-results/test-card/card.png.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/test-card");
const OWNER = "https://splinelink.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";

test("with ?debug: the owner's chain card, redrawn as the numbers change", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  // Past the first visit, whose opening words are in the list's place: a phone has paired.
  await page.addInitScript(() => localStorage.setItem("splinelink-desktop:phone", JSON.stringify({ device: "iPhone, Safari", at: "" })));
  await page.goto("./?debug");
  const card = page.locator("#card-side");
  await expect(card).toBeVisible();
  await expect(card.locator("[data-card-link]")).toHaveText(OWNER);
  await expect(card.locator("[data-card-code] svg.qr")).toBeVisible();
  // Under it, the phone page's debug link for the Scan key (the Home Screen app's way into debug mode).
  await expect(card.locator("[data-debug-link]")).toHaveText("http://127.0.0.1:4173/phone/?debug");
  await expect(card.locator("[data-debug-code] svg.qr")).toBeVisible();
  await expect(card.locator("[data-debug-code]")).toContainText("Phone debug mode");
  await page.screenshot({ path: path.join(SHOTS, "card.png") });

  await card.locator("#card-pitch").fill("12.98");
  await expect(card.locator("[data-card-link]")).toContainText(";p=12.98;h=4.44;");
  await card.locator("#card-hw").fill("44.4");
  await expect(card.locator('[role="alert"]')).toBeVisible();
  await expect(card.locator("[data-card-code] svg.qr")).toHaveCount(0);
  await expect(card.locator("[data-debug-code] svg.qr")).toBeVisible();      // the debug code stays
});

test("without ?debug: no test card", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator("#chain-mark svg")).toBeVisible();     // the presets are in
  await expect(page.locator("#card-side")).toBeHidden();
});
