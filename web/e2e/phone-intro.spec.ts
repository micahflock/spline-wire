// The phone page's opening (src/phone/intro.ts, D42), in the built site: on a phone that has nothing yet it is there in
// place of the tool, with the home page's words and demo; a chain card's or a pairing code's link goes past it.
// Screenshots: test-results/phone-intro/.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test, type Page } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/phone-intro");
const { defaultBrowserType: _, ...pixel } = devices["Pixel 7"];
test.use(pixel);

const CARD = "#cal=1;base=snap;p=12.94;h=4.44;k=l";
const words = async (page: Page, box: string) =>
  (await page.locator(`${box} .hero > div:first-child > *`).allTextContents()).map((t) => t.replace(/\s+/g, " ").trim());

test("a phone that has nothing yet: the home page's opening and demo, then buy or print a chain, and on to setup", async ({ page }) => {
  await page.goto("phone/");
  const intro = page.locator("#intro");
  await expect(intro.getByRole("heading", { name: "A ruler for curves." })).toBeVisible();
  const said = await words(page, "#intro");
  expect(said).toHaveLength(4);
  // The demo runs, and a tap holds it.
  await expect(intro.locator(".demo svg").first()).toBeVisible();
  await expect(intro.locator(".makes")).toHaveText("Ukulele → a stand");
  await intro.getByRole("button", { name: "Pause" }).tap();
  await expect(intro.getByRole("button", { name: "Play" })).toBeVisible();
  // Nothing of the tool, but the site's other pages.
  for (const part of [".capture", "#setup", "#link-chip", "#s-pins", "#chain-strip", "#settings-title", "#s-chain"]) await expect(page.locator(part)).toBeHidden();
  await expect(page.locator("nav.site a")).toHaveText(["Print a chain", "Buy a chain", "Privacy", "Support"]);
  await expect(page.locator("nav.site")).toBeVisible();
  await expect(intro.getByRole("link", { name: "Print a chain" })).toHaveAttribute("href", "../print/");
  await expect(intro.getByRole("link", { name: "Buy a chain" })).toHaveAttribute("href", "../buy/");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(page.viewportSize()!.width);
  await page.screenshot({ path: path.join(SHOTS, "intro.png"), fullPage: true });

  await page.getByRole("button", { name: "Continue to setup" }).tap();
  await expect(intro).toBeHidden();
  await expect(page.locator("#setup-title")).toBeFocused();
  for (const part of [".capture", "#setup", "#link-chip", "#s-pins", "#s-chain"]) await expect(page.locator(part)).toBeVisible();
  expect(await page.evaluate(() => scrollY)).toBe(0);
  // Remembered for the visit.
  await page.reload();
  await expect(page.locator("#setup")).toBeVisible();
  await expect(intro).toBeHidden();
});

test("the same words as the home page's", async ({ page }) => {
  await page.goto("phone/");
  await expect(page.locator("#intro .hero")).toBeVisible();
  const phone = await words(page, "#intro");
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.addInitScript(() => Object.defineProperty(navigator, "userAgent", { get: () => "a computer" }));
  await page.goto("./");
  await expect(page.locator("#hello .hero")).toBeVisible();
  expect(await words(page, "#hello")).toEqual(phone);
});

test("a chain card's link goes straight to setup, in a new page or over the opening", async ({ page, context }) => {
  await page.goto(`phone/${CARD}`);
  await expect(page.locator('#setup [data-row="chain"]')).toHaveClass("done");
  await expect(page.locator("#intro")).toBeHidden();

  // A card that can't be read: setup all the same, with what is wrong. (Another visit: a chain set would decide it.)
  await page.evaluate(() => localStorage.clear());
  const other = await context.newPage();
  await other.goto("phone/");
  await expect(other.locator("#intro")).toBeVisible();
  await other.evaluate(() => { location.hash = "#cal=damaged"; });
  await expect(other.locator("#toast")).toContainText("splinelink couldn't read this chain card.");
  await expect(other.locator("#setup")).toBeVisible();
  await expect(other.locator("#intro")).toBeHidden();
});

test("a pairing code's link goes straight to setup, also when the pairing is turned down", async ({ page }) => {
  page.on("dialog", (d) => void d.dismiss());
  await page.goto("phone/#pair=AAAAAAAAAAAAAAAAAAAAAA");
  await expect(page.locator("#toast")).toContainText("Not paired.");
  await expect(page.locator("#setup")).toBeVisible();
  await expect(page.locator("#intro")).toBeHidden();
});
