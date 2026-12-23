// The desktop page round the tool (src/desktop/setup-view.ts, D38): the opening words and the demo on a first visit,
// the strip, and the settings under it in three columns. What a paired phone changes is in desktop-paired.spec.ts, the
// programs' steps and the wheel over a photo in desktop.spec.ts, the links to the other pages in pages.spec.ts.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/desktop-setup");
const cell = (page: Page, key: string) => page.locator(`[data-cell="${key}"]`);
const col = (page: Page, key: string) => page.locator(`[data-col="${key}"]`);
const scrolled = (page: Page) => page.evaluate(() => scrollY);
/** Past the first visit: a phone has paired with this computer. */
const paired = (page: Page) =>
  page.addInitScript(() => localStorage.setItem("splinelink-desktop:phone", JSON.stringify({ device: "iPhone, Safari", at: "" })));
/** Press the strip's last key where it is on the screen: Playwright's own click scrolls to where a sticky element would be. */
const pressUpDown = async (page: Page) => {
  const box = (await page.locator(".updown").boundingBox())!;
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
};

test("a first visit: the demo, the strip and all three steps on one screen", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.goto("./");
  await expect(page.locator("#hello .hero-title")).toHaveText("A ruler for curves.");
  await expect(page.locator(".layout")).toBeHidden();
  for (const [key, title] of [["chain", "Get a chain"], ["phone", "Pair your phone"], ["cad", "Pick your CAD"]] as const) {
    await expect(col(page, key).locator(".step h3")).toContainText(title);
    await expect(col(page, key).locator(".step")).toBeInViewport({ ratio: 1 });
  }
  await expect(page.locator("#strip [data-cell]")).toHaveText([/Not set/, /Not paired/, /Not picked/]);
  await page.screenshot({ path: path.join(SHOTS, "first-visit.png") });

  // The demo, drawn here (no graphics hardware): a thing's steps in turn, then the next thing, and Pause holds it.
  const demo = page.locator("#hello .demo");
  await expect(demo).toHaveAttribute("data-look", "drawn");
  await expect(demo.locator(".makes")).toHaveText("Ukulele → a stand");
  await expect(demo.locator(".steps .on")).toHaveText("Photograph", { timeout: 8000 });
  await expect(demo.locator(".found")).toBeVisible();
  await expect(demo.locator(".steps .on")).toHaveText("Into CAD", { timeout: 8000 });
  await expect(demo.locator(".steps .on")).toHaveText("Wrap", { timeout: 8000 });
  await expect(demo.locator(".makes")).toHaveText("Dashboard → a gauge pod");
  await demo.getByRole("button", { name: "Banister" }).click();
  await expect(demo.locator(".makes")).toHaveText("Banister → a gate mount");
  await demo.getByRole("button", { name: "Pause" }).click();
  const held = await demo.locator(".steps").innerHTML();
  await page.waitForTimeout(500);
  expect(await demo.locator(".steps").innerHTML()).toBe(held);
  await expect(demo.getByRole("button", { name: "Play" })).toBeVisible();

  // CAD picked: its step goes, the cell fills, and the programs' steps are headings under the chips.
  for (const p of ["fusion", "openscad"]) await col(page, "cad").locator(`.chip[data-prog="${p}"]`).click();
  await expect(cell(page, "cad")).toHaveAttribute("aria-label", "CAD: Fusion, OpenSCAD");
  await expect(col(page, "cad").locator(".step")).toHaveCount(0);
  await expect(col(page, "cad").locator(".fold summary")).toHaveText(["Fusion", "OpenSCAD", "If your CAD isn't listed"]);
  await page.reload();
  await expect(cell(page, "cad")).toHaveAttribute("aria-label", "CAD: Fusion, OpenSCAD");
  await expect(col(page, "cad").locator(".fold[open]")).toHaveCount(0);
});

test("the demo in 3D: it takes the drawing's place, and shows the thing picked", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.goto("./?demo=live");                               // as a device with graphics hardware would choose
  const demo = page.locator("#hello .demo"), meshes: string[] = [];
  page.on("request", (r) => { if (r.url().includes(".mesh")) meshes.push(r.url().replace(/.*\/([a-z]+)-.*/, "$1")); });
  await expect(demo).toHaveAttribute("data-look", "live", { timeout: 60_000 });
  await expect(demo.locator("canvas")).toBeVisible();
  await demo.getByRole("button", { name: "Banister" }).click();
  await expect(demo.locator(".makes")).toHaveText("Banister → a gate mount", { timeout: 30_000 });
  expect(meshes).toContain("banister");
  expect(meshes).not.toContain("molding");                       // a thing's shape comes when it is wanted
  await demo.screenshot({ path: path.join(SHOTS, "demo-3d.png") });
});

test("with a phone: the tool fills the first screen, the strip leads down to the settings and back up", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await paired(page);
  await page.goto("./");
  await expect(page.locator("#hello .demo")).toHaveCount(0);
  await expect(page.locator("#main .coach")).toBeVisible();
  const strip = page.locator("#strip"), updown = page.locator(".updown");
  const bottom = async () => { const b = (await strip.boundingBox())!; return b.y + b.height; };
  expect(await bottom()).toBeCloseTo(768, 0);                   // the first screen's bottom edge
  await expect(updown).toHaveText("Settings ↓");
  await pressUpDown(page);
  await expect(updown).toHaveText("Curves ↑");
  await expect.poll(async () => (await strip.boundingBox())!.y).toBeLessThan(12);
  await expect(col(page, "chain")).toBeInViewport();
  await page.screenshot({ path: path.join(SHOTS, "settings.png") });
  await pressUpDown(page);
  await expect.poll(() => scrolled(page)).toBe(0);
  await expect(updown).toHaveText("Settings ↓");
  // By keyboard, and by a cell.
  await updown.focus();
  await page.keyboard.press("Enter");
  await expect(updown).toHaveText("Curves ↑");
  await page.keyboard.press("Enter");
  await expect.poll(() => scrolled(page)).toBe(0);
  await cell(page, "phone").click();
  await expect(col(page, "phone")).toBeFocused();
  await expect(col(page, "phone").locator('[data-row="Phone"] td')).toHaveText("iPhone, Safari");
  // Advanced is closed until it is opened, and stays open as the page is drawn again.
  const advanced = col(page, "chain").locator('[data-fold="chain-more"]');
  await expect(advanced).not.toHaveAttribute("open", "");
  await advanced.locator("summary").click();
  await advanced.locator('[data-set="pins"]').fill("14");
  await advanced.locator('[data-set="pins"]').press("Tab");
  await advanced.locator('[data-set="colours"]').selectOption("orange");
  await expect(advanced).toHaveAttribute("open", "");
  await page.reload();
  await advanced.locator("summary").click();
  await expect(advanced.locator('[data-set="pins"]')).toHaveValue("14");
  await expect(advanced.locator('[data-set="colours"]')).toHaveValue("orange");
  await expect(advanced.locator('[data-set="chain"]')).toHaveValue("snap");
});

test("a narrow window: the columns are three headings, one open at a time", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("./");
  const open = page.locator(".col.open");
  await expect(open).toHaveAttribute("data-col", "chain");
  await col(page, "phone").locator(".colh").click();
  await expect(open).toHaveCount(1);
  await expect(open).toHaveAttribute("data-col", "phone");
  await expect(col(page, "phone").locator("svg.qr")).toBeVisible();
  await expect(col(page, "chain").locator(".colb")).toBeHidden();
  await cell(page, "cad").click();
  await expect(open).toHaveAttribute("data-col", "cad");
  await col(page, "cad").locator(".colh").click();
  await expect(open).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
});

test("the Fusion palette has none of it", async ({ page }) => {
  await page.goto("./?fusion");
  await expect(page.locator("body")).toHaveClass(/fusion/);
  for (const id of ["#hello", "#strip", "#columns"]) await expect(page.locator(id)).toBeHidden();
});
