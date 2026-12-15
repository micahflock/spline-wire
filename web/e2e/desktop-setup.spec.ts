// The desktop page's Setup page (src/desktop/setup-view.ts, D37): over the tool on a first visit with the hero and
// four cards; closed, it no longer opens on load and comes back as Settings by scrolling down or by the tab at the
// bottom edge, without the hero. The paired cards (Link, Calibrate) are in desktop-paired.spec.ts; the wheel over
// Measure a photo's photo in desktop.spec.ts.

import { expect, test } from "@playwright/test";

test("a first visit: the Setup page, its cards ticked as they are done, closed to the tool and back as Settings", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.goto("./");
  const setup = page.locator("#setup");
  const card = (key: string) => setup.locator(`[data-card="${key}"]`);
  await expect(setup).toBeVisible();
  await expect(setup.locator(".hero svg")).toBeVisible();
  await expect(setup.locator(".setup-title")).toHaveText("Set up");
  await expect(setup.locator(".card")).toHaveCount(4);
  await expect(setup.locator(".card.done")).toHaveCount(0);
  // All four cards are in view at 1366 × 768, under the hero.
  for (const key of ["chain", "link", "calibrate", "cad"]) await expect(card(key).locator(".head")).toBeInViewport();
  await expect(page.locator("#setup-tab")).toBeHidden();

  await expect(card("chain").getByRole("link", { name: "Buy a chain" })).toHaveAttribute("href", "buy/");
  await expect(card("chain").getByRole("link", { name: "Print your own" })).toHaveAttribute("href", "print/");
  // The settings below: a printed chain is measured with the wizard (phase 4).
  await expect(setup.locator('[data-grp="chain"]').getByRole("link", { name: "Measure your chain" })).toHaveAttribute("href", "calibrate/");
  await card("chain").getByRole("button", { name: "I have a chain" }).click();
  await expect(card("chain")).toHaveClass(/done/);
  await expect(card("chain").locator(".tx")).toHaveText("You have a chain. Calibrate it on your phone.");

  await expect(card("link").locator("svg.qr")).toBeVisible();
  await expect(card("calibrate").locator(".tx")).toHaveText("Pair your phone first.");

  // CAD: several programs; one with an add-in opens its install steps below at once.
  await card("cad").locator('[data-prog="fusion"]').click();
  await card("cad").locator('[data-prog="openscad"]').click();
  await expect(card("cad")).toHaveClass(/done/);
  await expect(card("cad").locator(".tx")).toHaveText("Fusion, OpenSCAD");
  const cadGroup = setup.locator('[data-grp="cad"]');
  await expect(cadGroup.locator('details[data-prog="fusion"]')).toHaveAttribute("open", "");
  await expect(cadGroup.locator('details[data-prog="fusion"]')).toContainText("Download the add-in");
  await expect(cadGroup.locator('details[data-prog="openscad"]')).toContainText("Copy as OpenSCAD");
  await card("cad").getByRole("button", { name: "Done" }).click();
  await expect(card("cad").getByRole("button", { name: "Change" })).toBeVisible();
  await expect(card("cad").locator(".chip")).toHaveCount(0);

  // Closed: no phone and no curves, so the tool, with the pairing code beside the list.
  await page.getByRole("button", { name: "Close setup" }).click();
  await expect(setup).toBeHidden();
  await expect(page.locator("#main")).toContainText("No curves yet");
  await expect(page.locator("#pair-side svg.qr")).toBeVisible();
  await expect(page.locator("#setup-tab")).toHaveText("Settings");

  // A reload: the tool, not the Setup page.
  await page.reload();
  await expect(page.locator("#setup-tab")).toBeVisible();
  await expect(setup).toBeHidden();

  // Scrolling down over the workspace opens it as Settings, without the hero; Escape closes it.
  const main = (await page.locator("#main").boundingBox())!;
  await page.mouse.move(main.x + main.width / 2, main.y + main.height / 2);
  await page.mouse.wheel(0, 30);
  await expect(setup).toBeHidden();                       // a stray nudge is not enough
  for (let i = 0; i < 3; i++) await page.mouse.wheel(0, 40);
  await expect(setup).toBeVisible();
  await expect(setup.locator(".setup-title")).toHaveText("Settings");
  await expect(setup.locator(".hero")).toHaveCount(0);
  await expect(card("chain")).toHaveClass(/done/);         // each card as it stands
  await expect(card("cad").locator(".tx")).toHaveText("Fusion, OpenSCAD");
  await page.keyboard.press("Escape");
  await expect(setup).toBeHidden();

  // The tab opens it too, and the X closes it.
  await page.locator("#setup-tab").click();
  await expect(setup).toBeVisible();
  await page.getByRole("button", { name: "Close setup" }).click();
  await expect(setup).toBeHidden();
  await expect(page.locator("#setup-tab")).toBeFocused();
});

test("the Fusion palette has no Setup page", async ({ page }) => {
  await page.goto("./?fusion");
  await expect(page.locator("body")).toHaveClass(/fusion/);
  await expect(page.locator("#setup")).toBeHidden();
  await expect(page.locator("#setup-tab")).toBeHidden();
});
