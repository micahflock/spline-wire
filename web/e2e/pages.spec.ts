// The small pages beside the tool: /print/ (how many pins, the files, the guide and the calibration wizard, its pairing code and
// its card), /phone/calibrate/ (the wizard on a phone), /buy/ (the checkout's button, off when the build has none), /privacy/ and /support/;
// the header and footer they share; the addresses that lead on (/start/, /calibrate/, and / on a phone); and the desktop
// page's links to them (never in Fusion).
//
//   npm run e2e -- pages      (after npm run assets)
//
// Screenshots: test-results/pages/.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test } from "@playwright/test";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/pages");

test("/print/: the print file, the reference and the license; the wizard on the page", async ({ page, request }) => {
  await page.setViewportSize({ width: 1100, height: 900 });
  await page.goto("./print/");
  await expect(page.locator('[data-size="plate"]')).toHaveText(/^ · \d+ KB$/);
  for (const name of ["Download the print file", "Download the reference link", "full license"]) {
    const href = await page.getByRole("link", { name }).getAttribute("href");
    expect((await request.get(new URL(href!, page.url()).href)).status(), name).toBe(200);
  }
  await expect(page.getByRole("link", { name: "Download the print file" })).toHaveAttribute("href", /_deskew_13_pins\.step$/);
  expect((await (await request.get("./models/LICENSE.txt")).text())).toContain("CC BY-NC-SA 4.0");
  // Every picture is there.
  for (const img of await page.locator("main img").all()) {
    expect(await img.evaluate((i: HTMLImageElement) => i.decode().then(() => i.naturalWidth)), (await img.getAttribute("src"))!).toBeGreaterThan(0);
  }
  await expect(page.locator("section.wizard")).toHaveAttribute("data-step", "1");
  await expect(page.locator("#calibrate-phone")).toBeHidden();
  await page.screenshot({ path: path.join(SHOTS, "print.png"), fullPage: true });
});

test("/print/: 13 pins as one file; any other count its length, and each part's own file", async ({ page, request }) => {
  await page.setViewportSize({ width: 1100, height: 900 });
  await page.goto("./print/");
  const pins = page.locator("#pins"), more = page.locator(".size").getByRole("button", { name: "One pin more" }), fewer = page.locator(".size").getByRole("button", { name: "One pin fewer" });
  const plate = page.getByRole("link", { name: "Download the print file" }), own = page.locator("#own");
  const counts = async () => (await page.locator(".parts [data-count]").allTextContents()).join(" ");
  await expect(page.locator('[data-size="plate"]')).toHaveText(/KB$/);
  await expect(pins).toHaveValue("13");
  await expect(page.locator("#length")).toHaveText("16.5 cm");
  await expect(plate).toBeVisible();
  await expect(own).toBeHidden();
  expect(await counts()).toBe("1× 11× 1×");
  // One more: a pitch longer, one link more, the parts in place of the 13-pin file.
  await more.click();
  await expect(pins).toHaveValue("14");
  await expect(page.locator("#length")).toHaveText("17.8 cm");
  await expect(plate).toBeHidden();
  await expect(own).toBeVisible();
  expect(await counts()).toBe("1× 12× 1×");
  // Typed, as it is typed.
  await pins.fill("20");
  await expect(page.locator("#length")).toHaveText("25.6 cm");
  await expect(own.locator("[data-count]")).toHaveText(["1×", "18×", "1×"]);
  await page.screenshot({ path: path.join(SHOTS, "print-20.png") });
  for (const [name, solid] of [["Download the start link", "Start Link"], ["Download the link", "Main Link Deskew"], ["Download the end pin", "End Pin"]] as const) {
    const href = await page.getByRole("link", { name }).getAttribute("href");
    const step = await (await request.get(new URL(href!, page.url()).href)).text();
    expect(step.match(/MANIFOLD_SOLID_BREP\('([^']*)'/g), name).toEqual([`MANIFOLD_SOLID_BREP('${solid}'`]);
  }
  // Out of range: the nearest count, and no key beyond it. Not a number: the count as it was.
  await pins.fill("500");
  await expect(page.locator("#length")).toHaveText("25.6 cm");
  await pins.blur();
  await expect(pins).toHaveValue("100");
  await expect(more).toBeDisabled();
  await pins.fill("");
  await pins.blur();
  await expect(pins).toHaveValue("100");
  await pins.fill("2");
  await pins.blur();
  await expect(pins).toHaveValue("7");
  await expect(fewer).toBeDisabled();
  await expect(page.locator("#extra")).toBeHidden();         // the 13-pin file has more than it takes
  await pins.fill("13");
  await expect(plate).toBeVisible();
  await expect(own).toBeHidden();
});

test("the wizard on /print/: one reading a step, the pitch as it is typed, a miscount said, and a code that pairs and sends the chain", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 900 });
  await page.goto("./print/#calibrate");
  const wiz = page.locator("section.wizard");
  const next = wiz.locator('[data-act="next"]'), field = wiz.locator("[data-field]"), pitch = wiz.locator("[data-pitch]");
  await expect(wiz).toHaveAttribute("data-step", "1");
  await expect(page.locator("#calibrate")).toBeInViewport();
  await expect(page.locator(".bar .on")).toHaveText("Outside");
  await expect(wiz.locator("[data-count]")).toHaveText("10");
  await expect(wiz.locator('[data-act="back"], [data-act="skip"]')).toHaveCount(0);
  // Next with nothing typed: the step says so and stays.
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "1");
  await expect(wiz.locator('[role="alert"]')).toContainText("Enter the outside span in millimeters");
  await field.fill("125.16");
  await expect(pitch).toHaveText("12.93 mm");
  await expect(wiz.locator("svg.jaws [data-reading]")).toHaveAttribute("data-reading", "125.16");   // on the calipers' own display
  // Eleven rims counted: far off the scale, and Next says which count fits.
  await wiz.locator('[data-rims="more"]').click();
  await expect(wiz.locator("[data-count]")).toHaveText("11");
  await expect(wiz.locator(".gauge")).toHaveClass(/bad/);
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "1");
  await expect(wiz.locator('[role="alert"]')).toContainText("Count the rims again, because 10 rims would fit this reading.");
  await expect(wiz.locator(".field")).toHaveClass(/bad/);
  await wiz.locator('[data-rims="fewer"]').click();
  await page.screenshot({ path: path.join(SHOTS, "calibrate-1.png") });
  await field.press("Enter");
  await expect(wiz).toHaveAttribute("data-step", "2");
  await expect(field).toBeFocused();
  await field.fill("107.74");
  await expect(pitch).toHaveText("12.94 mm");
  await next.click();
  await expect(wiz).toHaveAttribute("data-step", "3");
  await field.fill("8.84\n8.86\n8.88\n8.89\n8.90\n8.91\n8.93\n8.90");
  await page.screenshot({ path: path.join(SHOTS, "calibrate-3.png") });
  await next.click();
  const result = page.locator("section.wizard[data-result]");
  await expect(result.locator("[data-result-pitch]")).toHaveText("12.94 mm");
  await expect(result.locator("h2")).toHaveText("Scan this code with your phone");
  await expect(result.locator("h2")).toBeFocused();
  await expect(result).toContainText("4.44 mm");
  await expect(result.locator("svg.qr")).toBeVisible();
  // The code pairs with this computer's tool page and carries the chain as use=, not chain=; its address isn't shown.
  await expect(result.locator("[data-pair-link]")).toBeHidden();
  const pair = await result.locator("[data-pair-link]").textContent();
  expect(pair).toMatch(/\/phone\/#pair=[A-Za-z0-9_-]{22}&use=1;base=snap;p=12\.94;h=4\.44;n=13;k=.$/);
  const stored = await page.evaluate(() => [localStorage.getItem("splinelink-desktop:use-chain"),
    localStorage.getItem("splinelink-desktop:pairing")]);
  expect(stored[0]).toMatch(/^1;base=snap;p=12\.94;h=4\.44;n=13;k=.$/);
  expect(pair).toContain(`#pair=${stored[1]}&`);
  // Another count picked at the top of the page: the wizard has it, and the code and the card carry it, at once.
  const pins = page.locator("#w-pins");
  await expect(pins).toHaveValue("13");
  await expect(page.locator("#print-card")).toContainText("Snap-fit chain, 13 pins");
  await page.locator("#pins").fill("20");
  await expect(pins).toHaveValue("20");
  await expect(result.locator("[data-pair-link]")).toHaveText(/&use=1;base=snap;p=12\.94;h=4\.44;n=20;k=.$/);
  await expect(page.locator("#print-card")).toContainText("Snap-fit chain, 20 pins");
  // Or in the wizard, whose count is the page's: it stays where it is on the screen as the parts above it change.
  const top = async () => Math.round((await pins.boundingBox())!.y);
  await pins.scrollIntoViewIfNeeded();
  const before = await top();
  await pins.fill("13");
  await expect(result.locator("[data-pair-link]")).toHaveText(pair!);
  await expect(page.locator("#pins")).toHaveValue("13");
  await expect(page.locator("#plate")).toBeVisible();
  expect(await top()).toBe(before);
  await page.locator('[data-pins="more"]').click();
  await expect(result.locator("[data-pair-link]")).toHaveText(/;n=14;k=.$/);
  await expect(page.locator("#own")).toBeVisible();
  expect(await top()).toBe(before);
  // Not a count in range: the nearest one, on leaving the field.
  await pins.fill("3");
  await expect(result.locator("[data-pair-link]")).toHaveText(/;n=14;k=.$/);
  await pins.blur();
  await expect(pins).toHaveValue("7");
  await expect(page.locator('[data-pins="fewer"]')).toBeDisabled();
  await pins.fill("13");
  await expect(result.locator("[data-pair-link]")).toHaveText(pair!);
  await page.screenshot({ path: path.join(SHOTS, "calibrate-result.png") });
  // Print a card: the chain card's own code, never the pairing, alone on the paper; the guide prints as itself again after.
  await expect(page.locator("#print-card svg.qr")).toHaveCount(1);
  await expect(page.locator("#print-card")).toContainText("pitch 12.94 mm");
  await page.evaluate(() => { window.print = () => document.body.setAttribute("data-printed", document.body.className); });
  await page.locator('[data-act="print"]').click();
  await expect(page.locator("body")).toHaveAttribute("data-printed", "card-only");
  await page.emulateMedia({ media: "print" });
  await expect(page.locator("#print-card")).toBeVisible();
  await expect(page.locator("main")).toBeHidden();
  await page.screenshot({ path: path.join(SHOTS, "calibrate-card.png") });
  await page.evaluate(() => dispatchEvent(new Event("afterprint")));
  await expect(page.locator("#print-card")).toBeHidden();
  await expect(page.locator("main")).toBeVisible();
  await page.emulateMedia({ media: "screen" });
  // Back to the steps, then Skip clears each step's field: the outside span alone still makes a chain.
  await result.locator('[data-act="back"]').click();
  await expect(wiz).toHaveAttribute("data-step", "3");
  await wiz.locator('[data-act="back"]').click();
  await wiz.locator('[data-act="skip"]').click();
  await expect(wiz).toHaveAttribute("data-step", "3");
  await wiz.locator('[data-act="skip"]').click();
  await expect(result.locator("[data-result-pitch]")).toHaveText("12.93 mm");
});

test.describe("on a phone", () => {
  const { defaultBrowserType: _, ...pixel } = devices["Pixel 7"];
  test.use(pixel);
  test("/print/ leads to the phone's own wizard, which makes the chain the phone's own: Calibrated", async ({ page }) => {
    await page.goto("./print/");
    await expect(page.locator("#wizard")).toBeHidden();
    await page.getByRole("link", { name: "Calibrate the chain on this phone" }).tap();
    await expect(page).toHaveURL(/\/phone\/calibrate\/$/);
    const wiz = page.locator("section.wizard"), next = wiz.locator('[data-act="next"]'), field = wiz.locator("[data-field]");
    await expect(field).toHaveAttribute("inputmode", "decimal");
    await field.fill("125.25");
    await next.tap();
    await wiz.locator('[data-act="skip"]').tap();
    await wiz.locator('[data-act="skip"]').tap();
    const result = page.locator("section.wizard[data-result]");
    await expect(result.locator("[data-result-pitch]")).toHaveText("12.94 mm");
    await expect(result.locator("h2")).toHaveText("Saved on this phone");
    await page.screenshot({ path: path.join(SHOTS, "calibrate-phone.png"), fullPage: true });
    // Done, the way back, is as wide as the screen allows.
    const done = result.getByRole("link", { name: "Done" });
    expect((await done.boundingBox())!.width).toBeGreaterThan(300);
    await done.tap();
    await expect(page).toHaveURL(/\/phone\/$/);
    const chain = page.locator('#setup [data-row="chain"]');
    await expect(chain).toHaveClass("done");
    await expect(chain.locator(".tx")).toHaveText("Calibrated · pitch 12.94 mm");
  });

  test("a longer chain: the count picked on /print/ is the wizard's, can be changed in it, and is saved with the chain", async ({ page }) => {
    const wiz = page.locator("section.wizard"), pins = page.locator("#w-pins");
    const calibrateChain = async () => {
      await wiz.locator("[data-field]").fill("125.25");
      await wiz.locator('[data-act="next"]').tap();
      await wiz.locator('[data-act="skip"]').tap();
      await wiz.locator('[data-act="skip"]').tap();
      await expect(page.locator("[data-result] h2")).toHaveText("Saved on this phone");
    };
    const saved = () => page.evaluate(() => {
      const s = JSON.parse(localStorage.getItem("splinelink-phone:phone-settings")!);
      return [s.pins, s.chains.map((c: { n_pins?: number }) => c.n_pins)];
    });
    await page.goto("./print/");
    await page.locator("#pins").fill("15");
    await page.getByRole("link", { name: "Calibrate the chain on this phone" }).tap();
    await expect(page).toHaveURL(/\/phone\/calibrate\/#pins=15$/);
    await expect(pins).toHaveValue("15");
    await page.locator('[data-pins="more"]').tap();
    await calibrateChain();
    await expect(pins).toHaveValue("16");
    expect(await saved()).toEqual([16, [16]]);
    // Changed on the result: the one chain, with that count.
    await page.locator('[data-pins="more"]').tap();
    await expect(pins).toHaveValue("17");
    expect(await saved()).toEqual([17, [17]]);
    await page.screenshot({ path: path.join(SHOTS, "calibrate-phone-pins.png") });
    await page.getByRole("link", { name: "Done" }).tap();
    await expect(page.locator("#s-pins input")).toHaveValue("17");
    // From the phone page the wizard starts at the phone's own count; fewer pins than ten, and fewer rims between the jaws.
    await page.goto("./phone/calibrate/");
    await expect(pins).toHaveValue("17");
    await pins.fill("8");
    await expect(wiz.locator("[data-count]")).toHaveText("8");
    await expect(wiz.locator('[data-rims="more"]')).toBeDisabled();
  });

  test("the count left as it is on /print/: calibrating on the phone keeps the pins set there", async ({ page }) => {
    await page.goto("./phone/");
    await page.getByRole("button", { name: "Continue to setup" }).tap();
    const pins = page.locator("#s-pins input");
    await pins.fill("20");
    await pins.blur();
    await page.goto("./print/");
    await page.getByRole("link", { name: "Calibrate the chain on this phone" }).tap();
    await expect(page.locator("#w-pins")).toHaveValue("20");
    const wiz = page.locator("section.wizard");
    await wiz.locator("[data-field]").fill("125.25");
    await wiz.locator('[data-act="next"]').tap();
    await wiz.locator('[data-act="skip"]').tap();
    await wiz.locator('[data-act="skip"]').tap();
    await page.getByRole("link", { name: "Done" }).tap();
    await expect(page.locator('#setup [data-row="chain"] .tx')).toHaveText("Calibrated · pitch 12.94 mm");
    await expect(pins).toHaveValue("20");
  });

  test("splinelink.com opens the phone page, with the rest of its address; the Fusion palette doesn't", async ({ page }) => {
    await page.goto("./");
    await expect(page).toHaveURL(/\/phone\/$/);
    await expect(page.locator("#intro")).toBeVisible();
    await page.goto("./?relay=ws%3A%2F%2F127.0.0.1%3A9#x");
    await expect(page).toHaveURL(/\/phone\/\?relay=ws%3A%2F%2F127\.0\.0\.1%3A9#x$/);
    await page.goto("./start/");                                          // an old link: the tool, so the phone page
    await expect(page).toHaveURL(/\/phone\/$/);
    await page.goto("./?fusion");
    await expect(page.locator("body")).toHaveClass(/fusion/);
    expect(new URL(page.url()).search).toBe("?fusion");
  });
});

test("a tablet keeps the computer's page at /", async ({ browser, baseURL }) => {
  const { defaultBrowserType: _, ...ipad } = devices["iPad (gen 7)"];
  const ctx = await browser.newContext({ ...ipad, baseURL: baseURL! });
  const page = await ctx.newPage();
  await page.goto("./");
  await expect(page.locator("#pick-label")).toBeVisible();
  expect(new URL(page.url()).pathname).not.toContain("phone");
  await ctx.close();
});

test("/buy/: with no checkout in the build, the button is off, and the stock is neither asked for nor shown", async ({ page }) => {
  // With a checkout: src/buy/buy.test.ts.
  let asked = 0;
  await page.route("**/api/stock*", (r) => { asked++; return r.fulfill({ json: 12 }); });
  await page.goto("./buy/");
  const button = page.locator("#buy-button");
  await expect(button).toHaveText("Buy a chain");
  await expect(button).toHaveAttribute("aria-disabled", "true");
  expect(await button.getAttribute("href")).toBeNull();
  await expect(page.locator(".run")).toHaveText(/^\s*Buy a chain\s*The checkout page shows the price and the ship date\.\s*$/);
  await expect(page.locator("#card-code svg.qr")).toBeVisible();
  await expect(page.locator("#stock")).toHaveText("");
  expect(asked).toBe(0);
  await page.screenshot({ path: path.join(SHOTS, "buy.png"), fullPage: true });
});

test("the small pages: their header and footer lead to each other, and nothing loads from elsewhere", async ({ page, baseURL }) => {
  // The privacy page says every page loads only from this site.
  const origin = new URL(baseURL!).origin, elsewhere: string[] = [];
  page.on("request", (r) => { if (new URL(r.url()).origin !== origin) elsewhere.push(r.url()); });
  const PAGES = [["print", "Print your own chain"], ["buy", "Buy a calibrated chain"], ["privacy", "Privacy"], ["support", "Support"]] as const;
  for (const [from, title] of PAGES) {
    await page.goto(`./${from}/`, { waitUntil: "networkidle" });
    await expect(page.locator("h1")).toHaveText(title);
    await expect(page.locator("#build")).toContainText("splinelink");
    await expect(page.locator(".top .strip svg")).toBeVisible();
    await expect(page.locator('footer a[aria-current="page"]')).toHaveAttribute("href", "./");
    for (const [to] of PAGES.filter((p) => p[0] !== from)) await expect(page.locator(`footer a[href="../${to}/"]`)).toHaveCount(1);
  }
  // The page the footers' Support leads to, now the last one open: where to write.
  for (const to of ["support", "contact"]) await expect(page.locator(`.lede a[href="mailto:${to}@splinelink.com"]`)).toHaveCount(1);
  await page.locator('footer a[href="../buy/"]').click();
  await expect(page).toHaveURL(/\/buy\/$/);
  await page.getByRole("link", { name: "Your curves" }).click();
  await expect(page.locator("#pick-label")).toBeVisible();
  expect(elsewhere).toEqual([]);
  // The footer's links are full size for a finger.
  await page.setViewportSize({ width: 390, height: 780 });
  await page.goto("./print/");
  for (const a of await page.locator("footer a, .top nav a").all()) expect((await a.boundingBox())!.height).toBeGreaterThanOrEqual(44);
});

test("the old addresses lead on: /start/ to the tool, /calibrate/ to the wizard on /print/", async ({ page }) => {
  await page.goto("./start/");
  await expect(page.locator("#pick-label")).toBeVisible();
  expect(new URL(page.url()).pathname).not.toContain("start");
  await page.goto("./calibrate/");
  await expect(page).toHaveURL(/\/print\/#calibrate$/);
  await expect(page.locator("section.wizard")).toBeInViewport();
});

test("the 404 page: a link missing, and two ways on", async ({ page }) => {
  await page.goto("./404.html");
  await expect(page.locator("h1")).toHaveText("Missing link");
  await expect(page.locator(".missing")).toBeVisible();
  await expect(page.locator("main a")).toHaveText(["Open splinelink", "Print a chain"]);
  await page.screenshot({ path: path.join(SHOTS, "404.png") });
});

test("the desktop page's links to the other pages: in its columns and its last line, never in ?fusion", async ({ page }) => {
  await page.goto("./?fusion");
  await expect(page.locator("body")).toHaveClass(/fusion/);
  await expect(page.locator("#foot-links")).toBeHidden();
  await expect(page.locator("#strip")).toBeHidden();
  await expect(page.locator("#columns")).toBeHidden();
  const chain = page.locator('[data-col="chain"]');
  for (const [name, at] of [["Buy a chain", "buy"], ["Print your own", "print"], ["calibrate it", "print/#calibrate"]] as const) {
    await page.goto("./");
    await chain.getByRole("link", { name }).click();
    await expect(page).toHaveURL(new RegExp(`/${at.includes("#") ? at : `${at}/`}$`));
  }
  await page.goto("./");
  await expect(page.locator("#foot-links a")).toHaveText(["Support", "Source", "Privacy"]);
  await page.locator("#foot-links").getByRole("link", { name: "Privacy" }).click();
  await expect(page).toHaveURL(/\/privacy\/$/);
});

test("every page links the logo's icons (brand/, npm run icons), and each is served", async ({ request, baseURL }) => {
  const TYPES: Record<string, RegExp> = { ico: /image\/(x-icon|vnd\.microsoft\.icon)/, svg: /image\/svg\+xml/, png: /image\/png/ };
  for (const at of ["", "phone/", "print/", "calibrate/", "phone/calibrate/", "buy/", "start/", "privacy/", "support/"]) {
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
