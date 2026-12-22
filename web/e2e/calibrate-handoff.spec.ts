// One QR pairs and sends the chain (D37, phase 5): the calibration wizard on a computer (/print/), its code
// opened on a phone that holds another chain, through the dev relay. The phone pairs and makes the wizard's chain
// its active one (Calibrated); the computer's tool page then hears it and its own code goes back to chain=.
//
//   npm run e2e -- calibrate-handoff      (after npm run assets; needs web/relay's npm install)
//
// Screenshots: test-results/handoff/.

import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test } from "@playwright/test";
import { linkUrl, PHONE_PAGE } from "../src/pipeline/chainlink";
import { startDemo, type Demo } from "../relay/demo/serve";

const SHOTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../test-results/handoff");
const { defaultBrowserType: _, ...PHONE } = devices["Pixel 7"];
const PRESETS = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };

let demo: Demo;
test.beforeAll(async () => { demo = await startDemo(); });
test.afterAll(async () => { await demo?.close(); });

test("the wizard's code pairs a phone that has another chain and makes the measured chain its own", async ({ browser }) => {
  const relay = `?relay=${encodeURIComponent(demo.relay.url)}`;
  const desk = await browser.newContext({ viewport: { width: 1200, height: 900 } });

  // The computer: a 20-pin chain picked, then the wizard, outside and inside spans, the widths skipped.
  const wizard = await desk.newPage();
  await wizard.goto(`calibrate/${relay}`);           // the old address, as old links have it: on to /print/, the relay kept
  await expect(wizard).toHaveURL(/\/print\/\?relay=[^#]+#calibrate$/);
  await wizard.locator("#pins").fill("20");
  const wiz = wizard.locator("section.wizard"), field = wiz.locator("[data-field]"), next = wiz.locator('[data-act="next"]');
  await field.fill("125.16");
  await next.click();
  await field.fill("107.74");
  await next.click();
  await wiz.locator('[data-act="skip"]').click();
  const code = (await wizard.locator("[data-pair-link]").textContent())!;
  expect(code).toMatch(/#pair=[A-Za-z0-9_-]{22}&use=1;base=snap;p=12\.94;n=20;/);
  const use = await wizard.evaluate(() => localStorage.getItem("splinelink-desktop:use-chain"));
  expect(code.endsWith(`&use=${use}`)).toBe(true);
  // The tool page, open beside it, carries the same chain in its own code.
  const tool = await desk.newPage();
  await tool.goto(`./${relay}`);
  await expect(tool.locator("[data-pair-link]").first()).toHaveText(code);

  // The phone: a chain of its own from a card, then the wizard's code opened (the camera app's way).
  const phoneCtx = await browser.newContext({ ...PHONE });
  const phone = await phoneCtx.newPage();
  const card = linkUrl({ base: "snap", pitch_mm: 13.2 }, PRESETS, PHONE_PAGE);
  await phone.goto(`phone/${relay}#${card.split("#")[1]}`);
  const chain = phone.locator('#setup [data-row="chain"]'), computer = phone.locator('#setup [data-row="computer"]');
  await expect(chain.locator(".tx")).toHaveText("Set from its card · pitch 13.2 mm");
  await phone.goto("about:blank");
  phone.once("dialog", (d) => void d.accept());       // the pairing question: a code in the address is asked about
  await phone.goto(`phone/${relay}#${code.split("#")[1]}`);
  await expect(phone).toHaveURL(/\/phone\/\?relay=[^#]*$/);   // the secret and the chain taken off the address
  await expect(chain).toHaveClass("done");
  await expect(chain.locator(".tx")).toHaveText("Calibrated · pitch 12.94 mm");
  await expect(phone.locator("#s-pins input")).toHaveValue("20");
  await expect(computer).toHaveClass("done", { timeout: 15_000 });
  await phone.screenshot({ path: path.join(SHOTS, "phone.png") });

  // The computer hears the phone's chain: the wizard's is delivered, so the code carries the phone's (chain=).
  await expect.poll(() => tool.evaluate(() => localStorage.getItem("splinelink-desktop:use-chain")), { timeout: 20_000 }).toBeNull();
  await expect(tool.locator("[data-pair-link]").first()).toHaveText(code.replace("&use=", "&chain="));
  await desk.close();
  await phoneCtx.close();
});
