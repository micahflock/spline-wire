// S4 in a real browser, on the relay's demo pages (relay/demo/, bundled and served by
// relay/demo/serve.ts with a dev relay beside them): two pages paired by the link the desktop
// shows, a curve passed, the pairing remembered over a reload, and delivery after the relay
// drops every socket. The phone and the desktop each get their own browser context, so they
// share no storage, as two devices would not.

import { expect as baseExpect, test, type Page } from "@playwright/test";
import { startDemo } from "../relay/demo/serve";

const expect = baseExpect.configure({ timeout: 15_000 });

test("two demo pages paired by the link: curves passed, a reload, the relay dropped and back", async ({ browser }) => {
  const demo = await startDemo();
  const desktopCtx = await browser.newContext(), phoneCtx = await browser.newContext();
  try {
    const desktop = await desktopCtx.newPage();
    const phone = await phoneCtx.newPage();
    for (const p of [desktop, phone]) p.on("pageerror", (e) => console.log("page error: " + e.message));
    const status = (p: Page) => p.locator("#status");
    const curves = desktop.locator("#curves");
    let pairing = "";

    await test.step("the desktop shows the pairing link", async () => {
      await desktop.goto(demo.desktop);
      await expect(desktop.locator("#pair")).toHaveText(/#pair=[A-Za-z0-9_-]{22}$/);
      pairing = (await desktop.locator("#pair").getAttribute("href"))!;
    });

    await test.step("the phone opens the link, removes the secret from its address, both pages are in the room", async () => {
      await phone.goto(pairing);
      await expect(phone.locator("#pairing")).toHaveText(/^Paired/);
      expect(phone.url(), "the phone page left the secret in its address").not.toContain("#");
      await expect(status(phone)).toHaveText(/open, 1 peer/);
      await expect(status(desktop)).toHaveText(/open, 1 peer/);
    });

    await test.step("a curve goes from the phone to the desktop and is acknowledged", async () => {
      await phone.click("#send");
      await expect(curves).toHaveText(/demo-1\.jpg/);
      await expect(phone.locator("#delivered")).toHaveText(/^1$/);
    });

    await test.step("the desktop reloads: same pairing (localStorage), the received curve still listed, back in the room", async () => {
      const before = await desktop.locator("#pair").getAttribute("href");
      await desktop.reload();
      await expect(status(desktop)).toHaveText(/open, 1 peer/);
      expect(await desktop.locator("#pair").getAttribute("href"), "the desktop made a new pairing on reload").toBe(before);
      await expect(curves).toHaveText(/demo-1\.jpg/);
    });

    await test.step("a second curve arrives after the reload", async () => {
      await phone.click("#send");
      await expect(curves).toHaveText(/demo-2\.jpg/);
    });

    await test.step("the relay drops every socket: the phone queues a curve, both reconnect, it arrives once", async () => {
      await demo.stopRelay();
      await expect(status(phone)).toHaveText(/^(waiting|connecting)/);
      await phone.click("#send");
      await expect(phone.locator("#outbox")).toHaveText(/demo-3\.jpg: queued/);
      await demo.restartRelay();
      await expect(curves).toHaveText(/demo-3\.jpg/, { timeout: 40_000 });
      await expect(phone.locator("#delivered")).toHaveText(/^3$/);
      expect(await desktop.locator("#curves li").count(), "curves the desktop lists").toBe(3);
    });
  } finally {
    await desktopCtx.close();
    await phoneCtx.close();
    await demo.close();
  }
});
