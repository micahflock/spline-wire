// The desktop page (index.html, the site's root, as built) end to end with a dev relay, paired
// with a test phone (desktop-phone-entry.ts: the real backbone with no page around it, bundled
// here and served on a port of its own) by the link the page shows, and a Python measurement
// (src/test-data/measurement.json) sent through them. Checks that the curve arrives and is shown,
// that Copy points and Ctrl+C put Python's table on the clipboard, that every download is byte for
// byte Python's file (the DXF and SVG the site's own writers' of the points), which curve is shown,
// that a reload keeps the pairing and the list, warnings, Delete and Unpair, and a page with no
// storage and no relay; and that the chain measured with the wizard on /print/ in another tab goes into the pairing code as
// use= until the phone reports it back (D37, phase 5). Screenshots, light and dark at 1280×800, are attached to the test (and kept
// in test-results/).

import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { createServer as netServer, type AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { expect as baseExpect, test, type Page } from "@playwright/test";
import { startDevRelay, type DevRelay } from "../relay/dev-relay";
import { linkValue, type ChainLink } from "../src/pipeline/chainlink";
import { swappedFiles } from "../src/desktop/swap";
import type { Curve } from "../src/relay/messages";

const expect = baseExpect.configure({ timeout: 15_000 });

const fixture = JSON.parse(readFileSync(fileURLToPath(new URL("../src/test-data/measurement.json", import.meta.url)), "utf8")) as {
  document: { name: string; result: Record<string, unknown> };
  outputs: Record<string, string>;
  chain: { pitch_mm: number; half_width_mm: number; n_pins: number };
};
const ctx = { chainName: "O-ring chain", pitch_mm: fixture.chain.pitch_mm, half_width_mm: fixture.chain.half_width_mm, n_pins: fixture.chain.n_pins };
const NAMES: Record<string, string> = {
  dxf: "IMG_0001-curve.dxf", svg: "IMG_0001-curve.svg", csv: "IMG_0001-curve.csv", json: "IMG_0001.json",
  fusion_csv: "IMG_0001-fusion-cm.csv", tsv: "IMG_0001-points.tsv",
};
const PHONE_HTML = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Test phone</title></head>
<body><p>Status: <span id="status">off</span></p><script type="module" src="./phone.js"></script></body></html>`;

let relay: DevRelay;
let phoneServer: Server;
/** The test phone's page, served from the loopback address as the site is (a page fulfilled by
 * page.route counts as public, and Chromium's local network checks then keep it from the relay). */
let phoneSite: string;
test.beforeAll(async () => {
  relay = await startDevRelay({ port: 0 });
  const bundle = await build({
    entryPoints: [fileURLToPath(new URL("desktop-phone-entry.ts", import.meta.url))],
    bundle: true, write: false, format: "esm", target: "es2022", logLevel: "warning",
  });
  const phoneJs = bundle.outputFiles[0]!.text;
  phoneServer = createServer((req, res) => {
    const js = new URL(req.url ?? "/", "http://x").pathname === "/phone.js";
    res.writeHead(200, { "content-type": js ? "text/javascript" : "text/html; charset=utf-8" }).end(js ? phoneJs : PHONE_HTML);
  });
  await new Promise<void>((r) => phoneServer.listen(0, "127.0.0.1", r));
  phoneSite = `http://127.0.0.1:${(phoneServer.address() as AddressInfo).port}`;
});
test.afterAll(async () => {
  await relay?.close();
  phoneServer?.closeAllConnections();
  await new Promise((r) => phoneServer?.close(r));
});

async function freePort(): Promise<number> {
  const s = netServer();
  await new Promise<void>((r) => s.listen(0, "127.0.0.1", r));
  const port = (s.address() as { port: number }).port;
  await new Promise((r) => s.close(r));
  return port;
}

/** A tile's photo, from its tooltip (the tile is only the drawing): `name` or `name · …`. */
const photo = (name: string) => new RegExp(`^${name.replace(/\./g, "\\.")}( · |$)`);
/** The phone's call: a curve from the fixture's measurement under a photo's name. */
const sendCurve = (phone: Page, doc: unknown, name: string) =>
  phone.evaluate(`sendCurve(...${JSON.stringify([doc, fixture.outputs, name, ctx])})`);

test("the desktop page paired with a test phone: a Python measurement received, copied, downloaded, kept, deleted, unpaired", async ({ browser, baseURL }, testInfo) => {
  const site = new URL(baseURL!).origin;
  const errors: string[] = [];
  const shot = async (page: Page, name: string) => {
    const path = testInfo.outputPath(`${name}.png`);
    await page.screenshot({ path });
    await testInfo.attach(name, { path, contentType: "image/png" });
  };
  const desktopCtx = await browser.newContext({
    viewport: { width: 1280, height: 800 },
    permissions: ["clipboard-read", "clipboard-write"],
    acceptDownloads: true,
  });
  const phoneCtx = await browser.newContext();
  const bareCtx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  try {
    const desktop = await desktopCtx.newPage();
    const phone = await phoneCtx.newPage();
    for (const [name, p] of [["desktop", desktop], ["phone", phone]] as const) {
      p.on("pageerror", (e) => errors.push(`${name}: ${e.message}`));
      p.on("console", (m) => {
        if (m.type() === "error") errors.push(`${name} console: ${m.text()}`);
      });
    }
    /** The clipboard once it holds `want`, or what it holds after 5 s (the copy is asynchronous). */
    const clipboard = async (want: string) => {
      let got = "";
      for (let i = 0; i < 50 && got !== want; i++) {
        got = await desktop.evaluate(() => navigator.clipboard.readText());
        if (got !== want) await new Promise((r) => setTimeout(r, 100));
      }
      return got;
    };
    const pairLink = desktop.locator("[data-pair-link]").first();
    const linkText = desktop.locator("#link-text");
    const cell = (key: string) => desktop.locator(`[data-cell="${key}"]`);
    const view = desktop.locator(".view").first();
    const tiles = desktop.locator(".tile[data-id]");
    const current = desktop.locator('.tile[aria-current="true"]').first();
    const delivered = () => phone.evaluate("delivered()");
    let pairing = "";

    await test.step("first visit: the opening words, the Phone column's QR code and link to /phone/ with the relay passed on; status \"connected, no phone\"; the footer", async () => {
      await desktop.goto(`./?relay=${encodeURIComponent(relay.url)}`);
      await expect(desktop.locator("#hello .demo svg").first()).toBeVisible();             // on a first visit only
      await expect(pairLink).toHaveText(/#pair=[A-Za-z0-9_-]{22}$/);
      await expect(linkText).toHaveText("Connected · no phone open");
      pairing = (await pairLink.textContent())!;
      const pairUrl = new URL(pairing);
      expect(`${pairUrl.origin}${pairUrl.pathname}`, "the pairing link is the phone page").toBe(`${site}/phone/`);
      expect(pairUrl.searchParams.get("relay"), "the pairing link carries the relay override").toBe(relay.url);
      await expect(desktop.locator('[data-step="pair"] svg.qr'), "a QR code on a first visit").toBeInViewport({ ratio: 1 });
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Not paired");
      expect(await desktop.textContent("#build"), "the footer").toMatch(/^splinelink \S+ · build \S+$/);
      await shot(desktop, "desktop-welcome-light");
    });

    await test.step("the test phone opens the link: the status line and the strip name it, the coach takes the opening words' place; its chain and its lens fill the strip and end their steps, kept on reload", async () => {
      const pairUrl = new URL(pairing);
      await phone.goto(`${phoneSite}/${pairUrl.search}${pairUrl.hash}`);
      await expect(linkText).toHaveText("Phone connected · Test phone");
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Test phone");       // it hasn't said its lens
      await expect(desktop.locator("#hello .demo")).toHaveCount(0);
      await expect(desktop.locator("#main .coach")).toBeVisible();
      await expect(desktop.locator('[data-step="pair"]')).toHaveCount(0);
      const row = (name: string) => desktop.locator(`[data-row="${name}"] td`);
      await expect(row("Phone")).toHaveText("Test phone");
      await expect(row("Phone's page")).toHaveText("open now");
      // The design's numbers, and no lens known: a step for each.
      await phone.evaluate(`say(${JSON.stringify({ type: "chain", link: null })})`);
      await phone.evaluate(`say(${JSON.stringify({ type: "focal", known: false })})`);
      await expect(cell("chain")).toHaveAttribute("aria-label", "Chain: 13 mm · not calibrated");
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Test phone · lens not set");
      await expect(desktop.locator('[data-step="calibrate"]')).toBeVisible();
      await expect(desktop.locator('[data-step="lens"]')).toBeVisible();
      // The phone's calibrated chain, then its lens.
      await phone.evaluate(`say(${JSON.stringify({ type: "chain", link: "1;base=snap;p=12.987;h=4.39;k=k" })})`);
      await expect(cell("chain")).toHaveAttribute("aria-label", "Chain: 12.987 mm");
      await expect(pairLink).toHaveText(/&chain=1;base=snap;p=12\.987;h=4\.39;k=k$/);   // the pairing code carries the phone's chain
      pairing = (await pairLink.textContent())!;
      await phone.evaluate(`say(${JSON.stringify({ type: "focal", known: true, focal35: 26 })})`);
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Test phone · 26 mm lens");
      await expect(desktop.locator("[data-step]:not([data-step=cad]):not(.coach [data-step])")).toHaveCount(0);
      // Kept: the test phone says neither again on meeting the reloaded page.
      await desktop.reload();
      await expect(linkText).toHaveText("Phone connected · Test phone");
      await expect(cell("chain")).toHaveAttribute("aria-label", "Chain: 12.987 mm");
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Test phone · 26 mm lens");
      await expect(row("Half width")).toHaveText("4.39 mm");
      await expect(row("Set by")).toHaveText("the phone");
      // Photos measured here use it too.
      await expect(desktop.locator('[data-set="chain"]')).toHaveValue(/^cal:/);
      await desktop.locator('[data-fold="chain-more"] summary').click();
      const [select, column] = [(await desktop.locator('[data-set="chain"]').boundingBox())!, (await desktop.locator('[data-col="chain"]').boundingBox())!];
      expect(select.x + select.width, "its long name stays in the column").toBeLessThanOrEqual(column.x + column.width);
      // An older phone page only says that it knows one.
      await phone.evaluate(`say(${JSON.stringify({ type: "focal", known: true })})`);
      await expect(cell("phone")).toHaveAttribute("aria-label", "Phone: Test phone · lens set");
    });

    await test.step("a curve from Python's measurement arrives, is acknowledged, selected and drawn; the code is under \"Pair another phone\"", async () => {
      await sendCurve(phone, fixture.document, "IMG_0001.jpg");
      await expect(view).toHaveAttribute("aria-label", "IMG_0001.jpg");
      await expect(current).toHaveAttribute("title", photo("IMG_0001.jpg"));
      await expect.poll(delivered, { timeout: 15_000 }).toBe(1);
      expect(await desktop.locator(".plot svg .pt").count(), "points drawn").toBe(13);
      await expect(desktop.locator('[data-fold="phone-pair"] summary')).toHaveText("Pair another phone");
      await expect(desktop.locator('[data-fold="phone-pair"] svg.qr'), "the code is folded away once paired").toBeHidden();
    });

    await test.step("Copy points and Ctrl+C put Python's points_tsv on the clipboard, byte for byte", async () => {
      await desktop.click('[data-act="copy"]');
      expect(await clipboard(fixture.outputs.tsv!), "Copy points").toBe(fixture.outputs.tsv);
      await desktop.evaluate(() => navigator.clipboard.writeText(""));
      await current.focus();
      await desktop.keyboard.press("Control+c");
      expect(await clipboard(fixture.outputs.tsv!), "Ctrl+C").toBe(fixture.outputs.tsv);
    });

    await test.step("all 6 downloads have their names; the CSV, JSON, Fusion CSV and TSV are Python's bytes, the DXF and SVG made here from the points (the SVG within 0.0001 mm of Python's)", async () => {
      await expect(desktop.locator("#exp a[data-kind]")).toHaveCount(6);
      await desktop.click(".more-exp summary");            // every download is in More exports
      // The DXF and SVG are made here from the curve's points (curve-view.ts makeDownloads: nothing the phone sent is served as a
      // drawing), so they are the site's own writers' files of the points as received, which carry 4 decimals:
      // compared with what swap.ts's swappedFiles makes of the stored curve, and the SVG with Python's to 0.0001 mm.
      const stored = (await desktop.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:inbox") ?? "[]"))) as
        Pick<Curve, "points_mm" | "pins_mm">[];
      const madeHere: Record<string, string | undefined> = swappedFiles(stored[stored.length - 1]!);
      const numbers = (t: string) => (t.match(/-?\d+\.\d+/g) ?? []).map(Number);
      for (const kind of Object.keys(NAMES)) {
        const [download] = await Promise.all([desktop.waitForEvent("download"), desktop.click(`#exp a[data-kind="${kind}"]`)]);
        expect(download.suggestedFilename(), `${kind}'s file name`).toBe(NAMES[kind]);
        const bytes = await readFile(await download.path());
        const drawing = kind === "dxf" || kind === "svg";
        const want = drawing ? madeHere[kind]! : fixture.outputs[kind]!;
        expect(bytes.equals(Buffer.from(want, "utf8")), `the ${kind} download is ${drawing ? "the site's writer's" : "Python's"} file`).toBe(true);
        if (kind === "svg") {
          const a = numbers(bytes.toString("utf8")), b = numbers(fixture.outputs.svg!);
          expect(a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) <= 1.5e-4),
            "the svg download's numbers within 0.0001 mm of Python's").toBe(true);
        }
      }
    });

    await test.step("a new curve is shown unless the person just picked another; then it flashes at the top of the list, newest first", async () => {
      await sendCurve(phone, fixture.document, "IMG_0002.jpg");
      await expect(view).toHaveAttribute("aria-label", "IMG_0002.jpg");
      await tiles.nth(1).click();                                // the person picks the older one
      await expect(view).toHaveAttribute("aria-label", "IMG_0001.jpg");
      await sendCurve(phone, fixture.document, "IMG_0003.jpg");
      await expect(tiles.first()).toHaveAttribute("title", photo("IMG_0003.jpg"));
      await expect(desktop.locator(".tile.flash").first()).toHaveAttribute("title", photo("IMG_0003.jpg"), { timeout: 2000 });
      expect(await view.getAttribute("aria-label"), "a new curve took the place of the person's pick").toBe("IMG_0001.jpg");
      const names = await tiles.evaluateAll((els) => els.map((e) => (e as HTMLElement).title.split(" · ")[0]));
      expect(names, "the list's order").toEqual(["IMG_0003.jpg", "IMG_0002.jpg", "IMG_0001.jpg"]);
    });

    await test.step("reload: same pairing, the three curves still listed, the phone back in the room", async () => {
      await desktop.reload();
      await expect(linkText).toHaveText("Phone connected · Test phone");
      expect(await pairLink.textContent(), "the desktop made a new pairing on reload").toBe(pairing);
      expect(await tiles.count(), "the list survived the reload").toBe(3);
    });

    await test.step("arrow keys and End move through the tiles, focus following the curve on show", async () => {
      await current.focus();
      await desktop.keyboard.press("ArrowRight");
      await expect(view).toHaveAttribute("aria-label", "IMG_0002.jpg");
      await expect(desktop.locator(":focus")).toHaveAttribute("aria-current", "true");
      await desktop.keyboard.press("End");
      await expect(view).toHaveAttribute("aria-label", "IMG_0001.jpg");
    });

    await test.step("warnings in orange (the tile's dot, the Check tag, notes, rows) and Python's note in grey", async () => {
      // The fixture's measurement had none: give one the warnings Python writes for a
      // photo with two pins hidden and no focal length, and a note.
      const doc = fixture.document;
      const warned = { ...doc, result: { ...doc.result, missing_pins: 2, focal_source: "estimated",
        warnings: ["2 pin(s) not detected; the curve bridges those gaps",
          "no focal length (none in the photo's EXIF, and none set); estimating it from the chain, which is unreliable for nearly straight chains"],
        notes: ["ignored 3 look-alike detection(s) not on the chain"] } };
      await sendCurve(phone, warned, "IMG_0004.jpg");
      await expect(tiles.first()).toHaveAttribute("title", photo("IMG_0004.jpg"));
      await tiles.first().click();                               // the keys above were a pick: it holds
      await expect(view).toHaveAttribute("aria-label", "IMG_0004.jpg");
      expect(await desktop.locator(".note.warn b").allTextContents(), "warnings").toEqual(["2 pins weren't found, so the curve is estimated across the gap", "Focal length estimated"]);
      expect(await desktop.locator(".note.info b").allTextContents(), "notes").toEqual(["3 round marks ignored"]);
      expect(await desktop.locator("#list > li:first-child > .tile[data-id] .dot.chk").count(), "the tile's Check dot").toBe(1);
      // The tile draws the spline as the big drawing has it, not straight from point to point.
      const drawn = (await desktop.locator("#list > li:first-child path.cv").getAttribute("d"))!.match(/[A-Za-z]/g)!.length;
      expect(drawn, "points along the tile's curve").toBeGreaterThan(100);
      expect(await tiles.first().getAttribute("aria-label"), "the tile counts the warnings").toContain("2 warnings");
      expect(await desktop.textContent(".view .tag"), "the curve's tag").toBe("Check");
      expect(await desktop.locator(".spec tr.warn").count(), "the pin count and the estimated focal length marked").toBe(2);

      await desktop.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
      await new Promise((r) => setTimeout(r, 2000));      // past the new curve's flash
      await shot(desktop, "desktop-curve-light");
      await desktop.emulateMedia({ colorScheme: "dark" });
      await shot(desktop, "desktop-curve-dark");
      await desktop.emulateMedia({ colorScheme: "light" });
    });

    await test.step("Delete asks first, then takes the curve off the list and shows the next", async () => {
      await desktop.click('[data-act="delete"]');
      await desktop.click("#confirm-yes");
      await expect(tiles).toHaveCount(3);
      expect(await view.getAttribute("aria-label"), "after a delete the next curve is shown").toBe("IMG_0003.jpg");
    });

    await test.step("Unpair: a new link and QR code, the old phone cut off, the curves kept", async () => {
      const qrBefore = await desktop.innerHTML("#columns svg.qr");
      await desktop.click('[data-fold="phone-unpair"] summary');
      await desktop.click('[data-act="unpair"]');
      await desktop.click("#confirm-yes");
      await expect(pairLink).not.toHaveText(pairing);
      expect(await desktop.innerHTML("#columns svg.qr"), "Unpair made a new QR code").not.toBe(qrBefore);
      await expect(linkText).toHaveText("Connected · no phone open");
      expect(await tiles.count(), "Unpair kept the curves").toBe(3);
      expect(await desktop.evaluate(() => [localStorage.getItem("splinelink-desktop:phone-chain"), localStorage.getItem("splinelink-desktop:phone-focal")]),
        "Unpair forgot the old phone's chain and focal length").toEqual([null, null]);
      await expect(desktop.locator('[data-step="pair"]')).toBeVisible();                 // back to pairing one, the curves above it
      await shot(desktop, "desktop-unpaired-light");
    });

    await test.step("no localStorage: the page works and says the pairing will not be remembered; no relay: it says so, counts down and offers Retry now", async () => {
      // A private window where localStorage throws, and a relay that is not there.
      const bare = await bareCtx.newPage();
      bare.on("pageerror", (e) => errors.push(`no-storage page: ${e.message}`));
      await bare.addInitScript(
        `Object.defineProperty(window, "localStorage", { get() { throw new DOMException("denied", "SecurityError"); } });`);
      await bare.goto(`./?relay=${encodeURIComponent("ws://127.0.0.1:" + (await freePort()))}`);
      await expect(bare.locator("#storage-note")).not.toHaveAttribute("hidden");
      await expect(bare.locator('[data-step="pair"] svg.qr')).toBeAttached();          // a first visit each time: nothing is kept
      await expect(bare.locator("#link-text")).toHaveText("Can't reach the relay");
      await expect(bare.locator("#retry")).not.toHaveAttribute("hidden");
      await expect(bare.locator("#link-wait")).toHaveText(/^Trying again in \d+ s$/);
      await shot(bare, "desktop-no-storage-no-relay-light");
    });

    expect(errors, "page errors").toEqual([]);
  } finally {
    await desktopCtx.close();
    await phoneCtx.close();
    await bareCtx.close();
  }
});

test("the chain calibrated on /print/ in another tab: the pairing code carries it as use= until the phone reports it back; kept by Unpair", async ({ browser }) => {
  const errors: string[] = [];
  const chains = { snap: { pitch_mm: 13, half_width_mm: 4.39 } };
  const value = (l: Omit<ChainLink, "base">) => linkValue({ base: "snap", ...l }, chains);
  /** The wizard's chain below (pitch 12.94 mm, half width 4.44 mm), with the pins it always gives. */
  const measured = value({ pitch_mm: 12.94, half_width_mm: 4.44, n_pins: 13 });
  const other = value({ pitch_mm: 12.9, half_width_mm: 4.4 });
  const desktopCtx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const phoneCtx = await browser.newContext();
  try {
    const desktop = await desktopCtx.newPage();
    const wizardTab = await desktopCtx.newPage();
    const phone = await phoneCtx.newPage();
    for (const [name, p] of [["desktop", desktop], ["wizard", wizardTab], ["phone", phone]] as const) {
      p.on("pageerror", (e) => errors.push(`${name}: ${e.message}`));
      p.on("console", (m) => {
        if (m.type() === "error") errors.push(`${name} console: ${m.text()}`);
      });
    }
    const pairLink = desktop.locator("[data-pair-link]").first();
    const stored = (key: string) => desktop.evaluate((k) => localStorage.getItem(`splinelink-desktop:${k}`), key);
    const say = (link: string | null) => phone.evaluate(`say(${JSON.stringify({ type: "chain", link })})`);
    const esc = (v: string) => v.replace(/[.;]/g, (c) => `\\${c}`);
    const carries = (param: "chain" | "use", v: string) => new RegExp(`#pair=[A-Za-z0-9_-]{22}&${param}=${esc(v)}$`);

    await test.step("paired, the phone's chain reported: the code carries it as chain=", async () => {
      await desktop.goto(`./?relay=${encodeURIComponent(relay.url)}`);
      await expect(pairLink).toHaveText(/#pair=[A-Za-z0-9_-]{22}$/);
      const pairUrl = new URL((await pairLink.textContent())!);
      await phone.goto(`${phoneSite}/${pairUrl.search}${pairUrl.hash}`);
      await expect(desktop.locator("#link-text")).toHaveText("Phone connected · Test phone");
      await say(measured);
      await expect(pairLink).toHaveText(carries("chain", measured));
    });

    await test.step("the wizard in another tab measures that chain: the tool page's code carries it as use=, no chain=", async () => {
      await wizardTab.goto("./print/#calibrate");
      const wiz = wizardTab.locator("section.wizard");
      const next = wiz.locator('[data-act="next"]'), field = wiz.locator("[data-field]");
      await expect(wiz).toHaveAttribute("data-step", "1");
      await field.fill("125.16");
      await next.click();
      await field.fill("107.74");
      await next.click();
      await field.fill("8.84\n8.86\n8.88\n8.89\n8.90\n8.91\n8.93\n8.90");
      await next.click();
      await expect(wizardTab.locator("section.wizard[data-result] [data-pair-link]")).toHaveText(carries("use", measured));
      expect(await stored("use-chain")).toBe(measured);
      await expect(pairLink).toHaveText(carries("use", measured));
      expect(await pairLink.textContent()).not.toContain("chain=");
      // Measure a photo on this computer uses it too, in the page that was open already.
      const kept = JSON.parse((await stored("phone-settings"))!) as { chain: string; pins: number; chains: { pitch_mm: number; via: string }[] };
      expect([kept.chain, kept.pins]).toEqual(["snap", 13]);
      expect(kept.chains[0]).toMatchObject({ pitch_mm: 12.94, half_width_mm: 4.44, via: "calibrated" });
      // A paired phone has to be given it: a step with the code.
      await expect(desktop.locator('[data-cell="chain"]')).toHaveAttribute("aria-label", "Chain: 12.94 mm · not on the phone");
      await expect(desktop.locator('[data-step="send"] svg.qr')).toBeVisible();
    });

    await test.step("the phone says the same chain again (its chain unchanged here): use-chain cleared, the code back to chain=", async () => {
      await say(measured);
      await expect(pairLink).toHaveText(carries("chain", measured));
      await expect.poll(() => stored("use-chain")).toBeNull();
      await expect(desktop.locator('[data-step="send"]')).toHaveCount(0);
    });

    await test.step("another chain from the wizard: a different chain reported, or the old one, does not clear it", async () => {
      await wizardTab.evaluate((v) => localStorage.setItem("splinelink-desktop:use-chain", v), other);
      await expect(pairLink).toHaveText(carries("use", other));
      const different = value({ pitch_mm: 13.05 });
      await say(different);
      await expect.poll(() => stored("phone-chain")).toBe(different);
      await say(measured);
      await expect.poll(() => stored("phone-chain")).toBe(measured);
      await say(null);
      await expect.poll(() => stored("phone-chain")).toBe("");
      await expect(pairLink).toHaveText(carries("use", other));
      expect(await stored("use-chain")).toBe(other);
    });

    await test.step("Unpair keeps the wizard's chain: the new code carries it", async () => {
      const before = (await pairLink.textContent())!;
      await desktop.click('[data-fold="phone-unpair"] summary');
      await desktop.click('[data-act="unpair"]');
      await desktop.click("#confirm-yes");
      await expect(pairLink).not.toHaveText(before);
      await expect(pairLink).toHaveText(carries("use", other));
      expect(await stored("use-chain")).toBe(other);
    });

    await test.step("the phone pairs with the new code and reports that chain with its own colours added: cleared, the code carries the phone's", async () => {
      const pairUrl = new URL((await pairLink.textContent())!);
      await phone.goto("about:blank");                    // the same address but its fragment: loaded afresh
      await phone.goto(`${phoneSite}/${pairUrl.search}${pairUrl.hash}`);
      await expect(desktop.locator("#link-text")).toHaveText("Phone connected · Test phone");
      const withColours = value({ pitch_mm: 12.9, half_width_mm: 4.4, fiducial_shade: "dark", gray_channel: "b" });
      await say(withColours);
      await expect(pairLink).toHaveText(carries("chain", withColours));
      await expect.poll(() => stored("use-chain")).toBeNull();
    });

    expect(errors, "page errors").toEqual([]);
  } finally {
    await desktopCtx.close();
    await phoneCtx.close();
  }
});
