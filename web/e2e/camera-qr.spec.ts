// Pairing from the live camera: the phone page's camera view, pointed at the
// desktop page's pairing code, pairs without leaving the camera.
//
// Chromium's fake camera streams one frame drawn here: the code as the desktop
// page draws it (desktop/qr.ts: level M, 4 modules of quiet zone), a quarter of
// the frame wide and turned 8°, on a dark screen, at the full sensor size an
// iPhone streams (3024×4032). Read at qr-scan.ts's 2048 px that is about 8 px a
// module. Then a code a seventh of the frame wide, as the owner's iPhone saw a
// 220 px code on a laptop screen from 25-30 cm (2026-11-30): about 5 px a module
// at 2048 px, 2.4 at the 1024 px read before, which did not read it. Once as a
// pairing code, once as a chain card. The frames are drawn in the QR worker from
// a VideoFrame (camera/qr-scan.ts); with ?grab=main on the page, as before. Last
// the phone page's debug link (the desktop page's ?debug test card shows it), the
// Home Screen app's way into debug mode, and ?debug=0's way out. Each read is
// outlined in the view where the code is, and what it did said in the view's note
// (phone/code-note.ts): a code that is none of the site's too, and one read again.
//
//   npm run e2e         (after npm run assets)

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices, expect, test, type Browser, type Page } from "@playwright/test";
import qrcode from "qrcode-generator";
import type { CameraStats } from "../src/phone/camera-view";
import { skipIntro } from "./skip-intro";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const OUT = path.resolve(ROOT, "web/test-results/camera-qr");
const BASE = "http://127.0.0.1:4173/";
const SECRET = "UkypDe-UM7GtIrxg48MQHw";

/** A one-frame YUV4MPEG2 file (4:2:0, gray) of the pairing code `text`. */
function codeVideo(file: string, text: string, fraction = 0.25, w = 3024, h = 4032): void {
  const qr = qrcode(0, "M");
  qr.addData(text, "Byte");
  qr.make();
  const n = qr.getModuleCount(), size = n + 8;
  const side = fraction * w, cell = side / size;
  const cx = w / 2, cy = h * 0.45, a = (8 * Math.PI) / 180, cos = Math.cos(a), sin = Math.sin(a);
  /** Brightness at a point: the screen, the white card, a dark module. */
  const at = (x: number, y: number) => {
    const u = ((x - cx) * cos + (y - cy) * sin) / cell + size / 2;
    const v = (-(x - cx) * sin + (y - cy) * cos) / cell + size / 2;
    if (u < 0 || v < 0 || u >= size || v >= size) return 45;
    const c = Math.floor(u) - 4, r = Math.floor(v) - 4;
    return c >= 0 && r >= 0 && c < n && r < n && qr.isDark(r, c) ? 35 : 220;
  };
  const y = Buffer.alloc(w * h);
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      // 2×2 samples a pixel, so module edges are soft as a camera sees them.
      y[j * w + i] = (at(i + 0.25, j + 0.25) + at(i + 0.75, j + 0.25) + at(i + 0.25, j + 0.75) + at(i + 0.75, j + 0.75)) / 4;
    }
  }
  const chroma = Buffer.alloc((w / 2) * (h / 2) * 2, 128);
  fs.writeFileSync(file, Buffer.concat([Buffer.from(`YUV4MPEG2 W${w} H${h} F30:1 Ip A1:1 C420jpeg\nFRAME\n`), y, chroma]));
}

let browser: Browser | undefined;
test.afterEach(async () => { await browser?.close(); browser = undefined; });

/** The phone page with the fake camera streaming `text` as a code `fraction` of the frame wide. */
async function phoneSeeing(name: string, text: string, fraction: number, address = "phone/") {
  fs.mkdirSync(OUT, { recursive: true });
  const video = path.join(OUT, `${name}.y4m`);
  codeVideo(video, text, fraction);
  browser = await chromium.launch({
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-video-capture=${video}`],
  });
  const context = await skipIntro(await browser.newContext({ ...devices["Pixel 7"], baseURL: BASE, permissions: ["camera"] }));
  const page = await context.newPage();
  page.on("pageerror", (e) => console.log("[page error]", e.message));
  await page.goto(address);
  return page;
}

/** The note in the camera view saying what the code read did (phone/code-note.ts). */
const note = (page: Page) => page.locator("#cam-note");

/** The outline's centre and size, in the video's pixels (its SVG's viewBox). */
async function markAt(page: Page): Promise<{ x: number; y: number; side: number; box: string }> {
  return page.evaluate(() => {
    const pts = (document.getElementById("cam-mark-shape")!.getAttribute("points") ?? "").trim().split(/\s+/).map((p) => p.split(",").map(Number));
    const xs = pts.map((p) => p[0]!), ys = pts.map((p) => p[1]!);
    return { x: xs.reduce((a, b) => a + b, 0) / xs.length, y: ys.reduce((a, b) => a + b, 0) / ys.length,
      side: Math.hypot(xs[1]! - xs[0]!, ys[1]! - ys[0]!), box: document.getElementById("cam-mark")!.getAttribute("viewBox") ?? "" };
  });
}

/** The camera view's QR line (CameraStats.qr). */
const qrStats = (page: Page) => page.evaluate(() => (window as unknown as { phone: { camera: CameraStats } }).phone.camera.qr);

test("the live camera pairs with the computer whose code it sees, and stays open", async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const video = path.join(OUT, "camera.y4m");
  codeVideo(video, `${BASE}phone/#pair=${SECRET}`);
  browser = await chromium.launch({
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-video-capture=${video}`],
  });
  const context = await skipIntro(await browser.newContext({ ...devices["Pixel 7"], baseURL: BASE, permissions: ["camera"] }));
  const page = await context.newPage();
  page.on("pageerror", (e) => console.log("[page error]", e.message));
  await page.goto("phone/");
  await expect(page.locator("#pair-text")).toContainText("Not paired");
  await page.locator("#take-camera").click();
  // Said in the view: what reading it did, with Undo.
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.", { timeout: 20_000 });
  await expect(page.locator("#cam-note-title")).toHaveText("QR code read");
  await expect(note(page).locator("button", { hasText: "Undo" })).toBeVisible();
  await expect(page.locator("#toast")).not.toHaveClass(/\bon\b/);       // not a toast
  expect(await page.evaluate(() => localStorage.getItem("splinelink-phone:pairing"))).toBe(SECRET);
  await expect(page.locator("#cam")).toBeVisible();                 // still measuring: the camera stays open
  // Outlined where it is: the code (without its quiet zone, 37 of 45 modules) a quarter of the 3024 px frame wide,
  // centred at (1512, 1814), in the video's pixels.
  await expect(page.locator("#cam-mark")).toHaveClass(/\bon\b/);
  const mark = await markAt(page);
  expect(mark.box).toBe("0 0 3024 4032");
  expect(Math.abs(mark.x - 1512)).toBeLessThan(40);
  expect(Math.abs(mark.y - 0.45 * 4032)).toBeLessThan(40);
  expect(Math.abs(mark.side - (0.25 * 3024 * 37) / 45)).toBeLessThan(40);
  expect(page.url()).toBe(`${BASE}phone/`);                          // and the address is left alone
  // The frames drawn in the worker from a VideoFrame, the page's share a fraction of a ms (camera/qr-scan.ts):
  // "2 × page 0.1 ms, worker 54+412 ms gpu, read full" once a frame drawn there is decoded.
  await expect.poll(() => qrStats(page), { timeout: 10_000 }).toMatch(/× page \d+\.\d ms, worker \d+\+\d+ ms (gpu|cpu)/);
  const st = await page.evaluate(() => (window as unknown as { phone: { camera: CameraStats } }).phone.camera);
  console.log("[camera-qr]", `qr: ${st.qr}; page ${st.pageMs.length ? Math.max(...st.pageMs).toFixed(1) : "–"} ms a frame at most`);
  await expect(page.locator("html")).not.toHaveClass(/cam-starting/);
  await page.locator("#cam").click({ position: { x: 4, y: 4 } });      // a tap round the card closes it
  await expect(page.locator("#pair-text")).toContainText("Paired");
});

test("with the grab on the page (?grab=main, as where a browser cannot draw a VideoFrame in a worker): the page reads the code itself, and pairs", async () => {
  const page = await phoneSeeing("grab-main", `${BASE}phone/#pair=${SECRET}`, 1 / 4, "phone/?grab=main");
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.", { timeout: 20_000 });
  const mark = await markAt(page);
  expect(Math.abs(mark.x - 1512)).toBeLessThan(40);
  await expect.poll(() => qrStats(page), { timeout: 10_000 }).toMatch(/× page \d+(\.\d)? ms, worker \d+ ms(,|$)/);
  console.log("[camera-qr] grab=main:", `qr: ${await qrStats(page)}`);
});

test("a small code, a seventh of the frame wide: pairs", async () => {
  const page = await phoneSeeing("small-pair", `${BASE}phone/#pair=${SECRET}`, 1 / 7);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.", { timeout: 20_000 });
  const st = await page.evaluate(() => (window as unknown as { phone: { camera: CameraStats } }).phone.camera);
  console.log("[camera-qr] small:", `qr: ${st.qr}`);
});

test("a pairing code with the computer's calibration (use=): pairs, and its chain is the one in use", async () => {
  const page = await phoneSeeing("pair-use", `${BASE}phone/#pair=${SECRET}&use=1;base=snap;p=12.94;h=4.44;k=l`, 1 / 4);
  await page.locator("#take-camera").click();
  // Both said, each its own line (a toast showed only the last).
  await expect(note(page)).toContainText("Pitch 12.94 mm. The chain came from your computer.", { timeout: 20_000 });
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.");
  expect(await page.evaluate(() => localStorage.getItem("splinelink-phone:pairing"))).toBe(SECRET);
  expect(JSON.parse(await page.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings")) ?? "{}").chains)
    .toMatchObject([{ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44, via: "calibrated" }]);
  await expect(page.locator("#cam")).toBeVisible();                 // the camera stays open
});

test("a small chain card, a seventh of the frame wide: sets up the chain", async () => {
  const card = "https://splinelink.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";
  const page = await phoneSeeing("small-card", card, 1 / 7);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Pitch 12.94 mm", { timeout: 20_000 });
});

test("a chain card printed before the rename (splinewire.com, D35): sets up the chain the same", async () => {
  const card = "https://splinewire.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";
  const page = await phoneSeeing("old-card", card, 1 / 4);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Pitch 12.94 mm", { timeout: 20_000 });
});

test("the phone page's debug link turns debug mode on in place, with Undo, in a page opened without ?debug", async () => {
  const page = await phoneSeeing("debug-on", `${BASE}phone/?debug`, 1 / 4);
  await expect(page.locator("#debug-box")).toBeHidden();
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Debug mode is on (Settings, Debug).", { timeout: 20_000 });
  await expect(page.locator("#debug-box")).toBeVisible();              // Settings, Debug, as with ?debug
  await expect(page.locator("#cam-info")).toBeVisible();               // the camera's diagnostics, at once
  await expect(page.locator("#cam")).toBeVisible();                    // the camera stays open
  expect(page.url()).toBe(`${BASE}phone/`);                            // and the page is not navigated
  expect(JSON.parse((await page.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings")))!).debug).toBe(true);
  await note(page).locator("button", { hasText: "Undo" }).click();
  await expect(note(page)).toContainText("Undone. Debug mode is off, as before.");
  await expect(page.locator("#debug-box")).toBeHidden();
  await expect(page.locator("#cam-info")).toBeHidden();
  expect(JSON.parse((await page.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings")))!).debug).toBe(false);
});

test("?debug=0 in a code turns debug mode off, and the address's ?debug with it", async () => {
  const page = await phoneSeeing("debug-off", `${BASE}phone/?debug=0`, 1 / 4, "phone/?debug");
  await expect(page.locator("#debug-box")).toBeVisible();
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Debug mode is off.", { timeout: 20_000 });
  await expect(page.locator("#debug-box")).toBeHidden();
  expect(page.url()).toBe(`${BASE}phone/`);                            // so a reload does not turn it on again
});

test("a code that is none of the site's: outlined, and the note says nothing was done and what it reads", async () => {
  const page = await phoneSeeing("other", "WIFI:S:workshop;T:WPA;P:not-a-pairing;;", 1 / 4);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("That isn't a splinelink code, so nothing was done. The code reads “WIFI:S:workshop;T:WPA;P:not-a-pairing;;”.",
    { timeout: 20_000 });
  expect(Math.abs((await markAt(page)).x - 1512)).toBeLessThan(40);
  await expect(page.locator("#pair-text")).toContainText("Not paired");
});

test("the same code read again (the view opened again): says it is already paired", async () => {
  const page = await phoneSeeing("again", `${BASE}phone/#pair=${SECRET}`, 1 / 4);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.", { timeout: 20_000 });
  // Held in view, read again and again: the note stays as it was, nothing done again.
  await expect.poll(() => qrStats(page), { timeout: 10_000 }).toMatch(/^[3-9]\d* × |^\d{2,} × /);
  await expect(note(page)).toContainText("Paired. Curves measured on this phone are sent to the computer.");
  await expect(note(page).locator("li")).toHaveCount(1);
  await page.locator("#cam").click({ position: { x: 4, y: 4 } });      // closed
  await expect(page.locator("html")).not.toHaveClass(/cam-on/);
  await page.locator("#take-camera").click();
  await expect(note(page)).toContainText("This phone is already paired with this computer.", { timeout: 20_000 });
  await expect(page.locator("#cam-mark")).toHaveClass(/\bon\b/);
});

