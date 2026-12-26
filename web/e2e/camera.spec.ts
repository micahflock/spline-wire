// The phone page's camera view end to end (docs/web-build.md, D7 and D13), at a phone's
// size in Chromium, with its fake camera streaming a rendered chain
// (e2e/camera_scene.py: 3024×4032 portrait, the full sensor an iPhone streams):
//
//   - the overlay says "point at the chain" for a chain it cannot order, names
//     the problem when pins are missing, and with the right pin count holds
//     steady and takes the still itself; the still is measured and its pins
//     match native Python on the same bytes;
//   - the cost per frame and the page's responsiveness while it runs;
//   - Live camera / Upload a photo: upload releases every track, live opens
//     the stream again, the choice is remembered;
//   - a camera that is not allowed falls back to the system camera's file input.
//
//   npm run e2e         (after npm run assets)
//
// Numbers are printed as "[camera] ..." lines; screenshots of the camera view
// go to test-results/camera/ (or CAMERA_SHOTS).

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices, expect, test, type Browser, type BrowserContext, type Page } from "@playwright/test";
import type { Point } from "../src/core/types";
import type { CameraStats, CameraView } from "../src/phone/camera-view";
import { skipIntro } from "./skip-intro";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const OUT = path.resolve(ROOT, "web/test-results/camera-scene");
const SHOTS = process.env.CAMERA_SHOTS ?? path.resolve(ROOT, "web/test-results/camera");
const PHONE = devices["Pixel 7"];
/** As e2e/phone.spec.ts: the browser's OpenCV against native, pins drawn rounded to 0.01 px. */
const PX_TOLERANCE = 0.06;
const BASE = "http://127.0.0.1:4173/";

interface Scene { size: [number, number]; pins_px: Point[]; focal_35mm: number; chain: Record<string, unknown> }
interface PhoneWindow {
  phone: { engine: unknown; camera: CameraStats; cameraView: CameraView; timings: { status: string; ms: number }[] };
  __streams: MediaStream[];
}

const log = (...a: unknown[]) => console.log("[camera]", ...a);
const med = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1]! : NaN);
const p95 = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[Math.floor(0.95 * (v.length - 1))]! : NaN);

let scene: Scene;
let browser: Browser;
let context: BrowserContext;
let page: Page;

test.describe.configure({ mode: "serial" });
test.use({ actionTimeout: 30_000 });

/** Every stream the page opens, so the test can tell that each track was stopped. */
const recordStreams = () => {
  const w = window as unknown as PhoneWindow;
  w.__streams = [];
  const md = navigator.mediaDevices;
  if (!md?.getUserMedia) return;
  const real = md.getUserMedia.bind(md);
  md.getUserMedia = async (c) => {
    const s = await real(c);
    w.__streams.push(s);
    return s;
  };
};

/** Settings as the phone page keeps them (settings.ts): the scene's focal length saved. */
/** The phone page's saved settings for these tests: the O-ring dot chain, which
 * this file's camera scene draws (the snap-fit chain, the default, has camera-snap.spec.ts). */
function settings(extra: Record<string, unknown> = {}): string {
  // At full resolution: Chromium's fake camera scales its portrait file to the
  // fast stream's landscape 1920×1440 (camera-snap.spec.ts tests the fast stream).
  return JSON.stringify({ chain: "oring", savedFocal35: 24, liveSize: "full", ...extra });
}

test.beforeAll(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });
  execFileSync("uv", ["run", "python", "web/e2e/camera_scene.py", OUT], { cwd: ROOT, stdio: "inherit" });
  scene = JSON.parse(fs.readFileSync(path.join(OUT, "camera.json"), "utf8")) as Scene;
  browser = await chromium.launch({
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
      `--use-file-for-fake-video-capture=${path.join(OUT, "camera.y4m")}`],
  });
  context = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await context.addInitScript(recordStreams);
  await context.addInitScript((s) => localStorage.getItem("splinelink-phone:phone-settings") ?? localStorage.setItem("splinelink-phone:phone-settings", s), settings());
  page = await context.newPage();
  page.on("console", (m) => { if (m.type() === "error") console.log("[page]", m.text()); });
  page.on("pageerror", (e) => console.log("[page error]", e.message));
});

test.afterAll(async () => {
  await context?.close();
  await browser?.close();
});

const stats = () => page.evaluate(() => (window as unknown as PhoneWindow).phone.camera);
const liveTracks = () => page.evaluate(() => (window as unknown as PhoneWindow).__streams
  .flatMap((s) => s.getTracks()).filter((t) => t.readyState === "live").length);

async function setChain(key: string, pins: number): Promise<void> {
  await page.evaluate(([key, pins]) => {
    const select = document.getElementById("s-chain") as HTMLSelectElement;
    select.value = key as string;
    select.dispatchEvent(new Event("change"));
    const input = document.querySelector("#s-pins input") as HTMLInputElement;
    input.value = String(pins);
    input.dispatchEvent(new Event("change"));
  }, [key, pins] as const);
}

async function openCamera(): Promise<void> {
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-live")).toHaveAttribute("data-ready", "true", { timeout: 20_000 });
}

/** A tap on the page round the card: the view has no close key. Once it shows (taps are ignored while it starts). */
async function tapBackdrop(): Promise<void> {
  await expect(page.locator("html")).not.toHaveClass(/cam-starting/, { timeout: 20_000 });
  await page.locator("#cam").click({ position: { x: 4, y: 4 } });
}

async function closeCamera(): Promise<void> {
  await tapBackdrop();
  await expect(page.locator("#cam")).toBeHidden();
  expect(await liveTracks()).toBe(0);
}

test("the overlay coaches: no chain, pins missing", async () => {
  await page.goto("phone/");
  await expect.poll(() => page.evaluate(() => (window as unknown as PhoneWindow).phone.engine !== null), { timeout: 180_000 }).toBe(true);

  // The snap-fit chain's pitch and fiducials: these dots are not that chain.
  await setChain("snap", 11);
  await openCamera();
  await expect(page.locator("#cam-live")).toHaveAttribute("data-phase", "searching", { timeout: 30_000 });
  await expect(page.locator("#cam-count")).toHaveText("0/11");
  await expect(page.locator("#cam-say-title")).toHaveText("Point the camera at the chain");
  await page.screenshot({ path: path.join(SHOTS, "searching.png") });
  const first = await stats();
  log(`opened ${first.camera} at ${first.size}; ImageCapture ${first.imageCapture ? "yes" : "no"}; focal ${first.focal}`);
  expect(first.size).toBe(`${scene.size[0]}×${scene.size[1]}`);
  await closeCamera();

  // Two pins fewer than the chain has: read as a chain of its own, and not shot without its last pins.
  await setChain("oring", 11);
  await openCamera();
  await expect(page.locator("#cam-say-title")).toHaveText("13 pins found, but Pins is set to 11", { timeout: 30_000 });
  await expect(page.locator("#cam-count")).toHaveText("13/11");
  await page.screenshot({ path: path.join(SHOTS, "more-pins.png") });
  await page.waitForTimeout(2000);
  expect(await page.locator("#photos .tile").count()).toBe(0);
  await closeCamera();

  // Two pins more than the chain has: the coach asks for the rest, then names both counts, and never shoots.
  await setChain("oring", 15);
  await openCamera();
  await expect(page.locator("#cam-say-title")).toHaveText("Some rims can't be read", { timeout: 30_000 });
  await expect(page.locator("#cam-count")).toHaveText("13/15");
  await page.screenshot({ path: path.join(SHOTS, "adjusting.png") });
  await expect(page.locator("#cam-say-title")).toHaveText("13 pins found, but Pins is set to 15", { timeout: 15_000 });
  await expect(page.locator("#cam-say-detail")).toContainText("set Pins to 13");

  // The performance budget, measured while it runs: the overlay's cost per
  // frame, the analyses, and how late a 16 ms timer fires (the page's responsiveness).
  const before = await stats();
  const lag = await page.evaluate(async () => {
    const late: number[] = [];
    const end = performance.now() + 5000;
    while (performance.now() < end) {
      const t = performance.now();
      await new Promise((r) => setTimeout(r, 16));
      late.push(performance.now() - t - 16);
    }
    return late;
  });
  const after = await stats();
  const frames = after.frames - before.frames, analysed = after.analysed - before.analysed;
  log(`work canvas: ${after.work}; frames grabbed: ${after.grab}; regions ${JSON.stringify(after.regions)}, last ${after.region};`,
    `the page's own time per frame ${med(after.pageMs).toFixed(1)} ms (p95 ${p95(after.pageMs).toFixed(1)})`);
  log(`per frame over 5 s: grab+gray ${med(after.grabMs).toFixed(1)} ms (p95 ${p95(after.grabMs).toFixed(1)}),`,
    `blobs ${med(after.blobMs).toFixed(1)} ms (p95 ${p95(after.blobMs).toFixed(1)}); ${(frames / 5).toFixed(1)} frames/s worked,`,
    `${after.skipped - before.skipped} skipped; ${(analysed / 5).toFixed(1)} analyses/s, analysis ${med(after.analyseMs).toFixed(0)} ms`,
    `(p95 ${p95(after.analyseMs).toFixed(0)}); 16 ms timer late by median ${med(lag).toFixed(1)} ms, p95 ${p95(lag).toFixed(1)}, max ${Math.max(...lag).toFixed(1)}`);
  // Where the grab's time goes, and whether a CPU-backed canvas would be cheaper here.
  const parts = await page.evaluate(() => {
    const v = document.getElementById("cam-video") as HTMLVideoElement;
    const w = Math.round(v.videoWidth / 6.3), h = Math.round(v.videoHeight / 6.3);
    const time = (cpu: boolean) => {
      const c = new OffscreenCanvas(w, h);
      const g = c.getContext("2d", { willReadFrequently: cpu })!;
      g.imageSmoothingQuality = "high";
      let draw = 0, read = 0;
      for (let i = 0; i < 15; i++) {
        const t0 = performance.now();
        g.drawImage(v, 0, 0, w, h);
        const t1 = performance.now();
        g.getImageData(0, 0, w, h);
        read += performance.now() - t1;
        draw += t1 - t0;
      }
      return [draw / 15, read / 15];
    };
    return { gpu: time(false), cpu: time(true) };
  });
  log(`grab parts at ${await page.evaluate(() => { const v = document.getElementById("cam-video") as HTMLVideoElement; return `${v.videoWidth}×${v.videoHeight}`; })}:`,
    `GPU canvas drawImage ${parts.gpu[0]!.toFixed(1)} ms + getImageData ${parts.gpu[1]!.toFixed(1)} ms;`,
    `CPU canvas (willReadFrequently) ${parts.cpu[0]!.toFixed(1)} + ${parts.cpu[1]!.toFixed(1)} ms`);
  expect(analysed).toBeGreaterThan(5);
  expect(p95(lag)).toBeLessThan(150);           // a tap is still answered at once; CI has no GPU either
  expect(await page.locator("#photos .tile").count()).toBe(0);           // pins missing: no shot
  await closeCamera();
});

test("with the right pin count it holds steady, takes the still, and measures it as native Python does", async () => {
  await setChain("oring", 13);
  await openCamera();
  // Catch the hold while the lock-on rings close (700 ms of good readings).
  await expect(page.locator("#cam-live")).toHaveAttribute("data-phase", "steady", { timeout: 30_000 });
  await page.waitForTimeout(300);
  // Nothing left over from the view opened before (it ended on "pins missing", whose detail this has none of).
  await expect(page.locator("#cam-say-detail")).toHaveText("");
  await page.screenshot({ path: path.join(SHOTS, "steady.png") });
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the still was taken, the camera released
  expect(await liveTracks()).toBe(0);
  const st = await stats();
  log(`still: ${st.still}; takePhoto ${st.takePhotoMs ?? "-"} ms${st.takePhotoError ? `, failed: ${st.takePhotoError}` : ""}`);

  const item = page.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 120_000 });
  await expect(page.locator("#overlay [data-k]")).toHaveCount(13);
  await expect(page.locator("#r-meta")).toContainText("page camera");
  await expect(page.locator("#r-meta")).toContainText("live view scale");
  const meta = await page.locator("#r-meta").textContent();
  log(`photo: ${meta}`);

  // The still's bytes, from the page's photo store, measured natively with the same focal length.
  const id = (await item.getAttribute("data-id"))!;
  const got = await page.evaluate(async (id) => {
    const db = await new Promise<IDBDatabase>((res, rej) => {
      const r = indexedDB.open("splinelink-phone");
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    const get = <T,>(store: string, key: string) => new Promise<T>((res, rej) => {
      const r = db.transaction(store).objectStore(store).get(key);
      r.onsuccess = () => res(r.result as T);
      r.onerror = () => rej(r.error);
    });
    const blob = await get<Blob>("blobs", `${id}:original`);
    const rec = await get<{ name: string; focal?: { focal35: number } | null; doc: { result: { focal_source: string; focal_35mm: number } } }>("photos", id);
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return { b64: btoa(bin), name: rec.name, focal: rec.focal?.focal35 ?? null, source: rec.doc.result.focal_source, f35: rec.doc.result.focal_35mm };
  }, id);
  const still = path.join(OUT, got.name);
  fs.writeFileSync(still, Buffer.from(got.b64, "base64"));
  const native = JSON.parse(execFileSync("uv", ["run", "python", "-c", [
    "import json, sys",
    "from splinelink.session import PhotoSession",
    "s = PhotoSession.open(open(sys.argv[1], 'rb').read(), 'still')",
    "focal = None if sys.argv[3] == 'null' else float(sys.argv[3])",
    "d = s.measure({'chain': json.loads(sys.argv[2]), 'saved_focal_35mm': 24, 'focal_override_35mm': focal})",
    "print(json.dumps({'pins': [[p['x'], p['y']] for p in d['view']['pins']], 'size': [s.size[0], s.size[1]]}))",
  ].join("\n"), still, JSON.stringify(scene.chain), String(got.focal)], { cwd: ROOT, encoding: "utf8" }).trim().split("\n").at(-1)!) as { pins: Point[]; size: [number, number] };
  const px = await page.evaluate(() => [...document.querySelectorAll<SVGGraphicsElement>("#overlay [data-k]")]
    .sort((a, b) => Number(a.dataset.k) - Number(b.dataset.k))
    .map((c): [number, number] => [Number(c.getAttribute("cx")), Number(c.getAttribute("cy"))]));
  const along = (pins: Point[]) => Math.max(...px.map((p, i) => Math.hypot(p[0] - pins[i]![0], p[1] - pins[i]![1])));
  const fwd = along(native.pins), rev = along([...native.pins].reverse());
  if (rev < fwd) log(`the page's chain runs the other way from native Python's (${fwd.toFixed(1)} px forward)`);
  const worst = Math.min(fwd, rev);
  // And against the scene's truth, when the still is the frame's own size.
  const truth = native.size[0] === scene.size[0] && native.size[1] === scene.size[1]
    ? Math.max(...px.map((p) => Math.min(...scene.pins_px.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]))))) : NaN;
  log(`still ${native.size.join("×")}, focal ${got.f35} mm (${got.source}${got.focal ? ", from the frame" : ""});`,
    `pins ${worst.toFixed(3)} px from native Python on the same bytes, ${truth.toFixed(2)} px from the rendered truth`);
  expect(worst).toBeLessThan(PX_TOLERANCE);
});

test("without ImageCapture (Firefox) the still is the video frame, measured with the saved focal length and marked so", async () => {
  await page.evaluate(() => delete (window as { ImageCapture?: unknown }).ImageCapture);
  const before = await page.locator("#photos .tile").count();
  await openCamera();
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });
  // The photo joins the list once its preview is encoded. Chromium encodes a
  // canvas's toBlob in idle time: it waits up to 1 s for an idle period, then
  // up to 5 s more before it forces the encode, so in a busy headless run the
  // photo can arrive 7-8 s after the camera closes (measured 2026-11-18).
  await expect(page.locator("#photos .tile")).toHaveCount(before + 1, { timeout: 30_000 });
  const item = page.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 120_000 });
  await expect(page.locator("#overlay [data-k]")).toHaveCount(13, { timeout: 30_000 });
  await expect(page.locator("#r-meta")).toContainText("page camera, video frame");
  await expect(page.locator("#numbers")).toContainText("the focal length in Settings (a video frame has no camera data)");
  await expect(page.locator("#numbers")).toContainText("24.0 mm");
  log(`frame still: ${(await stats()).still}; ${await page.locator("#r-meta").textContent()}`);
});

test("Scan opens the camera and closing it gives it back; Upload never opens it; the diagnostics show under the card in debug mode only", async () => {
  // No mode switch and no Upload key in the camera view (the owner's layout): Scan and Upload are two keys.
  await expect(page.locator("#mode-live, #mode-upload, #cam-upload")).toHaveCount(0);
  await expect(page.locator("#cam")).toBeHidden();
  // 15 pins for the 13-pin chain in view: the coach never takes the still, so the view stays
  // open until closed. With 13, as the tests before leave it, it took the still and closed
  // whenever the steps below outlasted its 700 ms hold (CI runs 45530875471, 45866565957).
  await setChain("oring", 15);
  const opened = await page.evaluate(() => (window as unknown as PhoneWindow).__streams.length);
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect.poll(liveTracks).toBe(1);
  expect(await page.evaluate(() => (window as unknown as PhoneWindow).__streams.length)).toBe(opened + 1);
  await expect(page.locator("#cam-info")).toBeHidden();               // only in debug mode
  await expect(page.locator("#cam-debug")).toHaveCount(0);            // no Debug key
  // The page behind does not scroll: a touch drag over the view is refused, a tap on the card leaves it open.
  await expect(page.locator("html")).not.toHaveClass(/cam-starting/, { timeout: 20_000 });
  expect(await page.locator("#cam").evaluate((cam) => {
    const t = new Touch({ identifier: 1, target: cam, clientX: 4, clientY: 300 });
    const e = new TouchEvent("touchmove", { touches: [t], cancelable: true, bubbles: true });
    cam.dispatchEvent(e);
    return e.defaultPrevented;
  })).toBe(true);
  await page.locator("#cam-live").click();
  await expect(page.locator("#cam")).toBeVisible();
  await tapBackdrop();
  await expect(page.locator("#cam")).toBeHidden();
  // The camera is chosen in Settings, Camera (not in the view): the one the view opened is remembered and shown
  // there (this test's camera is a canvas stream, so the browser names no cameras: the menu holds that one).
  const savedCamera = () => page.evaluate(() => (JSON.parse(localStorage.getItem("splinelink-phone:phone-settings") ?? "{}") as { camera?: { deviceId: string } | null }).camera ?? null);
  expect(await page.locator("#s-cam option").count()).toBeGreaterThanOrEqual(2);     // Automatic, and the camera
  const camId = await page.locator("#s-cam").inputValue();
  expect(camId).not.toBe("");
  expect((await savedCamera())?.deviceId).toBe(camId);
  await page.locator("#s-cam").selectOption("");                                     // Automatic
  expect(await savedCamera()).toBeNull();
  await page.goto("phone/?debug");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect.poll(liveTracks).toBe(1);
  await expect(page.locator("#cam-info")).toBeVisible({ timeout: 20_000 });   // from the start, no key
  await expect(page.locator("#cam-info")).toContainText("frame");
  // Under the card, not over it.
  const card = (await page.locator("#cam-live").boundingBox())!, info = (await page.locator("#cam-info").boundingBox())!;
  expect(info.y).toBeGreaterThanOrEqual(card.y + card.height);
  await page.screenshot({ path: path.join(SHOTS, "camera-debug.png") });
  await tapBackdrop();
  await expect(page.locator("#cam")).toBeHidden();
  expect(await liveTracks()).toBe(0);
  // A reload opens no camera; Upload opens the library picker, not the camera.
  await page.reload();
  expect(await liveTracks()).toBe(0);
  const chooser = page.waitForEvent("filechooser");
  await page.locator("#upload").click();
  expect((await chooser).isMultiple()).toBe(true);
  expect(await liveTracks()).toBe(0);
  await page.goto("phone/?debug=0");                                   // out of debug mode for the tests after
  await expect(page.locator("#debug-box")).toBeHidden();
});

test("a live view that cannot lock on, the focal length unknown, offers to teach it; taught, the stream goes fast", async () => {
  // A phone photo's EXIF: the lens it teaches (lenses.learn), a main camera.
  const lensPhoto = path.join(OUT, "lens.jpg");
  execFileSync("uv", ["run", "python", "-c", [
    "import sys; from PIL import Image",
    "e = Image.Exif(); e[0x010F] = 'Maker'; e[0x0110] = 'Phone'",
    "x = e.get_ifd(0x8769); x[0xA405] = 24; x[0x920A] = 6.3; x[0xA434] = 'Phone back camera 6.3mm f/1.8'",
    "Image.new('L', (4032, 3024), 128).save(sys.argv[1], 'JPEG', exif=e)",
  ].join("\n"), lensPhoto], { cwd: ROOT, stdio: "inherit" });
  // 15 pins for the 13 in view: it never locks. No focal length typed or learned, and the fast stream allowed.
  await page.goto("phone/");
  const key = "splinelink-phone:phone-settings";
  const put = (extra: Record<string, unknown>) => page.evaluate(([key, extra]) => {
    const s = JSON.parse(localStorage.getItem(key as string) ?? "{}") as Record<string, unknown>;
    localStorage.setItem(key as string, JSON.stringify({ ...s, ...(extra as Record<string, unknown>) }));
  }, [key, extra] as const);
  await put({ chain: "oring", pins: 15, savedFocal35: null, focalOverride35: null, lenses: [], cameras: {}, liveSize: "fast", fullStreamCameras: [] });
  await page.goto("phone/?debug=0");                                   // on the ordinary page
  await openCamera();
  await expect(page.locator("#cam-teach")).toBeVisible({ timeout: 10_000 });
  expect((await stats()).size).not.toContain("(fast)");
  await expect(page.locator("#cam-nudge")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#cam-teach")).toBeHidden();                // the card says it instead
  await page.screenshot({ path: path.join(SHOTS, "cant-lock.png") });
  // Estimating the focal length, the view analyses as often as the analysis's cost allows (focal.ts
  // estimatingIntervalMs), not once a second.
  const a0 = (await stats()).analysed;
  await page.waitForTimeout(3000);
  const estimating = await stats();
  log(`focal estimated: ${((estimating.analysed - a0) / 3).toFixed(1)} analyses/s, analysis ${med(estimating.analyseMs).toFixed(0)} ms`);
  expect(estimating.analysed - a0).toBeGreaterThan(6);
  // Choose photo: the same picker as Settings' Teach from a photo; the view stays open.
  const chooser = page.waitForEvent("filechooser");
  await page.locator("#cam-nudge-teach").click();
  await (await chooser).setFiles(lensPhoto);
  await expect(page.locator("#cam-nudge")).toBeHidden();
  await expect(page.locator("#toast")).toContainText("Learned 24mm");
  await expect(page.locator("#cam")).toBeVisible();
  await expect.poll(async () => (await stats()).focal, { timeout: 10_000 }).toContain("24.0 mm");
  await expect.poll(async () => (await stats()).size, { timeout: 10_000 }).toContain("(fast)");
  await expect(page.locator("#cam-teach")).toBeHidden();
  log(`taught while open: ${(await stats()).size}, ${(await stats()).stream}`);
  await closeCamera();
  // The settings as the tests after expect them.
  await put({ savedFocal35: 24, lenses: [], cameras: {}, liveSize: "full" });
  await page.goto("phone/");
});

test("a live view that takes no photo offers the system camera and Upload after a while, in place of the lens card", async () => {
  // 15 pins for the 13 in view: no photo. The lens unknown: its card first, and unanswered it gives way.
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15, savedFocal35: null }));
  const p = await ctx.newPage();
  try {
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-nudge")).toBeVisible({ timeout: 30_000 });
    await expect(p.locator("#cam-ways")).toBeHidden();
    await expect(p.locator("#cam-ways")).toBeVisible({ timeout: 40_000 });
    await expect(p.locator("#cam-nudge")).toBeHidden();                   // one card at a time
    await expect(p.locator("#cam-teach")).toBeVisible();                  // the lens's small key stays
    await p.screenshot({ path: path.join(SHOTS, "no-photo.png") });
    const card = (await p.locator("#cam-ways").boundingBox())!, say = (await p.locator(".cam-say").boundingBox())!;
    expect(card.y + card.height).toBeLessThanOrEqual(say.y);              // clear of the coach's words
    // Its keys take no tap in the moment it replaces the other card.
    await p.waitForTimeout(600);
    const chooser = p.waitForEvent("filechooser");
    await p.locator("#cam-ways-system").click();
    expect(await (await chooser).element().getAttribute("capture")).toBe("environment");
    await expect(p.locator("#cam")).toBeHidden();
  } finally {
    await ctx.close();
  }
});

test("a permission prompt left up says what it waits for, and the view opens once the camera is allowed", async () => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
  await ctx.addInitScript(() => {
    const md = navigator.mediaDevices, real = md.getUserMedia.bind(md);
    let asked = 0;
    md.enumerateDevices = async () => [{ deviceId: "", label: "", kind: "videoinput", groupId: "" } as MediaDeviceInfo];
    md.getUserMedia = async (c) => {
      if (asked++ === 0) await new Promise<void>((r) => ((window as unknown as { __allow: () => void }).__allow = r));
      return real(c);
    };
  });
  const p = await ctx.newPage();
  try {
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-fail-title")).toHaveText("Waiting for permission to use the camera.", { timeout: 20_000 });
    await expect(p.locator("#cam-fail-system")).toBeVisible();
    await expect(p.locator("#cam-fail-upload")).toBeVisible();
    await p.screenshot({ path: path.join(SHOTS, "waiting.png") });
    await p.evaluate(() => (window as unknown as { __allow: () => void }).__allow());
    await expect(p.locator("#cam-live")).toHaveAttribute("data-ready", "true", { timeout: 20_000 });
    await expect(p.locator("#cam-fail")).toBeHidden();
    await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 30_000 });
  } finally {
    await ctx.close();
  }
});

test("the chain's details not loaded: the view says so, and Scan again loads them", async () => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await ctx.addInitScript(recordStreams);
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
  const p = await ctx.newPage();
  let failures = 2;                                                       // the page's own load, and the first Scan's
  await p.route("**/chains.json", (route) => (failures-- > 0 ? route.abort() : route.continue()));
  try {
    await p.goto("phone/");
    await expect(p.locator("#engine-fail")).toBeVisible();
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-fail-title")).toHaveText("The chain's details couldn't be loaded.", { timeout: 20_000 });
    expect(await p.evaluate(() => (window as unknown as PhoneWindow).__streams
      .flatMap((s) => s.getTracks()).filter((t) => t.readyState === "live").length)).toBe(0);
    await p.locator("#cam-fail-close").click();
    await expect(p.locator("#cam")).toBeHidden();
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 40_000 });
  } finally {
    await ctx.close();
  }
});

test("on a phone that runs one camera at a time, the main one opens in place of the ultra-wide", async () => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
  await ctx.addInitScript(() => {
    const md = navigator.mediaDevices, real = md.getUserMedia.bind(md);
    const CAMS = { wide: "camera2 2, facing back", main: "camera2 0, facing back" };
    const live: { id: string; track: MediaStreamTrack }[] = [];
    let allowed = false;
    md.enumerateDevices = async () => (Object.keys(CAMS) as (keyof typeof CAMS)[])
      .map((id) => ({ deviceId: allowed ? id : "", label: allowed ? CAMS[id] : "", kind: "videoinput", groupId: "" }) as MediaDeviceInfo);
    md.getUserMedia = async (c) => {
      const { deviceId, ...video } = c!.video as Omit<MediaTrackConstraints, "deviceId"> & { deviceId?: { exact: keyof typeof CAMS } };
      const id = deviceId?.exact ?? "wide";
      if (live.some((o) => o.id !== id && o.track.readyState === "live")) throw new DOMException("Could not start video source", "NotReadableError");
      const stream = await real({ video });
      allowed = true;
      const track = stream.getVideoTracks()[0]!, set = track.getSettings.bind(track);
      Object.defineProperty(track, "label", { value: CAMS[id] });
      track.getSettings = () => ({ ...set(), deviceId: id });
      live.push({ id, track });
      return stream;
    };
  });
  const p = await ctx.newPage();
  try {
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-live")).toHaveAttribute("data-ready", "true", { timeout: 20_000 });
    expect(await p.evaluate(() => (window as unknown as PhoneWindow).phone.camera.camera)).toBe("camera2 0, facing back");
    await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 30_000 });
    const saved = await p.evaluate(() => JSON.parse(localStorage.getItem("splinelink-phone:phone-settings")!) as { camera: { deviceId: string } });
    expect(saved.camera.deviceId).toBe("main");
  } finally {
    await ctx.close();
  }
});

test("a permission prompt that hides the page does not close the camera view (iOS, the first tap of a visit)", async () => {
  // WebKit on iOS asks for the camera once a visit, and the page can be
  // reported hidden while it asks. The view used to close then: the person was
  // sent back to the page and had to tap Live camera again.
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  // 15 pins for a 13-pin chain: the coach never takes the still, so the view stays open.
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
  await ctx.addInitScript(() => {
    let state: DocumentVisibilityState = "visible";
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
    Object.defineProperty(document, "hidden", { configurable: true, get: () => state === "hidden" });
    const set = (v: DocumentVisibilityState) => {
      state = v;
      document.dispatchEvent(new Event("visibilitychange"));
    };
    (window as unknown as { __visibility: typeof set }).__visibility = set;
    const md = navigator.mediaDevices;
    const real = md.getUserMedia.bind(md);
    let asked = 0;
    md.getUserMedia = async (c) => {
      if (asked++ > 0) return real(c);
      set("hidden");                                  // the prompt is up
      await new Promise((r) => setTimeout(r, 300));
      const stream = await real(c);
      setTimeout(() => set("visible"), 200);          // the camera answers just before the page is shown again
      return stream;
    };
  });
  const p = await ctx.newPage();
  try {
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-live")).toHaveAttribute("data-ready", "true", { timeout: 20_000 });
    await expect(p.locator("#cam")).toBeVisible();
    await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 30_000 });
    await expect(p.locator("#cam-info")).toContainText("grab in a worker", { timeout: 10_000 });
    log(`after a prompt: ${await p.locator("#cam-info").textContent()}`);
    // Leaving the page once the camera is open still gives it back.
    await p.evaluate(() => (window as unknown as { __visibility: (v: string) => void }).__visibility("hidden"));
    await expect(p.locator("#cam")).toBeHidden();
  } finally {
    await ctx.close();
  }
});

test("switching from iOS's triple camera to its main lens does not close the camera view (the first tap of a visit)", async () => {
  // As an iPhone does it: no camera names until the camera is allowed, so the
  // page opens the default rear camera, the virtual "Back Triple Camera", then
  // switches to "Back Camera" once the names come; and iOS runs one camera at
  // a time, ending the open one as the next opens. The view took that end for
  // the camera going away and closed.
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
  await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
  await ctx.addInitScript(() => {
    const md = navigator.mediaDevices;
    const realGum = md.getUserMedia.bind(md);
    let allowed = false;
    const live: MediaStreamTrack[] = [];
    md.enumerateDevices = async () => (allowed
      ? [{ deviceId: "triple", label: "Back Triple Camera" }, { deviceId: "wide", label: "Back Camera" }, { deviceId: "front", label: "Front Camera" }]
      : [{ deviceId: "", label: "" }]).map((d) => ({ ...d, kind: "videoinput", groupId: "" }) as MediaDeviceInfo);
    md.getUserMedia = async (c) => {
      for (const t of live.splice(0)) {            // one camera at a time
        t.stop();
        t.dispatchEvent(new Event("ended"));
      }
      const { deviceId, ...video } = (c?.video ?? {}) as MediaTrackConstraints;
      const want = (deviceId as { exact?: string } | undefined)?.exact === "wide" ? ["wide", "Back Camera"] : ["triple", "Back Triple Camera"];
      const stream = await realGum({ ...c, video });
      allowed = true;
      for (const t of stream.getVideoTracks()) {
        Object.defineProperty(t, "label", { configurable: true, get: () => want[1] });
        const settings = t.getSettings.bind(t);
        t.getSettings = () => ({ ...settings(), deviceId: want[0] });
        live.push(t);
      }
      return stream;
    };
  });
  const p = await ctx.newPage();
  try {
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-live")).toHaveAttribute("data-ready", "true", { timeout: 20_000 });
    await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 30_000 });
    await expect(p.locator("#cam")).toBeVisible();
    await expect(p.locator("#cam-info")).toContainText("Back Camera");               // switched to the main lens
    await expect(p.locator("#toast")).not.toContainText("The camera closed");
    log(`after the switch: ${await p.locator("#cam-info").textContent()}`);
    // A camera that stops while it is open (another app took it) still closes the view, and says why.
    await p.evaluate(() => {
      const v = document.getElementById("cam-video") as HTMLVideoElement;
      for (const t of (v.srcObject as MediaStream).getTracks()) {
        t.stop();
        t.dispatchEvent(new Event("ended"));
      }
    });
    await expect(p.locator("#cam")).toBeHidden();
    await expect(p.locator("#toast")).toContainText("The camera closed because the camera stopped.");
  } finally {
    await ctx.close();
  }
});

for (const turn of [90, 270] as const) {
  test(`frames that come turned ${turn}° from the video (Safari on iPhone) are turned upright in the worker`, async () => {
    // Safari on an iPhone gives a 3024×4032 video's VideoFrames as 4032×3024 (the
    // sensor's way round), saying nothing of the turn: here VideoFrame is made so.
    const ctx = await skipIntro(await browser.newContext({ ...PHONE, baseURL: BASE, permissions: ["camera"] }));
    await ctx.addInitScript((s) => localStorage.setItem("splinelink-phone:phone-settings", s), settings({ pins: 15 }));
    await ctx.addInitScript((turn) => {
      const Real = VideoFrame;
      const Turned = function (this: unknown, src: CanvasImageSource, init?: VideoFrameInit) {
        if (!(src instanceof HTMLVideoElement)) return new Real(src as VideoFrame, init);
        const vw = src.videoWidth, vh = src.videoHeight;
        const c = new OffscreenCanvas(vh, vw);
        const g = c.getContext("2d")!;
        // The frame is the video turned back: shown (x, y) is frame (y, vw - x) for 90, (vh - y, x) for 270.
        if (turn === 90) g.setTransform(0, -1, 1, 0, 0, vw);
        else g.setTransform(0, 1, -1, 0, vh, 0);
        g.drawImage(src, 0, 0);
        return new Real(c, { timestamp: init?.timestamp ?? 0 });
      } as unknown as typeof VideoFrame;
      (window as unknown as { VideoFrame: typeof VideoFrame }).VideoFrame = Turned;
    }, turn);
    const p = await ctx.newPage();
    try {
      await p.goto("phone/");
      await p.locator("#take-camera").click();
      await expect(p.locator("#cam-info")).toContainText(`grab in a worker (frames turned ${turn}°)`, { timeout: 30_000 });
      await expect(p.locator("#cam-count")).toHaveText("13/15", { timeout: 30_000 });
      const info = await p.locator("#cam-info > div").allTextContents();
      log(`frames turned ${turn}°: ${info.join(" | ")}`);
      expect(info.length).toBe(13);                                            // one item a line
      expect(info[0]).toMatch(/^Chrome \d+.* · Android.* · build /);           // Pixel 7's user agent, as Playwright gives it
    } finally {
      await ctx.close();
    }
  });
}

test("the view shows covered, and the picture is uncovered a moment later (iPhone's small picture at opening)", async () => {
  // iPhone Safari draws a new camera picture small, then at 75 %, then whole, finishing only once it is seen: the
  // view shows with black over the picture (.covered) and uncovers it COVER_MS (450 ms) later.
  await page.goto("phone/?debug");
  await setChain("oring", 15);                           // never steady: the view stays open until closed
  await page.locator("#take-camera").click();
  await expect(page.locator("html")).not.toHaveClass(/cam-starting/, { timeout: 20_000 });
  await expect(page.locator("#cam-live")).toHaveClass(/covered/);
  expect(await page.locator(".cam-cover").evaluate((e) => getComputedStyle(e).opacity)).toBe("1");
  await expect(page.locator("#cam-live")).not.toHaveClass(/covered/, { timeout: 5_000 });
  const opening = await page.evaluate(() => (window as unknown as PhoneWindow).phone.camera.opening);
  log(`covered, then uncovered: ${opening}`);
  const [, shown, uncovered] = /(\d+) shown.*?(\d+) uncovered/.exec(opening) ?? [];
  expect(Number(uncovered) - Number(shown)).toBeGreaterThanOrEqual(440);
  await closeCamera();
  await page.goto("phone/?debug=0");
});

test("a device with no camera says so, and offers Upload alone", async ({ browser: b }) => {
  const ctx = await skipIntro(await b.newContext({ ...PHONE, baseURL: BASE }));
  await ctx.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("Requested device not found", "NotFoundError"));
  });
  const p = await ctx.newPage();
  await p.goto("phone/");
  await p.locator("#take-camera").click();
  await expect(p.locator("#cam-fail-title")).toHaveText("No camera was found.", { timeout: 20_000 });
  await expect(p.locator("#cam-fail-text")).toHaveText("This device has no camera that splinelink can use. Upload a photo of the chain instead.");
  await expect(p.locator("#cam-fail-system")).toBeHidden();
  await expect(p.locator("#cam-fail-lens")).toBeHidden();
  const chooser = p.waitForEvent("filechooser");
  await p.locator("#cam-fail-upload").click();
  await chooser;
  await ctx.close();
});

test("a camera that is not allowed falls back to the system camera", async () => {
  // Chromium's stand-in for the permission prompt, answering no: getUserMedia fails with NotAllowedError.
  const denied = await chromium.launch({ args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream=deny"] });
  try {
    const ctx = await skipIntro(await denied.newContext({ ...PHONE, baseURL: BASE }));
    await ctx.addInitScript((s) => localStorage.getItem("splinelink-phone:phone-settings") ?? localStorage.setItem("splinelink-phone:phone-settings", s), settings());
    const p = await ctx.newPage();
    await p.goto("phone/");
    await p.locator("#take-camera").click();
    await expect(p.locator("#cam-fail")).toBeVisible({ timeout: 20_000 });
    log(`denied: ${await p.locator("#cam-fail-title").textContent()} ${await p.locator("#cam-fail-text").textContent()}`);
    await expect(p.locator("#cam-fail-title")).toHaveText("splinelink doesn't have permission to use the camera.");
    await expect(p.locator("#cam-fail")).toContainText("photos taken this way don't include the lens's");
    await p.screenshot({ path: path.join(SHOTS, "denied.png") });
    const chooser = p.waitForEvent("filechooser");
    await p.locator("#cam-fail-system").click();
    const fc = await chooser;
    expect(await fc.element().getAttribute("capture")).toBe("environment");
    await fc.setFiles(path.join(OUT, "camera.jpg"));
    await expect(p.locator("#cam")).toBeHidden();
    const item = p.locator("#photos .tile").first();
    await expect(item).toHaveAttribute("data-status", "done", { timeout: 180_000 });
    await expect(p.locator("#overlay [data-k]")).toHaveCount(13);
    await expect(p.locator("#r-meta")).toContainText("system camera");
    await expect(p.locator("#numbers")).toContainText("from the photo");
    await ctx.close();
  } finally {
    await denied.close();
  }
});
