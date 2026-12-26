// The camera view with the snap-fit chain (data/chain-snap.yaml): rings, not
// dots. Found by the owner on a phone: with the snap preset chosen, the live
// view found nothing, because the overlay's frame detector knew only solid
// dots. Chromium's fake camera streams a rendered snap chain (camera_scene.py
// ... snap SPAN); the preset is chosen in settings, and the overlay must find
// all 13 rims, hold, take the still by itself, and the still must measure.
//
// At three distances (span: the chain's extent plus a link's width over the
// frame's short side; experiments/live_view/README.md, Findings):
//   0.55  close, as before;
//   0.30  where the old 800 px work frame found none of the rims: the live
//         view tracks the chain in a region drawn finer (overlay/region.ts),
//         and the coach takes the still (its pins span 0.27 > minSpan 0.26);
//   0.22  every rim still found and tracked, but the coach asks to come closer
//         (its pins span 0.20 < 0.22, minSpan's keep) and takes no still.
// The first grabs frames on the page (?grab=main), the others in the worker
// (camera/grab.ts).
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices, expect, test, type Browser, type Page } from "@playwright/test";
import type { CameraStats } from "../src/phone/camera-view";
import { skipIntro } from "./skip-intro";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const BASE = "http://127.0.0.1:4173/";
const log = (...a: unknown[]) => console.log("[camera-snap]", ...a);
const med = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1]! : NaN);

let browser: Browser | null = null;

test.describe.configure({ mode: "serial" });
test.use({ actionTimeout: 30_000 });

test.afterEach(async () => {
  await browser?.close();
  browser = null;
});

/** A phone page whose fake camera streams the snap chain at `span` (with `dark`,
 * printed the other way round, and Colours set to match; seen `tilt` degrees
 * off straight-on, 12 by default). The live camera at full resolution
 * (Settings): Chromium's fake camera scales its portrait file to the fast
 * stream's landscape 1920×1440, where a phone gives a portrait 1440×1920
 * (camera/stream.ts); `fast` streams a landscape scene and leaves Settings as they are. */
async function phoneAt(span: number, query = "", dark = false, tilt?: number, fast = false, liveView?: string, noPhoto = false,
  colour: { orange?: boolean; channel?: string; liveWork?: string; torch?: boolean } = {}): Promise<Page> {
  const out = sceneDir(span, dark, tilt, fast, colour.orange);
  fs.mkdirSync(out, { recursive: true });
  execFileSync("uv", ["run", "python", "web/e2e/camera_scene.py", out, fast ? "4032x3024" : "3024x4032", "snap", String(span), ...(dark ? ["dark"] : []),
    ...(tilt !== undefined ? [`tilt=${tilt}`] : []), ...(colour.orange ? ["orange"] : [])], { cwd: ROOT, stdio: "inherit" });
  browser = await chromium.launch({
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
      `--use-file-for-fake-video-capture=${path.join(out, "camera.y4m")}`],
  });
  const context = await skipIntro(await browser.newContext({ ...devices["Pixel 7"], baseURL: BASE, permissions: ["camera"] }));
  // The snap preset chosen, and the scene's focal length saved, as a person would have it.
  await context.addInitScript(([shade, liveSize, liveView, channel, liveWork]) => localStorage.setItem("splinelink-phone:phone-settings",
    JSON.stringify({ savedFocal35: 24, chain: "snap", shade, liveSize, ...(liveView ? { liveView } : {}), ...(channel ? { channel } : {}),
      ...(liveWork ? { liveWork } : {}) })),
    [dark ? "dark" : "light", fast ? "fast" : "full", liveView ?? "", colour.channel ?? "", colour.liveWork ?? ""]);
  // takePhoto refused, as on the owner's iPhone with the fast stream (build 25).
  if (noPhoto) await context.addInitScript(() => {
    const IC = (globalThis as { ImageCapture?: { prototype: { takePhoto(): Promise<Blob> } } }).ImageCapture;
    if (IC) IC.prototype.takePhoto = () => Promise.reject(new DOMException("refused in this test", "NotSupportedError"));
  });
  // A camera with a torch, reporting its exposure as Chrome on Android does (100 µs units): 1/25 s with the light
  // off, 1/100 s with it on. Chromium's fake camera has neither. The constraints each call asked for are kept.
  if (colour.torch) await context.addInitScript(() => {
    type Constraints = { advanced?: { torch?: boolean }[] };
    const P = MediaStreamTrack.prototype as unknown as {
      getCapabilities(): object; getSettings(): object; applyConstraints(c?: Constraints): Promise<void>;
    };
    const caps = P.getCapabilities, settings = P.getSettings, apply = P.applyConstraints;
    const torch = new WeakMap<object, boolean>();
    const asked: unknown[] = ((globalThis as unknown as { torchAsked: unknown[] }).torchAsked = []);
    P.getCapabilities = function (this: object) { return { ...caps.call(this), torch: true }; };
    P.getSettings = function (this: object) { const on = torch.get(this) ?? false; return { ...settings.call(this), torch: on, exposureTime: on ? 100 : 400 }; };
    P.applyConstraints = async function (this: object, c?: Constraints) {
      asked.push(JSON.parse(JSON.stringify(c ?? {})));
      const t = c?.advanced?.find((a) => "torch" in a)?.torch;
      const { advanced: _, ...rest } = c ?? {};
      await apply.call(this, rest);
      torch.set(this, t ?? false);
    };
  });
  const page = await context.newPage();
  page.on("pageerror", (e) => console.log("[page error]", e.message));
  await page.goto(`phone/${query}`);
  await expect(page.locator("#s-chain")).toHaveValue("snap");
  return page;
}

function sceneDir(span: number, dark = false, tilt?: number, fast = false, orange = false): string {
  return path.resolve(ROOT, `web/test-results/camera-scene-snap-${span}${dark ? "-dark" : ""}${tilt !== undefined ? `-tilt${tilt}` : ""}${fast ? "-fast" : ""}${orange ? "-orange" : ""}`);
}

const stats = (page: Page) => page.evaluate(() => (window as unknown as { phone: { camera: CameraStats } }).phone.camera);

/** The camera tracked the chain at this work size. Read from the stats, which every frame updates: the info line is
 * drawn at most every 500 ms, and a fast machine can take the still before it shows the tracked region (Web on main,
 * 2026-12-07: the line still said the first frame's "region tile"). */
async function trackedAt(page: Page, work: RegExp): Promise<void> {
  await expect(page.locator("#cam-info")).toContainText(new RegExp(`region \\S+ \\d+×\\d+, ${work.source}`), { timeout: 5000 });
  await expect.poll(async () => { const st = await stats(page); return `${st.regions.track > 0 ? "tracked" : "not tracked"}, ${st.workSize}`; },
    { timeout: 5000 }).toMatch(new RegExp(`^tracked, ${work.source}`));
}

/** The camera view's per-frame cost and regions so far, as a line for the log. */
function costs(st: CameraStats): string {
  return `grab+gray ${med(st.grabMs).toFixed(1)} ms, blobs ${med(st.blobMs).toFixed(1)} ms, the page's own ${med(st.pageMs).toFixed(1)} ms,`
    + ` over ${st.frames} frames, grabbed: ${st.grab};`
    + ` regions: ${st.regions.full} full, ${st.regions.tile} quarter, ${st.regions.track} tracked (last ${st.region}); ${st.work}`;
}

async function measured(page: Page): Promise<void> {
  const item = page.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 120_000 });
  await expect(page.locator("#overlay [data-k]")).toHaveCount(13);
  log(await page.locator("#r-meta").textContent());
}

test("span 0.55: the live view finds the snap chain's rims, takes the still, and it measures (grabbing on the page, the video in colour)", async () => {
  // ?grab=main: the page grabs, as a browser without VideoFrame does (camera/grab.ts).
  const page = await phoneAt(0.55, "?grab=main", false, undefined, false, "color");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam")).not.toHaveClass(/\bgrey\b|chain-only/);
  expect(await page.locator("#cam-video").evaluate((v) => getComputedStyle(v).filter)).toBe("none");
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  const st = await stats(page);
  log(`0.55: ${costs(st)}`);
  expect(st.grab).toMatch(/^main/);
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });       // the coach took the still
  await measured(page);
});

test("span 0.30: tracked in a finer region, every rim found, the still taken and measured (the video gray, by default)", async () => {
  const page = await phoneAt(0.3);
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  // Settings' default: the video shown grey and dimmed; only what is shown, the frames read keep their colour.
  await expect(page.locator("#cam")).toHaveClass(/\bgrey\b/);
  expect(await page.locator("#cam-video").evaluate((v) => getComputedStyle(v).filter)).toBe("grayscale(1) brightness(0.6)");
  await expect(page.locator("#cam-info")).toContainText("video gray");
  fs.writeFileSync(path.resolve(ROOT, "web/test-results/camera-grey.png"), await page.locator("#cam").screenshot());
  const st = await stats(page);
  expect(st.shows).toBe("grey");
  log(`0.30: ${costs(st)}`);
  expect(st.regions.track).toBeGreaterThan(0);
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });
  await measured(page);
});

test("span 0.22: every rim found and tracked, and the coach asks to come closer", async () => {
  const page = await phoneAt(0.22);
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect(page.locator("#cam-say-title")).toHaveText("Move closer", { timeout: 30_000 });
  // Watch it for a while: tracked throughout, all 13 pins, no still.
  const before = await stats(page);
  await page.waitForTimeout(3000);
  const st = await stats(page);
  log(`0.22: ${costs(st)}`);
  expect(st.grab).toBe("worker");                         // Chromium has VideoFrame: the worker grabs
  expect(st.regions.track - before.regions.track).toBeGreaterThan(10);
  expect(st.regions.full + st.regions.tile).toBe(before.regions.full + before.regions.tile);   // never lost
  await expect(page.locator("#cam-count")).toHaveText("13/13");
  await expect(page.locator("#cam-info")).toContainText("track");
  expect(await page.locator("#photos .tile").count()).toBe(0);
  await page.screenshot({ path: path.resolve(ROOT, "web/test-results/camera-scene-snap-0.22/too-far.png") });
});

test("low light: a long exposure warns, the torch key turns the light on, keeping the stream's size, and the warning goes", async () => {
  // Outside debug mode (D34: on the ordinary pages): at 1/25 s (camera/light.ts: 30 ms and longer) "Low light", and the key.
  let page = await phoneAt(0.22, "", false, undefined, false, undefined, false, { torch: true });
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect(page.locator("#cam-torch")).toBeVisible();
  await expect(page.locator("#cam-dim")).toBeVisible({ timeout: 10_000 });
  await browser?.close();
  // Debug mode as well, for the light meter's line in the diagnostics.
  page = await phoneAt(0.22, "?debug", false, undefined, false, undefined, false, { torch: true });
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect(page.locator("#cam-torch")).toBeVisible();
  await expect(page.locator("#cam-torch")).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator("#cam-dim")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#cam-dim")).toHaveText("Low light");
  await expect(page.locator("#cam-info")).toContainText(/light exp 40 ms · \d+ fps · level \d+ · noise [\d.]+ · low light \(exposure/);
  await page.screenshot({ path: path.resolve(ROOT, "web/test-results/camera-scene-snap-0.22/low-light.png") });
  const size = (await stats(page)).size;
  await page.locator("#cam-torch").click();
  await expect(page.locator("#cam-torch")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#cam-torch")).toHaveText("Light on");
  await expect(page.locator("#cam-dim")).toBeHidden();
  await expect.poll(async () => (await stats(page)).torch).toBe("on");
  // The torch's call kept the stream's size: the video is as it was, and the call asked for it.
  const asked = await page.evaluate(() => (globalThis as unknown as { torchAsked: { width?: unknown; advanced?: { torch?: boolean }[] }[] }).torchAsked);
  const on = asked.find((c) => c.advanced?.[0]?.torch === true)!;
  expect(on.width).toBeDefined();
  await page.waitForTimeout(2500);                                   // 1/100 s now: the meter clears (LIGHT.leaveMs)
  const st = await stats(page);
  log(`low light: ${st.light}; torch ${st.torch}; ${st.size}`);
  expect(st.dim).toBe(false);
  expect(st.size).toBe(size);
  await expect(page.locator("#cam-count")).toHaveText("13/13");
  await page.screenshot({ path: path.resolve(ROOT, "web/test-results/camera-scene-snap-0.22/torch-on.png") });
  // Off again.
  await page.locator("#cam-torch").click();
  await expect.poll(async () => (await stats(page)).torch).toBe("off");
});

test("dark rims on light links (Colours: dark): tracked in the worker, every rim found, the still taken and measured", async () => {
  const page = await phoneAt(0.3, "", true);
  await expect(page.locator("#s-shade")).toHaveValue("dark");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  const st = await stats(page);
  log(`dark 0.30: ${costs(st)}`);
  expect(st.regions.track).toBeGreaterThan(0);
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the coach took the still
  await measured(page);
});

test("orange rims on off-white links: lost in gray, tracked through the blue channel (worker), the still taken and measured", async () => {
  // The colour channel (experiments/colour_channel/): gray, even with Colours dark, does not hold the chain on a dark table.
  let page = await phoneAt(0.3, "?debug", true, undefined, false, undefined, false, { orange: true });
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await page.waitForTimeout(4000);
  const gray = await stats(page);
  log(`orange, gray: ${costs(gray)}; count ${await page.locator("#cam-count").textContent()}`);
  await expect(page.locator("#cam-count")).not.toHaveText("13/13");
  expect(await page.locator("#photos .tile").count()).toBe(0);
  await browser?.close();
  page = await phoneAt(0.3, "?debug", true, undefined, false, undefined, false, { orange: true, channel: "b" });
  await expect(page.locator("#s-channel")).toHaveValue("b");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  // The worker grabs once its check against the page's own grab has agreed (camera/grab.ts): an unsure
  // check is tried again on a later frame, so it may still be checking when the 13 pins first show.
  await expect.poll(async () => (await stats(page)).grab, { timeout: 30_000 }).toBe("worker");
  const st = await stats(page);
  log(`orange, blue: ${costs(st)}`);
  expect(st.regions.track).toBeGreaterThan(0);
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the coach took the still
  await measured(page);                                                    // and it measured, through blue
  await expect(page.locator("#r-meta")).toContainText("blue channel");
});

test("debug mode's Live work size: standard until chosen; Smaller draws fewer work pixels, every rim tracked, the still taken and measured", async () => {
  // Standard in debug mode until chosen, and the info line says so (overlay/work-size.ts).
  let page = await phoneAt(0.3, "?debug");
  await expect(page.locator("#s-work")).toHaveValue("standard");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await trackedAt(page, /work standard/);
  const standard = await stats(page);
  log(`work standard 0.30: ${costs(standard)}`);
  const px = (st: CameraStats) => st.region.match(/(\d+)×(\d+)/)!.slice(1).reduce((a, b) => a * Number(b), 1);
  await browser?.close();
  // Smaller: the same chain, fewer work pixels, still every rim and the still.
  page = await phoneAt(0.3, "?debug", false, undefined, false, undefined, false, { liveWork: "smaller" });
  await expect(page.locator("#s-work")).toHaveValue("smaller");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await trackedAt(page, /work smaller ×0\.\d+/);
  const smaller = await stats(page);
  log(`work smaller 0.30: ${costs(smaller)}`);
  expect(smaller.workSize).toMatch(/^work smaller ×/);
  // Rims 20 work px against 34, but at this span the standard region is already drawn at its finest
  // (rims ~28 px, REGIONS.finestLongSide) and its margins are links: ~0.6 of the work pixels.
  expect(px(smaller)).toBeLessThan(0.75 * px(standard));
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the coach took the still
  await measured(page);
});

test("tilted 32 degrees: no still, and an arrow the way to move the phone", async () => {
  const page = await phoneAt(0.4, "", false, 32);
  const truth = JSON.parse(fs.readFileSync(path.join(sceneDir(0.4, false, 32), "camera.json"), "utf-8")) as { move_dir: [number, number] };
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect(page.locator("#cam-say-title")).toHaveText("Tilted too far", { timeout: 30_000 });
  await expect(page.locator("#cam-say-detail")).toHaveText(/arrow/);
  await expect.poll(async () => (await stats(page)).arrow, { timeout: 10_000 }).not.toBeNull();
  await page.waitForTimeout(1500);
  const arrow = (await stats(page)).arrow!;
  const off = (Math.acos(Math.min(1, arrow[0] * truth.move_dir[0] + arrow[1] * truth.move_dir[1])) * 180) / Math.PI;
  log(`tilt 32: arrow (${arrow.map((v) => v.toFixed(3)).join(", ")}), truth (${truth.move_dir.map((v) => v.toFixed(3)).join(", ")}): ${off.toFixed(1)} degrees off`);
  expect(off).toBeLessThan(15);
  expect(await page.locator("#photos .tile").count()).toBe(0);                // too tilted for the still
  await page.screenshot({ path: path.join(sceneDir(0.4, false, 32), "arrow.png") });
});

test("the fast stream: 1920×1440 once the focal length is known, every rim tracked, the still taken and measured", async () => {
  // A landscape scene (a camera whose frames come across, as a desktop webcam's
  // do): the fast stream's 1920×1440 is then the same picture, scaled.
  const page = await phoneAt(0.4, "", false, undefined, true);
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  // The info lines (size among them) are refreshed twice a second: wait for the first.
  await expect.poll(async () => (await stats(page)).size, { timeout: 10_000 }).toBe("1920×1440 (fast)");
  const st = await stats(page);
  log(`fast: ${st.size}, ${costs(st)}; ${st.canvas}`);
  expect(st.regions.track).toBeGreaterThan(0);
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the coach took the still
  const after = await stats(page);
  log(`fast: the still ${after.still}, ${after.stillSize}`);
  expect(after.stillSize).toMatch(/^\d+×\d+$/);
  // A still smaller than the full sensor puts this camera back to full size (Settings.fullStreamCameras).
  const [w, h] = after.stillSize!.split("×").map(Number) as [number, number];
  const refused = await page.evaluate(() => JSON.parse(localStorage.getItem("splinelink-phone:phone-settings")!).fullStreamCameras as string[]);
  expect(refused.length).toBe(Math.max(w, h) < 0.9 * 4032 ? 1 : 0);
  // Where the still's time went, in the photo's details: the stream back to full size, the sizes, takePhoto.
  expect(after.still).toMatch(/ \(full stream \d+, sizes \d+, takePhoto \d+ ms\)$/);
  await measured(page);
  await expect(page.locator("#r-meta")).toContainText(/still \d+ ms \(full stream \d+, sizes \d+, takePhoto \d+ ms\)/);
});

test("Live camera shows only the chain: no video seen, every rim still tracked, the still taken and measured", async () => {
  const page = await phoneAt(0.3, "", false, undefined, false, "chain");
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toHaveClass(/chain-only/);
  await expect(page.locator("#cam")).not.toHaveClass(/\bgrey\b/);
  // The video plays under the overlay, which is opaque: what the screen shows is the overlay alone.
  // Read before the chain is found: once it is held the still can be under way, and its flash
  // fades the overlay to grey (CI caught it at rgb(15, 15, 15)).
  expect(await page.locator("#cam-overlay").evaluate((c) => getComputedStyle(c).backgroundColor)).toBe("rgb(0, 0, 0)");
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  expect(await page.locator("#cam-video").evaluate((v) => (v as HTMLVideoElement).paused)).toBe(false);
  const shot = await page.locator("#cam").screenshot();
  fs.writeFileSync(path.resolve(ROOT, "web/test-results/camera-chain-only.png"), shot);
  const st = await stats(page);
  log(`chain only: ${st.loop}; ${costs(st)}`);
  expect(st.shows).toBe("chain");
  expect(st.loop).toBe("video frames");
  await expect(page.locator("#cam-info")).toContainText("video hidden");
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });     // the coach took the still
  await measured(page);
});

test("the fast stream when takePhoto gives nothing: the still is a full-size frame, says why, and the camera opens full size next time", async () => {
  const page = await phoneAt(0.4, "", false, undefined, true, undefined, true);
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam")).toBeVisible();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect.poll(async () => (await stats(page)).size, { timeout: 10_000 }).toBe("1920×1440 (fast)");
  await expect(page.locator("#cam")).toBeHidden({ timeout: 30_000 });
  await expect(page.locator("#r-meta")).toContainText("4032×3024", { timeout: 30_000 });            // the frame at full size
  await expect(page.locator("#r-meta")).toContainText("video frame (takePhoto: NotSupportedError");
  const refused = await page.evaluate(() => JSON.parse(localStorage.getItem("splinelink-phone:phone-settings")!).fullStreamCameras as string[]);
  expect(refused.length).toBe(1);
  await measured(page);
  // Next time this camera opens at full size, and says why.
  await page.locator("#take-camera").click();
  await expect(page.locator("#cam-count")).toHaveText("13/13", { timeout: 30_000 });
  await expect.poll(async () => (await stats(page)).size, { timeout: 10_000 }).toBe("4032×3024");
  expect((await stats(page)).stream).toMatch(/came back small/);
});

