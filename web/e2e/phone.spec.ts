// The phone page end to end, at a phone's size with touch (Pixel 7 in Chromium):
// take a synthetic photo while the engine loads, check its pins against native
// Python, edit by touch in the expanded view, swap the side, copy the points, reload, an error;
// then pair with a minimal desktop through the dev relay and send the curve.
// Last, the engine downloads nothing, and the retired service worker removes itself.
//
//   npm run e2e         (after npm run assets; needs web/relay's npm install)
//
// Timings are printed as "[phone] ..." lines; screenshots go to
// test-results/phone/ (or PHONE_SHOTS).

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { devices, expect, test, type BrowserContext, type Page } from "@playwright/test";
import type { CoreClient } from "../src/core/client";
import type { Point } from "../src/core/types";
import { unpack } from "../src/relay/files";
import { PACE } from "../src/relay/link";
import type { Curve } from "../src/relay/messages";
import { startDemo, type Demo } from "../relay/demo/serve";
import { skipIntro } from "./skip-intro";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SHOTS = process.env.PHONE_SHOTS ?? path.resolve(ROOT, "web/test-results/phone");
const PHONE = devices["Pixel 7"];
/** The browser's OpenCV against native: S1, e2e/core.spec.ts. Pins are drawn rounded to 0.01 px. */
const PX_TOLERANCE = 0.06;
const MM_TOLERANCE = 0.005;

interface NativePhoto { photo: string; pins_px: Point[]; tsv: string; cli_truth: { max_error_mm: number } }
interface PhoneWindow { phone: { core: CoreClient; timings: { id: string; status: string; ms: number }[]; engine: { readyAt: number } | null } }

const log = (...a: unknown[]) => console.log("[phone]", ...a);

/** A small JPEG in three bands, red, green and blue (made in the page): a photo whose colour shows. */
async function colourJpeg(page: Page): Promise<Buffer> {
  const b64 = await page.evaluate(async () => {
    const c = document.createElement("canvas");
    c.width = 600;
    c.height = 400;
    const g = c.getContext("2d")!;
    ["#e01010", "#10c010", "#1010e0"].forEach((fill, i) => {
      g.fillStyle = fill;
      g.fillRect(i * 200, 0, 200, 400);
    });
    const blob = await new Promise<Blob>((r) => c.toBlob((b) => r(b!), "image/jpeg", 0.95));
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let s = "";
    for (const x of bytes) s += String.fromCharCode(x);
    return btoa(s);
  });
  return Buffer.from(b64, "base64");
}

/** The RGB of the middle of each band of the photo an SVG <image> shows (its blob: address);
 * null while it shows none (the page clears it while the photo is made again). */
async function bandColours(page: Page, image: string): Promise<number[][] | null> {
  return page.locator(image).evaluate(async (el) => {
    const href = el.getAttribute("href");
    if (!href?.startsWith("blob:")) return null;
    let bmp: ImageBitmap;
    try {
      bmp = await createImageBitmap(await (await fetch(href)).blob());
    } catch {
      return null;                                 // replaced (and released) meanwhile
    }
    const c = document.createElement("canvas");
    c.width = bmp.width;
    c.height = bmp.height;
    const g = c.getContext("2d")!;
    g.drawImage(bmp, 0, 0);
    return [1, 3, 5].map((k) => [...g.getImageData(Math.round((k / 6) * bmp.width), Math.round(bmp.height / 2), 1, 1).data.slice(0, 3)]);
  });
}

const spread = (rgb: number[]) => Math.max(...rgb) - Math.min(...rgb);
/** The most and the least colourful band, or null while no photo is shown. */
const spreads = async (page: Page, image: string) => {
  const bands = await bandColours(page, image);
  return bands && { most: Math.max(...bands.map(spread)), least: Math.min(...bands.map(spread)) };
};


let pipe: NativePhoto;
let heic: NativePhoto;            // the pipe photo as an iPhone's HEIC, which Chromium cannot decode
let broken: string;               // a crop with too few pins and no EXIF
let lensPhoto: string;            // a back-camera photo with full EXIF, no chain
let selfie: string;
let darkRims: string;
let orangeRims: string;           // orange rims on off-white links on a dark table, found only through blue
/** The snap-fit chain rendered 1.5% long (pitch 13.2 mm), its truth, and its card's link (work queue item 14). */
let offPitch: { photo: string; truth: Point[]; card: string };
let context: BrowserContext;
let page: Page;

/** A pairing code in the phone page's address is asked about first (the audit's H1): yes, here. Other dialogs are
 * left to the tests' own handlers. */
function acceptPairing(p: Page): void {
  p.on("dialog", (d) => {
    if (d.message().startsWith("Pair this phone")) void d.accept();
  });
}
/** A chain measured with the computer's calibration wizard, as its pairing code's `use=` carries it (its check character
 * as linkValue writes it: src/phone/calibration.test.ts), and what the phone calls it. */
const USE_VALUE = "1;base=snap;p=12.94;h=4.44;k=l";
const USE_LABEL = "Calibrated snap-fit chain · pitch 12.94 mm · half width 4.44 mm";
let photoId: string;
/** The engine's files for photoId as last measured (the Copy points test). */
let photoFiles: Record<string, string>;

test.describe.configure({ mode: "serial" });
// A button that stays disabled is a failure, not something to wait ten minutes for.
test.use({ actionTimeout: 30_000 });

test.beforeAll(async ({ browser }) => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "splinelink-phone-"));
  execFileSync("uv", ["run", "python", "web/e2e/native.py", out], { cwd: ROOT, stdio: "inherit" });
  ({ pipe, heic } = (JSON.parse(fs.readFileSync(path.join(out, "native.json"), "utf8")) as { photos: { pipe: NativePhoto; heic: NativePhoto } }).photos);
  // The left part of the pipe photo: three dots, two of them in a row; saved
  // without EXIF, so the focal length is unknown too.
  broken = path.join(out, "crop.jpg");
  execFileSync("uv", ["run", "python", "-c", [
    "import sys; from PIL import Image",
    "im = Image.open(sys.argv[1]); w, h = im.size",
    "im.crop((0, 0, 1850, h)).save(sys.argv[2], 'JPEG', quality=90)",
  ].join("\n"), pipe.photo, broken], { cwd: ROOT, stdio: "inherit" });
  // Two small photos as a phone's camera app writes them (D17): one from the
  // back camera, to teach the focal length, and a selfie, which must not.
  // The snap-fit chain printed the other way round: dark rims on light links.
  execFileSync("uv", ["run", "splinelink", "synth", "--shape", "pipe", "--dark-fiducials", "--size", "2000x1500",
    "--out", path.join(out, "dark")], { cwd: ROOT, stdio: "inherit" });
  darkRims = path.join(out, "dark", "pipe.jpg");
  // Coloured rims that read poorly in gray (work queue item 13, experiments/colour_channel/).
  execFileSync("uv", ["run", "splinelink", "synth", "--shape", "pipe", "--size", "2000x1500", "--rim-rgb", "240,122,35",
    "--link-rgb", "235,230,214", "--table-rgb", "60,60,60", "--out", path.join(out, "orange")], { cwd: ROOT, stdio: "inherit" });
  orangeRims = path.join(out, "orange", "pipe.jpg");
  execFileSync("uv", ["run", "splinelink", "synth", "--shape", "pipe", "--size", "2000x1500", "--pitch", "13.2",
    "--out", path.join(out, "offpitch")], { cwd: ROOT, stdio: "inherit" });
  fs.renameSync(path.join(out, "offpitch", "pipe.jpg"), path.join(out, "offpitch", "pipe-13.2.jpg"));
  const card = execFileSync("uv", ["run", "splinelink", "chain-link", "--pitch", "13.2", "--page", "x"], { cwd: ROOT }).toString().trim();
  offPitch = {
    photo: path.join(out, "offpitch", "pipe-13.2.jpg"),
    truth: (JSON.parse(fs.readFileSync(path.join(out, "offpitch", "pipe-truth.json"), "utf8")) as { pin_points: Point[] }).pin_points,
    card: card.slice(card.indexOf("#")),             // #cal=1;base=snap;p=13.2;k=…
  };
  lensPhoto = path.join(out, "lens.jpg");
  selfie = path.join(out, "selfie.jpg");
  execFileSync("uv", ["run", "python", "-c", [
    "import sys; from PIL import Image",
    "for path, f35, mm, lens in [(sys.argv[1], 26, 4.25, 'Phone back camera 4.25mm f/1.8'), (sys.argv[2], 30, 2.7, 'Phone front camera 2.7mm f/2.2')]:",
    "    e = Image.Exif(); e[0x010F] = 'Maker'; e[0x0110] = 'Phone'",
    "    x = e.get_ifd(0x8769); x[0xA405] = f35; x[0x920A] = mm; x[0xA434] = lens",
    "    Image.new('L', (400, 300), 128).save(path, 'JPEG', exif=e)",
  ].join("\n"), lensPhoto, selfie], { cwd: ROOT, stdio: "inherit" });
  fs.mkdirSync(SHOTS, { recursive: true });
  context = await skipIntro(await browser.newContext({ ...PHONE, permissions: ["clipboard-read", "clipboard-write"] }));
  page = await context.newPage();
  acceptPairing(page);
  page.on("console", (m) => { if (m.type() === "error") console.log("[page]", m.text()); });
  page.on("pageerror", (e) => console.log("[page error]", e.message));
});

test.afterAll(async () => {
  await context?.close();
});

const pins = () => page.locator("#overlay [data-k]");

/** The largest distance between measured and true pins, after moving, turning and (if need be)
 * mirroring the measured ones onto the truth, but not scaling them: a pitch error shows as it is. */
function rigidError(measured: Point[], truth: Point[]): number {
  const centred = (ps: Point[]): Point[] => {
    const [cx, cy] = ps.reduce(([x, y], [a, b]) => [x + a / ps.length, y + b / ps.length], [0, 0]);
    return ps.map(([x, y]) => [x - cx, y - cy]);
  };
  const b = centred(truth);
  let best = Infinity;
  for (const mirror of [1, -1]) for (const reversed of [false, true]) {
    const m = measured.map(([x, y]): Point => [x, mirror * y]);
    const a = centred(reversed ? m.reverse() : m);
    let sin = 0, cos = 0;
    a.forEach(([x, y], i) => { const [u, v] = b[i]!; sin += x * v - y * u; cos += x * u + y * v; });
    const t = Math.atan2(sin, cos);
    const worst = Math.max(...a.map(([x, y], i) => Math.hypot(x * Math.cos(t) - y * Math.sin(t) - b[i]![0], x * Math.sin(t) + y * Math.cos(t) - b[i]![1])));
    best = Math.min(best, worst);
  }
  return best;
}
const tile = (id: string, p: Page = page) => p.locator(`#photos .tile[data-id="${id}"]`);
const selectedId = () => page.locator("#photos .tile.on").getAttribute("data-id");

/** The working curve card grown to fill the screen (the editor and the sheet are in it); waits for its animation. */
async function expand(p: Page = page): Promise<void> {
  if (await p.locator("#xv").isHidden()) await p.locator("#expand").tap();
  await expect(p.locator("#xv")).toBeVisible();
  await expect(p.locator("html")).not.toHaveClass(/\bvt\b/);       // the view transition has finished
}

async function collapse(p: Page = page): Promise<void> {
  if (await p.locator("#xv").isVisible()) await p.locator("#collapse").tap();
  await expect(p.locator("#xv")).toBeHidden();
  await expect(p.locator("html")).not.toHaveClass(/\bvt\b/);
}
const viewBox = async () => (await page.locator("#photo").getAttribute("viewBox"))!.split(" ").map(Number);
const lastMs = () => page.evaluate(() => (window as unknown as PhoneWindow).phone.timings.at(-1)!.ms);

async function pinPositions(): Promise<Point[]> {
  return page.evaluate(() => [...document.querySelectorAll<SVGGraphicsElement>("#overlay [data-k]")]
    .filter((c) => c.classList.contains("ov-pin") || c.classList.contains("ov-mine"))
    .sort((a, b) => Number(a.dataset.k) - Number(b.dataset.k))
    .map((c): [number, number] => [Number(c.getAttribute("cx")), Number(c.getAttribute("cy"))]));
}

async function center(selector: string): Promise<{ x: number; y: number }> {
  const b = (await page.locator(selector).first().boundingBox())!;
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

/** One or two fingers, through the DevTools protocol: Playwright's touchscreen only taps. */
async function touch(paths: { x: number; y: number }[][], steps = 8): Promise<void> {
  const cdp = await context.newCDPSession(page);
  const at = (i: number) => paths.map((p, id) => {
    const [a, b] = [p[0]!, p[p.length - 1]!];
    return { x: a.x + ((b.x - a.x) * i) / steps, y: a.y + ((b.y - a.y) * i) / steps, id };
  });
  await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: at(0) });
  for (let i = 1; i <= steps; i++) await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: at(i) });
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await cdp.detach();
}

async function tapButton(name: string | RegExp): Promise<void> {
  const b = page.getByRole("button", { name }).first();
  await b.scrollIntoViewIfNeeded();
  await b.tap();
}

test("a photo taken while the engine loads is measured when it is ready", async () => {
  // The TypeScript engine is ready almost at once, sooner than the check below
  // can see its notice: hold its worker's script back so the photo really is
  // taken while it loads.
  let release!: () => void;
  const held = new Promise<void>((r) => { release = r; });
  await page.route(/\/assets\/engine-[^/]*\.js$/, async (route) => {
    await held;
    await route.continue();
  });
  const t0 = Date.now();
  await page.goto("phone/");
  await expect(page.locator("#engine")).toBeVisible();
  await page.setInputFiles("#take", pipe.photo);
  const item = page.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", /loading|queued/);
  release();
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 180_000 });
  photoId = (await selectedId())!;
  const engine = await page.evaluate(() => (window as unknown as PhoneWindow).phone.engine);
  const ms = await lastMs();
  await expect(pins()).toHaveCount(13);
  const px = await pinPositions();
  const fwd = Math.max(...px.map((p, i) => Math.hypot(p[0] - pipe.pins_px[i]![0], p[1] - pipe.pins_px[i]![1])));
  expect(fwd).toBeLessThan(PX_TOLERANCE);
  await expect(page.locator("#numbers")).toContainText("13 / 13");
  await expect(page.locator("#numbers")).toContainText("from the photo");
  await expect(page.locator("#r-tag")).toHaveText(/OK|Check/);
  log(`first visit: engine ready ${(engine!.readyAt / 1000).toFixed(1)} s after the page opened;`,
      `photo measured ${(ms / 1000).toFixed(2)} s; pins ${fwd.toFixed(3)} px from native (CLI truth error`,
      `${pipe.cli_truth.max_error_mm.toFixed(4)} mm); ${(Date.now() - t0) / 1000} s in all`);
  await page.locator("#result").scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(SHOTS, "measured-light.png"), fullPage: true });
});

test("the expanded view has the card's star, time and tag in the same corners", async () => {
  // The card's corners, then the view's: the view is shown in place of the page, so never both at once.
  const corners = async (pic: string, ids: string[]) => {
    const p = (await page.locator(pic).boundingBox())!;
    return Promise.all(ids.map(async (id) => {
      const b = (await page.locator(id).boundingBox())!;
      return { top: b.y - p.y, left: b.x - p.x, right: p.x + p.width - b.x };
    }));
  };
  const card = await corners("#card-pic", ["#star", "#r-time", "#r-tag"]);
  // Opening morphs the card's photo box and its corner keys into the view's (the browser's view transition).
  await page.locator("#expand").tap();
  await expect.poll(() => page.evaluate(() => document.getAnimations()
    .map((a) => (a.effect as KeyframeEffect | null)?.pseudoElement ?? "").filter((p) => p.startsWith("::view-transition-group"))))
    .toEqual(expect.arrayContaining(["::view-transition-group(x-photo)", "::view-transition-group(x-tl)", "::view-transition-group(x-br)"]));
  // The pictures are moved and scaled by animations of their own (main.ts, animatePictures) …
  await expect.poll(() => page.evaluate(() => document.getAnimations()
    .filter((a) => !(a as CSSAnimation).animationName && (a.effect as KeyframeEffect | null)?.pseudoElement?.includes("(x-photo)")).length)).toBeGreaterThan(0);
  await expand();
  // … which end with the transition: left holding their last frame, they would apply to the next one's snapshots.
  expect(await page.evaluate(() => document.getAnimations().filter((a) => (a.effect as KeyframeEffect | null)?.pseudoElement?.startsWith("::view-transition")).length)).toBe(0);
  // The settings slide out from under the photo every time, not only the first (Safari ran CSS keyframes once).
  const sheetSlides = () => page.evaluate(() => document.getAnimations()
    .filter((a) => (a.effect as KeyframeEffect | null)?.pseudoElement === "::view-transition-new(x-sheet)").length);
  for (let i = 0; i < 2; i++) {
    await collapse();
    await page.locator("#expand").tap();
    await expect.poll(sheetSlides).toBe(1);
    await expand();
  }
  await expect(page.locator("#page")).toBeHidden();                       // in place of the page, not over it
  const view = await corners("#photo", ["#x-star", "#x-time", "#x-tag"]);
  card.forEach((c, i) => {
    expect(Math.abs(view[i]!.top - c.top)).toBeLessThan(1);               // as far from the photo's top
    expect(Math.abs(i === 0 ? view[i]!.left - c.left : view[i]!.right - c.right)).toBeLessThan(1);   // and its left or right edge
  });
  await expect(page.locator("#x-time")).toHaveText((await page.locator("#r-time").textContent())!);
  await expect(page.locator("#x-tag")).toHaveText(/OK|Check/);
  // The photo's box keeps its size while the page scrolls under a finger (no toolbar-driven resizing, no own scroll).
  const box = (await page.locator("#photo").boundingBox())!;
  await page.mouse.wheel(0, 400);
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(0);
  const moved = (await page.locator("#photo").boundingBox())!;
  expect([moved.width, moved.height]).toEqual([box.width, box.height]);
  expect(await page.locator("#sheet").evaluate((e) => e.scrollHeight <= e.clientHeight)).toBe(true);
  await page.evaluate(() => scrollTo(0, 0));
  await page.locator("#x-star").tap();
  await expect(page.locator("#x-nm input.rename")).toBeFocused();         // starring offers a name, beside the star
  await expect(page.getByRole("button", { name: "Rename" })).toHaveCount(0);   // no Rename key: a name is tapped
  await page.locator("#x-nm input.rename").press("Escape");
  await expect(page.locator("#star")).toHaveAttribute("aria-pressed", "true");
  await page.locator("#x-star").tap();
  await expect(page.locator("#x-star")).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator("#star")).toHaveAttribute("aria-pressed", "false");
  await collapse();                // the title's name field changed the photo's size: open it framed again
});

test("a tap on a pin removes it, Undo brings it back", async () => {
  await expand();
  const before = await viewBox();
  await page.touchscreen.tap(...Object.values(await center('#overlay [data-k="5"]')) as [number, number]);
  await expect(pins()).toHaveCount(12);
  await expect(page.locator("#overlay .ov-removed")).toHaveCount(1);
  await expect(page.locator("#numbers")).toContainText("12 / 13");
  const removed = await lastMs();
  expect(await viewBox()).toEqual(before);         // an edit keeps the view
  await tapButton("Undo the last pin change");
  await expect(pins()).toHaveCount(13);
  await expect(page.locator("#overlay .ov-removed")).toHaveCount(0);
  const undone = await lastMs();
  expect((await pinPositions()).length).toBe(13);
  // A tap on empty photo adds a pin by hand; Reset removes it. (Left of the chain, clear of the star in the corner.)
  const b = (await page.locator("#photo").boundingBox())!;
  await page.touchscreen.tap(b.x + 12, b.y + b.height / 2);
  await expect(page.locator("#overlay .ov-hand, #overlay .ov-mine")).toHaveCount(1);
  await tapButton("Remove all pin changes");
  await expect(page.locator("#overlay .ov-hand, #overlay .ov-mine")).toHaveCount(0);
  await expect(pins()).toHaveCount(13);
  await page.screenshot({ path: path.join(SHOTS, "expanded-light.png") });
  log(`re-measure after a tap: removed ${removed} ms, undone ${undone} ms`);
});

test("a drag pans and a pinch zooms, and neither adds a pin; a double tap fits the chain again", async () => {
  await expand();
  const c = await center("#photo");
  const start = await viewBox();
  await touch([[{ x: c.x, y: c.y }, { x: c.x + 90, y: c.y + 40 }]]);
  const panned = await viewBox();
  expect(panned[0]).toBeLessThan(start[0]!);
  expect(panned[2]).toBeCloseTo(start[2]!, 3);
  await touch([[{ x: c.x - 30, y: c.y }, { x: c.x - 120, y: c.y }], [{ x: c.x + 30, y: c.y }, { x: c.x + 120, y: c.y }]]);
  const zoomed = await viewBox();
  expect(zoomed[2]).toBeLessThan(panned[2]! / 2);
  await page.waitForTimeout(300);
  await expect(pins()).toHaveCount(13);
  await expect(page.locator("#overlay .ov-hand, #overlay .ov-mine, #overlay .ov-removed")).toHaveCount(0);
  // No Fit key: a double tap fits the chain to the view, and is no edit.
  await page.touchscreen.tap(c.x, c.y);
  await page.touchscreen.tap(c.x, c.y);
  await expect.poll(async () => (await viewBox())[2]!).toBeCloseTo(start[2]!, 1);
  await page.waitForTimeout(500);
  await expect(pins()).toHaveCount(13);
  await expect(page.locator("#overlay .ov-hand, #overlay .ov-mine, #overlay .ov-removed")).toHaveCount(0);
});

test("Swap side puts the curve on the other side of the chain, and back; no tapping its side", async () => {
  // The side, from the measurement's own file (the Measurement table no longer lists it).
  const side = () => page.evaluate(async (id) =>
    JSON.parse((await (window as unknown as PhoneWindow).phone.core.call("outputs", { photo: id })).files.json).object_side as string, photoId);
  await expect.poll(side).toBe("inside");
  await expect(page.locator("#numbers")).not.toContainText("Object side");
  await expect(page.getByRole("button", { name: "Tap its side" })).toHaveCount(0);
  await page.locator("#x-swap").tap();                 // in the expanded view
  await expect.poll(side).toBe("outside");
  await expect(pins()).toHaveCount(13);                 // not an edit
  await collapse();
  await page.locator("#swap").tap();                   // on the card
  await expect.poll(side).toBe("inside");
  await expect(page.locator("#photos .tile.on")).toHaveAttribute("data-status", "done");
});

test("the chain style is chosen per photo in the expanded view; the table has no curve points", async () => {
  await expand();
  const select = page.locator("#r-chain");
  await expect(select).toHaveValue("snap");
  await expect(select.locator("option")).toHaveText(["Snap-fit chain", "O-ring chain"]);
  await expect(page.locator("#numbers")).not.toContainText("Curve points");
  await select.selectOption("oring");                  // this photo only: measured again with the O-ring chain
  await expect(page.locator("#x-details")).toBeHidden();               // no title or details line outside debug mode
  await expect(page.locator("#r-meta")).toContainText("O-ring chain");   // the photo's details (shown in debug mode only)
  await expect(page.locator("#r-pins input")).toHaveValue("13");          // the O-ring preset's own count
  await expect(page.locator("#photos .tile.on")).toHaveAttribute("data-status", /done|error/);
  await select.selectOption("snap");
  await expect(page.locator("#r-meta")).toContainText("Snap-fit chain");
  await expect(page.locator("#photos .tile.on")).toHaveAttribute("data-status", "done");
  await expect(pins()).toHaveCount(13);
  await collapse();
});

test("Copy points puts the Fusion add-in's table on the clipboard", async () => {
  await expect(page.locator("#photos .tile.on")).toHaveAttribute("data-status", "done");
  await expect(page.locator("#settings #copy")).toHaveCount(0);
  await expect(page.locator("#send-note")).toHaveText("No computer paired");         // This curve is in the expanded view, not Settings
  await expand();
  await tapButton("Copy points");
  await expect(page.locator("#toast")).toContainText("Copied");
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  const core = await page.evaluate((id) => (window as unknown as PhoneWindow).phone.core.call("outputs", { photo: id }), photoId);
  expect(copied).toBe(core.files.tsv);                 // byte for byte what Python writes
  photoFiles = core.files;
  const rows = copied.trimEnd().split("\n"), native = pipe.tsv.trimEnd().split("\n");
  expect(rows[0]).toBe("x_mm\ty_mm");
  expect(rows.length).toBe(native.length);
  const worst = Math.max(...rows.slice(1).map((r, i) => {
    const [a, b] = [r.split("\t").map(Number), native[i + 1]!.split("\t").map(Number)];
    return Math.max(Math.abs(a[0]! - b[0]!), Math.abs(a[1]! - b[1]!));
  }));
  expect(worst).toBeLessThan(MM_TOLERANCE);
  await expect(page.locator("#downloads button")).toHaveCount(5);
  const download = page.waitForEvent("download");
  await tapButton("Download the DXF file");
  expect((await download).suggestedFilename()).toBe("pipe-curve.dxf");
  await page.locator("#this-curve").screenshot({ path: path.join(SHOTS, "expanded-this-curve.png") });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.locator("#this-curve").screenshot({ path: path.join(SHOTS, "expanded-this-curve-dark.png") });
  await page.emulateMedia({ colorScheme: "light" });
  await collapse();
});

test("a reload keeps the photo and its measurement", async () => {
  await page.reload();
  const item = tile(photoId);
  await expect(item).toHaveAttribute("data-status", "done");
  await expect(pins()).toHaveCount(13);                // from the stored measurement, before the engine is back
  await expect(page.locator("#numbers")).toContainText("13 / 13");
  await expect(page.locator("#photo-img")).toHaveAttribute("href", /^blob:/);
});

test("settings learn a focal length per lens, not from a selfie, and take the main camera's as the saved one", async () => {
  // The synthetic photo has the 35 mm tag but names no camera or lens: nothing to remember it under (D17).
  await expect(page.locator("#s-focal-status")).toContainText("The focal length isn't set yet.");
  await expect(page.locator("#s-camera")).toHaveText("None yet");
  await expect(page.locator("#s-focal")).toHaveValue("");
  await page.setInputFiles("#s-teach", selfie);
  await expect(page.locator("#toast")).toContainText("front camera");
  await expect(page.locator("#s-camera")).toHaveText("None yet");
  await page.setInputFiles("#s-teach", lensPhoto);
  await expect(page.locator("#toast")).toContainText("Learned 26mm (4.25mm f/1.8) for Phone back camera.");
  // The detected camera, its focal length under it; taken without asking: the override box shows it in use.
  await expect(page.locator("#s-camera span")).toHaveText("Phone back camera");
  await expect(page.locator("#s-camera b")).toHaveText("26mm (4.25mm f/1.8)");
  await expect(page.locator("#s-focal")).toHaveValue("26");
  await expect(page.locator("#s-focal-status")).toHaveText(
    "The focal length comes from the detected camera. splinelink uses the focal length for photos without camera data. iPhones often remove that data. "
      + "To override the focal length, enter another value.");
  // The chain and its pitch are everyone's; the settings for testing wait for debug mode.
  await expect(page.locator("#s-chain")).toHaveValue("snap");
  for (const id of ["#s-chain", "#s-cal-pitch", "#s-cal-add"]) await expect(page.locator(id)).toBeVisible();
  for (const id of ["#debug-box", "#s-live", "#s-work", "#s-override", "#keep-data", "#debug-note"]) await expect(page.locator(id)).toBeHidden();
  expect(await page.locator("#s-view option").evaluateAll((o) => o.filter((x) => !(x as HTMLOptionElement).hidden).map((x) => (x as HTMLOptionElement).value)))
    .toEqual(["grey", "color"]);
  await page.locator("#settings").scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(SHOTS, "settings-light.png"), fullPage: true });
  await page.locator("#s-focal").fill("24");
  await page.locator("#s-focal").blur();
  await expect(page.locator("#s-focal-status")).toContainText("You entered the focal length. splinelink uses the focal length for photos without camera data");
  await expect(page.locator("#s-focal-status")).toContainText("To use the detected camera's 26 mm instead, clear the value.");
  await expect(page.locator("#s-focal")).toHaveValue("24");
  await expect(page.locator("#s-camera b")).toHaveText("26mm (4.25mm f/1.8)");                   // still detected
  await page.locator("#s-focal").fill("");                                          // cleared: the detected one again
  await page.locator("#s-focal").blur();
  await expect(page.locator("#s-focal")).toHaveValue("26");
  await expect(page.locator("#s-focal-status")).toContainText("The focal length comes from the detected camera.");
  await page.locator("#s-focal").evaluate((e) => e.closest(".grp")!.scrollIntoView());
  await page.screenshot({ path: path.join(SHOTS, "settings-focal.png") });
});

test("debug mode, from ?debug, shows the settings for testing until left, and their leftovers are named outside it", async () => {
  await page.goto("phone/?debug");
  await expect(page.locator("#debug-box")).toBeVisible();
  await expect(page.locator("#s-chain")).toHaveValue("snap");
  await expand();                                                      // the photo's details, above it in debug mode
  await expect(page.locator("#x-details")).toBeVisible();
  await expect(page.locator("#r-meta")).toContainText("pipe.jpg");
  await expect(page.locator("#r-meta")).toContainText(/measured \d+\.\d s \(.*measure \d+\.\d s\)/);   // how long, and where the time went
  await collapse();
  // Storage (docs/storage.md): the browser's answers, whichever they are, and asking it to keep the data.
  await expect(page.locator("#storage")).toHaveText(/^(best effort|persistent) · .+ of .+ · browser tab$/);
  await tapButton("Keep this phone's data");
  await expect(page.locator("#keep-note")).toHaveText(/^The browser said (yes|no): /);
  await expect(page.locator("#storage")).toHaveText(/^(best effort|persistent) · /);
  console.log(`[phone] storage: ${await page.locator("#storage").textContent()}; ${await page.locator("#keep-note").textContent()}`);
  await page.locator("#s-override").fill("25");
  await page.locator("#s-override").blur();
  await page.selectOption("#s-view", "chain");
  // The live view's work size: standard until chosen, kept, and not named outside debug mode (it does not apply there).
  await expect(page.locator("#s-work")).toHaveValue("standard");
  await page.selectOption("#s-work", "small");
  await expect(page.locator("#toast")).toContainText("×0.75 the standard size");
  await page.locator("#debug-box").scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(SHOTS, "settings-debug.png"), fullPage: true });
  await page.goto("phone/");                                           // remembered without the address
  await expect(page.locator("#debug-box")).toBeVisible();
  await tapButton("Leave debug mode");
  await expect(page.locator("#debug-box")).toBeHidden();
  expect(new URL(page.url()).searchParams.has("debug")).toBe(false);
  await expect(page.locator("#debug-note")).toHaveText(
    "Some debug settings are still on: focal override 25 mm, chain-only live view. To change them, open the page with ?debug.");
  await expect(page.locator("#s-view")).toHaveValue("chain");          // still shown while chosen
  await page.goto("phone/?debug");
  await expect(page.locator("#s-work")).toHaveValue("small");          // kept for debug mode
  await page.selectOption("#s-work", "standard");
  await page.locator("#s-override").fill("");
  await page.locator("#s-override").blur();
  await page.selectOption("#s-view", "grey");
  await page.goto("phone/?debug=0");
  await expect(page.locator("#debug-box")).toBeHidden();
  await expect(page.locator("#debug-note")).toBeHidden();
  await expect(page.locator("#s-view-chain")).toBeHidden();
});

test("an error is shown as is, and the photo can still be fixed by hand", async () => {
  await page.setInputFiles("#choose", broken);
  const item = page.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", "error", { timeout: 120_000 });
  await expect(page.locator("#r-problem")).toContainText("pins in a row");
  await expect(page.locator("#r-problem .raw")).toContainText("taking the perspective out needs at least");
  await expect(page.locator("#r-tag")).toHaveText("Failed");
  await expect(page.locator("#result")).toHaveClass(/\bbad\b/);
  await expect(page.locator("#swap")).toBeHidden();       // nothing to swap on a failed curve
  await expect(item.locator(".dot.bad")).toHaveCount(1);
  await page.screenshot({ path: path.join(SHOTS, "error-light.png"), fullPage: true });
  // Failed on the card opens the expanded view, as the expand key does.
  await expect(page.getByRole("button", { name: "Failed. Open the photo to see why." })).toBeVisible();
  await page.locator("#r-tag").tap();
  await expect(page.locator("#xv")).toBeVisible();
  await expect(page.getByRole("button", { name: "Copy points" })).toBeDisabled();
  await expect(page.locator("#xv")).toHaveClass(/\bbad\b/);
  await expect(page.locator("#overlay .ov-unused").first()).toBeVisible();
  await page.emulateMedia({ colorScheme: "dark" });
  await page.screenshot({ path: path.join(SHOTS, "expanded-error-dark.png") });
  await collapse();
  await page.screenshot({ path: path.join(SHOTS, "error-dark.png"), fullPage: true });
  await tile(photoId).tap();
  await expect(page.locator("#numbers")).toContainText("13 / 13");
  await page.locator("#result").scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(SHOTS, "measured-dark.png"), fullPage: true });
  await page.emulateMedia({ colorScheme: "light" });
  // Nothing wider than the phone.
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(PHONE.viewport.width);
});

test("dark rims on light links are found once the photo's Colours says so; Settings' Colours is for new photos", async () => {
  // The test before leaves its failed photo first in the list, already "error": wait for
  // this photo's tile to take its place before reading the status, or the check passes on
  // the old one and the message below gets only toContainText's 5 s (failed in CI run 45883557855).
  const before = await page.locator("#photos .tile").first().getAttribute("data-id");
  await page.setInputFiles("#choose", darkRims);
  const item = page.locator("#photos .tile").first();
  await expect(item).not.toHaveAttribute("data-id", before!, { timeout: 30_000 });
  await expect(item).toHaveAttribute("data-status", "error", { timeout: 120_000 });
  await expect(page.locator("#r-problem")).toContainText("No chain found");
  await expect(page.locator("#r-problem")).toContainText("choose Dark rims on light links under Colors in the expanded photo");
  await expect(page.locator("#try-colours")).toBeVisible();               // or let the page try them
  // Settings' Colours does not measure a photo already taken again.
  await page.locator("#s-colours").selectOption("dark");
  await page.waitForTimeout(1000);
  await expect(item).toHaveAttribute("data-status", "error");
  await page.locator("#s-colours").selectOption("light");
  // The photo's own Colours, in its expanded view, does; the two raw settings stay folded away.
  await expand();
  await expect(page.locator("#r-colours")).toHaveValue("light");
  await expect(page.locator("#r-colours-other")).toBeHidden();
  await page.locator("#r-colours").selectOption("dark");
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 120_000 });
  await expect(page.locator("#numbers")).toContainText("13 / 13");
  await collapse();
  await expect(page.locator("#s-colours")).toHaveValue("light");          // new photos as before
  // The light photo keeps its own colours.
  await tile(photoId).tap();
  await expand();
  await expect(page.locator("#r-colours")).toHaveValue("light");
  await collapse();
  await expect(tile(photoId)).toHaveAttribute("data-status", "done");
});

test("orange rims on off-white links: not found in gray; Try other colours finds them through blue, for new photos too", async () => {
  await expect(page.locator("#s-colours")).toHaveValue("light");
  await expect(page.locator("#s-colours-other")).toBeHidden();
  const before = await page.locator("#photos .tile").first().getAttribute("data-id");
  await page.setInputFiles("#choose", orangeRims);
  const item = page.locator("#photos .tile").first();
  await expect(item).not.toHaveAttribute("data-id", before!, { timeout: 30_000 });
  await expect(item).toHaveAttribute("data-status", "error", { timeout: 120_000 });
  const orangeId = (await item.getAttribute("data-id"))!;
  await expect(page.locator("#r-problem")).toContainText("No chain found");
  // The page tries the other readings on the photo: gray dark finds two rims of 13 in a row, then blue.
  await page.locator("#try-colours").tap();
  await expect(page.locator("#toast")).toContainText("Found the chain as orange rims on white links. This photo and new photos use this setting.", { timeout: 180_000 });
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 120_000 });
  await expect(page.locator("#numbers")).toContainText("13 / 13");
  await expect(page.locator("#s-colours")).toHaveValue("orange");
  await expand();
  await expect(page.locator("#r-colours")).toHaveValue("orange");
  await expect(page.locator("#r-meta")).toBeAttached();
  // Other shows the two raw settings, as found.
  await page.locator("#r-colours").selectOption("other");
  await expect(page.locator("#r-colours-other")).toBeVisible();
  await expect(page.locator("#r-shade")).toHaveValue("dark");
  await expect(page.locator("#r-channel")).toHaveValue("b");
  await page.screenshot({ path: path.join(SHOTS, "colours-other.png") });
  await collapse();
  // Settings' Colours is for new photos: the gray pipe photo is still read in gray.
  await tile(photoId).tap();
  await expand();
  await expect(page.locator("#r-colours")).toHaveValue("light");
  await collapse();
  await expect(tile(photoId)).toHaveAttribute("data-status", "done");
  // Kept: not a debug leftover, and the orange photo keeps its own.
  await page.reload();
  await expect(page.locator("#debug-note")).toBeHidden();
  await expect(page.locator("#s-colours")).toHaveValue("orange");
  await tile(orangeId).tap();
  await expand();
  await expect(page.locator("#r-channel")).toHaveValue("b");
  await collapse();
  await page.locator("#s-colours").selectOption("light");
  await expect(tile(orangeId)).toHaveAttribute("data-status", "done");    // measured with its own colours, kept
});

test.describe("paired with a computer", () => {
  let demo: Demo;
  let desk: BrowserContext;          // the computer's browser: its storage keeps the pairing and the curves
  let desktop: Page;
  let over = false;

  test.beforeAll(async ({ browser }) => {
    demo = await startDemo();
    desk = await browser.newContext();
  });
  test.afterAll(async () => {
    over = true;
    await page.goto("phone/");                         // no ?relay=: this build has no relay, so the page stops trying
    await desk?.close();
    await demo?.close();
  });

  /** For what the phone sends late in a test: these tests act faster than a person, and by the end of the names one the phone
   * has sent 42 or 43 messages of the 45 its link lets out in 11 s (PACE). Two more, on a slower runner, and the last waits its
   * turn: longer than the usual 5 s, never lost (CI, 2026-12-22). */
  const PACED = { timeout: PACE.windowMs + 5000 };

  /** The desktop page (the site's root) on the test relay. */
  const openDesktop = async (ctx: BrowserContext = desk) => {
    const p = await ctx.newPage();
    p.on("pageerror", (e) => log(`[desktop error] ${e.message}`));
    await p.goto(`./?relay=${encodeURIComponent(demo.relay.url)}`);
    return p;
  };
  const received = (p: Page = desktop) => p.evaluate(() =>
    JSON.parse(localStorage.getItem("splinelink-desktop:inbox") ?? "[]") as Curve[]);
  const items = (p: Page = desktop) => p.locator("#list button.tile[data-id]");
  const phoneItem = (id: string) => tile(id);
  /** A photo added on the phone (from the library), measured; its id. */
  const addPhoto = async () => {
    const before = await page.locator("#photos .tile").count();
    await page.setInputFiles("#choose", pipe.photo);
    // The tile shows once the photo is read and stored: on a loaded CI runner over 5 s (2026-11-30).
    await expect(page.locator("#photos .tile")).toHaveCount(before + 1, { timeout: 30_000 });
    const id = (await page.locator("#photos .tile").first().getAttribute("data-id"))!;
    await expect(phoneItem(id)).toHaveAttribute("data-status", "done", { timeout: 60_000 });
    return id;
  };

  test("pairs by the scanned link; a photo from before is sent with the button, with its files", async () => {
    desktop = await openDesktop();
    const link = (await desktop.locator("[data-pair-link]").first().textContent())!;
    const secret = new URL(link).hash;                 // #pair=<secret>
    expect(secret).toMatch(/^#pair=/);
    page.on("websocket", (ws) => {
      ws.on("close", () => { if (!over) log(`relay socket closed: ${ws.url()}`); });
    });
    await page.goto(`phone/?relay=${encodeURIComponent(demo.relay.url)}${secret}`);
    await expect(page).toHaveURL(/\/phone\/\?relay=[^#]*$/);   // the secret is taken off the address
    await expect(page.locator("#link-text")).toHaveText(/^Linked/);
    await expect(phoneItem(photoId)).toHaveAttribute("data-status", "done");
    // Unsent: its tile says so, and Send to computer is on the card's photo, next to Swap side.
    await expect(phoneItem(photoId).locator(".unsent-chip")).toBeVisible();
    await phoneItem(photoId).tap();
    await expect(page.locator("#result #send")).toBeVisible();
    await expand();                                    // This curve: in the expanded view
    await expect(page.locator("#send-note")).toContainText("This photo was taken before the phone was paired.");
    // The engine is new after the navigation: the files sent are the ones kept with the photo when it was measured.
    await tapButton("Send to computer");
    await expect(items()).toHaveCount(1, { timeout: 60_000 });
    await expect(page.locator("#send-note")).toHaveText(/Delivered to the computer/);
    await expect(page.getByRole("button", { name: "Send to computer" })).toBeHidden();
    await expect(phoneItem(photoId).locator(".unsent-chip")).toHaveCount(0);
    const [curve] = await received();
    expect(curve!.rev).toBe(1);
    expect(curve!.points_mm.length).toBeGreaterThan(10);
    expect(curve!.photo).toBe(path.basename(pipe.photo));
    const files = await unpack(curve!.files!);
    // The same files the engine wrote for this photo, the DXF included (nothing in it changes with time).
    for (const kind of ["json", "csv", "svg", "dxf", "fusion_csv"] as const) {
      expect(files[kind], kind).toBe(photoFiles[kind]);
    }
    log("link states:", JSON.stringify(await page.evaluate(() => (window as unknown as { phone: { link: unknown } }).phone.link)));
    await collapse();
  });

  test("a change on the phone replaces the curve on the computer, also one made while it is closed", async () => {
    const id = (await received())[0]!.id;
    await page.locator("#swap").tap();                 // the object side changed
    await expect.poll(async () => (await received()).map((c) => [c.id, c.rev, c.object_side])).toEqual([[id, 2, "outside"]]);
    await expect(items()).toHaveCount(1);
    await expect(desktop.locator("#toast")).toContainText("changed on the phone.");
    await expect(page.locator("#send-note")).toHaveText("Delivered to the computer, with your changes.");
    await desktop.close();                             // the computer's page is closed
    await expect(page.locator("#link-text")).toHaveText("Off");
    await expand();
    await page.touchscreen.tap(...Object.values(await center('#overlay [data-k="3"]')) as [number, number]);
    await expect(pins()).toHaveCount(12);
    await expect(page.locator("#send-note")).toHaveText(/Queued, because splinelink isn't open on the computer\. The change is sent/);
    await expect(page.locator("#link-text")).toHaveText("Off · 1 curve queued");
    // The details open in place, one line a curve, the pill and its details one shape (in dark, as on the owner's iPhone).
    await collapse();
    await page.locator("#link-chip").tap();
    await expect(page.locator('#outbox li[data-state="queued-no-computer"] .state')).toHaveText("Queued");
    const [chip, box] = [(await page.locator("#link-chip").boundingBox())!, (await page.locator("#pair-box").boundingBox())!];
    expect(Math.abs(box.x - chip.x)).toBeLessThan(1);
    expect(Math.abs(box.width - chip.width)).toBeLessThan(1);
    const rowHeights = await page.locator("#outbox li").evaluateAll((li) => li.map((e) => e.getBoundingClientRect().height));
    expect(Math.max(...rowHeights)).toBeLessThan(50);
    await page.emulateMedia({ colorScheme: "dark" });
    await page.locator("#pair-box").screenshot({ path: path.join(SHOTS, "pairing-queued-dark.png") });
    await page.screenshot({ path: path.join(SHOTS, "pairing-queued-dark-page.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await page.locator("#link-chip").tap();
    await expand();
    await expect(page.locator('#outbox li[data-state="queued-no-computer"]')).toHaveCount(1);
    await expect(page.locator('#outbox li button')).toHaveCount(0);       // a change to a delivered curve is not held back
    desktop = await openDesktop();
    await expect.poll(async () => (await received()).map((c) => [c.id, c.rev, c.diagnostics.missing_pins])).toEqual([[id, 3, 1]]);
    await expect(page.locator("#send-note")).toHaveText(/Delivered/);
    await tapButton("Undo the last pin change");
    await expect(pins()).toHaveCount(13);
    await expect.poll(async () => (await received()).map((c) => [c.rev, c.diagnostics.missing_pins])).toEqual([[4, 0]]);
    await expect(items()).toHaveCount(1);
    await collapse();
    await page.locator("#link-chip").tap();             // the pairing details, in place
    await expect(page.locator("#pair-box")).toBeVisible();
    await expect(page.locator("#link-who")).not.toBeEmpty();      // the computer's name, from its hello
    await page.screenshot({ path: path.join(SHOTS, "paired-light.png"), fullPage: true });
    await page.locator("#link-chip").tap();
    await expect(page.locator("#pair-box")).toBeHidden();
  });

  test("a photo taken while paired goes by itself; stars and deletions stay in step both ways", async () => {
    const curveOf = async (photo: string) => (await received()).find((c) => c.photo === path.basename(pipe.photo) && c.id !== photo);
    const first = (await received())[0]!.id;
    const b = await addPhoto();                         // no button: it goes once measured
    await expect(items()).toHaveCount(2, { timeout: 30_000 });
    await expect(page.locator("#send-note")).toHaveText(/Delivered to the computer/);
    const bCurve = (await curveOf(first))!.id;

    // A star set on the phone (the card's) shows on the computer; one taken off there goes off on the phone.
    await phoneItem(photoId).tap();
    await page.locator("#star").tap();
    await expect(page.getByRole("textbox", { name: "Name of the curve" })).toBeFocused();   // starring offers a name
    await page.getByRole("textbox", { name: "Name of the curve" }).press("Escape");
    await expect(phoneItem(photoId).locator(".tl")).toHaveCount(1);
    await expect(desktop.locator(`button.tile[data-id="${first}"] .tl svg`)).toHaveCount(1);
    await desktop.locator(`button.tile[data-id="${first}"]`).click();
    await expect(desktop.locator('[data-act="star"]')).toHaveAttribute("aria-pressed", "true");
    await desktop.locator('[data-act="star"]').click();
    await expect(page.locator("#star")).toHaveAttribute("aria-pressed", "false");
    await expect(phoneItem(photoId).locator(".tl")).toHaveCount(0);
    // Starred on the computer while the phone's page is closed: the phone has it when it opens.
    await desktop.locator('[data-act="star"]').click();
    await page.goto("phone/");                          // the phone's page reloaded, paired
    await page.goto(`phone/?relay=${encodeURIComponent(demo.relay.url)}`);
    await expect(page.locator("#link-text")).toHaveText(/^Linked/);
    await expect(phoneItem(photoId).locator(".tl")).toHaveCount(1);
    await phoneItem(photoId).tap();
    await expect(page.locator("#star")).toHaveAttribute("aria-pressed", "true");
    await page.screenshot({ path: path.join(SHOTS, "paired-star.png") });
    await desktop.screenshot({ path: path.join(SHOTS, "desktop-star.png") });

    // Deleted on the computer: the photo goes from the phone.
    await desktop.locator(`button.tile[data-id="${bCurve}"]`).click();
    await desktop.locator('[data-act="delete"]').click();
    await expect(desktop.locator("#confirm-body")).toContainText("The photo is also deleted from the phone");
    await desktop.locator("#confirm-yes").click();
    await expect(phoneItem(b)).toHaveCount(0);
    await expect(page.locator("#toast")).toContainText("was deleted on the computer.");

    // Deleted on the phone: the curve goes from the computer, also while its page is closed.
    const c = await addPhoto();
    await expect(items()).toHaveCount(2, { timeout: 30_000 });
    await desktop.close();
    page.once("dialog", (d) => {
      expect(d.message()).toContain("from this phone and the computer");
      void d.accept();
    });
    await phoneItem(c).tap();
    await expand();
    await page.locator("#delete").tap();                // in the expanded view's sheet
    await expect(phoneItem(c)).toHaveCount(0);
    await expect(page.locator("#xv")).toBeHidden();
    desktop = await openDesktop();
    await expect(items()).toHaveCount(1);
    expect((await received()).map((x) => x.id)).toEqual([first]);
    await desktop.close();
  });

  test("a name given on either side shows on both, and the files take it", async () => {
    desktop = await openDesktop();
    const first = (await received())[0]!.id;
    const row = desktop.locator(`button.tile[data-id="${first}"]`);
    await row.click();
    // Named on the phone, beside the expanded view's star.
    await phoneItem(photoId).tap();
    await expand();
    await expect(page.locator("#x-star")).toHaveAttribute("aria-pressed", "true");   // starred on the computer, unnamed:
    await page.locator("#x-star").tap();                                              // off, and on again offers the name
    await page.locator("#x-star").tap();
    const field = page.getByRole("textbox", { name: "Name of the curve" });
    await field.fill("Pipe 1.5in, left");
    await field.press("Enter");
    await expect(page.locator("#x-nm")).toBeVisible();                 // beside the view's star, as on the card
    await expect(page.locator("#x-nm")).toHaveText("Pipe 1.5in, left");
    await expect(page.locator("#r-name")).toHaveText("Pipe 1.5in, left");
    await expect(page.getByRole("region", { name: "Pipe 1.5in, left" })).toBeVisible();   // no title bar: the view is named after it
    // A name given is renamed by tapping it (a button to a screen reader) …
    await page.locator("#xv").getByRole("button", { name: "Rename Pipe 1.5in, left" }).tap();
    await expect(page.locator("#x-nm input.rename")).toBeFocused();
    await page.locator("#x-nm input.rename").press("Escape");
    await expect(page.locator("#x-nm")).toHaveText("Pipe 1.5in, left");
    await expect(phoneItem(photoId)).toHaveAttribute("aria-label", /^Open Pipe 1\.5in, left,/);
    // On the computer: beside the star and over the tile, the view named after it, the photo's name in the readout.
    await expect(row.locator(".tl")).toHaveText("Pipe 1.5in, left", PACED);
    await expect(desktop.locator(".view .nm")).toHaveText("Pipe 1.5in, left");
    await expect(desktop.locator(".view")).toHaveAttribute("aria-label", "Pipe 1.5in, left");
    await expect(desktop.locator(".read .spec")).toContainText("pipe.jpg");          // the photo's name, for reference
    await expect(desktop.locator('#exp a[data-kind="dxf"]')).toHaveAttribute("download", "Pipe 1.5in, left-curve.dxf");
    // Renamed on the computer by clicking the name: Enter keeps it.
    await desktop.getByRole("button", { name: "Rename Pipe 1.5in, left" }).click();
    await desktop.getByRole("textbox", { name: "Name of the curve" }).fill("Pipe, left");
    await desktop.keyboard.press("Enter");
    await expect(desktop.locator(".view .nm")).toHaveText("Pipe, left");
    await expect(phoneItem(photoId)).toHaveAttribute("aria-label", /^Open Pipe, left,/);
    await expect(page.locator("#x-nm")).toHaveText("Pipe, left");
    // Escape does not; a click elsewhere does, and the click still goes where it was meant.
    await desktop.locator(".view .nm").click();
    await desktop.getByRole("textbox", { name: "Name of the curve" }).fill("Not this");
    await desktop.keyboard.press("Escape");
    await expect(desktop.locator(".view .nm")).toHaveText("Pipe, left");
    await desktop.locator(".view .nm").click();
    await desktop.getByRole("textbox", { name: "Name of the curve" }).fill("Pipe bend");
    await desktop.getByRole("button", { name: /Copy points/ }).click();
    await expect(desktop.locator(".view .nm")).toHaveText("Pipe bend");
    await expect(desktop.locator("#toast")).toContainText("Copied");                  // the click went to Copy points
    await expect(phoneItem(photoId)).toHaveAttribute("aria-label", /^Open Pipe bend,/);
    // The phone's own files take the name too (This curve, in the expanded view).
    const download = page.waitForEvent("download");
    await page.locator("#downloads button", { hasText: "CSV" }).first().tap();
    expect((await download).suggestedFilename()).toBe("Pipe bend-curve.csv");
    // An empty name: the phone calls it after its time, the computer after its photo.
    await expand();
    await page.locator("#x-nm").tap();                 // … by a tap
    await expect(page.locator("#x-nm input.rename")).toBeFocused();
    await field.fill("");
    await field.press("Enter");
    // Called after its time, as the corner shows it: the time of day, or the date once the day has turned (a run across midnight).
    await expect(page.locator("#xv")).toHaveAttribute("aria-label", `Curve ${await page.locator("#x-time").textContent()}`);
    await expect(page.locator("#x-nm")).toBeHidden();                    // no name: no chip
    await expect(page.locator("#r-name")).toHaveText("");
    await collapse();
    await expect(row.locator(".tl span")).toHaveCount(0, PACED);
    await expect(desktop.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
    await desktop.close();
  });

  test("a chain card's link in the pairing link: measured with the card's pitch, off by the pitch error without it", async () => {
    const relay = `relay=${encodeURIComponent(demo.relay.url)}`;
    desktop = await openDesktop();                     // the same computer (its storage keeps the pairing), opened again
    const url = new URL((await desktop.locator("[data-pair-link]").first().textContent())!);
    const secret = `#pair=${new URLSearchParams(url.hash.slice(1)).get("pair")}`;      // the secret alone, without the chain
    // The card scanned before pairing: both in one address, the card's link first. Each reader strips only its own.
    await page.goto(`phone/?${relay}#${offPitch.card.slice(1)}&${secret.slice(1)}`);
    await expect(page.locator("#toast")).toContainText("The chain is set. Pitch 13.2 mm.");
    await expect(page.locator("#toast button")).toHaveText("Undo");
    await expect(page).toHaveURL(/\/phone\/\?relay=[^#]*$/);
    await expect(page.locator("#link-text")).toHaveText(/^Linked/);
    await expect(page.locator("#s-chain option:checked")).toHaveText("Calibrated snap-fit chain · pitch 13.2 mm");
    // The computer hears the phone's chain, and its Measure a photo would use it. The page was not loaded again
    // (only its hash changed), so its link still counts the earlier tests' frames against the send pacing
    // (relay/link.ts PACE, 45 frames per 11 s): the chain can wait most of a window (6.4 s seen), hence 15 s.
    await expect.poll(() => desktop.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:phone-settings") ?? "{}").chains?.[0]), { timeout: 15000 })
      .toMatchObject({ base: "snap", pitch_mm: 13.2, via: "phone" });

    const before = await page.locator("#photos .tile").count();
    await page.setInputFiles("#choose", offPitch.photo);
    await expect(page.locator("#photos .tile")).toHaveCount(before + 1);
    const id = (await page.locator("#photos .tile").first().getAttribute("data-id"))!;
    await expect(phoneItem(id)).toHaveAttribute("data-status", "done", { timeout: 60_000 });
    const sent = async (rev: number) => {
      let c: Curve | undefined;
      await expect.poll(async () => (c = (await received()).find((x) => x.photo === "pipe-13.2.jpg"))?.rev, { timeout: 60_000 }).toBe(rev);
      return c!;
    };
    const card = await sent(1);
    expect([card.chain.name, card.chain.pitch_mm, card.chain.half_width_mm]).toEqual(["Snap-fit chain", 13.2, 4.39]);
    const withCard = rigidError(card.pins_mm, offPitch.truth);
    await desktop.locator(`button.tile[data-id="${card.id}"]`).click();
    const pitchRow = desktop.locator(".read .spec tr", { hasText: "Link length" });
    await expect(pitchRow.locator("td")).toContainText("13.2 mm");
    await expect(pitchRow.locator("td small").last()).toHaveText("calibrated");

    // The same photo with the preset's nominal pitch (its chain style, in the expanded view): 1.5% small.
    await phoneItem(id).tap();
    await expand();
    await expect(page.locator("#r-meta")).toContainText("Calibrated snap-fit chain · pitch 13.2 mm");
    await page.locator("#r-chain").selectOption("snap");
    const nominal = await sent(2);
    expect(nominal.chain.pitch_mm).toBe(13);
    const withNominal = rigidError(nominal.pins_mm, offPitch.truth);
    log(`chain rendered at 13.2 mm: pins off the truth by ${withCard.toFixed(4)} mm at most with the card's pitch, ${withNominal.toFixed(3)} mm with the nominal 13 mm`);
    expect(withCard).toBeLessThan(0.05);
    expect(withNominal).toBeGreaterThan(0.3);
    await collapse();

    // The calibration stays in use when the page is opened again, shown in Settings, not as a debug leftover.
    await page.goto(`phone/?${relay}`);                  // the address the next test opens a pairing code over
    await expect(page.locator("#s-chain option:checked")).toHaveText("Calibrated snap-fit chain · pitch 13.2 mm");
    await expect(page.locator("#debug-note")).toBeHidden();
    // Back to the preset, as the tests after this one expect.
    await page.locator("#s-chain").selectOption("snap");
    await expect(page.locator("#toast")).toContainText("The chain was changed. Snap-fit chain. Your computer uses this chain too.");
    await expect(page.locator("#debug-box")).toBeHidden();
  });

  test("a phone that lost its chains gets the computer's back by pairing again; one with its own keeps them", async ({ browser }) => {
    // The phone takes its card's chain from the test before (13.2 mm) again; the computer hears it, and its code carries it.
    await page.locator("#s-chain").selectOption({ label: "Calibrated snap-fit chain · pitch 13.2 mm" });
    await expect.poll(async () => new URL((await desktop.locator("[data-pair-link]").first().textContent())!).hash)
      .toMatch(/^#pair=[^&]+&chain=1;base=snap;p=13\.2;/);
    const hash = new URL((await desktop.locator("[data-pair-link]").first().textContent())!).hash;
    // A wiped phone (a private tab, Safari's clearing): a new browser.
    const wiped = await skipIntro(await browser.newContext({ ...PHONE }));
    try {
      const p = await wiped.newPage();
      acceptPairing(p);
      await p.goto(`phone/?relay=${encodeURIComponent(demo.relay.url)}${hash}`);
      await expect(p.locator("#toast")).toContainText("The chain is set. Pitch 13.2 mm. The chain came from your computer.");
      await expect(p).toHaveURL(/\/phone\/\?relay=[^#]*$/);
      await expect(p.locator("#s-chain option:checked")).toHaveText("Calibrated snap-fit chain · pitch 13.2 mm");
      await expect(p.locator("#link-text")).toHaveText(/^Linked/);
      await p.close();
    } finally {
      await wiped.close();
    }
    // This phone has chains of its own: the same code changes none of them.
    const other = execFileSync("uv", ["run", "splinelink", "chain-link", "--pitch", "12.9", "--page", "x"], { cwd: ROOT }).toString().trim();
    const chainsBefore = await page.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings"));
    await page.goto(`phone/?relay=${encodeURIComponent(demo.relay.url)}${hash.replace(/chain=.*$/, `chain=${other.split("cal=")[1]}`)}`);
    await expect(page).toHaveURL(/\/phone\/\?relay=[^#]*$/);
    await expect(page.locator("#link-text")).toHaveText(/^Linked/);
    await expect(page.locator("#toast")).not.toContainText("The chain came from your computer");
    expect(JSON.parse(await page.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings")) ?? "{}").chains)
      .toEqual(JSON.parse(chainsBefore ?? "{}").chains);
    // Back to the preset, as the tests after this one expect.
    await page.locator("#s-chain").selectOption("snap");
    await expect(page.locator("#toast")).toContainText("The chain was changed. Snap-fit chain. Your computer uses this chain too.");
  });

  test("a chain from the computer's calibration (use=) is made the chain in use over the phone's own, also when paired already", async ({ browser }) => {
    // A computer and a phone of their own (the computer's chain is the one heard last from a phone).
    const relay = `relay=${encodeURIComponent(demo.relay.url)}`;
    const deskCtx = await browser.newContext(), phoneCtx = await skipIntro(await browser.newContext({ ...PHONE }));
    try {
      const d = await deskCtx.newPage();
      await d.goto(`./?${relay}`);
      const secret = new URL((await d.locator("[data-pair-link]").first().textContent())!).hash;
      const code = `${secret}&use=${USE_VALUE}`;
      const p = await phoneCtx.newPage();
      acceptPairing(p);
      // The phone has a chain of its own, from its card.
      await p.goto(`phone/?${relay}${offPitch.card}`);
      const chainRow = p.locator('#setup [data-row="chain"] .tx');
      await expect(chainRow).toHaveText("Set from its card · pitch 13.2 mm");
      // The computer's code, from the calibration wizard, opened with the Camera app: paired, and its chain in use.
      await p.goto("about:blank");
      await p.goto(`phone/?${relay}${code}`);
      await expect(p.locator("#toast")).toContainText("The chain was changed. Pitch 12.94 mm. The chain came from your computer.");
      await expect(p.locator("#toast button")).toHaveText("Undo");
      await expect(p).toHaveURL(/\/phone\/\?relay=[^#]*$/);
      await expect(chainRow).toHaveText("Calibrated · pitch 12.94 mm");
      await expect(p.locator("#s-chain option:checked")).toHaveText(USE_LABEL);
      await expect(p.locator("#link-text")).toHaveText(/^Linked/);
      const phoneChains = async () => JSON.parse(await p.evaluate(() => localStorage.getItem("splinelink-phone:phone-settings")) ?? "{}").chains as { pitch_mm: number; via: string; at: number }[];
      expect((await phoneChains()).map((c) => [c.pitch_mm, c.via])).toEqual([[12.94, "calibrated"], [13.2, "card"]]);
      // The computer hears it.
      await expect.poll(() => d.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:phone-settings") ?? "{}").chains?.[0]), { timeout: 15000 })
        .toMatchObject({ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44, via: "phone" });
      // Another chain chosen, then the same code scanned again while the page is open, already paired: in use again.
      await p.locator("#s-chain").selectOption({ label: "Calibrated snap-fit chain · pitch 13.2 mm" });
      await expect(chainRow).toHaveText("Set from its card · pitch 13.2 mm");
      await expect.poll(() => d.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:phone-settings") ?? "{}").chains?.[0]?.pitch_mm), { timeout: 15000 })
        .toBe(13.2);
      await p.goto(`phone/?${relay}${code}`);                          // only the #fragment changes: not loaded again
      await expect(p.locator("#toast")).toContainText("The chain was changed. Pitch 12.94 mm. The chain came from your computer.");
      await expect(chainRow).toHaveText("Calibrated · pitch 12.94 mm");
      await expect(p).toHaveURL(/\/phone\/\?relay=[^#]*$/);
      await expect.poll(() => d.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:phone-settings") ?? "{}").chains?.[0]?.pitch_mm), { timeout: 15000 })
        .toBe(12.94);
      // And once more, as the computer's page keeps carrying it until it hears the chain: nothing changes, nothing is said.
      const before = await phoneChains();
      await p.goto(`phone/?${relay}`);
      await p.goto(`phone/?${relay}${code}`);
      await expect(p.locator("#toast")).toContainText(/already paired with [^.]+\./);       // its name, from its hello ("Linux, Chrome")
      await p.waitForTimeout(500);
      await expect(p.locator("#toast")).not.toContainText("The chain came from your computer");
      expect(await phoneChains()).toEqual(before);
      // Its Undo: the phone's own chain again.
      await p.goto(`phone/?${relay}`);
      await p.locator("#s-chain").selectOption({ label: "Calibrated snap-fit chain · pitch 13.2 mm" });
      await p.goto(`phone/?${relay}${code}`);
      await expect(p.locator("#toast")).toContainText("The chain was changed. Pitch 12.94 mm. The chain came from your computer.");
      await p.locator("#toast button").tap();
      await expect(p.locator("#toast")).toContainText("Undone. New photos are measured as before.");
      await expect(chainRow).toHaveText("Set from its card · pitch 13.2 mm");
    } finally {
      await deskCtx.close();
      await phoneCtx.close();
    }
  });

  test("a code scanned while the page is open pairs it, without loading the page again", async ({ browser }) => {
    // Another computer, so another secret. The browser only changes the #fragment
    // of the open page (same document), as Safari does for a scanned link.
    const other = await browser.newContext();
    try {
      const otherDesktop = await openDesktop(other);
      const secret = new URL((await otherDesktop.locator("[data-pair-link]").first().textContent())!).hash;
      const marker = await page.evaluate(() => ((window as unknown as { loadMark: number }).loadMark = Math.random()));
      await page.goto(`phone/?relay=${encodeURIComponent(demo.relay.url)}${secret}`);
      expect(await page.evaluate(() => (window as unknown as { loadMark?: number }).loadMark)).toBe(marker);  // not reloaded
      await expect(page).toHaveURL(/\/phone\/\?relay=[^#]*$/);
      await expect(page.locator("#toast")).toContainText("Paired. Curves measured on this phone are sent to the computer.");
      await expect(page.locator("#link-text")).toHaveText(/^Linked/);
      await otherDesktop.close();
      await expect(page.locator("#link-text")).toHaveText(/^Off/);
    } finally {
      await other.close();
    }
  });

  test("a phone paired with the website and the Fusion palette sends to both, one curve id, deletions on both", async ({ browser }) => {
    const relay = `relay=${encodeURIComponent(demo.relay.url)}`;
    const siteCtx = await browser.newContext(), paletteCtx = await browser.newContext(), phoneCtx = await skipIntro(await browser.newContext({ ...PHONE }));
    try {
      const site = await siteCtx.newPage(), palette = await paletteCtx.newPage();
      await site.goto(`./?${relay}`);
      await palette.goto(`./?fusion&${relay}`);                       // outside Fusion: it pairs and lists curves all the same
      const code = async (d: Page) => new URL((await d.locator("[data-pair-link]").first().textContent())!).hash;
      const [siteCode, paletteCode] = [await code(site), await code(palette)];
      const p = await phoneCtx.newPage();
      acceptPairing(p);
      await p.goto(`phone/?${relay}${siteCode}`);
      await expect(p.locator("#link-text")).toHaveText(/^Linked/);
      await p.goto("about:blank");
      await p.goto(`phone/?${relay}${paletteCode}`);                     // it joins the website's pairing
      await expect(p.locator("#link-who")).toContainText("Fusion");
      await expect(p.locator("#link-who")).toContainText(" + ");
      await expect(p.locator("#link-text")).toHaveText(/linked · Fusion linked$/);
      await p.locator("#link-chip").tap();
      await expect(p.locator("#pair-more .pair-one")).toHaveCount(1);
      await expect(p.locator("#pair-more .pair-one p")).toContainText("Fusion: Paired. splinelink is open on the computer.");
      await p.screenshot({ path: path.join(SHOTS, "two-computers.png") });
      // A photo: its curve on both computers, with one id.
      await p.setInputFiles("#choose", pipe.photo);
      const inbox = (d: Page, prefix: string) => d.evaluate((k) => JSON.parse(localStorage.getItem(k) ?? "[]") as Curve[], `${prefix}:inbox`);
      await expect.poll(async () => (await inbox(site, "splinelink-desktop")).length, { timeout: 120_000 }).toBe(1);
      await expect.poll(async () => (await inbox(palette, "splinelink-fusion")).length, { timeout: 30_000 }).toBe(1);
      const id = (await inbox(site, "splinelink-desktop"))[0]!.id;
      expect((await inbox(palette, "splinelink-fusion"))[0]!.id).toBe(id);
      // Deleted on the website: gone from the phone, and so from the palette.
      await site.locator(`#list [data-id="${id}"]`).click();
      await site.locator("[data-act=delete]").click();
      await site.locator("#confirm-yes").click();
      await expect(p.locator("#photos .tile")).toHaveCount(0, { timeout: 30_000 });
      await expect.poll(async () => (await inbox(palette, "splinelink-fusion")).length, { timeout: 30_000 }).toBe(0);
      // Forget the palette: one computer again, the website's, as before.
      p.once("dialog", (d) => void d.accept());
      await p.locator("#pair-more").getByRole("button", { name: "Forget Fusion" }).tap();
      await expect(p.locator("#pair-more .pair-one")).toHaveCount(0);
      await expect(p.locator("#link-who")).not.toContainText("Fusion");
      await expect(p.locator("#link-text")).toHaveText(/^Linked/);
      const stored = await p.evaluate(() => JSON.parse(localStorage.getItem("splinelink-phone:pairings") ?? "[]") as { secret: string }[]);
      expect(stored.map((e) => `#pair=${e.secret}`)).toEqual([siteCode]);
    } finally {
      await siteCtx.close();
      await paletteCtx.close();
      await phoneCtx.close();
    }
  });

  test("a curve lost on the way goes again when the two meet; one never sent to a forgotten computer is offered again; another tab is no computer", async ({ browser }) => {
    const relay = `relay=${encodeURIComponent(demo.relay.url)}`;
    const deskCtx = await browser.newContext(), phoneCtx = await skipIntro(await browser.newContext({ ...PHONE }));
    try {
      const d = await openDesktop(deskCtx);
      const secret = new URL((await d.locator("[data-pair-link]").first().textContent())!).hash;
      const p = await phoneCtx.newPage();
      p.on("dialog", (x) => void x.accept());
      await p.goto(`phone/?${relay}${secret}`);
      const pill = p.locator("#link-text");
      await expect(pill).toHaveText(/^Linked/);
      const second = await phoneCtx.newPage();
      await second.goto(`phone/?${relay}`);
      await expect(second.locator("#link-text")).toHaveText(/^Linked/);
      await d.close();
      await expect(pill).toHaveText("Off");                             // two phone tabs in the room, and no computer
      await expect(second.locator("#link-text")).toHaveText("Off");
      await second.close();
      const add = async (n: number) => {
        await p.setInputFiles("#choose", pipe.photo);
        await expect(p.locator('#photos .tile[data-status="done"]')).toHaveCount(n, { timeout: 60_000 });
      };
      await add(1);
      await expect(pill).toHaveText("Off · 1 curve queued");
      // Lost: another tab wrote its own outbox over this one, or the browser's store was full.
      await p.evaluate(() => { for (const k of Object.keys(localStorage)) if (/^splinelink-phone:outbox/.test(k)) localStorage.removeItem(k); });
      await p.reload();
      await expect(pill).toHaveText("Off");
      await expect(p.locator("#send-note")).toHaveText(/^The curve hasn't reached .+\. Send the curve again\.$/);
      await expect(p.locator("#result #send")).toBeVisible();
      let back = await openDesktop(deskCtx);
      await expect(items(back)).toHaveCount(1, { timeout: 30_000 });     // by itself
      await expect(p.locator("#send-note")).toHaveText("Delivered to the computer.");
      await expect(p.locator("#result #send")).toBeHidden();
      await back.close();
      await expect(pill).toHaveText("Off");
      await add(2);
      await expect(pill).toHaveText("Off · 1 curve queued");
      await p.locator("#link-chip").tap();
      await p.locator("#unpair").tap();
      await expect(pill).toHaveText(/^Not paired/);
      // Stored before the page is left: a page closed in the same moment loses the write.
      await expect.poll(() => p.evaluate(() => new Promise<number>((resolve) => {
        const req = indexedDB.open("splinelink-phone");
        req.onsuccess = () => {
          const all = req.result.transaction("photos").objectStore("photos").getAll() as IDBRequest<{ syncs?: unknown[] }[]>;
          all.onsuccess = () => {
            req.result.close();
            resolve(all.result.filter((r) => !r.syncs?.length).length);
          };
        };
      }))).toBe(1);
      await p.goto("about:blank");
      await p.goto(`phone/?${relay}${secret}`);
      await expect(pill).toHaveText("Off");
      await expect(p.locator("#photos .unsent-chip")).toHaveCount(1);
      await expect(p.locator("#send-note")).toContainText("This photo was taken before the phone was paired.");
      back = await openDesktop(deskCtx);
      await expect(pill).toHaveText(/^Linked/);
      await p.locator("#result #send").tap();
      await expect(items(back)).toHaveCount(2, { timeout: 30_000 });
      await expect(p.locator("#photos .unsent-chip")).toHaveCount(0);
      // The design chosen on the phone is the one Measure a photo uses on the computer.
      await p.locator("#s-chain").selectOption("oring");
      await expect.poll(() => back.evaluate(() => JSON.parse(localStorage.getItem("splinelink-desktop:phone-settings") ?? "{}").chain)).toBe("oring");
      await expect(back.locator("#toast")).toContainText("Photos measured on this computer use the phone's chain: O-ring chain.");
    } finally {
      await deskCtx.close();
      await phoneCtx.close();
    }
  });

  test("the computer's coach ticks what the phone says, and the first curve offers the CAD pick", async ({ browser }) => {
    // A computer and a phone of their own: a new pairing, apart from the tests above.
    const deskCtx = await browser.newContext({ viewport: { width: 1280, height: 800 }, permissions: ["clipboard-read", "clipboard-write"] });
    const phoneCtx = await skipIntro(await browser.newContext({ ...PHONE }));
    try {
      const d = await deskCtx.newPage();
      d.on("pageerror", (e) => log(`[desktop error] ${e.message}`));
      const relay = `relay=${encodeURIComponent(demo.relay.url)}`;
      await d.goto(`./?${relay}`);
      const secret = new URL((await d.locator("[data-pair-link]").first().textContent())!).hash;
      await expect(d.locator("#main .coach")).toHaveCount(0);            // not before a phone has paired
      const p = await phoneCtx.newPage();
      acceptPairing(p);
      await p.goto(`phone/?${relay}${secret}`);
      const step = (key: string) => d.locator(`#main .coach li[data-step="${key}"]`);
      await expect(step("phone")).toHaveClass("done");
      await expect(step("chain")).toHaveClass("now");                    // the phone uses the design's numbers
      await expect(step("chain")).toContainText("splinelink is using the design pitch of 13 mm.");
      await expect(step("photo")).toHaveClass("todo");
      // The chain's card, scanned on the phone: the chain is ticked, the photo is next.
      await p.goto("about:blank");
      await p.goto(`phone/?${relay}${offPitch.card}`);
      await expect(step("chain")).toHaveClass("done");
      await expect(step("chain")).toHaveText(/Calibrated · pitch 13\.2 mm/);
      await expect(step("photo")).toHaveClass("now");
      await expect(step("photo")).toContainText("tap Scan on the phone.");
      // The camera view opened and closed on the phone (no camera here: it opens to its failure, which is enough).
      await p.evaluate(() => { void (window as unknown as { phone: { cameraView: { start(): Promise<void> } } }).phone.cameraView.start(); });
      await expect(step("photo")).toContainText("Hold the phone over the chain at a slight angle.");
      await d.screenshot({ path: path.join(SHOTS, "desktop-coach.png") });
      await p.evaluate(() => (window as unknown as { phone: { cameraView: { close(b: boolean): void } } }).phone.cameraView.close(false));
      await expect(step("photo")).toContainText("tap Scan on the phone.");
      // The phone's page closed: the coach asks for it.
      await p.close();
      await expect(step("phone")).toHaveClass("now");
      // The first curve: the coach goes, and Into CAD offers the CAD pick above Copy points (nothing is
      // picked here).
      const p2 = await phoneCtx.newPage();
      await p2.goto(`phone/?${relay}`);
      await expect(step("phone")).toHaveClass("done");
      await p2.setInputFiles("#choose", offPitch.photo);
      await expect(d.locator("#list button.tile[data-id]")).toHaveCount(1, { timeout: 120_000 });
      await expect(d.locator("#main .coach")).toHaveCount(0);
      const panel = d.locator(".into-cad");
      await expect(panel).toBeVisible();
      await expect(panel.locator(".chip")).toHaveCount(10);
      await expect(d.locator(".read table.spec")).toBeInViewport();      // the measurement stays in view
      await expect(d.locator(".out .fold")).toHaveCount(0);     // the install steps are in the CAD column
      await d.screenshot({ path: path.join(SHOTS, "desktop-into-cad.png") });
      // Copy points ends it, for good.
      await d.locator("[data-act=copy]").click();
      await expect(panel).toHaveCount(0);
      await d.reload();
      await expect(d.locator("#list button.tile[data-id]")).toHaveCount(1);
      await expect(d.locator(".into-cad")).toHaveCount(0);
    } finally {
      await deskCtx.close();
      await phoneCtx.close();
    }
  });
});

test("past Photos kept and with Delete photos, keep curves, photos go and their curves stay; Clear history empties the list", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE, permissions: ["clipboard-read", "clipboard-write"] }));
  const p = await ctx.newPage();
  const tap = async (name: string) => {
    const b = p.getByRole("button", { name }).first();
    await b.scrollIntoViewIfNeeded();
    await b.tap();
  };
  const blobKinds = (id: string) => p.evaluate((id) => new Promise<string[]>((resolve, reject) => {
    const req = indexedDB.open("splinelink-phone");
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const keys = req.result.transaction("blobs").objectStore("blobs").getAllKeys();
      keys.onsuccess = () => resolve((keys.result as string[]).filter((k) => k.startsWith(`${id}:`)).map((k) => k.slice(id.length + 1)).sort());
    };
  }), id);
  await p.goto("phone/");
  await p.selectOption("#s-keep", "1");
  await p.setInputFiles("#take", pipe.photo);
  const items = p.locator("#photos .tile");
  await expect(items.first()).toHaveAttribute("data-status", "done", { timeout: 180_000 });
  const first = (await items.first().getAttribute("data-id"))!;
  const want = await p.evaluate((id) => (window as unknown as PhoneWindow).phone.core.call("outputs", { photo: id }), first);
  await expect.poll(() => blobKinds(first)).toEqual(["original", "outputs", "preview"]);

  // A second photo: the first, past "the newest only", loses its photo and keeps its curve.
  await p.setInputFiles("#take", pipe.photo);
  await expect(items).toHaveCount(2);
  await expect(items.first()).toHaveAttribute("data-status", "done", { timeout: 180_000 });
  const old = tile(first, p);
  await expect(old).toHaveAttribute("data-photo", "deleted", { timeout: 15_000 });
  expect(await blobKinds(first)).toEqual(["outputs"]);
  await expect(p.locator("#space")).toContainText("1 photo (");
  await expect(p.locator("#space")).toContainText("1 curve without its photo");

  // After a reload, with the core holding nothing, the old curve is copied and downloaded from its kept files.
  await p.reload();
  await old.tap();
  await expect(p.locator("#result")).toHaveClass(/\bgone\b/);
  await expect(p.locator("#card-pic svg path.cv")).toHaveCount(1);     // the curve, drawn without its photo
  await expect(p.locator("#swap")).toBeDisabled();
  await expand(p);
  await expect(p.locator("#hint")).toHaveText("");
  await expect(p.locator("#photo")).toBeHidden();
  await expect(p.locator("#x-drawing svg")).toBeVisible();
  await expect(p.locator("#undo")).toBeDisabled();
  await tap("Copy points");                            // This curve, in the expanded view
  await expect(p.locator("#toast")).toContainText("Copied");
  expect(await p.evaluate(() => navigator.clipboard.readText())).toBe(want.files.tsv);
  const download = p.waitForEvent("download");
  await tap("Download the DXF file");
  expect(fs.readFileSync((await (await download).path())!, "utf8")).toBe(want.files.dxf);
  await collapse(p);
  await expect(old).toHaveAttribute("data-status", "done");

  // Delete photos, keep curves: the newer one goes too.
  p.once("dialog", (d) => {
    expect(d.message()).toBe("Delete 1 photo and keep its curve? You can still copy, download and send the curves, but you can no longer correct their pins.");
    void d.accept();
  });
  await tap("Delete photos, keep curves");
  await expect(p.locator("#toast")).toContainText("Deleted 1 photo and kept the curves.");
  await expect(p.locator('#photos .tile[data-photo="deleted"]')).toHaveCount(2);
  await expect(p.getByRole("button", { name: "Delete photos, keep curves" })).toBeHidden();

  // Clear history: nothing left, after a reload too.
  p.once("dialog", (d) => {
    expect(d.message()).toBe("Delete all 2 photos and curves from this phone?");
    void d.accept();
  });
  await tap("Clear history");
  await expect(items).toHaveCount(0);
  await expect(p.locator("#photos-box")).toBeHidden();
  await expect(p.locator("#result")).toBeHidden();
  await p.reload();
  await expect(p.locator("#engine-stage")).toBeAttached();
  await expect(items).toHaveCount(0);
  expect(await blobKinds(first)).toEqual([]);
  await ctx.close();
});

test("a HEIC photo, which Chromium cannot decode, gets its picture from the engine, kept like any other", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  const p = await ctx.newPage();
  await p.goto("phone/");
  await p.setInputFiles("#take", heic.photo);
  const item = p.locator("#photos .tile").first();
  await expect(item).toHaveAttribute("data-status", "done", { timeout: 60_000 });
  const card = p.locator("#card-pic image");
  await expect(card).toHaveAttribute("href", /^blob:/, { timeout: 30_000 });
  await expect(p.locator("#result")).not.toHaveClass(/\bgone\b/);
  const id = (await item.getAttribute("data-id"))!;
  const kept = () => p.evaluate((id) => new Promise<string[]>((resolve, reject) => {
    const req = indexedDB.open("splinelink-phone");
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const keys = req.result.transaction("blobs").objectStore("blobs").getAllKeys();
      keys.onsuccess = () => resolve((keys.result as string[]).filter((k) => k.startsWith(`${id}:`)).map((k) => k.slice(id.length + 1)).sort());
    };
  }), id);
  await expect.poll(kept).toEqual(["original", "outputs", "preview"]);
  await expand(p);
  await expect(p.locator("#photo-img")).toHaveAttribute("href", /^blob:/);
  await expect(p.locator("#photo-img")).toHaveAttribute("width", "4000");
  await expect(p.locator("#hint")).not.toContainText("can't show");
  // After a reload the kept copies are drawn, before the engine opens the photo again.
  await p.reload();
  await p.locator(`#photos .tile[data-id="${id}"]`).tap();
  await expect(p.locator("#card-pic image")).toHaveAttribute("href", /^blob:/);
  await ctx.close();
});

test("photos shown grey while the live camera is (the default), in colour when it is; measuring is unchanged", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  const p = await ctx.newPage();
  await p.goto("phone/");
  await p.setInputFiles("#take", { name: "colour.jpg", mimeType: "image/jpeg", buffer: await colourJpeg(p) });
  await expect(p.locator("#photo-img")).toHaveAttribute("href", /^blob:/);
  // Grey: each band's three channels equal (to JPEG's rounding), in the editor and on the card.
  await expect.poll(async () => (await spreads(p, "#photo-img"))?.most ?? Infinity).toBeLessThanOrEqual(4);
  await expect.poll(async () => (await spreads(p, "#card-pic image"))?.most ?? Infinity).toBeLessThanOrEqual(4);
  // Live camera shows: in colour. The photo is shown again in colour.
  await p.selectOption("#s-view", "color");
  await expect.poll(async () => (await spreads(p, "#photo-img"))?.least ?? 0).toBeGreaterThan(100);
  await expect.poll(async () => (await spreads(p, "#card-pic image"))?.least ?? 0).toBeGreaterThan(100);
  await ctx.close();
});

test("before the first photo the page says what is missing, the next step marked; Choose photo ticks the lens, a chain card the chain; a photo ends it", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  const p = await ctx.newPage();
  await p.goto("phone/");
  await expect(p.locator("#s-chain option").first()).toBeAttached();     // the presets are in
  const setup = p.locator("#setup");
  const row = (key: string) => setup.locator(`[data-row="${key}"]`);
  const [computer, chain, focal] = [row("computer"), row("chain"), row("focal")];
  await expect(setup).toBeVisible();
  await expect(setup.locator("li")).toHaveCount(3);
  expect(await setup.locator("li").evaluateAll((li) => li.map((x) => (x as HTMLElement).dataset.row))).toEqual(["chain", "computer", "focal"]);
  await expect(p.locator("#intro")).toBeHidden();                         // continued past (phone-intro.spec.ts)
  await expect(chain).toHaveClass("todo next");
  await expect(chain.locator(".tx")).toHaveText("Scan your chain's cardUse the Scan button below or your phone's camera app.");
  // The ways to a chain; the wizard is inside the phone page's scope.
  for (const [name, href] of [["buy one", "../buy/"], ["print one", "../print/"], ["calibrate it", "calibrate/"]] as const) {
    await expect(chain.getByRole("link", { name })).toHaveAttribute("href", href);
  }
  await expect(chain.getByRole("button")).toHaveCount(0);                 // Type a pitch is in Settings only
  await expect(computer).toHaveClass("todo");
  await expect(computer.locator(".tx")).toHaveText("Open splinelink.com on your computer and scan the code shown there.");
  await expect(focal).toHaveClass("todo");
  await expect(focal.locator(".lg")).toHaveText("Lens");
  await expect(focal.locator(".tx")).toHaveText(/^Take any photo with your phone's camera app, then choose that photo here\. .* You only need to do this once per phone\.$/);
  await expect(setup.locator("#setup-next")).toBeHidden();                // how to measure: once there is a chain
  await p.screenshot({ path: path.join(SHOTS, "setup-card.png") });
  await p.emulateMedia({ colorScheme: "dark" });
  await p.screenshot({ path: path.join(SHOTS, "setup-card-dark.png") });
  await p.emulateMedia({ colorScheme: "light" });
  // The hint: Settings' Colours, scrolled to and focused.
  await expect(p.locator("#s-colours")).not.toBeInViewport();
  await chain.getByRole("link", { name: "set its colors" }).tap();
  await expect(p.locator("#s-colours")).toBeFocused();
  await expect(p.locator("#s-colours")).toBeInViewport();
  await focal.scrollIntoViewIfNeeded();
  // Choose photo is Settings': one that doesn't say its lens leaves the row as it was, and says so.
  const choose = async (file: string) => {
    const [chooser] = await Promise.all([p.waitForEvent("filechooser"), focal.getByRole("button", { name: "Choose photo" }).tap()]);
    await chooser.setFiles(file);
  };
  await choose(broken);
  await expect(p.locator("#toast")).toContainText("That photo doesn't include the lens's focal length.");
  await expect(focal).toHaveClass("todo");
  await choose(lensPhoto);
  await expect(p.locator("#toast")).toContainText("Learned 26mm (4.25mm f/1.8) for Phone back camera.");
  await expect(focal).toHaveClass("done");
  await expect(focal.locator(".tx")).toHaveText("26mm (4.25mm f/1.8) · Phone back camera");
  await expect(focal.getByRole("button")).toHaveCount(0);
  // A chain card scanned with the Camera app opens the page with its link.
  await p.goto("about:blank");
  await p.goto(`phone/?debug${offPitch.card}`);
  await expect(chain).toHaveClass("done");
  await expect(chain.locator(".tx")).toHaveText("Set from its card · pitch 13.2 mm");
  await expect(chain.getByRole("link")).toHaveCount(0);
  await expect(computer).toHaveClass("todo next");                        // the next step moves on
  await expect(setup.locator("#setup-next")).toBeVisible();
  await expect(focal).toHaveClass("done");                                // kept
  await p.screenshot({ path: path.join(SHOTS, "setup-card-chain-set.png") });
  await p.setInputFiles("#take", pipe.photo);
  // The card goes once the photo is read and stored: on a loaded runner over 5 s (see addPhoto).
  await expect(setup).toBeHidden({ timeout: 30_000 });
  await expect(p.locator("#intro")).toBeHidden();
  await expect(p.locator("#result")).toBeVisible();
  await p.reload();
  await expect(p.locator("#photos .tile")).toHaveCount(1);
  await expect(setup).toBeHidden();                                       // a returning visit with a history
  // The links at the foot of the page, full size for a finger; the photo tips, folded.
  const site = p.locator("nav.site a");
  await expect(site).toHaveText(["Print a chain", "Buy a chain", "Privacy", "Support"]);
  for (const a of await site.all()) expect((await a.boundingBox())!.height).toBeGreaterThanOrEqual(44);
  await expect(p.locator(".tips li").first()).toBeHidden();
  await p.locator(".tips summary").tap();
  await expect(p.locator(".tips li")).toHaveCount(4);
  await expect(p.locator(".tips li").first()).toBeVisible();
  await ctx.close();
});

test("in a private tab photos are kept for the visit, and the page says so", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  // How Safari 17 and later refuse the origin private file system in a private tab (storage.ts, lookPrivate).
  await ctx.addInitScript(() => {
    navigator.storage.getDirectory = () => Promise.reject(new DOMException("unknown transient reason", "UnknownError"));
  });
  const p = await ctx.newPage();
  await p.goto("phone/");
  await expect(p.locator("#toast")).toContainText("This looks like a private tab");
  await expect(p.locator("#kept")).toHaveText("This visit only");
  await expect(p.locator("#kept-note")).toBeVisible();
  await p.setInputFiles("#take", pipe.photo);
  await expect(p.locator("#photos .tile").first()).toHaveAttribute("data-status", "done", { timeout: 180_000 });
  await expect(p.locator("#visit-note")).toHaveText(/^This is a private tab, so these photos are lost when you close the tab\./);
  // Nothing went to IndexedDB, and the toast is said once a tab.
  expect(await p.evaluate(() => indexedDB.databases().then((d) => d.map((x) => x.name)))).not.toContain("splinelink-phone");
  await p.reload();
  await expect(p.locator("#kept")).toHaveText("This visit only");
  await expect(p.locator("#photos .tile")).toHaveCount(0);
  await p.waitForTimeout(500);
  await expect(p.locator("#toast")).not.toContainText("private tab");
  await ctx.close();
});

test("a photo store that stops answering is given up after a few seconds: photos are kept for the visit, and still measured", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  // A write carrying a Blob that never finishes, as in Safari's private tab (photos.ts): a request
  // loop keeps its transaction from ever committing.
  await ctx.addInitScript(() => {
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (this: IDBObjectStore, value: unknown, key?: IDBValidKey) {
      if (value instanceof Blob && (window as unknown as { stallBlobs?: boolean }).stallBlobs) {
        const spin = () => { this.count().onsuccess = spin; };
        spin();
      }
      return put.call(this, value, key);
    };
  });
  const p = await ctx.newPage();
  await p.goto("phone/");
  await expect(p.locator("#kept")).toHaveText("On this phone only");
  await p.evaluate(() => ((window as unknown as { stallBlobs: boolean }).stallBlobs = true));
  await p.setInputFiles("#take", pipe.photo);
  await expect(p.locator("#toast")).toContainText("The phone's storage stopped responding", { timeout: 30_000 });
  await expect(p.locator("#photos .tile").first()).toHaveAttribute("data-status", "done", { timeout: 180_000 });
  await expect(p.locator("#kept")).toHaveText("This visit only");
  await expect(p.locator("#visit-note")).toHaveText(/^These photos are kept for this visit only\./);
  // The next photo is not held up.
  const t0 = Date.now();
  await p.setInputFiles("#take", pipe.photo);
  await expect(p.locator("#photos .tile")).toHaveCount(2, { timeout: 30_000 });
  expect(Date.now() - t0).toBeLessThan(8000);
  await ctx.close();
});

test("the engine downloads nothing and is ready at once", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  const p = await ctx.newPage();
  const fetched: string[] = [];
  p.on("request", (r) => { if (/\.wasm/.test(r.url())) fetched.push(r.url()); });
  await p.goto("phone/");
  await p.waitForFunction(() => (window as unknown as PhoneWindow).phone.engine !== null, null, { timeout: 60_000 });
  const engine = await p.evaluate(() => (window as unknown as PhoneWindow).phone.engine!);
  await ctx.close();
  log(`engine ready ${(engine.readyAt / 1000).toFixed(2)} s after the page opened; engine files fetched: ${fetched.length}`);
  expect(fetched).toEqual([]);
});

test("the page registers no service worker (D29)", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  const p = await ctx.newPage();
  await p.goto("phone/");
  expect(await p.evaluate(async () => (await navigator.serviceWorker.getRegistrations()).length)).toBe(0);
  await ctx.close();
});

test("a pairing code with the computer's calibration (use=), turned down: nothing is paired and its chain is not taken", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  try {
    const p = await ctx.newPage();
    p.on("dialog", (d) => void d.dismiss());
    await p.goto(`phone/#pair=AAAAAAAAAAAAAAAAAAAAAA&use=${USE_VALUE}`);
    await expect(p.locator("#toast")).toContainText("Not paired.");
    await expect(p).toHaveURL(/\/phone\/$/);
    await expect(p.locator("#s-chain option:checked")).toHaveText("Snap-fit chain");          // the presets are in, and the chain is the preset's
    await expect(p.locator('#setup [data-row="chain"]')).toHaveClass("todo next");
    await expect(p.locator("#toast")).toContainText("Not paired.");
    expect(await p.evaluate(() => [localStorage.getItem("splinelink-phone:pairings"), localStorage.getItem("splinelink-phone:phone-settings")]))
      .toEqual([null, null]);
  } finally {
    await ctx.close();
  }
});

// The pre-release audit's H1: a link anyone sent could pair this phone with their computer, which would then
// receive every curve. A code in the address is asked about; turned down, nothing is paired or kept.
test("a pairing code in the address is asked about first; turned down, nothing is paired", async ({ browser }) => {
  const ctx = await skipIntro(await browser.newContext({ ...PHONE }));
  try {
    const p = await ctx.newPage();
    const asked: string[] = [];
    p.on("dialog", (d) => {
      asked.push(d.message());
      void d.dismiss();
    });
    await p.goto("phone/#pair=AAAAAAAAAAAAAAAAAAAAAA");
    await expect(p.locator("#toast")).toContainText("Not paired.");
    expect(asked).toHaveLength(1);
    expect(asked[0]).toMatch(/^Pair this phone with the computer whose code you scanned\?/);
    await expect(p).toHaveURL(/\/phone\/$/);                              // the code is taken off the address all the same
    expect(await p.evaluate(() => [localStorage.getItem("splinelink-phone:pairings"), localStorage.getItem("splinelink-phone:pairing")]))
      .toEqual([null, null]);
    await expect(p.locator("#pair-text")).toContainText("Not paired");
  } finally {
    await ctx.close();
  }
});
