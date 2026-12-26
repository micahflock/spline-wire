// The desktop page measuring a photo itself (decision D9), end to end in
// Chromium at 1280×800: opening the page loads nothing of the engine; a picked
// photo shows the engine's progress, then the photo with its pins, compared
// with native Python; the mouse fixes pins (click), zooms (wheel) and pans
// (drag); the object side (Swap side); Add to the list, where the curve is marked
// "measured here", copies as Python's table and offers the files; a reload
// keeps it. Last, dropped files: one that is not a photo and a photo with too
// few pins show the core's message as is.
//
//   npm run e2e         (after npm run assets)
//
// Prints "[desktop] ..." lines: the JavaScript loaded at open and once the
// engine is needed, and the time from a photo to its pins. Screenshots go to
// test-results/desktop/ (or DESKTOP_SHOTS).

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type BrowserContext, type Page } from "@playwright/test";
import type { Point } from "../src/core/types";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SHOTS = process.env.DESKTOP_SHOTS ?? path.resolve(ROOT, "web/test-results/desktop");
/** The browser's OpenCV against native: S1, e2e/core.spec.ts. Pins are drawn rounded to 0.01 px. */
const PX_TOLERANCE = 0.06;
const MM_TOLERANCE = 0.005;

interface NativePhoto { photo: string; pins_px: Point[]; tsv: string }
interface Timing { name: string; status: string; ms: number; sinceDrop: number }
interface DesktopWindow { desktop: { timings(): Promise<Timing[]> } }

const log = (...a: unknown[]) => console.log("[desktop]", ...a);
const kib = (b: number) => `${(b / 1024).toFixed(1)} KiB`;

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
let broken: string;               // a crop with too few pins
let orangeRims: string;           // orange rims on off-white links on a dark table, found only through blue
let context: BrowserContext;
let page: Page;
let jsAtOpen: Set<string>;

test.describe.configure({ mode: "serial" });
test.use({ actionTimeout: 30_000 });

test.beforeAll(async ({ browser }) => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "splinelink-desktop-"));
  execFileSync("uv", ["run", "python", "web/e2e/native.py", out], { cwd: ROOT, stdio: "inherit" });
  ({ pipe, heic } = (JSON.parse(fs.readFileSync(path.join(out, "native.json"), "utf8")) as { photos: { pipe: NativePhoto; heic: NativePhoto } }).photos);
  broken = path.join(out, "crop.jpg");
  execFileSync("uv", ["run", "python", "-c", [
    "import sys; from PIL import Image",
    "im = Image.open(sys.argv[1]); w, h = im.size",
    "im.crop((0, 0, 1850, h)).save(sys.argv[2], 'JPEG', quality=90)",
  ].join("\n"), pipe.photo, broken], { cwd: ROOT, stdio: "inherit" });
  execFileSync("uv", ["run", "splinelink", "synth", "--shape", "pipe", "--size", "2000x1500", "--rim-rgb", "240,122,35",
    "--link-rgb", "235,230,214", "--table-rgb", "60,60,60", "--out", path.join(out, "orange")], { cwd: ROOT, stdio: "inherit" });
  orangeRims = path.join(out, "orange", "pipe.jpg");
  fs.mkdirSync(SHOTS, { recursive: true });
  context = await browser.newContext({ viewport: { width: 1280, height: 800 }, permissions: ["clipboard-read", "clipboard-write"] });
  page = await context.newPage();
  page.on("console", (m) => { if (m.type() === "error") console.log("[page]", m.text()); });
  page.on("pageerror", (e) => console.log("[page error]", e.message));
});

test.afterAll(async () => {
  await context?.close();
});

const pins = () => page.locator(".here .ov-layer [data-k]");
const viewBox = async () => (await page.locator(".here .photo-svg").getAttribute("viewBox"))!.split(" ").map(Number);
const timings = () => page.evaluate(() => (window as unknown as DesktopWindow).desktop.timings());

/** The scripts the page has loaded so far. */
async function scripts(): Promise<{ name: string; bytes: number }[]> {
  return page.evaluate(() => performance.getEntriesByType("resource")
    .filter((e) => /\.js(\?|$)/.test(e.name))
    .map((e) => ({ name: new URL(e.name).pathname, bytes: (e as PerformanceResourceTiming).decodedBodySize })));
}

async function center(locator: ReturnType<Page["locator"]>): Promise<{ x: number; y: number }> {
  const b = (await locator.boundingBox())!;
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

async function pinPositions(): Promise<Point[]> {
  return page.evaluate(() => [...document.querySelectorAll<SVGGraphicsElement>(".here .ov-layer [data-k]")]
    .sort((a, b) => Number(a.dataset.k) - Number(b.dataset.k))
    .map((c): [number, number] => [Number(c.getAttribute("cx")), Number(c.getAttribute("cy"))]));
}

/** A file dropped on the page, as the browser delivers a drag from the desktop. */
async function drop(name: string, bytes: Buffer, type: string): Promise<void> {
  await page.evaluate(([name, b64, type]) => {
    const data = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    dt.items.add(new File([data], name, { type }));
    for (const kind of ["dragenter", "dragover", "drop"]) {
      document.querySelector("main")!.dispatchEvent(new DragEvent(kind, { dataTransfer: dt, bubbles: true, cancelable: true }));
    }
  }, [name, bytes.toString("base64"), type] as const);
}

test("opens without loading any of the measuring engine", async () => {
  await page.goto("./");
  await expect(page.locator("#link-text")).not.toHaveText("Starting…");
  await page.waitForLoadState("networkidle");
  const js = await scripts();
  const all = await page.evaluate(() => performance.getEntriesByType("resource").map((e) => new URL(e.name).pathname));
  expect(all.filter((n) => /\.wasm|worker|engine|libheif/.test(n))).toEqual([]);
  // The chain presets (1 KB) are read, for the chain drawn in the header.
  await expect(page.locator("#chain-mark svg")).toHaveCount(1);
  jsAtOpen = new Set(js.map((s) => s.name));
  // Nor does any of it carry the engine's code: the core client (which makes
  // the worker), the photo editor and the phone's measuring logic come in here.ts's chunks.
  for (const { name } of js) {
    const text = await (await page.request.get(name)).text();
    expect(text, name).not.toMatch(/new Worker|the measuring engine was restarted|pointercancel/);
  }
  // The site is served without the headers for cross-origin isolation (COOP and
  // COEP), and so is `vite preview`: everything here runs without it.
  expect(await page.evaluate(() => self.crossOriginIsolated)).toBe(false);
  await expect(page.locator("#pick-label")).toContainText("Measure a photo");     // the one way in, besides dropping a photo
  log(`at open: ${js.length} scripts, ${kib(js.reduce((n, s) => n + s.bytes, 0))} (${js.map((s) => path.basename(s.name)).join(", ")})`);
});

test("Measure a photo can be reached with the keyboard", async () => {
  await page.locator("#pick").focus();
  await expect(page.locator("#pick")).toBeFocused();
  expect(await page.locator("#pick").evaluate((el) => getComputedStyle(el.parentElement!).outlineStyle)).toBe("solid");
});

test("a picked photo: the pins as native Python finds them", async () => {
  const t0 = Date.now();
  await page.setInputFiles("#pick", pipe.photo);
  // The engine has nothing to load: no progress to show.
  await expect(page.locator(".tile.draft")).toHaveAttribute("aria-label", /^pipe\.jpg, not added/);
  await expect(pins()).toHaveCount(13, { timeout: 180_000 });
  await expect(page.locator(".here .engine")).toBeHidden();
  const wall = Date.now() - t0;
  const t = (await timings()).at(-1)!;
  const px = await pinPositions();
  const worst = Math.max(...px.map((p, i) => Math.hypot(p[0] - pipe.pins_px[i]![0], p[1] - pipe.pins_px[i]![1])));
  expect(worst).toBeLessThan(PX_TOLERANCE);
  await expect(page.locator(".here [data-out=status]")).toHaveText(/^Measured \d+ points\.$/);
  await expect(page.locator(".here .nums")).toContainText("13 of 13");
  await expect(page.locator(".here [data-here=add]")).toBeEnabled();
  const js = await scripts();
  const later = js.filter((s) => !jsAtOpen.has(s.name));
  log(`photo to pins: ${(t.sinceDrop / 1000).toFixed(1)} s from the pick (engine load included; ${(wall / 1000).toFixed(1)} s in the test),`,
      `of which measuring ${(t.ms / 1000).toFixed(2)} s; pins ${worst.toFixed(3)} px from native`);
  log(`once the engine is needed: ${later.length} more scripts, ${kib(later.reduce((n, s) => n + s.bytes, 0))}`,
      `(${later.map((s) => path.basename(s.name)).join(", ")})`);
  expect(later.some((s) => /libheif/.test(s.name))).toBe(false);    // a JPEG needs no HEIC decoder
});

test("the mouse: a click removes a pin and Undo brings it back; the wheel zooms and a drag pans, adding nothing", async () => {
  const before = await viewBox();
  await page.mouse.click(...Object.values(await center(page.locator('.here .ov-layer [data-k="5"]'))) as [number, number]);
  await expect(pins()).toHaveCount(12);
  await expect(page.locator(".here .ov-removed")).toHaveCount(1);
  await expect(page.locator(".here .nums")).toContainText("12 of 13");
  expect(await viewBox()).toEqual(before);           // an edit keeps the view
  const removed = (await timings()).at(-1)!.ms;
  await page.mouse.move(5, 400);
  await page.screenshot({ path: path.join(SHOTS, "measure-here-editing-light.png") });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.screenshot({ path: path.join(SHOTS, "measure-here-editing-dark.png") });
  await page.emulateMedia({ colorScheme: "light" });
  await page.getByRole("button", { name: "Undo the last pin change" }).click();
  await expect(pins()).toHaveCount(13);
  await expect(page.locator(".here .ov-removed")).toHaveCount(0);

  const c = await center(page.locator(".here .photo-svg"));
  await page.mouse.move(c.x, c.y);
  await page.mouse.wheel(0, -400);
  await expect.poll(async () => (await viewBox())[2]).toBeLessThan(before[2]! * 0.8);
  const zoomed = await viewBox();
  await page.mouse.move(c.x, c.y);
  await page.mouse.down();
  await page.mouse.move(c.x + 60, c.y + 30, { steps: 6 });
  await page.mouse.move(c.x + 120, c.y + 60, { steps: 6 });
  await page.mouse.up();
  const panned = await viewBox();
  expect(panned[0]).toBeLessThan(zoomed[0]!);
  expect(panned[2]).toBeCloseTo(zoomed[2]!, 3);
  // Scrolling down over the photo zooms out: it never scrolls the page to the settings under the tool.
  await page.mouse.move(c.x, c.y);
  await page.mouse.wheel(0, 300);
  await expect.poll(async () => (await viewBox())[2]).toBeGreaterThan(panned[2]!);
  expect(await page.evaluate(() => scrollY)).toBe(0);
  // While the photo is open its settings are beside it, and not under Advanced too.
  const advanced = page.locator('[data-fold="chain-more"]');
  await advanced.locator("summary").click();
  await expect(advanced).toContainText("These settings are beside the photo you're measuring.");
  await expect(page.locator("#columns [data-set]")).toHaveCount(0);
  await advanced.locator("summary").click();
  await page.evaluate(() => scrollTo(0, 0));
  await page.waitForTimeout(300);
  await expect(pins()).toHaveCount(13);
  await expect(page.locator(".here .ov-hand, .here .ov-mine, .here .ov-removed")).toHaveCount(0);

  // A click on empty photo adds a pin by hand; Reset takes it away.
  await page.getByRole("button", { name: "Fit the chain to the view" }).click();
  const box = (await page.locator(".here .photo-svg").boundingBox())!;
  await page.mouse.click(box.x + 24, box.y + 24);
  await expect(page.locator(".here .ov-hand, .here .ov-mine")).toHaveCount(1);
  await page.getByRole("button", { name: "Remove all pin changes" }).click();
  await expect(page.locator(".here .ov-hand, .here .ov-mine")).toHaveCount(0);
  await expect(pins()).toHaveCount(13);
  log(`re-measure after a click: ${removed} ms`);
});

test("the object side: Swap side, to the other side and back (no Inside/Outside keys, no clicking its side)", async () => {
  const swap = page.getByRole("button", { name: "Swap the curve to the other side of the chain" });
  const side = page.locator(".here .cell", { hasText: "Curve" }).locator(".s");
  await expect(page.getByRole("button", { name: "Inside", exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Outside", exact: true })).toHaveCount(0);
  await expect(swap).toBeVisible();
  const before = (await side.textContent())!;
  expect(before).toMatch(/object on the (inside|outside)/);
  const other = before.includes("inside") ? "object on the outside" : "object on the inside";
  await swap.click();
  await expect(side).toHaveText(other);
  await expect(swap).toBeEnabled();
  await swap.click();
  await expect(side).toHaveText(before);
  await expect(pins()).toHaveCount(13);
});

test("Add to the list: marked as measured here, Python's table on the clipboard, and the files", async () => {
  await page.locator(".here [data-here=add]").click();
  await expect(page.locator(".here")).toHaveCount(0);
  await expect(page.locator(".tile.draft")).toHaveCount(0);
  const item = page.locator(".tile[data-id]").first();
  // The tile is only the drawing: its photo's name and time in the tooltip, no name over it until one is given.
  await expect(item).toHaveAttribute("title", /^pipe\.jpg · /);
  await expect(item.locator(".tl")).toHaveCount(0);
  await expect(item).toHaveAttribute("aria-current", "true");
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  await expect(page.locator(".view .nm")).toHaveCount(0);
  await expect(page.locator(".view .tag")).toHaveText("OK");
  await expect(page.locator(".read .spec")).toContainText("on this computer");
  await expect(page.locator(".read .spec")).toContainText("pipe.jpg");
  // One list, nothing in it twice: no object side, no points count, no "from the photo".
  await expect(page.locator(".read .spec th")).not.toContainText(["Object", "Points"]);
  await page.locator('[data-act="copy"]').click();
  await expect(page.locator("#toast")).toContainText("Copied");
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  const rows = copied.trimEnd().split("\n"), native = pipe.tsv.trimEnd().split("\n");
  expect(rows[0]).toBe("x_mm\ty_mm");
  expect(rows.length).toBe(native.length);
  const worst = Math.max(...rows.slice(1).map((r, i) => {
    const [a, b] = [r.split("\t").map(Number), native[i + 1]!.split("\t").map(Number)];
    return Math.max(Math.abs(a[0]! - b[0]!), Math.abs(a[1]! - b[1]!));
  }));
  expect(worst).toBeLessThan(MM_TOLERANCE);
  // Every download in More exports (closed); with no CAD program picked, the DXF and SVG beside Copy points.
  await expect(page.locator("#exp a[data-kind]")).toHaveCount(6);
  await expect(page.locator(".more-exp")).not.toHaveAttribute("open", "");
  await expect(page.locator(".out .hints")).toHaveCount(0);
  await expect(page.locator(".main-exp .btn")).toHaveText(["DXF", "SVG 1:1"]);
  const download = page.waitForEvent("download");
  await page.locator('.main-exp a[data-kind="dxf"]').click();
  const dxf = await download;
  expect(dxf.suggestedFilename()).toBe("pipe-curve.dxf");
  expect(fs.readFileSync((await dxf.path())!, "utf8")).toContain("SPLINE");
  await page.screenshot({ path: path.join(SHOTS, "measured-here-light.png") });
  log(`clipboard table ${rows.length - 1} rows, worst ${worst.toFixed(4)} mm from native Python`);
});

/** The CAD column under the tool, and one program's heading in it. */
const cadColumn = () => page.locator('[data-col="cad"]');
const chip = (prog: string) => cadColumn().locator(`.chip[data-prog="${prog}"]`);
const steps = (prog: string) => cadColumn().locator(`details[data-fold="cad-${prog}"]`);

test("Into CAD at the first curve while nothing is picked: the CAD pick; Done ends it for good", async () => {
  // Add to the list's Copy points and download ended the panel: here it is again, at the first curve, nothing picked.
  await page.evaluate(() => localStorage.removeItem("splinelink-desktop:into-cad-done"));
  await page.reload();
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  const panel = page.locator(".into-cad");
  await expect(panel).toBeVisible();
  await expect(panel.locator("#into-cad-title")).toHaveText("Into CAD");
  await expect(panel.locator("p")).toHaveText("Pick the CAD software you use. Your choice sets which export buttons appear.");
  await expect(panel.locator(".chip")).toHaveText(["Fusion", "Onshape", "FreeCAD", "Blender", "SOLIDWORKS", "AutoCAD", "NX", "Creo",
    "Inkscape", "OpenSCAD"]);
  await expect(panel.locator('.chip[aria-pressed="true"]')).toHaveCount(0);
  await expect(panel.locator("details, a[download]")).toHaveCount(0);       // the install steps are in the CAD column
  // A program without an add-on: picked, the panel goes; the page stays at the curve.
  await panel.locator('.chip[data-prog="solidworks"]').click();
  await expect(panel).toHaveCount(0);
  await expect(page.locator('[data-cell="cad"]')).toHaveAttribute("aria-label", "CAD: SOLIDWORKS");
  await expect(page.locator(".copy")).toBeInViewport();
  // Unpicked in the column: the panel is back.
  await expect(chip("solidworks")).toHaveAttribute("aria-pressed", "true");
  await chip("solidworks").click();
  await expect(panel).toBeVisible();
  // One with an add-on: its install steps come into view.
  await panel.locator('.chip[data-prog="fusion"]').click();
  await expect(panel).toHaveCount(0);
  await expect(steps("fusion")).toHaveAttribute("open", "");
  await expect(steps("fusion").locator("summary")).toBeInViewport();
  await expect(steps("fusion").locator("h4")).toHaveText(["Once", "Each curve"]);
  await chip("fusion").click();
  await expect(chip("fusion")).toBeFocused();                 // the step comes back round the chips; the key pressed stays
  await expect(cadColumn().locator('.chip[aria-pressed="true"]')).toHaveCount(0);
  // Done ends it, for good.
  await panel.locator('[data-act="into-cad-done"]').click();
  await expect(panel).toHaveCount(0);
  await page.reload();
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  await expect(page.locator(".into-cad")).toHaveCount(0);
});

test("Swap side, Undo and Reset on a curve in the list; the star names it", async () => {
  const swap = page.getByRole("button", { name: "Swap side" });
  const undo = page.getByRole("button", { name: "Undo" }), reset = page.getByRole("button", { name: "Reset" });
  await expect(undo).toBeDisabled();
  await expect(reset).toBeDisabled();
  await expect(page.locator('#exp a[data-kind="csv"]')).toHaveCount(1);
  const measured = await page.locator('#exp a[data-kind="csv"]').evaluate(async (a: HTMLAnchorElement) => (await fetch(a.href)).text());
  await swap.click();
  await expect(swap).toHaveAttribute("aria-pressed", "true");
  // The files are made here from the other side's points; the JSON, the measurement of the side measured, goes.
  await expect(page.locator("#exp a[data-kind]")).toHaveCount(5);
  await expect(page.locator("#exp")).toContainText("The side was swapped on this computer, so there is no JSON file.");
  const other = await page.locator('#exp a[data-kind="csv"]').evaluate(async (a: HTMLAnchorElement) => (await fetch(a.href)).text());
  expect(other.split("\r\n").length).toBe(measured.split("\r\n").length);
  expect(other).not.toBe(measured);
  await page.screenshot({ path: path.join(SHOTS, "swapped-light.png") });
  // A reload keeps the swap; Undo takes it back, Reset too.
  await page.reload();
  await expect(page.getByRole("button", { name: "Swap side" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Swap side" }).click();          // swapped back
  await expect(page.locator("#exp a[data-kind]")).toHaveCount(6);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(page.getByRole("button", { name: "Swap side" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Reset" }).click();
  await expect(page.getByRole("button", { name: "Swap side" })).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByRole("button", { name: "Reset" })).toBeDisabled();
  expect(await page.locator('#exp a[data-kind="csv"]').evaluate(async (a: HTMLAnchorElement) => (await fetch(a.href)).text())).toBe(measured);

  // The star opens the name field beside it; the name then sits there and on the tile, and renames when clicked.
  await page.getByRole("button", { name: "Favorite" }).click();
  await page.getByRole("textbox", { name: "Name of the curve" }).fill("Pipe 1.5in");
  await page.keyboard.press("Enter");
  await expect(page.locator(".view .nm")).toHaveText("Pipe 1.5in");
  await expect(page.locator(".tile[data-id] .tl").first()).toHaveText("Pipe 1.5in");
  await expect(page.locator('#exp a[data-kind="dxf"]')).toHaveAttribute("download", "Pipe 1.5in-curve.dxf");
  await page.locator(".view .nm").click();
  await page.getByRole("textbox", { name: "Name of the curve" }).fill("Pipe");
  await page.keyboard.press("Enter");
  await expect(page.locator(".view .nm")).toHaveText("Pipe");
  // Un-starring clears the name, as on the phone.
  await page.getByRole("button", { name: "Favorite" }).click();
  await expect(page.locator(".view .nm")).toHaveCount(0);
  await expect(page.locator(".tile[data-id] .tl")).toHaveCount(0);
});

test("the CAD column: the Fusion add-in can be downloaded from its install steps, which picking Fusion opens", async () => {
  await chip("fusion").click();
  const addin = steps("fusion");
  await expect(addin).toHaveAttribute("open", "");
  const download = page.waitForEvent("download");
  await addin.locator("a[download]").click();
  const zip = await download;
  expect(zip.suggestedFilename()).toBe("splinelink-fusion-addin.zip");
  // The add-in folder as Fusion wants it: splinelink/ holding splinelink.py and its manifest.
  const listing = execFileSync("python3", ["-c",
    "import sys, zipfile; print('\\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))", (await zip.path())!]).toString();
  const files = listing.split("\n").filter(Boolean);
  expect(files.filter((f) => !f.includes("/resources/")).sort()).toEqual(
    ["splinelink/LICENSE", "splinelink/clipboard.py", "splinelink/curvedata.py", "splinelink/palette.py", "splinelink/palettedata.py",
      "splinelink/sketch.py", "splinelink/splinelink.manifest",
      "splinelink/splinelink.py", "splinelink/toolbar.py"]);
  // The toolbar icons, light and dark (web/scripts/icons.ts).
  for (const icon of ["splinelink", "paste-from-splinelink"])
    for (const f of ["16x16.png", "32x32.png", "32x32@2x.png", "64x64.png", "16x16-dark.png"])
      expect(files).toContain(`splinelink/resources/${icon}/${f}`);
  await chip("fusion").click();       // unpicked again for the tests after
});

test("the CAD column: the add-in's steps copy Fusion's add-ins folder, for this system or the other", async () => {
  await chip("fusion").click();
  const addin = steps("fusion");
  // Headless Chromium on Linux: not a Mac, so the Windows steps first.
  await expect(addin).toHaveAttribute("open", "");
  await expect(addin.locator("ol")).toContainText("Win+R");
  await addin.locator('[data-act="copy-path"]').click();
  await expect(page.locator("#toast")).toContainText("Folder path copied");
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe("%APPDATA%\\Autodesk\\Autodesk Fusion 360\\API\\AddIns");
  await addin.locator('[data-act="addin-os"]').click();
  await expect(addin.locator("ol")).toContainText("Go to Folder");
  await expect(addin.locator("code").first()).toHaveText("~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns");
  await addin.locator('[data-act="addin-os"]').click();
  await expect(addin.locator("ol")).toContainText("Win+R");
  await chip("fusion").click();       // unpicked again for the tests after
});

test("Copy as SVG and Copy as OpenSCAD: the curve for Inkscape and OpenSCAD", async () => {
  // In More exports, with nothing picked (the next test picks the programs that put them beside Copy points).
  await page.locator(".more-exp summary").click();
  await page.locator('.more-exp [data-act="copy-svg"]').click();
  await expect(page.locator("#toast")).toContainText("as SVG");
  const svg = await page.evaluate(() => navigator.clipboard.readText());
  expect(svg).toMatch(/^<svg xmlns="http:\/\/www.w3.org\/2000\/svg" width="[\d.]+mm" height="[\d.]+mm" viewBox="0 0 [\d. ]+">/);
  expect(svg).toMatch(/<path id="splinelink-curve" d="M [\d.]+ [\d.]+ C /);
  // Chromium offers image/svg+xml on the async clipboard: Inkscape reads that type.
  const types = await page.evaluate(async () => (await navigator.clipboard.read()).flatMap((i) => [...i.types]));
  log(`Copy as SVG: clipboard types ${types.join(", ")}`);
  expect(types).toEqual(expect.arrayContaining(["text/plain", "image/svg+xml"]));
  await page.locator('.more-exp [data-act="copy-scad"]').click();
  await expect(page.locator("#toast")).toContainText("OpenSCAD");
  const scad = await page.evaluate(() => navigator.clipboard.readText());
  expect(scad).toMatch(/^splinelink_points = \[\[/m);
  expect(scad).toMatch(/^splinelink_curve = \[\[/m);
  expect(scad).toMatch(/^splinelink_line\(\);$/m);
  await page.locator(".more-exp summary").click();         // closed again for the tests after
});

test("a sharp corner marked on the drawing: the SVG and DXF have it, there is no Fusion CSV, and the note says what the JSON holds", async () => {
  const link = (kind: string) => page.locator(`#exp a[data-kind="${kind}"], .out a[data-kind="${kind}"]`).first();
  const smooth = await link("svg").evaluate(async (a) => (await fetch((a as HTMLAnchorElement).href)).text());
  const corner = page.locator('.view [data-act="corner"]').nth(5);
  await corner.dispatchEvent("click");
  await expect(page.locator(".out")).toContainText("The curve has sharp corners, so there is no Fusion CSV. That file can only hold one smooth spline."
    + " The JSON holds the measurement without the sharp corners.");
  const sharp = await link("svg").evaluate(async (a) => (await fetch((a as HTMLAnchorElement).href)).text());
  expect(sharp).toMatch(/^<svg [^>]*width="[\d.]+mm"/);
  expect(sharp).not.toBe(smooth);
  await expect(link("dxf")).toHaveCount(1);
  await expect(page.locator('a[data-kind="fusion_csv"]')).toHaveCount(0);
  await page.locator('.view [data-act="corner"]').nth(5).dispatchEvent("click");
  await expect(page.locator(".out")).not.toContainText("sharp corners, so");
});

test("the CAD programs picked choose the hints and exports beside Copy points; More exports has every one", async () => {
  const hints = page.locator(".out .hints li"), main = page.locator(".main-exp .btn"), more = page.locator(".more-exp");
  const toggle = async (...progs: string[]) => {
    for (const p of progs) await chip(p).click();
  };
  // Nothing picked: no hints, the DXF and SVG beside Copy points. More exports, opened, stays open as the pick changes.
  await expect(hints).toHaveCount(0);
  await expect(main).toHaveText(["DXF", "SVG 1:1"]);
  await more.locator("summary").click();
  await toggle("fusion", "openscad");
  await expect(more).toHaveAttribute("open", "");
  // Fusion and OpenSCAD: their hints, in the programs' order, and Copy as OpenSCAD beside the DXF and SVG (not Copy as SVG).
  await expect(hints).toHaveCount(2);
  await expect(page.locator('.out .hints li[data-hint="fusion"]')).toHaveText("Click Copy points. In Fusion, choose Insert → Paste from splinelink. "
    + "You can also pair the splinelink add-in with your phone, and each curve goes straight into the open sketch.");
  await expect(page.locator('.out .hints li[data-hint="openscad"]')).toHaveText("Click Copy as OpenSCAD. In OpenSCAD, paste the curve into your file.");
  await expect(main).toHaveText(["DXF", "SVG 1:1", "Copy as OpenSCAD"]);
  await expect(page.locator('.main-exp [data-act="copy-svg"]')).toHaveCount(0);
  await page.locator('.main-exp [data-act="copy-scad"]').click();
  await expect(page.locator("#toast")).toContainText("OpenSCAD");
  expect(await page.evaluate(() => navigator.clipboard.readText())).toMatch(/^splinelink_line\(\);$/m);
  // More exports has every one, whatever is picked.
  await expect(more.locator("a[data-kind]")).toHaveText(["DXF", "SVG 1:1", "CSV", "JSON", "Fusion CSV", "TSV"]);
  await expect(more.locator('[data-act="copy-svg"], [data-act="copy-scad"]')).toHaveCount(2);
  await page.screenshot({ path: path.join(SHOTS, "exports-picked-light.png") });
  await more.locator("summary").click();
  // Nothing picked again, for the tests after.
  await toggle("fusion", "openscad");
  await expect(hints).toHaveCount(0);
  await expect(main).toHaveText(["DXF", "SVG 1:1"]);
});

test("the CAD column: the Onshape feature, and the FreeCAD and Blender add-ons as their programs want them", async () => {
  const progs = ["onshape", "freecad", "blender"] as const;
  for (const k of progs) {
    await chip(k).click();
    await expect(steps(k)).toHaveAttribute("open", "");    // their steps, open at once
  }
  const zipFiles = async (prog: string, link: string) => {
    const download = page.waitForEvent("download");
    await steps(prog).locator(`a[href="${link}"]`).click();
    const file = await download;
    expect(file.suggestedFilename()).toBe(link);
    return execFileSync("python3", ["-c",
      "import sys, zipfile; print('\\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))", (await file.path())!]).toString().split("\n").filter(Boolean);
  };
  // FreeCAD: a splinelink folder for its Mod folder. Blender: the manifest at the zip's top, as an extension has it.
  expect(await zipFiles("freecad", "splinelink-freecad-addon.zip")).toEqual(expect.arrayContaining(["splinelink/InitGui.py", "splinelink/package.xml",
    "splinelink/splinelinkfc/sketch.py", "splinelink/splinelinkfc/curvedata.py"]));
  expect(await zipFiles("blender", "splinelink-blender-extension.zip")).toEqual(expect.arrayContaining(["blender_manifest.toml", "__init__.py",
    "curvedata.py", "geometry.py"]));
  const download = page.waitForEvent("download");
  await steps("onshape").locator('a[href="splinelink-onshape.fs"]').click();
  const feature = await download;
  expect(fs.readFileSync((await feature.path())!, "utf8")).toMatch(/^FeatureScript \d+;/);
  for (const k of progs) await chip(k).click();      // unpicked again for the tests after
  await expect(cadColumn().locator('.chip[aria-pressed="true"]')).toHaveCount(0);
});

test("a reload keeps the curve and its mark", async () => {
  await page.reload();
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  await expect(page.locator(".read .spec")).toContainText("on this computer");
});

test("dropped files: one that is not a photo, and a photo with too few pins, show the core's message as is", async () => {
  await drop("notes.txt", Buffer.from("shopping list"), "text/plain");
  await expect(page.locator(".here .problem")).toBeVisible({ timeout: 120_000 });
  await expect(page.locator(".here .problem b")).toHaveText("Couldn't read this photo.");
  await expect(page.locator(".here .problem .raw")).toContainText("notes.txt is not a photo");
  await expect(page.locator("#drop-hint")).toBeHidden();
  const notPhoto = (await timings()).at(-1)!;

  await drop("crop.jpg", fs.readFileSync(broken), "image/jpeg");
  await expect(page.locator("#toast")).toContainText("notes.txt wasn't added.");
  await expect(page.locator(".here .problem .raw")).toContainText("taking the perspective out needs at least", { timeout: 60_000 });
  await expect(page.locator(".here .problem b")).toContainText("pins in a row");
  await expect(page.locator(".here .problem .advice")).toContainText("click each pin");
  await expect(page.locator(".here .ov-unused").first()).toBeVisible();
  await expect(page.locator(".here [data-here=add]")).toBeDisabled();
  const crop = (await timings()).at(-1)!;
  await page.screenshot({ path: path.join(SHOTS, "measure-here-error-light.png") });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.screenshot({ path: path.join(SHOTS, "measure-here-error-dark.png") });
  await page.emulateMedia({ colorScheme: "light" });

  // A curve picked from the list leaves the photo where it is; Discard drops it.
  await page.locator(".tile[data-id]").first().click();
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  await page.locator(".tile.draft").click();
  await expect(page.locator(".here .problem .raw")).toContainText("taking the perspective out");
  await page.getByRole("button", { name: "Discard" }).click();
  await expect(page.locator(".tile.draft")).toHaveCount(0);
  await expect(page.locator(".view")).toHaveAttribute("aria-label", "pipe.jpg");
  log(`drop to answer: not a photo ${notPhoto.sinceDrop} ms (the engine loading again after the reload),`,
      `then a cropped photo ${crop.sinceDrop} ms (engine loaded)`);
});

test("Colours: orange rims on off-white links are not found in gray; Find colours finds them through blue", async () => {
  const colours = page.locator(".here [data-field=colours]");
  await page.goto("./");
  await page.setInputFiles("#pick", orangeRims);
  await expect(page.locator(".here .problem .raw")).toContainText("need the whole chain in view", { timeout: 120_000 });
  await expect(colours).toHaveValue("light");
  await expect(page.locator(".here [data-out=colours-other]")).toBeHidden();
  await colours.selectOption("dark");
  await expect(page.locator(".here .problem .raw")).toContainText("pins in a row", { timeout: 120_000 });     // gray: two rims of 13
  await page.locator(".here .read [data-here=find]").click();
  await expect(pins()).toHaveCount(13, { timeout: 180_000 });
  await expect(page.locator(".here .nums")).toContainText("13 of 13");
  await expect(colours).toHaveValue("orange");
  await expect(page.locator(".here [data-here=add]")).toBeEnabled();
  await page.screenshot({ path: path.join(SHOTS, "measure-here-blue-channel.png") });
  // Other shows Rims and Channel themselves.
  await colours.selectOption("other");
  await expect(page.locator(".here [data-field=channel]")).toHaveValue("b");
  await expect(page.locator(".here [data-field=shade]")).toHaveValue("dark");
  // Back to light rims in gray for what follows.
  await colours.selectOption("light");
  await expect(page.locator(".here .problem .raw")).toContainText("need the whole chain in view", { timeout: 120_000 });
  await page.getByRole("button", { name: "Discard" }).click();
  await page.goto("./");
  await page.setInputFiles("#pick", pipe.photo);
  await expect(pins()).toHaveCount(13, { timeout: 120_000 });
  await expect(colours).toHaveValue("light");
  await page.getByRole("button", { name: "Discard" }).click();
});

test("a chain card's link: Measure a photo uses its chain, and offers the presets beside it", async () => {
  const chainStyle = page.locator(".here [data-field=chain]");
  await page.goto("./#cal=1;base=snap;p=13.2;k=t");
  await expect(page.locator("#toast")).toContainText("Calibrated snap-fit chain set up · pitch 13.2 mm. Photos measured on this computer use this chain.");
  await expect(page).toHaveURL(/\/$/);
  await page.setInputFiles("#pick", pipe.photo);
  await expect(pins()).toHaveCount(13, { timeout: 120_000 });
  await expect(chainStyle.locator("option:checked")).toHaveText("Calibrated snap-fit chain · pitch 13.2 mm");
  await expect(chainStyle.locator("option")).toHaveText(["Snap-fit chain", "O-ring chain", "Calibrated snap-fit chain · pitch 13.2 mm"]);
  // A damaged link says so, and changes nothing.
  await page.goto("./#cal=1;base=snap;p=13.3;k=t");
  await expect(page.locator("#toast")).toContainText("splinelink couldn't read this chain card.");
  // Back to the preset for what follows.
  await page.setInputFiles("#pick", pipe.photo);
  await expect(pins()).toHaveCount(13, { timeout: 120_000 });
  await chainStyle.selectOption("snap");
  await expect(pins()).toHaveCount(13, { timeout: 120_000 });
  await page.getByRole("button", { name: "Discard" }).click();
  await page.goto("./");
});

test("a HEIC photo, which Chromium cannot decode, is drawn from the engine's copy under its pins", async () => {
  const t0 = Date.now();
  await page.setInputFiles("#pick", heic.photo);
  await expect(pins()).toHaveCount(13, { timeout: 60_000 });
  const image = page.locator(".here .photo-svg image");
  await expect(image).toHaveAttribute("href", /^blob:/, { timeout: 30_000 });
  const ms = Date.now() - t0;
  // Drawn over the photo's own pixels, upright, as the pins are.
  await expect(image).toHaveAttribute("width", "4000");
  await expect(image).toHaveAttribute("height", "3000");
  const shown = await image.evaluate(async (el) => {
    const img = await createImageBitmap(await (await fetch(el.getAttribute("href")!)).blob());
    return [img.width, img.height];
  });
  expect(shown).toEqual([2560, 1920]);                      // the pages' own preview size
  await expect.poll(async () => (await spreads(page, ".here .photo-svg image"))?.most ?? Infinity).toBeLessThanOrEqual(4);  // grey, as here
  await page.screenshot({ path: path.join(SHOTS, "heic.png") });
  log(`HEIC: pins and the photo under them ${(ms / 1000).toFixed(1)} s after the pick`);
  await page.getByRole("button", { name: "Discard" }).click();
  await expect(page.locator(".tile.draft")).toHaveCount(0);
});

test("a photo measured here is shown grey (the curve and pins stand out); the core reads the original", async () => {
  await drop("colour.jpg", await colourJpeg(page), "image/jpeg");
  await expect(page.locator(".here .photo-svg image")).toHaveAttribute("href", /^blob:/, { timeout: 60_000 });
  await expect.poll(async () => (await spreads(page, ".here .photo-svg image"))?.most ?? Infinity).toBeLessThanOrEqual(4);
  await page.getByRole("button", { name: "Discard" }).click();
  await expect(page.locator(".tile.draft")).toHaveCount(0);
});

