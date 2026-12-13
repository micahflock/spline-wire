// The phone-capabilities spike page (spikes/phone-capabilities/, S2 and S3 in docs/web-build.md)
// in desktop Chromium, served as it is in the repository (a static page, no build) by a server of
// its own on every interface, so that it can also be opened over plain HTTP at a non-loopback
// address (not a secure context). Test photos are made at run time (the repo's `splinelink synth`
// plus Pillow-made files), the Python code says what it reads from each, and the page's report is
// compared with it. The camera parts use Chromium's fake camera. Every check runs (soft
// assertions) and the failures are listed together, as the spike's own check did.

import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { networkInterfaces, tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices, expect, test, type Browser, type Page } from "@playwright/test";

const SPIKE = fileURLToPath(new URL("../spikes/phone-capabilities", import.meta.url));
const REPO = resolve(SPIKE, "../../..");

function check(cond: boolean, what: string, detail?: unknown): void {
  expect.soft(cond, what + (detail !== undefined ? "  -> " + JSON.stringify(detail) : "")).toBe(true);
}
const close = (a: number | null | undefined, b: number | null | undefined, tol = 1e-3) =>
  a != null && b != null && Math.abs(a - b) <= tol;

// ---------- fixtures ----------
const FIXTURE_PY = String.raw`
import json, struct, sys
from pathlib import Path
from PIL import Image
from splinelink.camera import focal_px_from_exif, EXIF_IFD
from splinelink.process import photo_info

out = Path(sys.argv[1])

def rich_exif():
    ex = Image.Exif()
    ex[0x010F] = "TestMake"; ex[0x0110] = "Test Phone 1"; ex[0x0112] = 6; ex[0x0131] = "17.1"
    sub = ex.get_ifd(EXIF_IFD)
    from PIL.TiffImagePlugin import IFDRational
    sub[0x920A] = IFDRational(57, 10); sub[0xA405] = 26; sub[0xA434] = "back camera 5.7mm f/1.6"
    sub[0xA002] = 800; sub[0xA003] = 600; sub[0x9003] = "2026:11:17 10:20:30"
    sub[0x829A] = IFDRational(1, 120)
    gps = ex.get_ifd(0x8825); gps[1] = "N"; gps[2] = (IFDRational(52), IFDRational(31), IFDRational(0))
    return ex

# a big-endian ("MM", as iPhones write) TIFF/EXIF block built by hand
def tiff_mm(ifd0, exif, gps):
    TYPES = {"A": 2, "H": 3, "L": 4, "R": 5}
    def encode(t, v):
        if t == "A": b = v.encode() + b"\0"; return b, len(b)
        if t == "H": return struct.pack(">H", v), 1
        if t == "L": return struct.pack(">L", v), 1
        if t == "R": return struct.pack(">LL", *v), 1
    def ifd_size(d): return 2 + 12 * len(d) + 4
    def data_size(d): return sum(len(encode(t, v)[0]) for t, v in d.values() if len(encode(t, v)[0]) > 4)
    o0 = 8
    oe = o0 + ifd_size(ifd0) + 12 * 2 + data_size(ifd0)
    og = oe + ifd_size(exif) + data_size(exif)
    ifd0 = dict(ifd0); ifd0[0x8769] = ("L", oe); ifd0[0x8825] = ("L", og)
    oe = o0 + ifd_size(ifd0) + data_size(ifd0)
    og = oe + ifd_size(exif) + data_size(exif)
    ifd0[0x8769] = ("L", oe); ifd0[0x8825] = ("L", og)
    blob = bytearray(b"MM\0*" + struct.pack(">L", o0))
    for d, start in ((ifd0, o0), (exif, oe), (gps, og)):
        assert len(blob) == start
        data_at = start + ifd_size(d); entries = b""; data = b""
        for tag in sorted(d):
            t, v = d[tag]; b, count = encode(t, v)
            if t == "A": count = len(b)
            if len(b) <= 4: val = b.ljust(4, b"\0")
            else: val = struct.pack(">L", data_at + len(data)); data += b
            entries += struct.pack(">HHL", tag, TYPES[t], count) + val
        blob += struct.pack(">H", len(d)) + entries + b"\0\0\0\0" + data
    return bytes(blob)

MM = tiff_mm(
    {0x010F: ("A", "BigEndianMake"), 0x0110: ("A", "BE Phone"), 0x0112: ("H", 1)},
    {0x920A: ("R", (6860, 1000)), 0xA405: ("H", 24), 0xA434: ("A", "main camera 6.86mm"),
     0x829A: ("R", (1, 60)), 0x9003: ("A", "2026:11:17 11:00:00"), 0xA002: ("L", 640), 0xA003: ("L", 480)},
    {0x0001: ("A", "N")})

im = Image.new("RGB", (800, 600), (120, 160, 200))
im.save(out / "rich-le.jpg", quality=90, exif=rich_exif())
Image.new("RGB", (640, 480), (90, 90, 90)).save(out / "rich-be.jpg", quality=90, exif=b"Exif\0\0" + MM)
Image.new("RGB", (640, 480), (200, 100, 50)).save(out / "no-exif.jpg", quality=90)
Image.new("RGB", (64, 48), (0, 200, 0)).save(out / "image.png")
(out / "notes.txt").write_text("not a photo\n")
heic_ok = False
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    Image.new("RGB", (512, 384), (30, 60, 90)).save(out / "photo.heic", exif=rich_exif())
    heic_ok = True
except Exception as e:
    print("no HEIC fixture:", e, file=sys.stderr)

def expected(p):
    with Image.open(p) as im:
        ex = im.getexif(); sub = ex.get_ifd(EXIF_IFD); gps = ex.get_ifd(0x8825)
        g = lambda tag: sub.get(tag, ex.get(tag))
        num = lambda v: None if v is None else float(v)
        return {
            "size": f"{im.size[0]}x{im.size[1]}", "format": im.format,
            "focal_px": focal_px_from_exif(im), "info": photo_info(p),
            "Make": g(0x010F), "Model": g(0x0110), "Orientation": g(0x0112),
            "LensModel": g(0xA434), "FocalLength": num(g(0x920A)), "FocalLengthIn35mmFilm": num(g(0xA405)),
            "PixelXDimension": g(0xA002), "PixelYDimension": g(0xA003),
            "DateTimeOriginal": g(0x9003), "ExposureTime": num(g(0x829A)), "gps_present": len(gps) > 0,
            "has_exif": len(ex) > 0,
        }

names = ["synth.jpg", "rich-le.jpg", "rich-be.jpg", "no-exif.jpg", "image.png"] + (["photo.heic"] if heic_ok else [])
print(json.dumps({n: expected(out / n) for n in names}, default=str))
`;

/** What Python reads from a test photo. */
type Expected = Record<string, unknown> & {
  size: string;
  focal_px: number | null;
  info: { focal_35mm: number | null };
  gps_present: boolean;
  has_exif: boolean;
};

async function makeFixtures(dir: string): Promise<Record<string, Expected>> {
  execFileSync("uv", ["run", "--quiet", "splinelink", "synth", "--shape", "pipe", "--size", "1600x1200", "--out", dir],
    { cwd: REPO, stdio: ["ignore", "ignore", "inherit"] });
  execFileSync("mv", [join(dir, "pipe.jpg"), join(dir, "synth.jpg")]);
  await writeFile(join(dir, "fixtures.py"), FIXTURE_PY);
  const out = execFileSync("uv", ["run", "--quiet", "python", join(dir, "fixtures.py"), dir],
    { cwd: REPO, stdio: ["ignore", "pipe", "inherit"] });
  return JSON.parse(out.toString()) as Record<string, Expected>;
}

// ---------- what the page reports (window.__spike.report) ----------
type Photo = {
  route: string; stored_size: string; format: string; exif_status: string; exif_byte_order?: string;
  focal: { focal_px?: number | null; focal_35mm?: number | null };
  exif?: Record<string, unknown> | null; gps_present?: boolean;
  decode?: string; error?: string; decoded_size?: string; bytes: number; menu_choice?: string;
};
type Report = {
  s2_photos: Photo[];
  errors: { error: string }[];
  s3: {
    devices: { label: string }[];
    capabilities?: { width?: { max: number } };
    settings?: { width: number };
    ladder: { requested: string; delivered?: string; error?: string; measured_fps: number }[];
    image_capture: { available?: boolean; photoCapabilities?: { imageWidth?: unknown }; photoCapabilities_error?: unknown };
    fov: { frame?: { size: string }; still?: { size: string }; match_percent?: number };
  };
};
type SpikeWindow = { __spike: { report: Report } };
const report = (page: Page) => page.evaluate(() => (window as unknown as SpikeWindow).__spike.report);

async function waitPhotos(page: Page, n: number): Promise<Photo[]> {
  await page.waitForFunction((n) => (window as unknown as SpikeWindow).__spike.report.s2_photos.length >= n, n, { timeout: 20000 });
  return (await report(page)).s2_photos;
}

// ---------- static server ----------
const TYPES: Record<string, string> = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".md": "text/plain" };
function serve(): Promise<Server> {
  const server = createServer(async (req, res) => {
    const path = decodeURIComponent(new URL(req.url ?? "/", "http://x").pathname);
    const file = join(SPIKE, path.endsWith("/") ? path + "index.html" : path);
    if (!file.startsWith(SPIKE)) { res.writeHead(403).end(); return; }
    try { const body = await readFile(file); res.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" }).end(body); }
    catch { res.writeHead(404).end("not found"); }
  });
  return new Promise((r) => server.listen(0, "0.0.0.0", () => r(server)));
}

let dir: string, server: Server, port: number, URL0: string, exp: Record<string, Expected>, browser: Browser;

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), "phone-cap-"));
  server = await serve();
  port = (server.address() as AddressInfo).port;
  URL0 = `http://localhost:${port}/`;
  exp = await makeFixtures(dir);
  browser = await chromium.launch({ args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] });
});

test.afterAll(async () => {
  await browser?.close();
  server?.close();
  if (dir) await rm(dir, { recursive: true, force: true });
});

test("the spike page: EXIF as Python reads it, every input route, the fake camera, the report", async () => {
  const ctx = await browser.newContext();
  await ctx.grantPermissions(["camera", "clipboard-read", "clipboard-write"], { origin: URL0.slice(0, -1) });
  const page = await ctx.newPage();
  const pageErrors: string[] = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  await page.goto(URL0);
  let n = 0;

  await test.step("S2: EXIF parsing vs the Python code", async () => {
    for (const [name, e] of Object.entries(exp)) {
      await page.setInputFiles("#in-library", join(dir, name));
      const photos = await waitPhotos(page, ++n);
      const got = photos[n - 1]!;
      const at = (what: string) => `${name}: ${what}`;
      check(got.route === "library", at("route recorded"), got.route);
      check(got.stored_size === e.size, at(`stored size ${e.size}`), got.stored_size);
      if (e.focal_px == null) {
        check(got.focal.focal_px == null, at("no focal_px (as Python)"), got.focal);
      } else {
        check(close(got.focal.focal_px, e.focal_px, 1e-3), at(`focal_px ${e.focal_px.toFixed(3)} matches Python`), got.focal.focal_px);
        check(close(got.focal.focal_35mm, e.info.focal_35mm), at(`focal_35mm ${e.info.focal_35mm} matches photo_info`), got.focal.focal_35mm);
      }
      if (e.has_exif) {
        const exif = got.exif ?? {};
        // pillow-heif moves a HEIC's rotation into the HEIF container and reports Orientation 1;
        // the page reads the EXIF bytes, which still say 6
        const keys = ["Make", "Model", "Orientation", "LensModel", "PixelXDimension", "PixelYDimension", "DateTimeOriginal"]
          .filter((k) => !(k === "Orientation" && name.endsWith(".heic")));
        for (const k of keys) {
          const v = e[k];
          const want = v == null ? null : (typeof v === "string" ? v.replace(/\0/g, "").trim() : v);
          check(String(exif[k]) === String(want), at(`${k} = ${want}`), exif[k]);
        }
        for (const k of ["FocalLength", "FocalLengthIn35mmFilm", "ExposureTime"]) {
          const have = exif[k] == null ? null : parseFloat(String(exif[k]));
          const want = e[k] as number | null;
          check(want == null ? have == null : close(have, want, 1e-4 * Math.max(1, want)), at(`${k} = ${want}`), exif[k]);
        }
        check(got.gps_present === e.gps_present, at(`GPS present = ${e.gps_present}`), got.gps_present);
        check(!JSON.stringify(got).includes("52") || !e.gps_present || !JSON.stringify(got.exif).includes("52"), at("GPS values not shown"));
      } else {
        check(!got.exif, at("no EXIF reported"), got.exif_status);
      }
      if (name.endsWith(".heic")) check(/HEIC/.test(got.exif_status) && got.format.startsWith("HEIF"), at("HEIC said clearly"), got.exif_status);
      if (name === "no-exif.jpg") check(/no EXIF/.test(got.exif_status), at("says JPEG with no EXIF"), got.exif_status);
      if (name === "image.png") check(got.format === "PNG" && /no EXIF/.test(got.exif_status), at("PNG, no EXIF"), [got.format, got.exif_status]);
      if (name === "rich-be.jpg") check(/MM/.test(got.exif_byte_order ?? ""), at("big-endian EXIF parsed"), got.exif_byte_order);
    }
  });

  await test.step("other routes and a non-image file", async () => {
    await page.setInputFiles("#in-camera", join(dir, "synth.jpg"));
    let photos = await waitPhotos(page, ++n);
    let last = photos[n - 1]!;
    check(last.route === "camera" && close(last.focal.focal_px, exp["synth.jpg"]!.focal_px), "camera input route", last.route);
    await page.setInputFiles("#in-files", join(dir, "notes.txt"));
    photos = await waitPhotos(page, ++n);
    last = photos[n - 1]!;
    check(last.route === "files" && last.format === "unknown" && /could not decode/.test(last.decode || ""),
      "text file: unknown format, decode failure recorded", [last.format, last.decode]);
    await page.setInputFiles("#in-jpeg", join(dir, "rich-le.jpg"));
    photos = await waitPhotos(page, ++n);
    check(photos[n - 1]!.route === "jpeg", "JPEG-only route", photos[n - 1]!.route);
    await page.locator(".result select").first().selectOption("Photo Library");
    check((await report(page)).s2_photos[n - 1]!.menu_choice === "Photo Library", "menu choice recorded");
  });

  await test.step("S3: fake camera", async () => {
    await page.click("#btn-start");
    await page.waitForFunction(() => /Streaming \d+x\d+/.test(document.getElementById("stream-status")!.textContent ?? ""), null, { timeout: 15000 });
    const s3a = (await report(page)).s3;
    check(Array.isArray(s3a.devices) && s3a.devices.length > 0 && s3a.devices[0]!.label !== "(no label)", "devices listed with labels", s3a.devices);
    check((s3a.capabilities?.width?.max ?? 0) > 0, "track capabilities recorded", s3a.capabilities?.width);
    check(!!s3a.settings && s3a.settings.width > 0, "track settings recorded", s3a.settings);

    await page.click("#btn-ladder");
    await page.waitForFunction(() => !(document.getElementById("btn-ladder") as HTMLButtonElement).disabled, null, { timeout: 90000 });
    const ladder = (await report(page)).s3.ladder;
    console.log("   ladder: " + ladder.map((l) => `${l.requested} -> ${l.delivered || l.error} @ ${l.measured_fps}`).join("; "));
    check(ladder.length >= 6 && ladder.every((l) => /^\d+x\d+$/.test(l.delivered || "")), "every ladder step delivered a size", ladder);
    check(ladder.every((l) => l.measured_fps > 1), "frame rate measured on every step", ladder.map((l) => l.measured_fps));
    check(ladder.some((l) => l.delivered === "1920x1080"), "1920x1080 delivered when asked", ladder.map((l) => l.delivered));

    await page.click("#btn-photo-caps");
    await page.waitForFunction(() => {
      const ic = (window as unknown as SpikeWindow).__spike.report.s3.image_capture;
      return ic.photoCapabilities || ic.photoCapabilities_error;
    }, null, { timeout: 15000 });
    const ic = (await report(page)).s3.image_capture;
    check(ic.available === true && !!ic.photoCapabilities && !!ic.photoCapabilities.imageWidth, "getPhotoCapabilities recorded", ic);

    await page.click("#btn-takephoto");
    const photos = await waitPhotos(page, ++n);
    const tp = photos[n - 1]!;
    check(tp.route === "imagecapture" && /^\d+x\d+$/.test(tp.decoded_size || "") && tp.bytes > 0,
      `takePhoto blob analysed (${tp.decoded_size}, ${tp.bytes} B, ${tp.exif_status})`, tp);

    await page.click("#btn-grab");
    await page.waitForFunction(() => (window as unknown as SpikeWindow).__spike.report.s3.fov.frame, null, { timeout: 10000 });
    await page.click("#btn-still-ic");
    await page.waitForFunction(() => (window as unknown as SpikeWindow).__spike.report.s3.fov.still, null, { timeout: 20000 });
    n++;
    await page.locator("#ov-scale").fill("80");
    await page.click("#btn-fov-record");
    const fov = (await report(page)).s3.fov;
    check(/^\d+x\d+$/.test(fov.frame?.size ?? "") && /^\d+x\d+$/.test(fov.still?.size ?? "") && fov.match_percent === 80,
      `FOV frame ${fov.frame?.size} vs still ${fov.still?.size}, match recorded`, fov);
  });

  await test.step("the report", async () => {
    await page.fill("#device-note", "desktop test");
    await page.click("#btn-copy");
    await page.waitForFunction(() => /Copied/.test(document.getElementById("copy-status")!.textContent ?? ""), null, { timeout: 5000 });
    const clip = await page.evaluate(() => navigator.clipboard.readText());
    check(clip.includes("Phone: desktop test") && clip.includes("----- full JSON -----"), "Copy report puts the report on the clipboard");
    const json = JSON.parse(clip.split("----- full JSON -----\n")[1] ?? "null") as
      { s2_photos: unknown[]; environment: { secureContext: boolean; userAgent: string } } | null;
    check(json?.s2_photos.length === n && json.environment.secureContext === true && !!json.environment.userAgent,
      "report JSON parses and holds every photo + environment", json?.s2_photos.length);
    check(!pageErrors.length, "no uncaught page errors", pageErrors);
  });
  await ctx.close();
});

test("the spike page's failure paths: no ImageCapture, camera denied, not a secure context", async () => {
  await test.step("ImageCapture missing (as on iOS Safari)", async () => {
    const ctx = await browser.newContext();
    await ctx.addInitScript(() => { delete (window as { ImageCapture?: unknown }).ImageCapture; });
    const p = await ctx.newPage();
    await p.goto(URL0);
    await p.click("#btn-takephoto");
    const ph = await waitPhotos(p, 1);
    check(/ImageCapture is not available/.test(ph[0]!.error || ""), "no ImageCapture: recorded as such", ph[0]);
    await ctx.close();
  });

  await test.step("camera permission denied (headless Chromium cannot show a prompt, so the denial is simulated)", async () => {
    const ctx = await browser.newContext();
    await ctx.addInitScript(() => {
      navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("Permission denied", "NotAllowedError"));
    });
    const p = await ctx.newPage();
    await p.goto(URL0);
    await p.click("#btn-start");
    await p.waitForFunction(() => (window as unknown as SpikeWindow).__spike.report.errors.length > 0, null, { timeout: 20000 });
    const err = (await report(p)).errors;
    check(/NotAllowedError/.test(err[0]!.error), `permission denied recorded (${err[0]!.error})`, err);
    check(/NotAllowedError/.test(await p.innerHTML("#stream-status")), "denial shown on the page");
    await p.click("#btn-takephoto");
    const ph = await waitPhotos(p, 1);
    check(/camera could not be started/.test(ph[0]!.error || ""), "takePhoto without camera: recorded", ph[0]);
    await ctx.close();
  });

  await test.step("insecure context: plain http on a non-loopback address", async () => {
    const ip = Object.values(networkInterfaces()).flat().find((i) => i && i.family === "IPv4" && !i.internal);
    if (!ip) {
      test.info().annotations.push({ type: "skipped", description: "the insecure-context check: no non-loopback IPv4 address" });
      return;
    }
    const ctx = await browser.newContext();
    const p = await ctx.newPage();
    await p.goto(`http://${ip.address}:${port}/`);
    const banner = (await p.textContent("#secure-banner")) ?? "";
    await p.click("#btn-start");
    await p.waitForFunction(() => (window as unknown as SpikeWindow).__spike.report.errors.length > 0, null, { timeout: 10000 });
    const err = (await report(p)).errors;
    check(/Not a secure context/.test(banner) && /secure context/.test(err[0]!.error), "insecure context: banner + error recorded", err);
    await ctx.close();
  });
});

test("the spike page at phone width: no horizontal scroll (screenshots attached)", async () => {
  const testInfo = test.info();
  const { defaultBrowserType: _, ...iphone } = devices["iPhone 13"];
  const ctx = await browser.newContext(iphone);
  const p = await ctx.newPage();
  await p.goto(URL0);
  await p.setInputFiles("#in-library", join(dir, "synth.jpg"));
  await waitPhotos(p, 1);
  for (const [name, fullPage] of [["phone-top", false], ["phone-full", true]] as const) {
    const path = testInfo.outputPath(`${name}.png`);
    await p.screenshot({ path, fullPage });
    await testInfo.attach(name, { path, contentType: "image/png" });
  }
  const overflow = await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  check(overflow <= 0, "no horizontal scroll at phone width", overflow);
  await ctx.close();
});
