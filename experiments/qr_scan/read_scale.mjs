// The phone page's Scan key and small QR codes (web-build.md Log, 2026-11-30).
//
// A chain card's code (37 modules, level M, 4 of quiet zone) in a camera frame
// at the stream's own resolution: M px a module, blur a fraction of a module
// (the lens and the screen, the same fraction at any read scale), noise sigma
// grey levels a pixel, turned up to 15 degrees. Read as qr-scan.ts reads it:
// scaled (area average) and decoded with jsQR. Three ways: at 1024 px of a
// 1440x1920 stream (before 2026-11-30), at the stream's resolution, and at the
// stream's resolution then at half if nothing was found (qr-worker.ts now).
//
//   cd web && node ../experiments/qr_scan/read_scale.mjs      (a few minutes)
import { createRequire } from "node:module";
const require = createRequire(process.cwd() + "/package.json");
const jsQR = require("jsqr"); const qrcode = require("qrcode-generator");
const text = "https://micahflock.github.io/spline-wire/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l";
const qr = qrcode(0, "M"); qr.addData(text, "Byte"); qr.make();
const n = qr.getModuleCount(), size = n + 8;
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
function frame(m, blurMod, noise) {
  const W = Math.ceil(size * m * 1.6) + 40, H = W;
  const a = (rnd() * 30 - 15) * Math.PI / 180, cos = Math.cos(a), sin = Math.sin(a);
  const cx = W / 2 + (rnd() - .5) * 10, cy = H / 2 + (rnd() - .5) * 10;
  const img = new Float32Array(W * H);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    let s = 0;
    for (const [dx, dy] of [[.25,.25],[.75,.25],[.25,.75],[.75,.75]]) {
      const x = i + dx - cx, y = j + dy - cy;
      const u = (x * cos + y * sin) / m + size / 2, v = (-x * sin + y * cos) / m + size / 2;
      let b = 40;
      if (u >= 0 && v >= 0 && u < size && v < size) { const c = Math.floor(u) - 4, r = Math.floor(v) - 4; b = c >= 0 && r >= 0 && c < n && r < n && qr.isDark(r, c) ? 70 : 190; }
      s += b;
    }
    img[j * W + i] = s / 4;
  }
  const sg = Math.max(0.3, blurMod * m), R = Math.ceil(3 * sg), k = []; let ks = 0;
  for (let t = -R; t <= R; t++) { const w = Math.exp(-t * t / (2 * sg * sg)); k.push(w); ks += w; }
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let s = 0; for (let t = -R; t <= R; t++) s += k[t + R] * img[j * W + Math.min(W - 1, Math.max(0, i + t))]; tmp[j * W + i] = s / ks; }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let s = 0; for (let t = -R; t <= R; t++) s += k[t + R] * tmp[Math.min(H - 1, Math.max(0, j + t)) * W + i]; out[j * W + i] = s / ks + noise * gauss(); }
  return { out, W, H };
}
function read({ out, W, H }, s) {
  const w = Math.floor(W * s), h = Math.floor(H * s), rgba = new Uint8ClampedArray(w * h * 4);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const x0 = i / s, x1 = (i + 1) / s, y0 = j / s, y1 = (j + 1) / s; let sum = 0, cnt = 0;
    for (let y = Math.floor(y0); y < Math.ceil(y1); y++) for (let x = Math.floor(x0); x < Math.ceil(x1); x++) { sum += out[Math.min(H-1,y) * W + Math.min(W-1,x)]; cnt++; }
    const p = 4 * (j * w + i); rgba[p] = rgba[p+1] = rgba[p+2] = sum / cnt; rgba[p+3] = 255;
  }
  return jsQR(rgba, w, h, { inversionAttempts: "dontInvert" })?.data === text;
}
const T = 30;
for (const noise of [2, 4, 6]) for (const blur of [0.15, 0.3]) {
  console.log(`noise ${noise}, blur ${blur} module: px a module at the stream's resolution -> read at 1024 / full / full then half`);
  for (const M of [3, 4, 5, 6.4, 8, 10]) {
    const ok = [0, 0, 0];
    for (let t = 0; t < T; t++) {
      const f = frame(M, blur, noise), full = read(f, 1);
      ok[0] += read(f, 1024 / 1920); ok[1] += full; ok[2] += full || read(f, 0.5);
    }
    console.log(`  ${String(M).padStart(4)}: ` + ok.map((o) => `${Math.round(100 * o / T)}%`.padStart(5)).join(" "));
  }
}
