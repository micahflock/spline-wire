// Decodes a QR code in a camera frame (qr-scan.ts), off the page's thread.
// The pairing code is dark on a white quiet zone (desktop/qr.ts), so inverted
// codes are not tried: that halves the cost.
//
// The frame comes at the stream's own resolution (up to QR_SIZE), read as it is
// and, if no code is found, again at half size. A small code (a card or the
// pairing code on a screen at arm's length) needs the pixels: modelled, 3 px a
// module at the stream's resolution reads at full size and never at half. A
// noisy frame needs the averaging: modelled, at 6 grey levels of noise a larger
// code reads at half size and not at full, where jsQR's local thresholds split
// the noise (web-build.md Log, 2026-11-30, the Scan key and small codes).

import jsQR from "jsqr";

export interface QrRequest { data: Uint8ClampedArray; width: number; height: number }
export interface QrReply { text: string | null; ms: number; scale: "full" | "half" | null }

function decode(data: Uint8ClampedArray, width: number, height: number): string | null {
  try {
    return jsQR(data, width, height, { inversionAttempts: "dontInvert" })?.data || null;
  } catch {
    return null;
  }
}

/** The frame at half size, each pixel the mean of 2×2 (RGBA, alpha opaque). */
export function halfSize(data: Uint8ClampedArray, width: number, height: number): { data: Uint8ClampedArray; width: number; height: number } {
  const w = width >> 1, h = height >> 1, out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const r0 = 2 * y * width * 4, r1 = r0 + width * 4;
    for (let x = 0; x < w; x++) {
      const a = r0 + 8 * x, b = r1 + 8 * x, o = 4 * (y * w + x);
      for (let c = 0; c < 3; c++) out[o + c] = (data[a + c]! + data[a + 4 + c]! + data[b + c]! + data[b + 4 + c]! + 2) >> 2;
      out[o + 3] = 255;
    }
  }
  return { data: out, width: w, height: h };
}

self.onmessage = (e: MessageEvent<QrRequest>) => {
  const t0 = performance.now();
  const { data, width, height } = e.data;
  let scale: QrReply["scale"] = null;
  let text = decode(data, width, height);
  if (text) scale = "full";
  else {
    const half = halfSize(data, width, height);
    text = decode(half.data, half.width, half.height);
    if (text) scale = "half";
  }
  (self as unknown as Worker).postMessage({ text, ms: performance.now() - t0, scale } satisfies QrReply);
};
