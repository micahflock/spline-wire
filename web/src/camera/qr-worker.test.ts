import qrcode from "qrcode-generator";
import { describe, expect, it, vi } from "vitest";
import type { QrReply, QrRequest } from "./qr-worker";

const scope: { onmessage: ((e: MessageEvent<QrRequest>) => void) | null; postMessage: (r: QrReply) => void } = { onmessage: null, postMessage: () => {} };
vi.stubGlobal("self", scope);
// The worker's canvas: what getContext gives (null: none), and what it was asked to draw.
let context: unknown = null;
vi.stubGlobal("OffscreenCanvas", class {
  constructor(public width: number, public height: number) {}
  getContext() {
    return context;
  }
});
const { halfSize } = await import("./qr-worker");

/** A pairing-like code, dark on white with its quiet zone, `cell` px a module, as RGBA. */
function codePixels(text: string, cell: number) {
  const qr = qrcode(0, "M");
  qr.addData(text, "Byte");
  qr.make();
  const n = qr.getModuleCount(), side = (n + 8) * cell, data = new Uint8ClampedArray(side * side * 4).fill(255);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const r = Math.floor(y / cell) - 4, c = Math.floor(x / cell) - 4;
      if (r >= 0 && c >= 0 && r < n && c < n && qr.isDark(r, c)) data.fill(30, 4 * (y * side + x), 4 * (y * side + x) + 3);
    }
  }
  return { data, width: side, height: side };
}

/** The worker's answer to `req`. */
function ask(req: QrRequest): QrReply {
  const replies: QrReply[] = [];
  scope.postMessage = (r) => void replies.push(r);
  scope.onmessage!({ data: req } as MessageEvent<QrRequest>);
  expect(replies).toHaveLength(1);
  return replies[0]!;
}

const frame = () => ({ displayWidth: 4032, displayHeight: 3024, close: vi.fn() }) as unknown as VideoFrame;
const TEXT = "https://splinelink.com/phone/#pair=UkypDe-UM7GtIrxg48MQHw";

describe("halfSize", () => {
  it("averages 2×2 pixels, drops an odd last row and column, keeps alpha opaque", () => {
    const w = 5, h = 3, data = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) data.set([i * 10, 255 - i * 10, 7, 200], 4 * i);
    const out = halfSize(data, w, h);
    expect([out.width, out.height]).toEqual([2, 1]);
    // pixels 0, 1, 5, 6: red 0, 10, 50, 60 -> 30; green 255 - those -> 225
    expect(Array.from(out.data.slice(0, 4))).toEqual([30, 225, 7, 255]);
    // pixels 2, 3, 7, 8: red 20, 30, 70, 80 -> 50
    expect(out.data[4]).toBe(50);
  });
});

describe("the QR worker", () => {
  it("says why when it cannot draw a VideoFrame, and closes it", () => {
    const f = frame();
    const r = ask({ frame: f, width: 2048, height: 1536 });
    expect(r).toMatchObject({ text: null, error: "Error: no 2D context on an OffscreenCanvas" });
    expect(f.close).toHaveBeenCalled();
  });

  it("draws a VideoFrame whole at the size asked, closes it before decoding, and decodes it", () => {
    const code = codePixels(TEXT, 6);
    const f = frame();
    const draws: unknown[][] = [];
    let closedAtRead = false;
    context = {
      drawImage: (...a: unknown[]) => void draws.push(a),
      getImageData: () => {
        closedAtRead = (f.close as ReturnType<typeof vi.fn>).mock.calls.length > 0;
        return { data: code.data };
      },
    };
    const r = ask({ frame: f, width: code.width, height: code.height });
    expect(draws).toEqual([[f, 0, 0, code.width, code.height]]);       // no source rectangle (grab.ts, transformFor)
    expect(closedAtRead).toBe(true);                                   // the camera's buffer back first
    expect(r).toMatchObject({ text: TEXT, scale: "full", canvas: "gpu" });  // the trial's first canvas
    expect(r.grabMs).toBeGreaterThanOrEqual(0);
    expect(r.error).toBeUndefined();
  });

  it("decodes pixels read on the page, with no draw of its own", () => {
    const code = codePixels(TEXT, 4);
    const r = ask({ ...code });
    expect(r).toMatchObject({ text: TEXT, scale: "full" });
    expect(r.grabMs).toBeUndefined();
    expect(ask({ data: new Uint8ClampedArray(64 * 64 * 4).fill(200), width: 64, height: 64 })).toMatchObject({ text: null, scale: null });
  });

  it("says where the code is: its four corners, in the pixels of the frame read, at half size too", () => {
    const cell = 4, code = codePixels(TEXT, cell), n = code.width / cell - 8;
    // The code's own corners (inside the quiet zone): top left, top right, bottom right, bottom left.
    const lo = 4 * cell, hi = (4 + n) * cell;
    const want = [lo, lo, hi, lo, hi, hi, lo, hi];
    const near = (got: number[] | undefined) => {
      expect(got).toHaveLength(8);
      got!.forEach((v, i) => expect(Math.abs(v - want[i]!)).toBeLessThan(1.5 * cell));
    };
    near(ask({ ...code }).corners);
    // Every other pixel crossed over (dark modules 30 and 160, light ones 255 and 100): no code at full size, the
    // code at half (each 2×2 averaged: 95 and 178). The corners come back in the full frame's pixels.
    const crossed = new Uint8ClampedArray(code.data);
    for (let i = 0; i < crossed.length; i += 4) {
      const x = (i / 4) % code.width, y = Math.floor(i / 4 / code.width);
      if ((x + y) % 2) for (let c = 0; c < 3; c++) crossed[i + c] = crossed[i + c]! > 128 ? 100 : 160;
    }
    const r = ask({ data: crossed, width: code.width, height: code.height });
    expect(r).toMatchObject({ text: TEXT, scale: "half" });
    near(r.corners);
    expect(ask({ data: new Uint8ClampedArray(64 * 64 * 4).fill(200), width: 64, height: 64 }).corners).toBeUndefined();
  });
});
