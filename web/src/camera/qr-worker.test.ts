import { describe, expect, it, vi } from "vitest";

vi.stubGlobal("self", {});
const { halfSize } = await import("./qr-worker");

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
