import { describe, expect, it } from "vitest";
import { frameLight, FrameRate, LIGHT, LightMeter, trackExposure } from "./light";
import type { GrayFrame } from "../overlay/types";

/** A flat frame at `level`, with normal noise of `sigma` (seeded). */
function flat(level: number, sigma: number, w = 300, h = 200): GrayFrame {
  let a = 3;
  const u = () => ((a = (Math.imul(a, 1103515245) + 12345) >>> 0) / 4294967296);
  const data = new Uint8Array(w * h).map(() =>
    Math.max(0, Math.min(255, Math.round(level + sigma * Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u())))));
  return { width: w, height: h, data };
}

describe("light meter", () => {
  it("reads a frame's level and its noise at mid gray, in video pixels", () => {
    const mid = frameLight(flat(128, 4), 1);
    expect(mid.level).toBeGreaterThanOrEqual(127);
    expect(mid.level).toBeLessThanOrEqual(129);
    expect(mid.noise).toBeGreaterThan(3.4);
    expect(mid.noise).toBeLessThan(4.6);
    // The same noise on a dark picture is more gain: it reads higher at mid gray.
    expect(frameLight(flat(40, 4), 1).noise).toBeGreaterThan(1.4 * mid.noise);
    // Drawn twice smaller, the video's noise was averaged down: it is scaled back up.
    expect(frameLight(flat(128, 2), 2).noise).toBeCloseTo(frameLight(flat(128, 2), 1).noise * 2, 5);
    expect(frameLight(flat(128, 0), 1).noise).toBeLessThan(0.2);
  });

  it("reads the exposure Chrome reports (100 µs units), and nothing where it is not", () => {
    expect(trackExposure({ exposureTime: 333, iso: 1250 } as MediaTrackSettings)).toEqual({ exposureMs: 33.3, iso: 1250 });
    expect(trackExposure({ width: 1440 })).toEqual({ exposureMs: null, iso: null });
    expect(trackExposure(undefined)).toEqual({ exposureMs: null, iso: null });
  });

  it("counts the video's frames a second from presentedFrames, or by its callbacks", () => {
    const r = new FrameRate();
    expect(r.fps).toBeNull();
    for (let k = 0; k <= 30; k++) r.frame(1000 + k * (1000 / 15), 100 + k);    // 15 fps
    expect(r.fps).toBeCloseTo(15, 0);
    const c = new FrameRate();
    for (let k = 0; k <= 60; k++) c.frame(k * (1000 / 30));                    // 30 callbacks a second
    expect(c.fps).toBeCloseTo(30, 0);
  });

  it("warns once a signal has been past its limit for a second, and stops two seconds after all are within", () => {
    const m = new LightMeter();
    m.update(0, { fps: 30, level: 120, noise: 2.2 });                           // an ordinary room
    expect(m.dim).toBe(false);
    m.update(100, { exposureMs: 33.3 });                                        // 1/30 s: past 30 ms
    expect([m.dim, m.why]).toEqual([false, ["exposureMs"]]);
    m.update(100 + LIGHT.enterMs, { exposureMs: 33.3 });
    expect(m.dim).toBe(true);
    expect(m.text()).toContain("low light (exposure)");
    // Within the enter limit but past keep: still low.
    m.update(2000, { exposureMs: 27 });
    m.update(2000 + LIGHT.leaveMs, { exposureMs: 27 });
    expect(m.dim).toBe(true);
    m.update(5000, { exposureMs: 10 });
    m.update(5000 + LIGHT.leaveMs - 1, { exposureMs: 10 });
    expect(m.dim).toBe(true);
    m.update(5000 + LIGHT.leaveMs, { exposureMs: 10 });
    expect(m.dim).toBe(false);
  });

  it("takes a slow frame rate, a dark picture or a noisy one as low light; ignores stale readings", () => {
    for (const r of [{ fps: 15 }, { level: 25 }, { noise: 3.0 }]) {
      const m = new LightMeter();
      m.update(0, r);
      m.update(LIGHT.enterMs, {});
      expect(m.dim).toBe(true);
    }
    const m = new LightMeter();
    m.update(0, { noise: 3 });                         // the scan's last full frame, then a chain tracked
    m.update(LIGHT.staleMs + 1, {});
    expect(m.why).toEqual([]);
    m.reset();
    expect([m.dim, m.readings.noise]).toEqual([false, null]);
  });
});
