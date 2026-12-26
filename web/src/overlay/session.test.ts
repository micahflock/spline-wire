import { describe, expect, it } from "vitest";
import type { FramePoints } from "../core/protocol";
import { specFromDict } from "../pipeline/chain";
import { analyse as liveAnalyse } from "../pipeline/live";
import { motion } from "./reading";
import { extraEnd, FAILING, FAINT, motionBase, OverlaySession, withoutFaint, type OverlayView } from "./session";
import { SNAP_SPEC, snapScene, VIDEO } from "./snap-frames";
import { followChain } from "./trace";
import type { Blob, FrameReading, GrayFrame, Point } from "./types";
import { AUTO, WORK_SIZES } from "./work-size";

/** A 640×360 work frame with a 9-pin chain: dark links, light dots, drawn without antialiasing. */
function workFrame(shift = 0): { frame: GrayFrame; pins: Point[] } {
  const w = 640, h = 360;
  const pins: Point[] = Array.from({ length: 9 }, (_, k) => [80 + 60 * k + shift, 180 + 40 * Math.sin(k * 0.8)]);
  const data = new Uint8Array(w * h).fill(128);
  const disc = (cx: number, cy: number, r: number, v: number) => {
    for (let y = Math.floor(cy - r); y <= cy + r; y++) {
      for (let x = Math.floor(cx - r); x <= cx + r; x++) {
        if (x >= 0 && x < w && y >= 0 && y < h && Math.hypot(x - cx, y - cy) <= r) data[y * w + x] = v;
      }
    }
  };
  for (let k = 0; k + 1 < pins.length; k++) {
    for (let i = 0; i <= 60; i++) {
      disc(pins[k]![0] + ((pins[k + 1]![0] - pins[k]![0]) * i) / 60, pins[k]![1] + ((pins[k + 1]![1] - pins[k]![1]) * i) / 60, 18, 30);
    }
  }
  for (const [x, y] of pins) disc(x, y, 11, 230);
  return { frame: { width: w, height: h, data }, pins };
}

/** Stands in for splinelink.live.analyse: orders the points left to right. */
async function analyse(p: FramePoints) {
  const order = p.points.map((_, i) => i).sort((a, b) => p.points[a]![0] - p.points[b]![0]);
  return { order, gaps: [], tilt_deg: 8, link_residual_max_mm: 0.05, tilt_dir: [1, 0] as [number, number] };
}

const chain = { pitch_mm: 10, half_width_mm: 4, fiducial_mm: 5, n_pins: 9 };
const turn = () => new Promise((r) => setTimeout(r, 0));

describe("overlay session", () => {
  it("coaches from video frames and takes the still once the chain has been steady", async () => {
    const views: OverlayView[] = [];
    let captures = 0;
    let finish: () => void = () => {};
    const overlay = new OverlaySession({
      chain, focalPx: () => 1500, analyse, show: (v) => views.push(v),
      capture: () => new Promise<void>((r) => { captures++; finish = r; }),
    });
    const { frame, pins } = workFrame();
    for (let t = 0; t <= 800 && captures === 0; t += 100) {
      overlay.frame(frame, 1920, 1080, t);
      await turn();
    }
    expect(captures).toBe(1);
    const last = views.at(-1)!;
    expect(last.blobs.length).toBe(9);
    expect(last.chain.length).toBe(9);
    expect(Math.abs(last.chain[0]![0] - (3 * pins[0]![0] + 1))).toBeLessThan(2);     // in video pixels
    overlay.frame(frame, 1920, 1080, 900);                    // while the still is being measured: no analysis
    await turn();
    expect(captures).toBe(1);
    finish();
    await turn();
    expect(overlay.coach.current.phase).toBe("searching");    // coaching again
  });

  it("does not take the still while the chain is moving", async () => {
    let captures = 0;
    const overlay = new OverlaySession({
      chain, focalPx: () => null, analyse, show: () => {}, capture: async () => void captures++,
    });
    for (let i = 0; i < 12; i++) {
      overlay.frame(workFrame(i * 12).frame, 1920, 1080, i * 100);    // two pitches a second
      await turn();
    }
    expect(captures).toBe(0);
    expect(overlay.coach.current.problems).toContain("moving");
  });

  it("takes the still on a slow phone too, once held, and not while the chain moves on a pitch at a time", async () => {
    const taken = async (ms: number, shift: (t: number) => number) => {
      let at: number | null = null;
      const overlay = new OverlaySession({ chain, focalPx: () => 1500, analyse, show: () => {}, capture: async () => void (at ??= t) });
      let t = 0;
      for (; t < 20_000 && at === null; t += ms) {
        overlay.frame(workFrame(shift(t)).frame, 1920, 1080, t);
        await turn();
      }
      return at as number | null;
    };
    for (const ms of [800, 1600, 2400]) {
      expect(await taken(ms, () => 0), `${ms} ms a frame`).toBeLessThanOrEqual(3 * ms);
      // Exactly one pitch (60 px) along itself from each frame to the next, back and forth.
      expect(await taken(ms, (t) => 60 * ((t / ms) % 2)), `${ms} ms a frame, moving`).toBeNull();
    }
  });

  it("tells a chain in view from the few pins ordered from a QR code's modules", async () => {
    const { frame } = workFrame();
    for (const [pins, is] of [[6, false], [7, false], [8, true], [9, true]] as const) {
      const overlay = new OverlaySession({
        chain: { ...chain, n_pins: 13 }, focalPx: () => 1500, show: () => {}, capture: async () => {},
        analyse: async (p) => {
          const all = await analyse(p);
          return { ...all, order: all.order.slice(0, pins) };
        },
      });
      expect(overlay.chainInView).toBe(false);
      for (let t = 0; t < 600; t += 50) {
        overlay.frame(frame, 1920, 1080, t);
        await turn();
      }
      expect(overlay.chainInView, `${pins} of 13`).toBe(is);
    }
  });

  it("says once that the analysis fails every time, not that its worker is starting again", async () => {
    const { frame } = workFrame();
    const run = async (fails: (k: number) => boolean) => {
      const said: string[] = [];
      let k = 0;
      const overlay = new OverlaySession({
        chain, focalPx: () => 1500, show: () => {}, capture: async () => {}, failed: (e) => said.push(e.message),
        analyse: (p) => (fails(k++) ? Promise.reject(new Error("no worker")) : analyse(p)),
      });
      const at: number[] = [];
      for (let t = 0; t < 4000; t += 100) {
        overlay.frame(frame, 1920, 1080, t);
        await turn();
        while (at.length < said.length) at.push(t);
      }
      return { said, at };
    };
    const never = await run(() => true);
    expect(never).toEqual({ said: ["no worker"], at: [FAILING.ms] });
    expect((await run((k) => k < 5)).said).toEqual([]);                    // back within the time
    expect((await run((k) => k % 4 !== 3)).said).toEqual([]);              // one in four gets through
  });

  it("analyses at most once per minIntervalMs, and never two at once", async () => {
    let calls = 0, open = 0, most = 0;
    const slow = async (p: FramePoints) => {
      calls++;
      most = Math.max(most, ++open);
      await turn();
      open--;
      return analyse(p);
    };
    const overlay = new OverlaySession({
      chain, focalPx: () => null, analyse: slow, show: () => {}, capture: async () => {}, minIntervalMs: () => 1000,
    });
    for (let t = 0; t <= 2500; t += 100) {
      overlay.frame(workFrame().frame, 1920, 1080, t);
      overlay.frame(workFrame().frame, 1920, 1080, t + 1);       // a second frame while the first is analysed
      await turn();
      await turn();
    }
    expect(calls).toBe(3);                                      // at 0, 1000 and 2000 ms
    expect(most).toBe(1);
    expect(overlay.stats).toMatchObject({ frames: 52, analysed: 3 });
  });

  it("measures motion in pitches per second, whichever end the order starts from", () => {
    const pts: Point[] = [[0, 0], [100, 0], [200, 0], [300, 0]];
    const prev = { t: 0, chain: pts } as FrameReading;
    const moved = pts.map(([x, y]) => [x + 10, y] as Point).reverse();
    expect(motion(prev, moved, 500)).toBeCloseTo(0.2);
    expect(motion(prev, [], 500)).toBeNull();
  });
});

it("measures motion against a reading at least COACH.motionBaseMs older, so frame-to-frame jitter is not motion", () => {
  const r = (t: number) => ({ t } as FrameReading);
  expect(motionBase([], 100)).toBeNull();
  expect(motionBase([r(0), r(25), r(50)], 75)).toEqual(r(0));                         // none old enough: the oldest
  expect(motionBase([r(0), r(100), r(200), r(275)], 300)).toEqual(r(100));            // the newest 200 ms older
  // Pins jittering by half a pixel at random, 40 readings a second, a 60 px pitch: still.
  const chain = (j: number): Point[] => Array.from({ length: 13 }, (_, k) => [100 + 60 * k + 0.5 * Math.sin(7 * j + k), 500 + 0.5 * Math.cos(5 * j + k)]);
  const at = (j: number) => ({ t: 25 * j, chain } as unknown as FrameReading);
  const frameToFrame = motion({ ...at(9), chain: chain(9) }, chain(10), 250)!;
  const over200 = motion({ ...at(2), chain: chain(2) }, chain(10), 250)!;
  expect(over200).toBeLessThan(frameToFrame / 4);
  expect(over200).toBeLessThan(0.1);
});

it("searches for the fiducial its chain preset names", () => {
  const snap = { pitch_mm: 13, half_width_mm: 4.68, fiducial_mm: 7.2, n_pins: 13, fiducial: "ring" as const, ring_inner_mm: 5.48 };
  const o = { focalPx: () => null, analyse, show: () => {}, capture: async () => {} };
  expect(new OverlaySession({ ...o, chain: snap }).shape.inner).toBeCloseTo(0.761, 3);
  expect(new OverlaySession({ ...o, chain }).shape.inner).toBe(0);
});

it("draws regions round the snap-fit chain at span 0.29, and the trace lands on its pins in video pixels", { timeout: 120_000 }, async () => {
  // 0.29 with a rim; the pins alone span 0.27 of the short side, past the coach's minSpan.enter (0.26).
  const sc = snapScene(0.29, 128, 0.62, 0.35);
  const spec = specFromDict(SNAP_SPEC);
  const views: OverlayView[] = [];
  const kinds: string[] = [];
  let captures = 0;
  const overlay = new OverlaySession({
    chain: SNAP_SPEC, focalPx: () => null, show: (v) => views.push(v), capture: async () => void captures++,
    // The live worker's analysis, answered at once.
    analyse: async (p) => liveAnalyse(p.points, p.diameters, [p.width, p.height], spec, p.focal_px),
  });
  for (let t = 0; t <= 1500 && captures === 0; t += 100) {
    const r = overlay.region(VIDEO.width, VIDEO.height);
    kinds.push(r.kind);
    overlay.frame(sc.draw(r), VIDEO.width, VIDEO.height, t, r);
    await turn();
  }
  expect(kinds[0]).toBe("full");
  expect(kinds.indexOf("track")).toBeGreaterThan(0);           // tracked once an analysis has ordered it
  expect(kinds.indexOf("track")).toBeLessThanOrEqual(5);
  expect(overlay.tracking).toBe(true);
  expect(captures).toBe(1);                                     // near enough to shoot
  const last = views.at(-1)!;
  const near = (pts: Point[]) => Math.max(...sc.pins.map(([x, y]) => Math.min(...pts.map(([px, py]) => Math.hypot(px - x, py - y)))));
  expect(last.chain.length).toBe(13);
  expect(near(last.chain)).toBeLessThan(0.3);
  expect(near(followChain(last.chain, last.blobs))).toBeLessThan(0.3);
});

describe("a look-alike a pitch past an end", () => {
  const blob = (x: number, contrast: number): Blob => ({ x, y: 0, d: 10, contrast, sharpness: 0.9 });

  it("names the end whose contrast stands out from its neighbours'", () => {
    // The owner's clip (2026-12-01): rims 98-170, the end pin's shadow 21-29.
    const rims = [147, 149, 169, 170, 167, 163, 164, 163, 162, 131, 104, 106, 150].map((c, k) => blob(10 * k, c));
    const blobs = [...rims, blob(130, 21)];
    const order = blobs.map((_, i) => i);
    expect(extraEnd(order, blobs)).toBe(13);
    expect(extraEnd([...order].reverse(), blobs)).toBe(13);
    // A bright look-alike stands out too.
    expect(extraEnd(order, [blob(-10, 400), ...rims].map((b, i) => ({ ...b, x: 10 * i })))).toBe(0);
    expect(extraEnd([0, 1, 2, 3, 4], blobs)).toBeNull();                  // too few to judge
  });

  it("is dropped before the reading: the chain has its own pin count and the right ends", async () => {
    // workFrame's 9 pins on their links, and a dot on the bare table a pitch past the last.
    const { frame, pins } = workFrame();
    const data = frame.data.slice();
    const [lx, ly] = pins.at(-1)!;
    for (let y = Math.floor(ly - 11); y <= ly + 11; y++) {
      for (let x = Math.floor(lx + 60 - 11); x <= lx + 60 + 11; x++) {
        if (Math.hypot(x - lx - 60, y - ly) <= 11) data[y * frame.width + x] = 200;
      }
    }
    const views: OverlayView[] = [];
    const asked: number[] = [];
    const overlay = new OverlaySession({
      chain, focalPx: () => 1500, show: (v) => views.push(v), capture: async () => {}, autoCapture: false,
      analyse: (p) => { asked.push(p.points.length); return analyse(p); },
    });
    overlay.frame({ ...frame, data }, 1920, 1080, 0);
    await turn();
    expect(views.at(-1)!.blobs.length).toBe(10);
    expect(asked).toEqual([10, 9]);                                       // asked again without it
    overlay.frame({ ...frame, data }, 1920, 1080, 100);
    await turn();
    const shown = views.at(-1)!.chain;
    expect(shown.length).toBe(9);
    expect(Math.max(...shown.map((p) => p[0]))).toBeLessThan(3 * (lx + 30));   // video pixels: the look-alike is not on it
    expect(overlay.coach.current.pinsFound).toBe(9);
  });
});

describe("a pin count that is not the chain's", () => {
  /** The snap-fit chain (13 pins) in view, its count set to `nPins`: the coach's last word after `ms`. */
  const coached = async (nPins: number, ms: number) => {
    const sc = snapScene(0.45), chain = { ...SNAP_SPEC, n_pins: nPins }, spec = specFromDict(chain);
    const views: OverlayView[] = [], drawn = new Map<string, GrayFrame>();
    let captures = 0;
    const overlay = new OverlaySession({
      chain, focalPx: () => 2800, show: (v) => views.push(v), capture: async () => void captures++,
      analyse: async (p) => liveAnalyse(p.points, p.diameters, [p.width, p.height], spec, p.focal_px),
    });
    for (let t = 0; t <= ms && captures === 0; t += 200) {
      const r = overlay.region(VIDEO.width, VIDEO.height), key = JSON.stringify(r);
      if (!drawn.has(key)) drawn.set(key, sc.draw(r));
      overlay.frame(drawn.get(key)!, VIDEO.width, VIDEO.height, t, r);
      await turn();
    }
    return { state: overlay.coach.current, captures, chain: views.at(-1)!.chain, pins: sc.pins };
  };

  it("set lower: no photo without the last pins, the chain traced whole and its count named", { timeout: 120_000 }, async () => {
    for (const set of [12, 10]) {
      const { state, captures, chain, pins } = await coached(set, 3000);
      expect(captures, `set to ${set}`).toBe(0);
      expect(state).toMatchObject({ phase: "adjusting", problems: ["pins-extra"], pinsFound: 13, pinsExpected: set });
      expect(chain).toHaveLength(13);
      for (const [x, y] of pins) expect(Math.min(...chain.map(([a, b]) => Math.hypot(a - x, b - y)))).toBeLessThan(1);
    }
  });

  it("set higher: the count named once it has held", { timeout: 120_000 }, async () => {
    const { state, captures } = await coached(15, 4500);
    expect(captures).toBe(0);
    expect(state).toMatchObject({ phase: "adjusting", problems: ["pins-fewer"], pinsFound: 13, pinsExpected: 15 });
  });

  it("set right: the photo", { timeout: 120_000 }, async () => {
    expect((await coached(13, 3000)).captures).toBe(1);
  });
});

describe("faint look-alikes", () => {
  const blob = (x: number, contrast: number, d = 45): Blob => ({ x, y: 0, d, contrast, sharpness: 0.9 });

  it("leaves out blobs much fainter than the chain's rims, relative to them", () => {
    // The owner's 14-pin clip on a mat printed with arcs (2026-12-02): rims 100-200, the arcs under 30.
    const rims = Array.from({ length: 14 }, (_, k) => blob(50 * k, 110 + 6 * k));
    const arcs = [blob(10, 18, 140), blob(30, 25, 220), blob(60, 29, 110)];
    expect(withoutFaint([...rims, ...arcs], 14)).toEqual(rims);
    // A dim scene, a dark chain: the same blobs at a third of the contrast keep their rims.
    const dim = (b: Blob) => ({ ...b, contrast: b.contrast / 3 });
    expect(withoutFaint([...rims, ...arcs].map(dim), 14)).toEqual(rims.map(dim));
    // Rims that differ (far ones fainter, as on the dotted mat: 40-200) are all kept.
    const mixed = [40, 55, 70, 90, 120, 150, 170, 200, 160, 140, 130, 110, 100].map((c, k) => blob(50 * k, c));
    expect(withoutFaint(mixed, 13)).toEqual(mixed);
    expect(withoutFaint(arcs.slice(0, 2), 14)).toHaveLength(2);         // too few to judge
    expect(withoutFaint([...rims, ...arcs], 14, 0)).toHaveLength(17);    // 0: every blob
    expect(FAINT.ratio).toBe(0.3);
  });

  it("draws its regions at the work size chosen: standard by default, auto stepping down on slow frames", () => {
    const make = (workSize?: "standard" | "small" | "auto") => new OverlaySession({
      chain: SNAP_SPEC, focalPx: () => null, analyse: async () => ({ order: [], gaps: [], tilt_deg: null, link_residual_max_mm: null, tilt_dir: null }),
      show: () => {}, capture: async () => {}, ...(workSize ? { workSize } : {}),
    });
    const scan = (o: OverlaySession) => Array.from({ length: 5 }, () => o.region(3024, 4032));
    const byDefault = make();
    expect(byDefault.work.text).toBe("work standard");
    expect(scan(byDefault)).toEqual(scan(make("standard")));
    const small = scan(make("small"));
    expect(small[0]!.workHeight).toBe(Math.round(scan(make())[0]!.workHeight * WORK_SIZES.small));
    // Auto: slow scan frames do not count; slow tracked frames step it down.
    const auto = make("auto");
    for (let i = 0; i < 3 * AUTO.frames; i++) {
      auto.region(3024, 4032);
      auto.found([], 3024, 4032, i * 33, 400);
    }
    expect(auto.work.current).toBe("standard");
    const pins = Array.from({ length: 13 }, (_, k) => ({ x: 1000 + 150 * k, y: 2000, d: 60, contrast: 100, sharpness: 1 }));
    // A chain to track (the analysis would report it: here the tracker is told through chainFound's caller, the session).
    (auto as unknown as { regions: { chainFound(c: Point[], d: number[], m: number): void } }).regions
      .chainFound(pins.map((p) => [p.x, p.y] as Point), pins.map((p) => p.d), 0);
    for (let i = 0; i < AUTO.frames; i++) {
      expect(auto.region(3024, 4032).kind).toBe("track");
      auto.found(pins, 3024, 4032, 2000 + i * 33, 400);
    }
    expect(auto.work.text).toBe(`work auto: small ×${WORK_SIZES.small}`);
  });
});
