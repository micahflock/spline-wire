import { afterEach, describe, expect, it } from "vitest";
import { ANIM } from "./animate";
import { ChainOverlay, faded, type Ink } from "./draw";
import type { OverlayView } from "./session";
import type { Blob, CoachState, Point } from "./types";

/** A 2D context that records what is drawn: each call and each property set, in order. */
function recorder() {
  const calls: unknown[][] = [];
  const state: Record<string | symbol, unknown> = {};
  const g = new Proxy(state, {
    get: (t, k) => (k in t ? t[k] : (...a: unknown[]) => void calls.push([k, ...a])),
    set: (t, k, v) => {
      t[k] = v;
      calls.push([`=${String(k)}`, v]);
      return true;
    },
  }) as unknown as CanvasRenderingContext2D;
  return { g, calls };
}

function canvas(width: number, height: number) {
  const main = recorder(), layer = recorder();
  const c = { width: 0, height: 0, getBoundingClientRect: () => ({ width, height }) as DOMRect, getContext: () => main.g };
  const layers: { width: number; height: number }[] = [];
  const newLayer = () => {
    const l = { width: 0, height: 0, getContext: () => layer.g };
    layers.push(l);
    return l;
  };
  return { c, calls: main.calls, layerCalls: layer.calls, layers, newLayer };
}

const INK: Ink = { steady: "#0000ff", fix: "#ff8000", mark: "#ffffff" };

const blob = (x: number, y: number, d = 20): Blob => ({ x, y, d, contrast: 100, sharpness: 0.8 });

function view(phase: CoachState["phase"], chain: Point[], o: Partial<CoachState> = {}): OverlayView {
  return {
    state: { phase, problems: [], hold: 0, pinsFound: chain.length, pinsExpected: chain.length, straighter: false, arrow: null, ...o },
    chain, blobs: chain.map(([x, y]) => blob(x, y)),
  };
}

const arcs = (calls: unknown[][]) => calls.filter((c) => c[0] === "arc");
/** The stroke style set last before each stroke. */
function strokeStyles(calls: unknown[][]): unknown[] {
  let style: unknown = null;
  const out: unknown[] = [];
  for (const c of calls) {
    if (c[0] === "=strokeStyle") style = c[1];
    if (c[0] === "stroke") out.push(style);
  }
  return out;
}

const dpr = (globalThis as { devicePixelRatio?: number });
afterEach(() => {
  delete dpr.devicePixelRatio;
});

describe("the live view's overlay", () => {
  const chain: Point[] = [[100, 200], [300, 200], [500, 200]];

  it("sizes the canvas to its box at the device's pixels, twice at most, and lays the video in it whole", () => {
    const t = canvas(300, 400);
    const o = new ChainOverlay(t.c, () => INK, t.newLayer);
    o.begin("grey");
    dpr.devicePixelRatio = 3;
    o.draw(view("searching", chain), 1000, 2000, 0);
    expect([t.c.width, t.c.height]).toEqual([600, 800]);
    // k = min(600/1000, 800/2000) = 0.4: the picture 400×800, 100 px in from the left.
    const pins = arcs(t.calls).map((a) => [a[1], a[2]]);
    expect(pins[0]![0]).toBeCloseTo(100 + 100.5 * 0.4);
    expect(pins[0]![1]).toBeCloseTo(200.5 * 0.4);
    // The ring: half the blobs' diameter in canvas pixels plus 2 device pixels, and 5 device pixels at least.
    expect(arcs(t.calls)[0]![3]).toBeCloseTo(5 * 2);
    t.calls.length = 0;
    const big = view("searching", chain);
    for (const b of big.blobs) b.d = 60;
    o.draw(big, 1000, 2000, 16);
    expect(arcs(t.calls)[0]![3]).toBeCloseTo(60 / 2 * 0.4 + 2 * 2);
  });

  it("rings the pins in the coach's colour: white looking, orange to fix, blue steady", () => {
    for (const [phase, want] of [["searching", faded(INK.mark, 0.85)], ["adjusting", INK.fix], ["steady", INK.steady], ["capture", INK.steady]] as const) {
      const t = canvas(300, 400);
      const o = new ChainOverlay(t.c, () => INK, t.newLayer);
      o.begin("color");
      o.draw(view(phase, chain), 1000, 2000, 0);
      // The links first (white), then a ring a pin; at "capture" the lock-on rings come between (blue).
      expect(strokeStyles(t.calls).slice(-chain.length)).toEqual(chain.map(() => want));
      expect(strokeStyles(t.calls)[0]).toBe(INK.mark);
    }
  });

  it("closes the lock-on rings on the pins as the hold fills", () => {
    const t = canvas(300, 400);
    const o = new ChainOverlay(t.c, () => INK, t.newLayer);
    o.begin("color");
    o.draw(view("steady", chain, { hold: 0 }), 1000, 2000, 0);
    expect(arcs(t.calls)).toHaveLength(3);                     // no hold: the pins' rings alone
    t.calls.length = 0;
    o.draw(view("steady", chain, { hold: 0.5 }), 1000, 2000, 16);
    const radii = arcs(t.calls).map((a) => a[3] as number);
    expect(radii).toHaveLength(6);
    expect(radii[0]!).toBeGreaterThan(radii[5]!);              // the lock-on ring wider than the pin's
  });

  it("points the arrow past the chain, fading in on a layer, then drawn straight; none while the still is taken", () => {
    const t = canvas(300, 400);
    const o = new ChainOverlay(t.c, () => INK, t.newLayer);
    o.begin("color");
    const arrow = { dir: [1, 0] as Point, tiltDeg: 20 };
    expect(o.draw(view("adjusting", chain, { arrow }), 1000, 2000, 0)).toEqual([1, 0]);
    expect(t.layers).toHaveLength(1);                          // alpha 0: drawn on the layer
    t.calls.length = 0;
    o.draw(view("adjusting", chain, { arrow }), 1000, 2000, ANIM.arrowFadeMs / 2);
    expect(t.calls.some((c) => c[0] === "drawImage")).toBe(true);
    t.calls.length = 0;
    o.draw(view("adjusting", chain, { arrow }), 1000, 2000, ANIM.arrowFadeMs + 16);
    expect(t.calls.some((c) => c[0] === "drawImage")).toBe(false);
    // Drawn straight: its edge, then its line in the rings' colour, right of the chain's last pin.
    expect(strokeStyles(t.calls).slice(-2)).toEqual(["rgba(0,0,0,.55)", INK.fix]);
    const last = 100 + 500.5 * 0.2;                            // dpr 1: k = 0.2, the picture 200 wide from x = 50
    const shaft = t.calls.filter((c) => c[0] === "moveTo").at(-2)!;
    expect(shaft[1] as number).toBeGreaterThan(last - 50);
    expect(o.draw(view("capture", chain, { arrow }), 1000, 2000, ANIM.arrowFadeMs + 32)).toBeNull();
    expect(t.layers).toHaveLength(1);                          // the layer kept from frame to frame
  });

  it("shows the picture's edge and every blob found in the chain-only view", () => {
    const t = canvas(300, 400);
    const o = new ChainOverlay(t.c, () => INK, t.newLayer);
    o.begin("chain");
    const v = view("searching", []);
    v.blobs = [blob(10, 10), blob(900, 1900)];
    o.draw(v, 1000, 2000, 0);
    expect(t.calls.find((c) => c[0] === "strokeRect")).toEqual(["strokeRect", 50.5, 0.5, 199, 399]);
    expect(t.calls.filter((c) => c[0] === "fill")).toHaveLength(2);
    // Not in the other views.
    const u = canvas(300, 400);
    const p = new ChainOverlay(u.c, () => INK, u.newLayer);
    p.begin("grey");
    p.draw(v, 1000, 2000, 0);
    expect(u.calls.some((c) => c[0] === "strokeRect" || c[0] === "fill")).toBe(false);
  });

  it("only clears with no video yet, and gives its buffers back", () => {
    const t = canvas(300, 400);
    const o = new ChainOverlay(t.c, () => INK, t.newLayer);
    o.begin("grey");
    expect(o.draw(view("adjusting", chain, { arrow: { dir: [0, 1], tiltDeg: 20 } }), 0, 0, 0)).toBeNull();
    expect(t.calls.map((c) => c[0])).toEqual(["clearRect"]);
    o.release();
    expect([t.c.width, t.c.height]).toEqual([0, 0]);
  });

  it("reads the colours once an opening", () => {
    const t = canvas(300, 400);
    let reads = 0;
    const o = new ChainOverlay(t.c, () => (reads++, INK), t.newLayer);
    o.begin("grey");
    o.draw(view("searching", chain), 1000, 2000, 0);
    o.draw(view("searching", chain), 1000, 2000, 16);
    expect(reads).toBe(1);
    o.begin("grey");
    o.draw(view("searching", chain), 1000, 2000, 32);
    expect(reads).toBe(2);
  });
});

describe("faded", () => {
  it("gives a #rrggbb colour an alpha, and leaves any other as it is", () => {
    expect(faded("#ff8000", 0.5)).toBe("rgba(255,128,0,0.5)");
    expect(faded("#FFFFFF", 0.3)).toBe("rgba(255,255,255,0.3)");
    expect(faded("white", 0.3)).toBe("white");
    expect(faded("#fff", 0.3)).toBe("#fff");
  });
});
