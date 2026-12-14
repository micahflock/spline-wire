import { describe, expect, it, vi } from "vitest";
import { fullRegion, region as makeRegion } from "../overlay/region";
import { canvasAsked, CanvasTrial, compareGrays, FrameGrab, GRAB, type GrabReply, type GrabRequest, type GrabWorkerLike, type Turn, transformFor, grayCorrelation, turnsFor, whyNotWorker } from "./grab";

/** A worker that answers each request as `answer` says (or never, with null), as grab-worker.ts does (core/rpc.ts). */
function fakeWorker(answer: (req: GrabRequest) => GrabReply | { error: string } | null) {
  const sent: GrabRequest[] = [];
  const transferred: Transferable[][] = [];
  let terminated = 0;
  const w: GrabWorkerLike = {
    onmessage: null, onerror: null,
    postMessage(msg, transfer = []) {
      const { id, cmd, args } = msg as { id: number; cmd: string; args: GrabRequest };
      expect(cmd).toBe("grab");
      sent.push(args);
      transferred.push(transfer);
      const reply = answer(args);
      const data = reply && ("error" in reply ? { id, ok: false, error: reply.error } : { id, ok: true, result: reply });
      if (data) queueMicrotask(() => w.onmessage?.({ data } as MessageEvent));
    },
    terminate: () => void terminated++,
  };
  return { w, sent, transferred, terminated: () => terminated };
}

const frame = () => ({ close: vi.fn() }) as unknown as VideoFrame;
const region = fullRegion(3024, 4032, 1200);
const shape = { inner: 0.8 };

describe("the frame grab in a worker", () => {
  it("is tried only where VideoFrame, OffscreenCanvas and workers exist, and not with ?grab=main; says why not", () => {
    const all = { VideoFrame: class {}, OffscreenCanvas: class {}, Worker: class {} };
    expect(whyNotWorker("", all)).toBeNull();
    expect(whyNotWorker("?grab=main", all)).toBe("?grab=main");
    expect(whyNotWorker("?debug", all)).toBeNull();
    expect(whyNotWorker("", { OffscreenCanvas: class {}, Worker: class {} })).toBe("no VideoFrame here");    // Firefox without WebCodecs
    expect(whyNotWorker("", { VideoFrame: class {}, Worker: class {} })).toBe("no OffscreenCanvas here");
    const page = new FrameGrab(() => fakeWorker(() => null).w, "no VideoFrame here");
    expect(page.mode).toBe("main");
    expect(page.describe()).toBe("grab on the page: no VideoFrame here");
    const tried = new FrameGrab(() => fakeWorker(() => null).w, null);
    expect(tried.describe()).toBe("grab on the page (checking the worker)");
    tried.checked("same");
    expect(tried.describe()).toBe("grab in a worker");
  });

  it("checks first, then hands frames over one at a time, transferring them", async () => {
    const fw = fakeWorker(() => ({ blobs: [{ x: 1, y: 2, d: 3, contrast: 4, sharpness: 1 }], grabMs: 5, blobMs: 1 }));
    const grab = new FrameGrab(() => fw.w, null);
    expect(grab.mode).toBe("check");
    expect(grab.wants()).toBe(true);
    grab.checked("unsure");                     // too plain a frame: the page grabs a while, then checks again
    const turns = Array.from({ length: GRAB.recheckFrames + 1 }, () => grab.wants());
    expect(turns.filter(Boolean)).toHaveLength(1);
    expect(turns.at(-1)).toBe(true);
    grab.checked("same");
    expect(grab.mode).toBe("worker");
    expect(grab.wants()).toBe(true);
    const p = grab.run(frame(), region, shape);
    expect(grab.busy).toBe(true);
    const reply = await p;
    expect(grab.busy).toBe(false);
    expect(reply.blobs).toHaveLength(1);
    expect(fw.sent[0]).toMatchObject({ region, shape, gray: false });
    expect(fw.transferred[0]).toEqual([fw.sent[0]!.frame]);       // transferred, not copied
    await grab.run(frame(), region, shape, true);
    expect(fw.sent[1]!.gray).toBe(true);
  });

  it("rejects on the worker's error and when it does not answer, and the page can then grab", async () => {
    const failing = fakeWorker(() => ({ error: "InvalidStateError: closed" }));
    const a = new FrameGrab(() => failing.w, null);
    await expect(a.run(frame(), region, shape)).rejects.toThrow("InvalidStateError");
    a.fallBack("it failed");
    expect(a.mode).toBe("main");
    expect(a.wants()).toBe(false);
    expect(a.why).toBe("it failed");
    expect(failing.terminated()).toBe(1);

    vi.useFakeTimers();
    try {
      const silent = fakeWorker(() => null);
      const b = new FrameGrab(() => silent.w, null, 500);
      const p = b.run(frame(), region, shape);
      const caught = expect(p).rejects.toThrow("did not answer");
      vi.advanceTimersByTime(600);
      await caught;
      expect(b.busy).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("closes a frame it could not post", async () => {
    const f = frame();
    const w = fakeWorker(() => null).w;
    w.postMessage = () => { throw new DOMException("cannot transfer", "DataCloneError"); };
    await expect(new FrameGrab(() => w, null).run(f, region, shape)).rejects.toThrow("cannot transfer");
    expect(f.close).toHaveBeenCalled();
  });

  it("compares the worker's copy of a frame with the page's", () => {
    const pic = Uint8Array.from({ length: 48 * 64 }, (_, i) => ((i % 48) * 5 + Math.floor(i / 48) * 2) % 256);
    const near = pic.map((v) => Math.min(255, v + 2));
    expect(compareGrays(pic, near)).toBe("same");
    expect(compareGrays(pic, pic.slice().reverse())).toBe("different");          // turned half round
    expect(compareGrays(pic, pic.slice(1))).toBe("different");
    expect(compareGrays(new Uint8Array(100).fill(30), new Uint8Array(100).fill(30))).toBe("unsure");   // too plain to tell
    const c = new FrameGrab(() => fakeWorker(() => null).w, null);
    c.checked("different");
    expect(c.mode).toBe("main");
    // As on the owner's iPhone: the worker's copy 8 gray levels lighter is the same picture.
    expect(compareGrays(pic, pic.map((v) => Math.min(255, v + 8)))).toBe("same");
    // The same picture made lighter and of more contrast correlates fully; turned, hardly.
    expect(grayCorrelation(pic, pic.map((v) => Math.min(255, 20 + Math.round(v * 0.8))))).toBeGreaterThan(0.99);
    expect(Math.abs(grayCorrelation(pic, pic.slice().reverse()))).toBeLessThan(0.5);
    expect(grayCorrelation(pic, pic.slice(1))).toBeNaN();
  });

  it("knows which turns could take a frame to the video", () => {
    expect(turnsFor(3024, 4032, 3024, 4032)).toEqual([0, 180]);
    expect(turnsFor(4032, 3024, 3024, 4032)).toEqual([90, 270, 0]);          // Safari on iPhone
    expect(turnsFor(4032, 3024, 3024, 4032, 270)).toEqual([270, 90, 0]);     // a browser that says
    expect(turnsFor(4032, 3024, 3024, 4032, 45)).toEqual([90, 270, 0]);
    expect(turnsFor(1920, 1080, 3024, 4032)).toBeNull();
  });

  it("draws a region upright from a whole frame turned any way", () => {
    // Where the shown video's point (x, y) is in a frame turned by `turn` (fw × fh the frame).
    const inFrame = (turn: Turn, x: number, y: number, fw: number, fh: number): [number, number] =>
      turn === 0 ? [x, y] : turn === 90 ? [y, fh - x] : turn === 180 ? [fw - x, fh - y] : [fw - y, x];
    const vw = 3024, vh = 4032;
    const r = makeRegion(1200.4, 1700.7, 372, 813, 2.14, 5, vw, vh, "track");
    for (const turn of [0, 90, 180, 270] as Turn[]) {
      const [fw, fh] = turn % 180 ? [vh, vw] : [vw, vh];
      const [a, b, c, d, e, f] = transformFor(r, turn, fw, fh);
      for (const [x, y] of [[r.x, r.y], [r.x + r.width, r.y], [r.x + 100, r.y + 700], [r.x + r.width, r.y + r.height], [0, 0], [vw, vh]]) {
        // The frame's point, under the transform...
        const [u, v] = inFrame(turn, x!, y!, fw, fh);
        const cx = a * u + c * v + e, cy = b * u + d * v + f;
        // ...lands where the work frame shows the video's point (off the canvas, outside the region).
        expect(cx).toBeCloseTo((x! - r.x) / r.scaleX, 6);
        expect(cy).toBeCloseTo((y! - r.y) / r.scaleY, 6);
      }
    }
  });

  it("checks each turn in order, and the page grabs only when none matches", () => {
    const grab = new FrameGrab(() => fakeWorker(() => null).w, null);
    expect(grab.turn).toBe(0);
    grab.setTurns([90, 270, 0]);
    grab.setTurns([0, 180]);                    // told once: the first frame's
    expect(grab.turn).toBe(90);
    grab.checked("different");
    expect([grab.mode, grab.turn]).toEqual(["check", 270]);
    grab.checked("same");
    expect(grab.describe()).toBe("grab in a worker (frames turned 270°)");
    const none = new FrameGrab(() => fakeWorker(() => null).w, null);
    none.setTurns([90, 270, 0]);
    none.checked("different", 41.2, 0.12);
    none.checked("different", 38.6, 0.97);
    none.checked("different", Infinity, NaN);
    expect(none.describe()).toBe("grab on the page: the worker's copy of a frame differs (90° 41 r 0.12, 270° 39 r 0.97, 0° –)");
  });
});

describe("CanvasTrial (the worker's canvas)", () => {
  it("takes turns between the two kinds, then keeps the faster", () => {
    const t = new CanvasTrial();
    expect(t.describe()).toBe("trying canvases (gpu –, cpu – ms)");
    const ms = { gpu: 12, cpu: 45 };
    for (let k = 0; k < 2 * CanvasTrial.TRIAL; k++) {
      expect(t.chosen).toBeNull();
      const kind = t.next();
      expect(kind).toBe(k % 2 ? "cpu" : "gpu");
      t.record(kind, ms[kind] + (k % 3));
    }
    expect(t.chosen).toBe("gpu");
    expect(t.next()).toBe("gpu");
    expect(t.describe()).toBe("gpu canvas (gpu 13, cpu 46 ms)");
    const slowGpu = new CanvasTrial();
    for (let k = 0; k < 2 * CanvasTrial.TRIAL; k++) {
      const kind = slowGpu.next();
      slowGpu.record(kind, kind === "gpu" ? 30 : 20);
    }
    expect(slowGpu.chosen).toBe("cpu");
  });

  it("uses the canvas ?canvas= asks for, without a trial", () => {
    expect(canvasAsked("?canvas=cpu")).toBe("cpu");
    expect(canvasAsked("?grab=main&canvas=gpu")).toBe("gpu");
    expect(canvasAsked("?canvas=fast")).toBeNull();
    const t = new CanvasTrial("cpu");
    t.record(t.next(), 40);
    expect(t.next()).toBe("cpu");
    expect(t.describe()).toBe("cpu canvas");
  });
});
