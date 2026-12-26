import { afterEach, describe, expect, it, vi } from "vitest";
import type { QrReply, QrRequest } from "./qr-worker";
import { QR_AGAIN_MS, QR_EVERY_FRAMES, QR_REST, QrScan, type QrWorkerLike, cornersInVideo, qrFrameSize } from "./qr-scan";

/** A worker that keeps what it is sent; reply() answers the last request. */
function fakeWorker() {
  const sent: { msg: QrRequest; transfer: Transferable[] }[] = [];
  let terminated = 0;
  const w: QrWorkerLike = {
    onmessage: null, onerror: null, onmessageerror: null,
    postMessage: (msg, transfer) => void sent.push({ msg, transfer }),
    terminate: () => void terminated++,
  };
  const reply = (r: QrReply) => w.onmessage?.({ data: r } as MessageEvent<QrReply>);
  return { w, sent, reply, terminated: () => terminated };
}

/** VideoFrame as Safari on iPhone makes it of a portrait video: the sensor's landscape. */
class FakeFrame {
  static made = 0;
  static fail: Error | null = null;
  displayWidth = 4032;
  displayHeight = 3024;
  close = vi.fn();
  constructor() {
    if (FakeFrame.fail) throw FakeFrame.fail;
    FakeFrame.made++;
  }
}

/** The page's canvas: counts its draws. */
function fakeDocument() {
  const draws: number[][] = [];
  const g = {
    drawImage: (_v: unknown, ...a: number[]) => void draws.push(a),
    getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
  };
  vi.stubGlobal("document", { createElement: () => ({ width: 0, height: 0, getContext: () => g }) });
  return draws;
}

/** `n` video frames go by. */
function ticks(scan: QrScan, n: number): void {
  for (let k = 0; k < n; k++) scan.tick();
}

const video = { videoWidth: 3024, videoHeight: 4032 } as HTMLVideoElement;

afterEach(() => {
  vi.unstubAllGlobals();
  FakeFrame.made = 0;
  FakeFrame.fail = null;
});

describe("qrFrameSize", () => {
  it("reads a frame at its own size up to QR_SIZE on its longer side", () => {
    expect(qrFrameSize(3024, 4032)).toEqual({ width: 1536, height: 2048 });
    expect(qrFrameSize(4032, 3024)).toEqual({ width: 2048, height: 1536 });
    expect(qrFrameSize(1440, 1920)).toEqual({ width: 1440, height: 1920 });   // the fast stream: as it is
  });
});

describe("cornersInVideo", () => {
  // A 4032×3024 frame of a 3024×4032 video, read at 2048×1536: a point a quarter across and a third down the frame.
  const read = { width: 2048, height: 1536 }, at = [512, 512];
  it("scales a frame read smaller back to the frame, and turns it as the video shows it (grab.ts, transformFor)", () => {
    expect(cornersInVideo(at, read, 4032, 3024, 0)).toEqual([1008, 1008]);
    expect(cornersInVideo(at, read, 4032, 3024, 90)).toEqual([3024 - 1008, 1008]);     // shown (frameH - v, u)
    expect(cornersInVideo(at, read, 4032, 3024, 180)).toEqual([4032 - 1008, 3024 - 1008]);
    expect(cornersInVideo(at, read, 4032, 3024, 270)).toEqual([1008, 4032 - 1008]);   // shown (v, frameW - u)
  });
});

describe("the QR scan", () => {
  it("hands the worker a VideoFrame where the grab is in a worker: the page draws nothing", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const found = vi.fn();
    const { w, sent, reply } = fakeWorker();
    const scan = new QrScan(found, () => w);
    expect(scan.frame(video, true, 90)).toBe(true);
    expect(sent).toHaveLength(1);
    const { msg, transfer } = sent[0]!;
    expect(msg).toMatchObject({ width: 2048, height: 1536 });        // the frame the way it comes, at QR_SIZE
    const handed = "frame" in msg ? msg.frame : null;
    expect(handed).toBeInstanceOf(FakeFrame);
    expect(transfer).toEqual([handed]);                                // transferred, not copied
    expect(scan.where).toBe("worker");
    expect(scan.describe()).toMatch(/^1 × page \d+\.\d ms, worker –$/);
    // Every QR_EVERY_FRAMES frames, and not while the worker has a frame.
    ticks(scan, QR_EVERY_FRAMES - 1);
    expect(scan.frame(video, true, 90)).toBe(false);
    ticks(scan, 1);
    expect(scan.frame(video, true, 90)).toBe(false);
    reply({ text: "code", ms: 412.3, scale: "half", grabMs: 52.6, canvas: "gpu" });
    expect(found).toHaveBeenCalledWith(expect.objectContaining({ text: "code", fresh: true }));
    expect(scan.describe()).toMatch(/^1 × page \d+\.\d ms, worker 53\+412 ms gpu, read half$/);
    expect(scan.frame(video, true, 90)).toBe(true);                        // due while the worker had a frame
    reply({ text: null, ms: 400, scale: null, grabMs: 50, canvas: "gpu" });
    ticks(scan, QR_EVERY_FRAMES - 1);
    expect(scan.frame(video, true, 90)).toBe(false);
    ticks(scan, 1);
    expect(scan.frame(video, true, 90)).toBe(true);
    reply({ text: "code", ms: 400, scale: "full", grabMs: 50, canvas: "gpu" });
    expect(found).toHaveBeenCalledTimes(2);                            // every read, the code read again not fresh
    expect(found).toHaveBeenLastCalledWith(expect.objectContaining({ text: "code", fresh: false }));
    expect(FakeFrame.made).toBe(3);
  });

  it("reads on the page, as before, where the grab is on the page", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const draws = fakeDocument();
    const { w, sent, reply } = fakeWorker();
    const scan = new QrScan(() => {}, () => w);
    expect(scan.frame(video, false)).toBe(true);
    expect(FakeFrame.made).toBe(0);
    expect(draws).toEqual([[0, 0, 1536, 2048]]);                       // the video upright, at QR_SIZE
    const { msg, transfer } = sent[0]!;
    expect(msg).toMatchObject({ width: 1536, height: 2048 });
    const data = "data" in msg ? msg.data : null;
    expect(data?.length).toBe(1536 * 2048 * 4);
    expect(transfer).toEqual([data?.buffer]);
    reply({ text: null, ms: 380, scale: null });
    expect(scan.where).toBe("page");
    expect(scan.why).toBe("");
    expect(scan.describe()).toMatch(/^1 × page \d+(\.\d)? ms, worker 380 ms$/);
  });

  it("reads on the page from then on when a VideoFrame cannot be made", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    FakeFrame.fail = new TypeError("no frame");
    const draws = fakeDocument();
    const { w, sent, reply } = fakeWorker();
    const scan = new QrScan(() => {}, () => w);
    expect(scan.frame(video, true, 90)).toBe(true);
    expect(scan.why).toBe("VideoFrame failed (TypeError)");
    expect("data" in sent[0]!.msg).toBe(true);
    reply({ text: null, ms: 1, scale: null });
    FakeFrame.fail = null;
    expect((ticks(scan, QR_EVERY_FRAMES), scan.frame(video, true, 90))).toBe(true);
    expect(FakeFrame.made).toBe(0);                                    // not tried again
    expect(draws).toHaveLength(2);
  });

  it("reads on the page from the next frame when the worker cannot draw a VideoFrame", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const draws = fakeDocument();
    const found = vi.fn();
    const { w, sent, reply } = fakeWorker();
    const scan = new QrScan(found, () => w);
    expect(scan.frame(video, true, 90)).toBe(true);
    reply({ text: null, ms: 0, scale: null, error: "Error: no 2D context on an OffscreenCanvas" });
    expect(scan.why).toBe("worker: Error: no 2D context on an OffscreenCanvas");
    expect(scan.frames).toBe(0);                                       // nothing decoded
    expect((ticks(scan, QR_EVERY_FRAMES), scan.frame(video, true, 90))).toBe(true);
    expect("data" in sent[1]!.msg).toBe(true);
    expect(draws).toHaveLength(1);
    reply({ text: "code", ms: 1, scale: "full" });
    expect(found).toHaveBeenCalledWith(expect.objectContaining({ text: "code", fresh: true }));
  });

  it("reads on the page when a VideoFrame cannot be sent, and gives the frame back", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    fakeDocument();
    const { w, sent } = fakeWorker();
    const frames: FakeFrame[] = [];
    w.postMessage = (msg, transfer) => {
      if ("frame" in msg) {
        frames.push(msg.frame as unknown as FakeFrame);
        throw new DOMException("not transferable", "DataCloneError");
      }
      sent.push({ msg, transfer });
    };
    const scan = new QrScan(() => {}, () => w);
    expect(scan.frame(video, true, 90)).toBe(true);
    expect(frames[0]!.close).toHaveBeenCalled();
    expect(scan.why).toBe("VideoFrame not sent (DataCloneError)");
    expect("data" in sent[0]!.msg).toBe(true);
  });

  it("asks for the canvas ?canvas= names, and stops for good when the worker fails", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const { w, sent, terminated } = fakeWorker();
    const scan = new QrScan(() => {}, () => w, "cpu");
    scan.frame(video, true, 90);
    expect(sent[0]!.msg).toMatchObject({ canvas: "cpu" });
    w.onerror?.({} as ErrorEvent);
    expect(terminated()).toBe(1);
    expect((ticks(scan, 10 * QR_EVERY_FRAMES), scan.frame(video, true, 90))).toBe(false);
  });

  it("says where the code is in the video, turned back from a turned frame; a frame turned an unknown way is read on the page", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const draws = fakeDocument();
    const found = vi.fn();
    const { w, sent, reply } = fakeWorker();
    let now = 0;
    const scan = new QrScan(found, () => w, null, () => now);
    // The grab's check has not found the turn: this frame is read upright, on the page, and the worker is kept.
    expect(scan.frame(video, true, null)).toBe(true);
    expect(FakeFrame.made).toBe(1);
    expect(draws).toHaveLength(1);
    expect(scan.where).toBe("page");
    expect(scan.why).toBe("");
    // Corners of the 1536×2048 read: back in the 3024×4032 video's pixels.
    reply({ text: "code", ms: 1, scale: "full", corners: [100, 200, 300, 200, 300, 400, 100, 400] });
    expect(found).toHaveBeenLastCalledWith({ text: "code", corners: [196.875, 393.75, 590.625, 393.75, 590.625, 787.5, 196.875, 787.5],
      width: 3024, height: 4032, fresh: true });
    // Turned 90° (found by the check): drawn in the worker the sensor's way round, the corners turned back.
    now = QR_AGAIN_MS;
    expect((ticks(scan, QR_EVERY_FRAMES), scan.frame(video, true, 90))).toBe(true);
    expect("frame" in sent[1]!.msg).toBe(true);
    reply({ text: "code", ms: 1, scale: "full", corners: [512, 512, 512, 512, 512, 512, 512, 512] });
    expect(found).toHaveBeenLastCalledWith(expect.objectContaining({ corners: [2016, 1008, 2016, 1008, 2016, 1008, 2016, 1008], fresh: false }));
    // Not read for longer than QR_AGAIN_MS: fresh again, as a second scan.
    now += QR_AGAIN_MS + 1;
    expect((ticks(scan, QR_EVERY_FRAMES), scan.frame(video, true, 90))).toBe(true);
    reply({ text: "code", ms: 1, scale: "half" });
    expect(found).toHaveBeenLastCalledWith(expect.objectContaining({ corners: null, fresh: true }));
    expect(found).toHaveBeenCalledTimes(3);
  });

  it("rests by what the last read cost while a chain is in view, and not at all without one or with a code in view", () => {
    vi.stubGlobal("VideoFrame", FakeFrame);
    const { w, reply } = fakeWorker();
    let now = 0;
    const scan = new QrScan(() => {}, () => w, null, () => now);
    /** Read a frame costing `cost` ms from `now` on; then the ms until the next is taken, the video at 30 frames/s. */
    const next = (cost: number, text: string | null, paced: boolean): number => {
      now += cost;
      reply({ text, ms: 0.8 * cost, scale: text ? "full" : null, grabMs: 0.2 * cost, canvas: "gpu" });
      const done = now;
      do {
        now += 1000 / 30;
        scan.tick();
      } while (!scan.frame(video, true, 90, paced));
      return now - done;
    };
    expect(scan.frame(video, true, 90, true)).toBe(true);                  // the first at once, chain or not
    expect(next(2000, null, true)).toBeGreaterThanOrEqual(QR_REST * 2000);
    expect(next(2000, null, true)).toBeLessThan(QR_REST * 2000 + 50);
    expect(next(2000, null, false)).toBeLessThan(1050);                    // the chain gone: as ever
    expect(next(2000, "code", true)).toBeLessThan(1050);                   // a code in view with the chain
    expect(next(200, null, true)).toBeLessThan(1050);                      // a fast phone: as ever
  });
});
