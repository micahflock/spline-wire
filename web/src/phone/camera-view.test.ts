// @vitest-environment happy-dom
// The camera view when it does not get as far as a picture: what it says, and that it lets go of the camera. (With a
// picture it is tested in Chromium, e2e/camera*.spec.ts.)
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { WAITING_MS } from "../camera/failure";
import { NO_PHOTO } from "../camera/nudge";
import { type CameraDeps, CameraView } from "./camera-view";
import { DEFAULT_SETTINGS } from "./settings";

const PAGE = readFileSync("phone/index.html", "utf8");
const CAM = PAGE.slice(PAGE.indexOf('<div class="cam" id="cam"'), PAGE.indexOf('<div id="toast"'));
const $ = (id: string) => document.getElementById(id)!;
const card = () => ($("cam-fail").hidden ? null : $("cam-fail-title").textContent);
const starting = () => document.documentElement.classList.contains("cam-starting");
const chain = { n_pins: 13, pitch_mm: 13, half_width_mm: 4.39, fiducial: "ring", fiducial_mm: 6.75 } as unknown as Awaited<ReturnType<CameraDeps["chain"]>>;

class Track {
  readyState = "live";
  label = "camera2 0, facing back";
  addEventListener() {}
  stop() {
    this.readyState = "ended";
  }
  getSettings = () => ({ deviceId: "main", width: 3024, height: 4032 });
  getCapabilities = () => ({});
  getConstraints = () => ({});
  applyConstraints = async () => {};
}

const views: CameraView[] = [];
/** The view on a phone whose getUserMedia is `getUserMedia` (null: none), its cameras named (allowed before) or not. */
function make(getUserMedia: (() => Promise<unknown>) | null, { allowed = false, deps = {} }: { allowed?: boolean; deps?: Partial<CameraDeps> } = {}) {
  document.body.innerHTML = CAM;
  vi.stubGlobal("isSecureContext", true);
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: getUserMedia && {
    getUserMedia, enumerateDevices: async () => [{ kind: "videoinput", deviceId: allowed ? "main" : "", label: allowed ? new Track().label : "" }],
  } });
  const video = $("cam-video") as HTMLVideoElement;
  for (const [k, value] of Object.entries({ videoWidth: 3024, videoHeight: 4032, readyState: 4, srcObject: null })) Object.defineProperty(video, k, { configurable: true, writable: true, value });
  video.play = async () => {};
  Object.assign(video, { requestVideoFrameCallback: () => 0 });    // no frame comes
  const did: string[] = [];
  const view = new CameraView({
    chain: async () => chain, settings: () => DEFAULT_SETTINGS, saveCamera: () => {}, engineReady: () => true,
    analyse: async () => ({ order: [], gaps: [], tilt_deg: null, link_residual_max_mm: null, tilt_dir: null }),
    still: () => {}, systemCamera: () => did.push("system camera"), upload: () => did.push("upload"), teach: () => {}, ...deps,
  });
  views.push(view);
  return { view, did };
}
const camera = () => {
  const track = new Track();
  return { track, stream: { getTracks: () => [track], getVideoTracks: () => [track] } };
};

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("Worker", class { postMessage() {} terminate() {} });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});
afterEach(() => {
  for (const v of views.splice(0)) v.close();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the camera view without a picture", () => {
  it("says it is waiting for permission while the camera does not answer, and opens if it then does", async () => {
    let allow!: (s: unknown) => void;
    const { view } = make(() => new Promise((r) => (allow = r)));
    void view.start();
    await vi.advanceTimersByTimeAsync(WAITING_MS - 100);
    expect(card()).toBeNull();
    expect(starting()).toBe(true);
    await vi.advanceTimersByTimeAsync(200);
    expect(card()).toBe("Waiting for permission to use the camera.");
    expect($("cam-fail-system").hidden).toBe(false);
    expect(starting()).toBe(false);
    expect(view.isOpen).toBe(true);
    const { track, stream } = camera();
    allow(stream);
    await vi.advanceTimersByTimeAsync(3000);
    expect(card()).toBeNull();
    expect($("cam-live").hidden).toBe(false);
    expect($("cam-live").dataset.ready).toBe("true");
    expect(starting()).toBe(false);
    expect(track.readyState).toBe("live");
    await vi.advanceTimersByTimeAsync(WAITING_MS);
    expect(card()).toBeNull();
  });

  it("does not speak of permission once the camera has been allowed", async () => {
    const { view } = make(() => new Promise(() => {}), { allowed: true });
    void view.start();
    await vi.advanceTimersByTimeAsync(WAITING_MS + 100);
    expect(card()).toBe("The camera is taking a long time to start.");
  });

  it("lets go of a camera that answers after the person went another way", async () => {
    let allow!: (s: unknown) => void;
    const { view, did } = make(() => new Promise((r) => (allow = r)));
    void view.start();
    await vi.advanceTimersByTimeAsync(WAITING_MS + 100);
    $("cam-fail-upload").click();
    expect(did).toEqual(["upload"]);
    expect(view.isOpen).toBe(false);
    const { track, stream } = camera();
    allow(stream);
    await vi.advanceTimersByTimeAsync(WAITING_MS);
    expect(track.readyState).toBe("ended");
    expect(view.isOpen).toBe(false);
  });

  it("says why the camera was refused, after the wait or before it", async () => {
    for (const ms of [500, WAITING_MS + 500]) {
      const { view } = make(() => new Promise((_, no) => setTimeout(() => no(new DOMException("Permission denied", "NotAllowedError")), ms)));
      void view.start();
      await vi.advanceTimersByTimeAsync(2 * WAITING_MS);
      expect(card()).toBe("splinelink doesn't have permission to use the camera.");
      view.close();
    }
  });

  it("says that the chain's details could not be loaded, and gives the camera back", async () => {
    const { track, stream } = camera();
    let online = false;
    const { view } = make(async () => stream, { deps: { chain: async () => {
      if (!online) throw new Error("chains.json: HTTP 503");
      return chain;
    } } });
    void view.start();
    await vi.advanceTimersByTimeAsync(1000);
    expect(card()).toBe("The chain's details couldn't be loaded.");
    expect(track.readyState).toBe("ended");
    // As the card says: closed, and Scan tapped again with the connection back.
    $("cam-fail-close").click();
    online = true;
    track.readyState = "live";
    void view.start();
    await vi.advanceTimersByTimeAsync(1000);
    expect(card()).toBeNull();
    expect($("cam-live").dataset.ready).toBe("true");
  });

  it("offers the system camera and Upload after a while, even if nothing at all comes of the frames", async () => {
    const { view, did } = make(async () => camera().stream);
    const open = async () => {
      void view.start();
      await vi.advanceTimersByTimeAsync(NO_PHOTO.STALLED_MS - 100);
      expect($("cam-ways").hidden).toBe(true);
      await vi.advanceTimersByTimeAsync(1500);
      expect($("cam-ways").hidden).toBe(false);
      expect($("cam-nudge").hidden).toBe(true);
    };
    await open();
    $("cam-ways-later").click();
    await vi.advanceTimersByTimeAsync(3 * NO_PHOTO.MOST_MS);
    expect($("cam-ways").hidden).toBe(true);
    expect(view.isOpen).toBe(true);
    view.close();
    for (const [key, what] of [["cam-ways-system", "system camera"], ["cam-ways-upload", "upload"]] as const) {
      await open();
      $(key).click();
      expect(did.pop()).toBe(what);
      expect(view.isOpen).toBe(false);
    }
  });

  it("sends the person to another browser from one without a camera, not to the https:// address they are at", async () => {
    const { view } = make(null);
    await view.start();
    expect(card()).toBe("This browser doesn't let websites use the camera.");
    expect($("cam-fail-text").textContent).toContain("Safari or Chrome");
    expect($("cam-fail-https").hidden).toBe(true);
  });
});
