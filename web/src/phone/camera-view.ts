// The phone page's camera (web-build.md D16, step 5): a live view (a card over the page)
// of the rear camera with the chain traced over it, a coach that says what to
// fix, and the still taken when the chain has been steady for a moment. There
// is no shutter: the coach takes the still, the lock-on rings on the pins showing
// the hold (the library picker on the page is the way round it).
// The diagnostics show under the card in debug mode, and not at all otherwise. The card carries the coach's phase (data-phase) and whether the view is
// ready to take a still (data-ready), for the tests.
//
// The decisions are in src/camera/ (which camera, focal lengths for frames),
// src/overlay/ (blobs, coach, the loop) and lenses.ts; this file is the
// browser's half: the stream, the frames, the drawing and the still.
//
// The still. ImageCapture.takePhoto() at the largest photo size gives the full
// sensor with its EXIF (S2: iPhone 4032×3024 in 1.3 s, Pixel 0.6 s). Where it
// is missing (Firefox) or fails, the still is the full-resolution video frame,
// which has no EXIF: it is measured with the frame's focal length
// (lenses.frameFocal) and marked so the person can tell.
//
// The stream is opened once, at the full 4:3 sensor size, so the still's focal
// length applies to the frames unchanged (S3: iPhone 3024×4032) and so that no
// second request at another size is needed: Firefox on a Pixel refused several
// (NotAllowedError). It is released as soon as the still is taken, the view is
// closed or the page is hidden: iOS keeps the camera light on otherwise.

import { chooseCamera, labelled, rearCameras, type CameraInfo } from "../camera/choose";
import { QR_CHAIN_PINS, QR_QUIET_MS, QrScan } from "../camera/qr-scan";
import { FULL_STREAM, smallStill, stillSize, streamFor, type StreamSize } from "../camera/stream";
import { canvasAsked, compareGrays, FrameGrab, grayCorrelation, grayDifference, turnsFor, whyNotWorker, type GrabWorkerLike } from "../camera/grab";
import { frameLight, FrameRate, LightMeter, trackExposure } from "../camera/light";
import { estimatingIntervalMs, type Size } from "../camera/focal";
import { PartialLock } from "../camera/nudge";
import type { FrameAnalysis, FramePoints } from "../core/protocol";
import type { ChainSpec, Point } from "../core/types";
import { releaseScratch, toGray } from "../overlay/blobs";
import { ArrowAnimator, HoldAnimator, lockAlpha, lockRadius } from "../overlay/animate";
import { COACH } from "../overlay/coach";
import type { Region } from "../overlay/region";
import type { CoachState } from "../overlay/types";
import { OverlaySession, type OverlayView } from "../overlay/session";
import { regionLine } from "../overlay/work-size";
import { followChain } from "../overlay/trace";
import { pinsText, sayFor } from "../overlay/words";
import { browserInfo, uaData, type UAData } from "./browser";
import { frameFocal, ultraWides, type FrameFocal } from "./lenses";
import { liveWorkSize, type LiveView, type Settings } from "./settings";

export interface Still {
  file: File;
  /** "photo": takePhoto, with the camera's EXIF; "frame": a video frame, none. */
  kind: "photo" | "frame";
  camera: string;
  facing: string | null;
  /** For a frame: the focal length it is to be measured with (null: estimate it). */
  frameFocal: FrameFocal | null;
  /** The chain the overlay last saw, in video pixels, and the video's size: to compare fields of view. */
  frameChain: Point[];
  frameSize: Size;
  /** From the coach's call to the still's bytes. */
  ms: number;
  /** Where `ms` went, ms (debug mode's photo details): the stream back to the full sensor and
   * the video at its size (0 when it was full already), the photo sizes read, takePhoto. */
  steps?: StillSteps;
  /** For a frame: why takePhoto gave no photo ("NotSupportedError: …"), if it was tried. */
  why?: string;
}

export interface StillSteps { full: number; caps: number; take: number }

/** The steps in words: "full stream 820, sizes 12, takePhoto 1010 ms". */
export function stillStepsText(s: StillSteps): string {
  return `full stream ${Math.round(s.full)}, sizes ${Math.round(s.caps)}, takePhoto ${Math.round(s.take)} ms`;
}

export interface CameraDeps {
  chain(): Promise<ChainSpec>;
  settings(): Settings;
  saveCamera(camera: CameraInfo): void;
  /** The phone's cameras as the view last found them (Settings, Camera, lists the back ones). */
  camerasListed?(devices: CameraInfo[]): void;
  engineReady(): boolean;
  analyse(points: FramePoints): Promise<FrameAnalysis>;
  /** The still, after the camera has been released. */
  still(still: Still): void;
  /** Open the file input's camera (a fresh tap: the browser wants one). */
  systemCamera(): void;
  /** The person chose Upload a photo: the page switches mode (the view is closed first). */
  upload(): void;
  /** Pick a photo to learn the focal length from (settings). */
  teach(): void;
  /** The view closed by itself (not the person's Close, Upload or back gesture): why, in a few words. */
  closedBy?(why: string): void;
  /** The view opened (true) or closed (false), whatever closed it: the computer's coach is told. */
  opened?(open: boolean): void;
  /** A QR code seen in the frames (once per code while the view is open): the desktop page's pairing code. */
  code?(text: string): void;
  /** This camera's still came back small with the fast stream (camera/stream.ts): open it at full size from now on. */
  fullStream?(cameraLabel: string): void;
}

interface PhotoCaps {
  imageWidth?: { max?: number };
  imageHeight?: { max?: number };
}
interface ImageCaptureLike {
  takePhoto(options?: { imageWidth?: number; imageHeight?: number }): Promise<Blob>;
  getPhotoCapabilities(): Promise<PhotoCaps>;
}
type VideoWithCallback = HTMLVideoElement & {
  requestVideoFrameCallback?(cb: (now: number, meta?: { width: number; height: number; presentedFrames?: number }) => void): number;
};

/** The frame rate asked for; the size is camera/stream.ts's (the full 4:3 sensor,
 * iPhone and Samsung 4032×3024, Pixel 4080×3072, delivered portrait; or the fast
 * 1440×1920). Ideal, not exact: a camera that cannot still opens. */
const FRAME_RATE = { frameRate: { ideal: 30 } };

type WorkMode = "gpu" | "cpu";
interface WorkCanvas {
  canvas: HTMLCanvasElement | OffscreenCanvas;
  g: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
}
/** Frames each work canvas is tried on before choosing. */
const TRIAL_FRAMES = 8;

/** How long a page hidden while the camera was asked for (a permission
 * prompt) may take to show again before the camera is given back, ms. */
const VISIBLE_AGAIN_MS = 1500;

/** The longest the view stays hidden waiting for the camera to settle at its final size (settled()):
 * past this it is shown anyway, so a camera that never reports its size does not leave it waiting. */
const SETTLE_MS = 2500;

/** A video frame callback this late, with the video playing, means the browser
 * stopped giving them (as it may for a video covered by Settings' chain-only
 * view): frames are then taken on animation frames, as without the callback. */
const VFC_STALL_MS = 1000;

/** After a change to the track's constraints, how long a frame of another size than the video's is
 * taken as the stream still changing (skipped) rather than as the frame grab failing. */
const CONSTRAIN_SETTLE_MS = 1500;

/** Time per frame the page spends on the overlay, as a share of the time between frames. */
const BUSY_SHARE = 0.5;

/** For the console and the performance test (window.phone.camera). */
export interface CameraStats {
  camera: string;
  size: string;
  /** grab + gray (ms) and blobs (ms) of recent frames. */
  grabMs: number[];
  blobMs: number[];
  /** Frames drawn from each kind of region (overlay/region.ts), and the last region drawn. */
  regions: Record<Region["kind"], number>;
  region: string;
  /** The work size the regions are drawn at (overlay/work-size.ts): "work standard", "work auto: small ×0.75". */
  workSize: string;
  /** Where frames are grabbed (camera/grab.ts): "worker", "check" (trying it), or "main: why". */
  grab: string;
  /** The worker's canvas and its trial (camera/grab.ts, CanvasTrial.describe). */
  canvas: string;
  /** The page's own time per frame (ms): all of it when the page grabs; taking
   * the VideoFrame and posting it when the worker does. */
  pageMs: number[];
  frames: number;
  skipped: number;
  analysed: number;
  analyseMs: number[];
  focal: string;
  /** Which work canvas was chosen, and the trial's medians. */
  work: string;
  /** The stream's size and why (camera/stream.ts, streamFor). */
  stream: string;
  /** The QR scan beside the overlay (camera/qr-scan.ts, QrScan.describe): frames decoded × the page's time
   * for the last (ms: the VideoFrame and the post, or the draw and read back), the worker's draw and read
   * back where it drew (and its canvas) + its decode (ms), which read found the last code, frames held off,
   * and why the page draws when it does on its own account: "3 × page 0.1 ms, worker 38+420 ms gpu, read full". */
  qr: string;
  imageCapture: boolean;
  takePhotoMs: number | null;
  takePhotoError: string | null;
  still: string | null;
  /** The last takePhoto still's size (JPEG or PNG), read with the fast stream (camera/stream.ts). */
  stillSize: string | null;
  /** Why the view last closed by itself, if it did. */
  closedBy: string | null;
  /** The browser, OS, phone and build, as the info's first line shows them. */
  browser: string;
  /** The way the arrow over the chain last pointed (frame axes, y down), or null with none drawn. */
  arrow: [number, number] | null;
  /** Holds broken, by the problem that broke them (overlay/coach.ts): "moving 3, pins-missing 1". */
  breaks: string;
  /** What paces the frames: "video frames" (requestVideoFrameCallback), or "animation frames" and why. */
  loop: string;
  /** Settings, Live camera shows: the video in colour or grey under the chain, or only the chain. */
  shows: LiveView;
  /** How the last opening went (debug mode's "open" line), ms from Scan: when the video's size changed and to
   * what, when the view was shown and uncovered (COVER_MS), and the frames' sizes in the first 600 ms shown. */
  opening: string;
  /** The light meter's readings and verdict (camera/light.ts, LightMeter.text). */
  light: string;
  /** The torch: "none" (the camera has none), "off", "on", or why it could not be set. */
  torch: string;
  /** The light meter's verdict: low light (the Low light note shows it, with the torch key). */
  dim: boolean;
}

/** How long the picture stays covered once the view shows (phone.css .cam-cover), ms; `?camcover=` sets it
 * (debug). On iPhone a new camera picture is shown small in the middle, then at 75 % of the card, then whole:
 * 0.2, 0.4 and 0.6 s after its first frame with the view seen throughout, and while the view was hidden it
 * stopped at 75 % until shown, then took 0.25-0.35 s more (owner's recordings, 2026-11-29, builds 59 and 60).
 * Covered, the picture is seen by Safari but not by the person, and fades in whole. */
const COVER_MS = coverMs(new URLSearchParams(location.search).get("camcover"));

/** `?camcover=` as ms: a number of 0 or more (0 is no cover), else the default 450. */
export function coverMs(asked: string | null): number {
  const n = asked === null || asked.trim() === "" ? NaN : Number(asked);
  return Number.isFinite(n) && n >= 0 ? n : 450;
}

export class CameraView {
  readonly stats: CameraStats = blankStats();
  /** How many back cameras the last opening saw. */
  rearCount = 0;
  private open = false;
  private gen = 0;
  private stream: MediaStream | null = null;
  private track: MediaStreamTrack | null = null;
  private capture: ImageCaptureLike | null = null;
  private caps: Promise<PhotoCaps | null> = Promise.resolve(null);
  private session: OverlaySession | null = null;
  private shooting = false;
  private lastWork = -Infinity;
  private gap = 0;
  private latest: OverlayView | null = null;
  private work: Partial<Record<WorkMode, WorkCanvas>> = {};
  /** Which work canvas is cheaper here, once tried (see workCanvas). */
  private workMode: WorkMode | null = null;
  private trial: Record<WorkMode, number[]> = { gpu: [], cpu: [] };
  /** The gray work frame, reused from frame to frame. */
  private gray = new Uint8Array(0);
  /** What Chromium tells of the phone when asked (browser.ts): the real Android version and model. */
  private ua: UAData | null = null;
  /** The camera is being asked for (getUserMedia): a permission prompt may be up. */
  private requesting = false;
  /** Another camera is being opened in place of the open one (switchTo). */
  private switching = false;
  /** The open stream was asked for at the fast size (camera/stream.ts). */
  private fast = false;
  /** The frame grab in a worker, when this browser can (camera/grab.ts). */
  private grab: FrameGrab | null = null;
  /** Looks for the desktop page's pairing code in the frames (camera/qr-scan.ts). */
  private qr: QrScan | null = null;
  /** The current still's steps (shoot, takePhoto). */
  private steps: StillSteps = { full: 0, caps: 0, take: 0 };
  /** When a chain was last tracked: no code is looked for until QR_QUIET_MS after. */
  private trackedAt = -Infinity;
  /** Frames the scan for a code was held off by a chain tracked lately (diagnostics). */
  private qrHeld = 0;
  /** The arrow and the lock-on rings as drawn: eased (overlay/animate.ts). */
  private readonly arrowShown = new ArrowAnimator();
  private readonly holdShown = new HoldAnimator();
  /** The opening's timeline (stats.opening): when start() began, and what happened since, in ms from then. */
  private openT0 = 0;
  private openEvents: string[] = [];
  private openShownAt: number | null = null;
  /** Where a fading arrow is drawn before it is laid over the video (drawArrowEased). */
  private arrowLayer: HTMLCanvasElement | null = null;
  /** The page's colours the overlay draws in, read when the view opens (the theme may change between). */
  private inkCache: { steady: string; fix: string; mark: string } | null = null;

  /** The curve's blue (steady), the Scan key's orange (something to fix) and white for the rest (the
   * links, the chain-only view's dots, the rings while looking: HELL MODE's colour there), from phone.css and hell.css. */
  private ink(): { steady: string; fix: string; mark: string } {
    if (!this.inkCache) {
      const css = getComputedStyle(document.documentElement);
      this.inkCache = { steady: css.getPropertyValue("--curve").trim() || "#2456f0", fix: css.getPropertyValue("--cap").trim() || "#ff5a14",
        mark: css.getPropertyValue("--cam-mark").trim() || "#ffffff" };
    }
    return this.inkCache;
  }
  /** The video frame callbacks stopped while the video played (VFC_STALL_MS): animation frames from then on. */
  private vfcStalled = false;
  /** The one VFC_STALL_MS timer of the frame loop: cleared at each frame and on close, so they do not pile up. */
  private stallTimer: ReturnType<typeof setTimeout> | undefined;
  /** Changes to the track's constraints (size, torch), one at a time: each applyConstraints replaces the last. */
  private constraints: Promise<unknown> = Promise.resolve();
  /** A constraint change is under way, or ended at this time (ms): the frames may not match the video's size yet. */
  private constraining = 0;
  private constrainedAt = -Infinity;
  /** Is the light too low (camera/light.ts)? Fed the video's frame rate, the scan's whole frames and the track's settings. */
  private readonly meter = new LightMeter();
  private readonly rate = new FrameRate();
  /** When the track's settings and the frame rate were last read into the meter. */
  private lightAt = -Infinity;
  /** The torch, as the person last set it: kept for the next opening while the page is open. */
  private torchOn = false;
  /** The open camera has a torch (its capabilities say so). */
  private torchCan = false;
  private shown = { title: "", detail: "", pins: "", phase: "", info: "" };
  private infoAt = 0;
  /** The live view half-locked (camera/nudge.ts): the chain in view, the still not taken. */
  private readonly lock = new PartialLock();
  /** The offer to teach the focal length, put away for the rest of the visit. */
  private nudgeDismissed = false;
  private nudgeOn = false;
  /** Whether the frames' focal length was known at the last info(): the stream goes fast when it becomes known. */
  private focalWasKnown: boolean | null = null;
  private readonly el: Record<string, HTMLElement>;
  private readonly video: VideoWithCallback;
  private readonly canvas: HTMLCanvasElement;

  constructor(private readonly deps: CameraDeps) {
    void uaData().then((d) => (this.ua = d));
    const $ = (id: string) => document.getElementById(id) as HTMLElement;
    this.el = Object.fromEntries(["cam", "cam-say-title", "cam-say-detail", "cam-count", "cam-info", "cam-fail",
      "cam-fail-title", "cam-fail-text", "cam-teach", "cam-live", "cam-torch", "cam-dim", "cam-nudge"].map((id) => [id, $(id)]));
    this.video = $("cam-video") as VideoWithCallback;
    this.canvas = $("cam-overlay") as HTMLCanvasElement;
    const sized = (what: string) => {
      this.fit();
      this.openNote(`${what} ${this.video.videoWidth}×${this.video.videoHeight}`);
    };
    this.video.addEventListener("loadedmetadata", () => sized("meta"));
    this.video.addEventListener("resize", () => sized("resize"));   // the stream's size changed (another camera, turned)
    // A tap on the page round the card closes the view (there is no close key). Not while the camera starts:
    // nothing is shown then, and a second tap on Scan would only cancel it.
    const cam = this.el["cam"]!;
    cam.addEventListener("click", (e) => {
      if (e.target === cam && !document.documentElement.classList.contains("cam-starting")) this.close();
    });
    // The page behind does not scroll: overflow: hidden (phone.css, html.cam-on) is not enough for touch on iOS.
    // Only the failure card and the diagnostics, which may be longer than the screen, scroll themselves.
    cam.addEventListener("touchmove", (e) => {
      if (!(e.target as Element).closest(".cam-fail, .cam-info")) e.preventDefault();
    }, { passive: false });
    $("cam-fail-close").onclick = () => this.close();
    this.el["cam-teach"]!.onclick = () => deps.teach();
    // Can't lock on? (camera/nudge.ts): either answer puts it away for the rest of the visit.
    $("cam-nudge-teach").onclick = () => {
      this.nudgeDismissed = true;
      this.showNudge(false);
      deps.teach();
    };
    $("cam-nudge-later").onclick = () => {
      this.nudgeDismissed = true;
      this.showNudge(false);
    };
    this.el["cam-torch"]!.onclick = () => void this.setTorch(!this.torchOn);
    $("cam-fail-system").onclick = () => {
      this.close();
      deps.systemCamera();
    };
    $("cam-fail-upload").onclick = () => {
      this.close();
      deps.upload();
    };
    window.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Escape" && this.open) this.close();
    });
    // Hidden (another app, the lock button): give the camera back now.
    // Not while the camera is being asked for: iOS's permission prompt (asked
    // once a visit) can report the page hidden, and closing then sent the
    // person back to the page on the first tap. start() looks again once the
    // camera has answered.
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden" && this.open && !this.requesting) this.closeBy("the page was hidden");
    });
    // The phone's back gesture closes the camera, not the page.
    addEventListener("popstate", () => {
      if (this.open) this.close(false);
    });
  }

  get isOpen(): boolean {
    return this.open;
  }

  /** Tracks this view holds that are still live: 0 once closed (the e2e test checks it). */
  liveTracks(): number {
    return this.stream?.getTracks().filter((t) => t.readyState === "live").length ?? 0;
  }

  /** Open the camera view. Failing to get the camera shows why, and the system camera instead. */
  async start(): Promise<void> {
    if (this.open) return;
    this.open = true;
    this.deps.opened?.(true);
    const gen = ++this.gen;
    Object.assign(this.stats, blankStats());
    this.shooting = false;
    this.latest = null;
    this.arrowShown.reset();
    this.inkCache = null;
    this.holdShown.reset();
    this.shown = { title: "", detail: "", pins: "", phase: "", info: "" };
    this.meter.reset();
    this.rate.reset();
    this.lightAt = -Infinity;
    this.torchCan = false;
    this.lightShown();
    this.lock.reset();
    this.showNudge(false);
    this.focalWasKnown = null;
    // What the last opening left on the view goes with it: say() and render() write only what changed
    // from `shown`, so an empty detail or count left the last one showing.
    for (const id of ["cam-say-title", "cam-say-detail", "cam-count", "cam-info"]) this.el[id]!.replaceChildren();
    this.el["cam"]!.hidden = false;
    this.stats.shows = this.deps.settings().liveView;
    this.inkCache = null;                          // the page's colours read again: HELL MODE may have come or gone
    this.el["cam"]!.classList.toggle("chain-only", this.stats.shows === "chain");
    this.el["cam"]!.classList.toggle("grey", this.stats.shows === "grey");
    this.el["cam-fail"]!.hidden = true;
    this.el["cam-live"]!.hidden = false;
    // The diagnostics only in debug mode (settings.ts), shown from the start.
    this.el["cam-info"]!.hidden = !this.deps.settings().debug;
    document.documentElement.classList.add("cam-on");
    // Not shown until the camera has settled (reveal): opening it switches lenses and sizes on the
    // way, which drew one box after another. Meanwhile the Scan key shows it is starting (phone.css).
    this.openT0 = performance.now();
    this.openEvents = [];
    this.openShownAt = null;
    this.openNote("start");
    document.documentElement.classList.add("cam-starting");
    history.pushState({ camera: true }, "");
    this.say("Starting the camera…", "");
    this.setReady(false);

    const md = navigator.mediaDevices;
    if (!window.isSecureContext || !md?.getUserMedia) {
      this.fail("insecure", null);
      return;
    }
    const s = this.deps.settings();
    const avoid = ultraWides(s);
    let devices = await cameras();
    // Labels are there only once the camera has been allowed (Chrome remembers
    // that; Safari asks each visit): then the right camera opens first time.
    const first = labelled(devices) ? chooseCamera(devices, s.camera, avoid) : null;
    let stream: MediaStream;
    this.requesting = true;
    this.fast = !!first && this.streamChoice(first.label).fast;
    try {
      stream = await request(first, this.fast ? this.streamChoice(first!.label).size : FULL_STREAM);
    } catch (e) {
      if (!first || (e as Error).name === "NotAllowedError") return this.fail("error", e as Error);
      this.fast = false;
      try {
        stream = await request(null, FULL_STREAM);             // the remembered camera is gone
      } catch (e2) {
        return this.fail("error", e2 as Error);
      }
    } finally {
      this.requesting = false;
    }
    // Hidden while it was asked for: a permission prompt, which gives the page
    // back in a moment; else the person left, and the camera is given back.
    if (gen === this.gen && !(await visibleWithin(VISIBLE_AGAIN_MS))) {
      stop(stream);
      this.closeBy("the page stayed hidden after the camera was allowed");
      return;
    }
    if (gen !== this.gen) {
      stop(stream);
      return;
    }
    await this.attach(stream, gen);
    if (gen !== this.gen) return;
    devices = await cameras();
    if (gen !== this.gen) return;
    const best = chooseCamera(devices, s.camera, avoid);
    if (best?.deviceId && best.deviceId !== this.current()?.deviceId) {
      // facingMode opened another camera: the virtual triple camera on iPhone,
      // the ultra-wide on a Galaxy S23 Ultra (S3).
      await this.switchTo(best, gen);
    }
    if (gen !== this.gen) return;
    this.listed(devices);
    const now = this.current();
    if (now) this.deps.saveCamera(now);
    await this.resize(gen);
    if (gen !== this.gen) return;
    await this.settled();
    if (gen !== this.gen) return;
    this.openNote("settled");
    // Shown covered (COVER_MS), so that Safari draws the picture whole before it is seen.
    this.el["cam-live"]!.classList.add("covered");
    this.reveal();
    setTimeout(() => {
      if (gen !== this.gen) return;
      this.el["cam-live"]!.classList.remove("covered");
      this.openNote("uncovered");
    }, COVER_MS);
    this.watchOpening(gen);
    // The chain before the session and its workers: a view closed meanwhile starts none of them.
    const chain = await this.deps.chain();
    if (gen !== this.gen) return;
    this.session = new OverlaySession({
      chain,
      focalPx: () => this.focal()?.px ?? null,
      // The torch on (the Light key): the coach keeps the pins out of its glare.
      torch: () => this.torchCan && this.torchOn,
      analyse: (p) => this.deps.analyse(p),
      show: (v) => this.draw(v),
      capture: () => this.shoot(),
      // Estimating the focal length costs more: three times as long as the last took, a second at most
      // (focal.ts estimatingIntervalMs; once a second until 2026-12-11).
      minIntervalMs: () => (this.focal() ? 0 : estimatingIntervalMs(this.session?.stats.lastAnalyseMs ?? 0)),
      // Standard unless chosen in debug mode (Settings, Live work size).
      workSize: liveWorkSize(this.deps.settings()),
    });
    this.grab = new FrameGrab(() => new Worker(new URL("../camera/grab-worker.ts", import.meta.url), { type: "module" }) as unknown as GrabWorkerLike,
      whyNotWorker(location.search), undefined, canvasAsked(location.search));
    this.stats.grab = this.grabText();
    this.qr = new QrScan((text) => this.deps.code?.(text), undefined, canvasAsked(location.search));
    this.trackedAt = -Infinity;
    this.qrHeld = 0;
    this.setReady(true);
    this.loop(gen);
  }

  /** The card takes the video's shape (phone.css, .cam-live.fit), so the picture fills it with no
   * black bars. Kept from one opening to the next: the same camera opens at the same shape. */
  private fit(): void {
    const v = this.video;
    if (!v.videoWidth || !v.videoHeight) return;
    // On the view, not the card: the diagnostics under the card place themselves by it too.
    this.el["cam"]!.style.setProperty("--cam-ar", String(v.videoWidth / v.videoHeight));
    this.el["cam"]!.classList.add("fit");
    this.el["cam-live"]!.classList.add("fit");
  }

  /** Until the video shows frames at the size its track has settled on (after the lens switch and
   * resize(); the video may be turned from the track's width and height), or SETTLE_MS at most. */
  private async settled(): Promise<void> {
    const v = this.video, until = performance.now() + SETTLE_MS;
    const sides = (a: number, b: number) => `${Math.min(a, b)}x${Math.max(a, b)}`;
    while (performance.now() < until) {
      const set = this.track?.getSettings();
      const want = set?.width && set?.height ? sides(set.width, set.height) : null;
      if (v.readyState >= 2 && v.videoWidth && (!want || want === sides(v.videoWidth, v.videoHeight))) return;
      await new Promise((r) => requestAnimationFrame(r));
    }
  }

  /** Show the view: the card (or why it failed) pops in, at its final shape. */
  private reveal(): void {
    this.fit();
    document.documentElement.classList.remove("cam-starting");
    if (this.openShownAt === null) {
      this.openShownAt = performance.now();
      this.openNote("shown");
    }
  }

  /** One event in the opening's timeline (stats.opening), at its time from start(). */
  private openNote(what: string): void {
    if (!this.open) return;
    this.openEvents.push(`${Math.round(performance.now() - this.openT0)} ${what}`);
    this.stats.opening = this.openEvents.join(", ");
  }

  /** The frames' sizes in the first 600 ms the view is shown, into the opening's timeline: one note a change. */
  private watchOpening(gen: number): void {
    const v = this.video;
    if (!v.requestVideoFrameCallback) return;
    let last = "";
    const each = (_: number, m?: { width: number; height: number }) => {
      if (gen !== this.gen || this.openShownAt === null || performance.now() - this.openShownAt > 600) return;
      const size = m ? `${m.width}×${m.height}` : "?";
      if (size !== last) this.openNote(`frame ${(last = size)}`);
      v.requestVideoFrameCallback!(each);
    };
    v.requestVideoFrameCallback(each);
  }

  /** Release the camera and hide the view. */
  /** Close by itself, and say why (deps.closedBy). */
  private closeBy(why: string): void {
    if (!this.open) return;
    this.close();
    this.stats.closedBy = why;
    this.deps.closedBy?.(why);
  }

  /** Debug mode turned on or off with the view open (a debug code scanned): its diagnostics shown or not. */
  debugChanged(): void {
    this.el["cam-info"]!.hidden = !this.deps.settings().debug;
  }

  close(fromButton = true): void {
    if (!this.open) return;
    this.open = false;
    this.deps.opened?.(false);
    this.gen++;
    clearTimeout(this.stallTimer);
    this.stallTimer = undefined;
    if (this.stream) stop(this.stream);
    this.stream = this.track = null;
    this.capture = null;
    this.session = null;
    this.grab?.close();
    this.grab = null;
    this.qr?.close();
    this.qr = null;
    this.video.srcObject = null;
    for (const w of Object.values(this.work)) w.canvas.width = w.canvas.height = 0;
    this.work = {};
    // The overlay's buffers go too (a phone counts canvas memory): drawn again at the next opening's size.
    this.canvas.width = this.canvas.height = 0;
    if (this.arrowLayer) this.arrowLayer.width = this.arrowLayer.height = 0;
    this.arrowLayer = null;
    this.gray = new Uint8Array(0);
    this.latest = null;
    releaseScratch();                            // the page's blob search's buffers (the worker's go with it)
    this.workMode = null;
    this.trial = { gpu: [], cpu: [] };
    this.el["cam"]!.hidden = true;
    this.el["cam-live"]!.classList.remove("covered");
    document.documentElement.classList.remove("cam-on", "cam-starting");
    if (fromButton && (history.state as { camera?: boolean } | null)?.camera) history.back();
  }

  /** The focal length the frames are analysed with, now. */
  focal(): FrameFocal | null {
    const v = this.video;
    if (!v.videoWidth) return null;
    return frameFocal(this.deps.settings(), this.current()?.label ?? null, { width: v.videoWidth, height: v.videoHeight });
  }

  // ---- the stream ----

  /** The size to open a camera at (camera/stream.ts). */
  private streamChoice(label: string) {
    const s = this.deps.settings();
    return streamFor({
      liveSize: s.liveSize,
      focalKnown: frameFocal(s, label || null, { width: 3024, height: 4032 }) !== null,
      imageCapture: typeof (globalThis as { ImageCapture?: unknown }).ImageCapture === "function",
      refused: s.fullStreamCameras.includes(label),
    });
  }

  /** The open stream at the size its camera should have (camera/stream.ts): a
   * camera opened before its name was known (the first tap of a visit) opens at
   * full size, and is made smaller here once it is known. Left as it is if the
   * camera will not change. */
  private async resize(gen = this.gen): Promise<void> {
    await this.constrain(gen, async (track) => {
      const want = this.streamChoice(track.label);
      this.stats.stream = want.why;
      if (want.fast === this.fast) return;
      try {
        await track.applyConstraints({ ...want.size, ...FRAME_RATE, ...this.torchConstraint() });
        if (gen === this.gen && track === this.track) this.fast = want.fast;
      } catch (e) {
        this.stats.stream = `${want.why}, not applied: ${(e as Error).name}`;
      }
    });
  }

  /** Change the open track's constraints, after any change under way (each applyConstraints replaces the
   * last, so two at once can undo each other: a size change dropping the torch, two torch taps crossing).
   * Skipped if the view closed or the track changed while it waited. While one runs, and for a moment
   * after, a frame of another size than the video's is skipped rather than taken as the grab failing. */
  private constrain(gen: number, change: (track: MediaStreamTrack) => Promise<void>): Promise<void> {
    const run = async () => {
      const track = this.track;
      if (gen !== this.gen || !track) return;
      this.constraining++;
      try {
        await change(track);
      } finally {
        this.constraining--;
        this.constrainedAt = performance.now();
      }
    };
    const next = this.constraints.then(run, run);
    this.constraints = next.catch(() => {});
    return next;
  }

  private current(): CameraInfo | null {
    if (!this.track) return null;
    return { deviceId: this.track.getSettings().deviceId ?? "", label: this.track.label };
  }

  private async attach(stream: MediaStream, gen: number): Promise<void> {
    if (gen !== this.gen) {
      stop(stream);                              // the view closed while this camera was asked for
      return;
    }
    const fast = this.fast;
    const old = this.stream;
    this.stream = stream;
    this.track = stream.getVideoTracks()[0] ?? null;
    if (old && old !== stream) stop(old);
    const track = this.track;
    if (!track) return;
    // The camera went away (another app took it, or it failed): close. Not
    // while switching cameras: iOS runs one camera at a time and ends the open
    // one as the next opens, and on the first tap of a visit the page switches
    // from the virtual triple camera it was given to the main lens (start()).
    track.addEventListener("ended", () => {
      if (this.open && this.track === track && !this.shooting && !this.switching) this.closeBy("the camera stopped");
    });
    // Firefox refused a second request at another size (S3): ask the live
    // track instead, only if it came well short of what it can do.
    try {
      const c = track.getCapabilities?.();
      const set = track.getSettings();
      const longMax = Math.max(c?.width?.max ?? 0, c?.height?.max ?? 0);
      if (!fast && longMax && Math.max(set.width ?? 0, set.height ?? 0) < 0.9 * longMax) {
        this.constraining++;
        try {
          await track.applyConstraints({ width: { ideal: c!.width!.max }, height: { ideal: c!.height!.max }, ...this.torchConstraint() });
        } finally {
          this.constraining--;
          this.constrainedAt = performance.now();
        }
      }
    } catch {
      /* keep the size it gave */
    }
    if (gen !== this.gen || this.track !== track) return;   // closed, or another camera attached meanwhile
    const IC = (globalThis as { ImageCapture?: new (t: MediaStreamTrack) => ImageCaptureLike }).ImageCapture;
    this.capture = IC ? new IC(track) : null;
    this.caps = this.capture ? this.capture.getPhotoCapabilities().catch(() => null) : Promise.resolve(null);
    this.stats.imageCapture = !!this.capture;
    this.video.srcObject = stream;
    await this.video.play().catch(() => {});
    if (gen !== this.gen || this.track !== track) return;
    this.stats.camera = track.label;
    // Another camera (or the first): its own torch, and its own light.
    this.meter.reset();
    this.rate.reset();
    this.torchCan = hasTorch(track);
    if (this.torchCan && this.torchOn) await this.constrain(gen, (t) => this.applyTorch(t));
    if (gen !== this.gen || this.track !== track) return;
    this.stats.torch = !this.torchCan ? "none" : this.torchOn ? this.stats.torch || "on" : "off";
    this.lightShown();
  }

  private async switchTo(camera: CameraInfo, gen: number): Promise<void> {
    if (!camera.deviceId || camera.deviceId === this.current()?.deviceId) return;
    const before = this.current();
    this.switching = true;
    try {
      const choice = this.streamChoice(camera.label);
      this.fast = choice.fast;
      await this.attach(await request(camera, choice.size), gen);   // stopped there if the view closed meanwhile
    } catch {
      // Keep the camera that is open (iOS may have stopped it: then open it again).
      if (gen === this.gen && this.track?.readyState === "ended" && before) {
        try {
          this.fast = false;
          await this.attach(await request(before, FULL_STREAM), gen);
        } catch (e) {
          if (gen === this.gen) this.fail("error", e as Error);
        }
      }
    } finally {
      this.switching = false;
    }
    const devices = await cameras();
    if (gen === this.gen) this.listed(devices);
  }

  /** The cameras found, for Settings (the camera is chosen there, not in the view). */
  private listed(devices: CameraInfo[]): void {
    this.rearCount = rearCameras(devices).filter((d) => d.deviceId).length;
    this.deps.camerasListed?.(devices);
  }

  // ---- frames ----

  private loop(gen: number): void {
    const v = this.video;
    let waiting = 0;
    const next = () => {
      if (gen !== this.gen) return;
      const id = ++waiting;
      // Whichever comes first for this wait; the other finds `waiting` moved on.
      const go = (now: number) => {
        if (id !== waiting) return;
        clearTimeout(this.stallTimer);
        tick(now);
      };
      clearTimeout(this.stallTimer);
      if (v.requestVideoFrameCallback && !this.vfcStalled) {
        v.requestVideoFrameCallback((now, meta) => {
          this.rate.frame(now, meta?.presentedFrames);
          go(now);
        });
        this.stallTimer = setTimeout(() => {
          if (id !== waiting || gen !== this.gen || v.paused || v.readyState < 2 || this.shooting) return;
          this.vfcStalled = true;
          this.stats.loop = `animation frames (no video frame for ${VFC_STALL_MS} ms)`;
          requestAnimationFrame(go);
        }, VFC_STALL_MS);
      } else {
        requestAnimationFrame(go);
      }
    };
    const tick = (now: number) => {
      if (gen !== this.gen) return;
      next();
      this.frame(now);
    };
    this.stats.loop = "requestVideoFrameCallback" in v && !this.vfcStalled ? "video frames" : this.stats.loop || "animation frames";
    next();
  }

  private frame(now: number): void {
    const v = this.video;
    if (this.shooting || !this.session || v.readyState < 2 || !v.videoWidth) return;
    // Leave the page at least half of its time: skip frames after a slow one;
    // and while the worker has the last frame, wait for it.
    if (now - this.lastWork < this.gap || this.grab?.busy) {
      this.stats.skipped++;
      return;
    }
    const t0 = performance.now();
    // A pairing code or chain card (camera/qr-scan.ts), looked for once a second
    // while no chain of QR_CHAIN_PINS or more is tracked or has been for QR_QUIET_MS:
    // measuring is never slowed, and look-alikes tracked for a moment do not stop it.
    // A frame it takes is the overlay's frame skipped, under the same budget;
    // asked before the region, so that it does not use up a step of the scan.
    if (this.session.trackedPins >= QR_CHAIN_PINS) this.trackedAt = now;
    const quiet = now - this.trackedAt > QR_QUIET_MS;
    if (this.qr && !quiet) this.qrHeld++;
    // Drawn in a worker, from a VideoFrame, where the live view grabs in one (camera/qr-scan.ts).
    if (this.qr && quiet && this.qr.frame(v, now, !!this.grab && this.grab.mode !== "main")) {
      const cost = this.qr.grabMs;
      this.stats.qr = this.qr.describe() + (this.qrHeld ? ` · held ${this.qrHeld}` : "") +
        (this.qr.why ? ` · on the page: ${this.qr.why}` : "");
      this.lastWork = now;
      this.gap = cost / BUSY_SHARE - cost;
      return;
    }
    // Only the part of the frame round the chain while it is tracked, drawn
    // finely; else the whole frame, or a quarter of it (overlay/region.ts).
    const r = this.session.region(v.videoWidth, v.videoHeight);
    // In a worker when the browser can (camera/grab.ts); a check frame is
    // grabbed here as well, and the two copies compared.
    let check: VideoFrame | null = null;
    // The check skips whole frames: a whole frame came out right on an iPhone
    // while regions came out shifted, so only a region tests the worker's drawing.
    if (this.grab && (this.grab.mode === "worker" || r.kind !== "full") && this.grab.wants()) {
      const frame = this.videoFrame();
      if (frame && this.grab.mode === "worker") {
        this.toWorker(frame, now, r, t0);
        return;
      }
      check = frame;
    }
    try {
      this.drawFrame(v, r, t0, now, check);
    } catch (e) {
      check?.close();                            // not handed to the worker: give the frame back
      throw e;
    }
  }

  /** The frame's region drawn and read here (the page's grab), the overlay fed, and a check frame handed on. */
  private drawFrame(v: VideoWithCallback, r: Region, t0: number, now: number, check: VideoFrame | null): void {
    const session = this.session!;
    // The trial takes turns, so that both canvases see the same mix of regions.
    const mode = this.workMode ?? (this.trial.gpu.length <= this.trial.cpu.length ? "gpu" : "cpu");
    const work = this.workCanvas(mode, r.workWidth, r.workHeight);
    // The whole frame, scaled and shifted so that the region lands on the
    // canvas: not drawImage's source rectangle, which Safari on iPhone took in
    // the camera sensor's landscape, not the portrait video's (owner's
    // screenshots, 2026-11-19: overlays off the chain, a chain in plain view
    // not found). A whole-frame draw is what the page did before regions.
    work.g.drawImage(v, -r.x / r.scaleX, -r.y / r.scaleY, v.videoWidth / r.scaleX, v.videoHeight / r.scaleY);
    const n = r.workWidth * r.workHeight;
    if (this.gray.length < n) this.gray = new Uint8Array(n);
    const gray = toGray(work.g.getImageData(0, 0, r.workWidth, r.workHeight).data, r.workWidth, r.workHeight, this.gray,
      session.shape.channel);
    const t1 = performance.now();
    this.lightTick(now, r.kind === "full" ? frameLight(gray, (r.scaleX + r.scaleY) / 2) : undefined);
    if (check) {
      const frame = check;
      check = null;                              // the worker's from here: check() closes it
      this.check(frame, r, gray.data.slice());
    }
    if (!this.workMode) {
      this.trial[mode].push(t1 - t0);
      if (this.trial.cpu.length >= TRIAL_FRAMES && this.trial.gpu.length >= TRIAL_FRAMES) {
        this.workMode = median(this.trial.gpu) <= median(this.trial.cpu) ? "gpu" : "cpu";
        const other = this.work[this.workMode === "gpu" ? "cpu" : "gpu"];
        if (other) other.canvas.width = other.canvas.height = 0;
        this.stats.work = `${this.workMode} canvas (gpu ${median(this.trial.gpu).toFixed(1)} ms, cpu ${median(this.trial.cpu).toFixed(1)} ms)`;
      }
    }
    const blobsBefore = session.stats.blobMs;
    session.frame(gray, v.videoWidth, v.videoHeight, now, r);
    const cost = performance.now() - t0;
    this.lastWork = now;
    this.gap = cost / BUSY_SHARE - cost;
    this.counted(r, t1 - t0, session.stats.blobMs - blobsBefore, cost);
  }

  private counted(r: Region, grabMs: number, blobMs: number, pageMs: number): void {
    const st = this.stats;
    st.frames++;
    st.regions[r.kind]++;
    st.region = `${r.kind} ${r.workWidth}×${r.workHeight}`;
    st.workSize = this.session?.work.text ?? "";
    push(st.grabMs, grabMs);
    push(st.blobMs, blobMs);
    push(st.pageMs, pageMs);
    if (this.session && this.session.stats.analysed !== st.analysed) {
      st.analysed = this.session.stats.analysed;
      push(st.analyseMs, this.session.stats.lastAnalyseMs);
    }
  }

  /** The video's current frame as a VideoFrame of the video's own size, or null
   * (and the page grabs from now on) if the browser cannot make one. */
  private videoFrame(): VideoFrame | null {
    const v = this.video, grab = this.grab!;
    let frame: VideoFrame;
    try {
      frame = new VideoFrame(v, { timestamp: Math.round(performance.now() * 1000) });
    } catch (e) {
      this.grabFailed(grab, `VideoFrame failed (${(e as Error).name})`);
      return null;
    }
    // The frame may come the sensor's way round (Safari on iPhone: 4032×3024 for
    // a 3024×4032 video): the worker turns it upright, and the check finds which way.
    const turns = turnsFor(frame.displayWidth, frame.displayHeight, v.videoWidth, v.videoHeight,
      (frame as unknown as { rotation?: unknown }).rotation);
    if (!turns || (grab.turnsKnown() && !turns.includes(grab.turn))) {
      // The stream changing size (resize, the still's full size, the torch): the video and its frames
      // disagree for a moment. Skipped, not failed: a failure gives up the worker for the visit.
      if (this.constraining > 0 || performance.now() - this.constrainedAt < CONSTRAIN_SETTLE_MS) {
        frame.close();
        return null;
      }
      this.grabFailed(grab, `VideoFrame ${frame.displayWidth}×${frame.displayHeight}, video ${v.videoWidth}×${v.videoHeight}`);
      frame.close();
      return null;
    }
    grab.setTurns(turns);
    return frame;
  }

  /** The worker draws `frame` from `r` too: is its copy the page's (`page`)? */
  private check(frame: VideoFrame, r: Region, page: Uint8Array): void {
    const grab = this.grab!, gen = this.gen;
    grab.run(frame, r, this.session!.shape, true).then((reply) => {
      if (gen !== this.gen || this.grab !== grab) return;
      const worker = reply.gray ?? new Uint8Array(0);
      grab.checked(compareGrays(page, worker), grayDifference(page, worker), grayCorrelation(page, worker));
      this.stats.grab = this.grabText();
    }, (e: Error) => {
      if (gen === this.gen) this.grabFailed(grab, `worker: ${e.message}`);
    });
  }

  /** Hand this frame to the grab worker, which draws `r` and finds its blobs. */
  private toWorker(frame: VideoFrame, now: number, r: Region, t0: number): void {
    const grab = this.grab!, session = this.session!, v = this.video, gen = this.gen;
    const vw = v.videoWidth, vh = v.videoHeight;
    let pageMs = 0;
    grab.run(frame, r, session.shape).then((reply) => {
      if (gen !== this.gen || this.session !== session || this.shooting) return;
      this.stats.canvas = grab.canvas;
      this.lightTick(now, reply.light);
      session.found(reply.blobs ?? [], vw, vh, now, reply.blobMs ?? 0);
      this.counted(r, reply.grabMs ?? 0, reply.blobMs ?? 0, pageMs);
    }, (e: Error) => {
      if (gen === this.gen) this.grabFailed(grab, `worker: ${e.message}`);
    });
    pageMs = performance.now() - t0;
    this.lastWork = now;
    this.gap = 0;                                // the page's share is the VideoFrame and the post: next frame at once
  }

  private grabFailed(grab: FrameGrab, why: string): void {
    if (this.grab !== grab) return;
    grab.fallBack(why);
    this.stats.grab = this.grabText();
  }

  private grabText(): string {
    const g = this.grab;
    return !g ? "" : g.mode === "main" ? `main: ${g.why}` : g.mode;
  }

  /** The small canvas a frame is drawn into and read back from. Which kind is
   * cheaper depends on the browser: a GPU canvas scales the frame on the GPU
   * and reads back only the small copy; a CPU one (willReadFrequently) avoids
   * the read-back but may copy the whole frame out of the GPU first. In
   * headless Chromium (no GPU) a 3024×4032 frame took 34 ms into a GPU canvas
   * and 21 ms into a CPU one; a phone has a GPU. So the first frames try each,
   * and the rest use the faster. */
  private workCanvas(mode: WorkMode, width: number, height: number): WorkCanvas {
    let w = this.work[mode];
    if (!w) {
      const canvas = typeof OffscreenCanvas === "function" ? new OffscreenCanvas(width, height) : document.createElement("canvas");
      const g = canvas.getContext("2d", { willReadFrequently: mode === "cpu" }) as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
      w = this.work[mode] = { canvas, g };
    }
    // The regions change size from frame to frame: the canvas only grows, and
    // each frame is drawn into its top-left corner (resizing reallocates it).
    if (w.canvas.width < width || w.canvas.height < height) {
      w.canvas.width = Math.max(w.canvas.width, width);
      w.canvas.height = Math.max(w.canvas.height, height);
    }
    w.g.imageSmoothingEnabled = true;
    w.g.imageSmoothingQuality = "high";          // area-like averaging, as the coach was calibrated with
    return w;
  }

  // ---- the light ----

  /** Into the light meter: the scan's whole frame's level and noise when there is one, and at most
   * twice a second the frame rate and what the track reports of its exposure. */
  private lightTick(now: number, light?: { level: number; noise: number }): void {
    if (light) this.meter.update(now, light);
    if (now - this.lightAt >= 500) {
      this.lightAt = now;
      this.meter.update(now, { fps: this.rate.fps, ...trackExposure(this.track?.getSettings()) });
    }
    this.stats.light = this.meter.text();
    if (this.meter.dim !== this.stats.dim) {
      this.stats.dim = this.meter.dim;
      this.lightShown();
    }
  }

  /** The torch key (when the camera has a torch) and the low-light note, with the light off. */
  private lightShown(): void {
    const key = this.el["cam-torch"]!, note = this.el["cam-dim"]!;
    key.hidden = !this.torchCan;
    key.setAttribute("aria-pressed", String(this.torchOn));
    key.textContent = this.torchOn ? "Light on" : "Light";
    note.hidden = !(this.meter.dim && !(this.torchCan && this.torchOn));
    note.textContent = this.torchCan ? "Low light" : "Low light: add light";
    this.el["cam-live"]!.dataset.dim = String(this.meter.dim);
  }

  /** What every applyConstraints call carries while the torch is on: a call replaces all the
   * constraints, and one without the torch may turn it off. */
  private torchConstraint(): { advanced?: MediaTrackConstraintSet[] } {
    return this.torchCan && this.torchOn ? { advanced: [{ torch: true } as MediaTrackConstraintSet] } : {};
  }

  /** The torch on or off (the key). The meter starts again: the light it measured has changed. */
  private async setTorch(on: boolean): Promise<void> {
    if (!this.track || !this.torchCan) return;
    const gen = this.gen;
    this.torchOn = on;
    this.lightShown();
    // In turn with any other change: taps in quick succession end with the torch as the last one set it.
    await this.constrain(gen, (track) => this.applyTorch(track));
    if (gen !== this.gen) return;
    this.meter.reset();
    this.lightShown();
  }

  /** The torch as `torchOn` says, keeping the track's other constraints (its size and frame rate). */
  private async applyTorch(track: MediaStreamTrack): Promise<void> {
    try {
      await track.applyConstraints({ ...track.getConstraints(), advanced: [{ torch: this.torchOn } as MediaTrackConstraintSet] });
      const set = (track.getSettings() as { torch?: boolean }).torch;
      this.stats.torch = set === undefined ? (this.torchOn ? "on (not reported)" : "off") : set ? "on" : "off";
    } catch (e) {
      this.stats.torch = `${this.torchOn ? "on" : "off"} refused: ${(e as Error).name}`;
    }
  }

  // ---- drawing ----

  private draw(view: OverlayView): void {
    this.latest = view;
    const now = performance.now();
    const v = this.video, c = this.canvas;
    const vw = v.videoWidth, vh = v.videoHeight;
    const box = c.getBoundingClientRect();
    const dpr = Math.min(2, devicePixelRatio || 1);
    const cw = Math.round(box.width * dpr), ch = Math.round(box.height * dpr);
    if (c.width !== cw || c.height !== ch) {
      c.width = cw;
      c.height = ch;
    }
    const g = c.getContext("2d")!;
    g.clearRect(0, 0, cw, ch);
    this.stats.arrow = null;
    if (vw && vh) {
      // The video is shown whole (object-fit: contain): what the still will hold.
      const k = Math.min(cw / vw, ch / vh), ox = (cw - vw * k) / 2, oy = (ch - vh * k) / 2;
      const X = (x: number) => ox + (x + 0.5) * k, Y = (y: number) => oy + (y + 0.5) * k;
      const ink = this.ink();
      if (this.stats.shows === "chain") {
        // No video: the picture's edge (what the still will hold), and every dot or rim
        // found, faint, so that the view is seen to be looking before it finds the chain.
        g.strokeStyle = faded(ink.mark, 0.3);
        g.lineWidth = 1 * dpr;
        g.strokeRect(ox + 0.5 * dpr, oy + 0.5 * dpr, vw * k - dpr, vh * k - dpr);
        g.fillStyle = faded(ink.mark, 0.35);
        for (const b of view.blobs) {
          g.beginPath();
          g.arc(X(b.x), Y(b.y), Math.max(1.5 * dpr, (b.d / 2) * k), 0, 2 * Math.PI);
          g.fill();
        }
      }
      const phase = view.state.phase;
      // The pins' rings say how it goes: the curve's blue once steady, the Scan key's orange while something
      // needs fixing, white while looking (the page's colours, phone.css --curve and --cap).
      const color = phase === "steady" || phase === "capture" ? ink.steady : phase === "adjusting" ? ink.fix : faded(ink.mark, 0.85);
      // Only the chain is drawn. Blobs off it (glints, holes, clutter, each
      // found in one frame and lost in the next) were drawn as faint rings
      // until 2026-11-19 and only flickered: the pin count and the coach's
      // message already say when pins are missing.
      const chain = followChain(view.chain, view.blobs);
      if (chain.length) {
        const r = Math.max(5 * dpr, (median(view.blobs.map((b) => b.d)) / 2) * k + 2 * dpr);
        // The links: a broad white line, faint, under the rings.
        g.save();
        g.globalAlpha = 0.35;
        g.lineWidth = Math.max(4 * dpr, 1.1 * r);
        g.strokeStyle = ink.mark;
        g.lineJoin = g.lineCap = "round";
        g.beginPath();
        chain.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
        g.stroke();
        g.restore();
        // Lock-on: a ring round each pin closing in on it as the hold fills,
        // meeting the pin's own ring as the still is taken (overlay/animate.ts).
        const hold = this.holdShown.update(phase === "steady" ? view.state.hold : phase === "capture" || phase === "captured" ? 1 : 0, now);
        if (hold > 0) {
          const R = lockRadius(r, hold), tick = Math.min(R - r, 0.35 * r);
          g.save();
          g.globalAlpha = lockAlpha(hold);
          g.strokeStyle = ink.steady;
          g.lineWidth = (1.5 + hold) * dpr;                // thin while wide, firmer as it closes
          g.lineCap = "round";
          for (const [x, y] of chain) {
            const px = X(x), py = Y(y);
            g.beginPath();
            g.arc(px, py, R, 0, 2 * Math.PI);
            // Four ticks pointing in, a sight's: shown while the ring is still wide.
            if (tick > 1) {
              for (let q = 0; q < 4; q++) {
                const a = Math.PI / 4 + (q * Math.PI) / 2, ca = Math.cos(a), sa = Math.sin(a);
                g.moveTo(px + ca * R, py + sa * R);
                g.lineTo(px + ca * (R - tick), py + sa * (R - tick));
              }
            }
            g.stroke();
          }
          g.restore();
        }
        g.lineWidth = 2.5 * dpr;
        g.strokeStyle = color;
        for (const [x, y] of chain) {
          g.beginPath();
          g.arc(X(x), Y(y), r, 0, 2 * Math.PI);
          g.stroke();
        }
        let cx = 0, cy = 0;
        for (const [x, y] of chain) {
          cx += X(x) / chain.length;
          cy += Y(y) / chain.length;
        }
        const arrow = view.state.arrow;
        let target: { centre: Point; dir: Point; along: number; length: number } | null = null;
        if (arrow && phase !== "capture" && phase !== "captured") {
          this.stats.arrow = arrow.dir;
          // The way to move the phone, just past the chain on that side (clear
          // of its pins); longer the more it is tilted.
          const [ux, uy] = arrow.dir;
          let reach = 0;
          for (const [x, y] of chain) reach = Math.max(reach, (X(x) - cx) * ux + (Y(y) - cy) * uy);
          const short = Math.min(vw, vh) * k;
          const grow = Math.min(1, Math.max(0, (arrow.tiltDeg - COACH.arrowDeg.enter) / 18));
          const length = short * (0.12 + 0.08 * grow);
          target = { centre: [cx, cy], dir: arrow.dir, along: reach + r + 10 * dpr + length / 2, length };
        }
        this.drawArrowEased(g, target, now, color, dpr, { ox, oy, w: vw * k, h: vh * k });
      } else {
        this.holdShown.update(0, now);
        this.drawArrowEased(g, null, now, color, dpr, { ox, oy, w: vw * k, h: vh * k });
      }
    }
    this.render(view);
  }

  /** The arrow eased toward `target` (overlay/animate.ts), round the chain's
   * centre (eased too) and kept inside the picture; fading out where it was when there is none. */
  private drawArrowEased(g: CanvasRenderingContext2D, target: { centre: Point; dir: Point; along: number; length: number } | null, now: number,
    color: string, dpr: number, pic: { ox: number; oy: number; w: number; h: number }): void {
    const pose = this.arrowShown.update(target, now);
    if (!pose) return;
    const [ux, uy] = pose.dir, [cx, cy] = pose.centre;
    const pad = 14 * dpr + pose.length / 2;
    const ax = Math.min(Math.max(cx + ux * pose.along, pic.ox + pad), pic.ox + pic.w - pad);
    const ay = Math.min(Math.max(cy + uy * pose.along, pic.oy + pad), pic.oy + pic.h - pad);
    if (pose.alpha >= 1) {
      drawArrow(g, ax, ay, pose.dir, pose.length, color, dpr);
      return;
    }
    // Fading: drawn whole on a layer of its own, then laid down at the pose's opacity, so it fades as one
    // shape (drawn straight at that opacity, its edge, stroke and fill each showed through the others).
    const half = Math.ceil(pose.length / 2 + 10 * dpr), size = 2 * half;
    const layer = (this.arrowLayer ??= document.createElement("canvas"));
    if (layer.width < size || layer.height < size) layer.width = layer.height = size;
    const lg = layer.getContext("2d")!;
    lg.clearRect(0, 0, size, size);
    drawArrow(lg, half, half, pose.dir, pose.length, color, dpr);
    g.save();
    g.globalAlpha = pose.alpha;
    g.drawImage(layer, 0, 0, size, size, ax - half, ay - half, size, size);
    g.restore();
  }

  private render(view: OverlayView): void {
    const st = view.state;
    this.nudge(st);
    const say = this.shooting ? { title: "Taking the photo…", detail: "Keep still for a moment." } : sayFor(st, { engineReady: this.deps.engineReady() });
    this.say(say.title, say.detail);
    const pins = pinsText(st);
    if (pins !== this.shown.pins) {
      // "13/13", the number found in the curve's blue (but none: "0/13" all white).
      this.shown.pins = pins;
      const m = /^([1-9]\d*)(.*)$/.exec(pins);
      this.el["cam-count"]!.replaceChildren(...(m ? [Object.assign(document.createElement("i"), { textContent: m[1] }), m[2]!] : [pins]));
    }
    if (st.phase !== this.shown.phase) this.el["cam-live"]!.dataset.phase = this.shown.phase = st.phase;
    const now = performance.now();
    if (now - this.infoAt > 500) {
      this.infoAt = now;
      this.info();
    }
  }

  private info(): void {
    const v = this.video, f = this.focal();
    const st = this.stats;
    const focal = f ? `${f.focal35.toFixed(1)} mm ${f.from === "lens" ? "(this camera's last photo)" : f.from === "override" ? "(override)" : "(Settings)"}` : "focal estimated";
    st.focal = focal;
    st.size = `${v.videoWidth}×${v.videoHeight}${this.fast ? " (fast)" : ""}`;
    // What broke a steady hold (the coach's problems that lasted), most first: what made the trace turn yellow.
    const breaks = Object.entries(this.session?.coach.breaks ?? {}).sort((a, b) => b[1] - a[1]);
    st.breaks = breaks.map(([p, n]) => `${p} ${n}`).join(", ");
    const sharp = this.latest?.blobs.length ? median(this.latest.blobs.map((b) => b.sharpness)) : null;
    // One item a line, always the same lines (a dash until there is a value).
    // Only the last, where frames are grabbed, may wrap (its reason can be
    // long): last, so its wrapping moves no other line.
    // First, what a screenshot sent by someone else must say: the browser, the OS, the phone and the build.
    st.browser = `${browserInfo(navigator.userAgent, this.ua)} · build ${import.meta.env.BUILD_ID}`;
    const lines = [st.browser, st.camera || "camera", `open ${st.opening || "–"}`,
      st.size + (this.fast || !st.stream ? "" : `, ${st.stream}`) + (st.shows === "chain" ? ", video hidden" : st.shows === "grey" ? ", video grey" : ""), focal,
      `frame ${st.grabMs.length ? `${median(st.grabMs.slice(-30)).toFixed(0)}+${median(st.blobMs.slice(-30)).toFixed(0)} ms` : "–"}`
        + (st.loop.startsWith("animation") ? `, ${st.loop}` : ""),
      regionLine(st.region, st.workSize),
      `analysis ${st.analyseMs.length ? `${Math.round(median(st.analyseMs))} ms` : "–"}`,
      `sharpness ${sharp !== null ? sharp.toFixed(2) : "–"}`,
      `holds broken ${st.breaks || "–"}`,
      `light ${st.light || "–"}, torch ${st.torch || "–"}`,
      `qr ${st.qr || "–"}`,
      this.grab?.describe() ?? "grab –"];
    const text = lines.join("\n");
    if (text !== this.shown.info) {
      this.shown.info = text;
      // The opening's timeline wraps too (it is long, and all of it matters).
      this.el["cam-info"]!.replaceChildren(...lines.map((l) => Object.assign(document.createElement("div"), { textContent: l, className: l.startsWith("open ") ? "wrap" : "" })));
    }
    this.el["cam-teach"]!.hidden = !!f || this.nudgeOn;
    // Taught while the view is open (the offer below, or the key above): the stream it would have opened at
    // now (stream.ts: fast once the focal length is known), without closing the view.
    const busy = this.shooting || this.switching;
    if (f && this.focalWasKnown === false && !busy) void this.resize(this.gen);
    if (!busy) this.focalWasKnown = !!f;
  }

  /** Can't lock on? With the frames' focal length unknown and the chain in view for a while without
   * the still (camera/nudge.ts), offer to teach it from a photo. */
  private nudge(st: CoachState): void {
    const stuck = this.lock.update(performance.now(), st);
    const on = stuck && !this.nudgeDismissed && !this.shooting && !this.focal();
    if (on !== this.nudgeOn) this.showNudge(on);
  }

  private showNudge(on: boolean): void {
    this.nudgeOn = on;
    this.el["cam-nudge"]!.hidden = !on;
    if (on) this.el["cam-teach"]!.hidden = true;
  }

  private say(title: string, detail: string): void {
    if (title !== this.shown.title) this.el["cam-say-title"]!.textContent = this.shown.title = title;
    if (detail !== this.shown.detail) this.el["cam-say-detail"]!.textContent = this.shown.detail = detail;
  }

  /** Whether the view can take a still now (not while one is being taken). */
  private setReady(on: boolean): void {
    this.el["cam-live"]!.dataset.ready = String(on);
  }

  private fail(why: "insecure" | "error", e: Error | null): void {
    if (!this.open) return;
    if (this.stream) stop(this.stream);
    this.stream = this.track = null;
    this.el["cam-live"]!.hidden = true;
    this.el["cam-fail"]!.hidden = false;
    this.reveal();
    const [title, text] = why === "insecure"
      ? ["This page can't use the camera here.", "The live camera needs the site's https:// address."]
      : e?.name === "NotAllowedError" || e?.name === "SecurityError"
        ? ["The camera wasn't allowed.", "To allow it: on iPhone, the aA button in the address bar, Website Settings, Camera; on Android, the icon left of the address, Permissions, Camera. Then open the camera again."]
        : ["The camera couldn't be opened.", `${e?.name ?? "Error"}: ${e?.message ?? ""}. Another app may be using it.`];
    this.el["cam-fail-title"]!.textContent = title;
    this.el["cam-fail-text"]!.textContent = text;
  }

  // ---- the still ----

  /** Take the still now: from the coach after a steady hold. */
  async shoot(): Promise<void> {
    if (this.shooting || !this.track || !this.open) return;
    const gen = this.gen;
    this.shooting = true;
    this.setReady(false);
    this.say("Taking the photo…", "Keep still for a moment.");
    this.el["cam"]!.classList.add("flash");
    const v = this.video;
    const frameSize = { width: v.videoWidth, height: v.videoHeight };
    const frameChain = this.latest?.chain.map((p) => [p[0], p[1]] as Point) ?? [];
    const camera = this.track.label;
    const facing = this.track.getSettings().facingMode ?? null;
    const t0 = performance.now();
    try {
      // The fast stream (camera/stream.ts) goes back to the full sensor for the
      // still: on the owner's iPhone (build 25) takePhoto gave no photo with it,
      // and the still was the 1440×1920 video frame.
      const wasFast = this.fast;
      if (wasFast) await this.fullForStill(gen);
      if (gen !== this.gen) return;              // closed meanwhile: no still
      this.steps = { full: performance.now() - t0, caps: 0, take: 0 };
      this.stats.takePhotoError = null;
      const photo = await this.takePhoto();
      if (gen !== this.gen) return;
      if (!photo && wasFast) this.deps.fullStream?.(camera);
      const stamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
      let still: Still;
      if (photo) {
        if (wasFast) await this.checkStill(photo, camera);
        const ext = photo.type === "image/png" ? "png" : "jpg";
        still = { file: new File([photo], `photo-${stamp}.${ext}`, { type: photo.type || "image/jpeg" }), kind: "photo",
          camera, facing, frameFocal: null, frameChain, frameSize, ms: performance.now() - t0, steps: this.steps };
      } else {
        const blob = await this.grabFrame();
        if (gen !== this.gen) return;
        // The chain as the live view saw it, in this (possibly larger) frame's pixels.
        const k = Math.max(v.videoWidth, v.videoHeight) / Math.max(frameSize.width, frameSize.height);
        still = { file: new File([blob], `frame-${stamp}.jpg`, { type: "image/jpeg" }), kind: "frame",
          camera, facing, frameFocal: this.focal(), frameChain: k === 1 ? frameChain : frameChain.map(([x, y]) => [x * k, y * k] as Point),
          frameSize: { width: v.videoWidth, height: v.videoHeight }, ms: performance.now() - t0,
          ...(this.stats.takePhotoError ? { why: this.stats.takePhotoError } : {}) };
      }
      if (gen !== this.gen) return;
      this.stats.still = `${still.kind} ${still.file.size} B in ${Math.round(still.ms)} ms` + (still.steps ? ` (${stillStepsText(still.steps)})` : "");
      this.close();
      this.deps.still(still);
    } catch (e) {
      if (gen !== this.gen) return;              // closed meanwhile: nothing to say on a closed view
      this.shooting = false;
      this.setReady(true);
      this.say("Couldn't take the photo.", (e as Error).message);
    } finally {
      this.el["cam"]?.classList.remove("flash");
    }
  }

  /** The fast stream back at the full sensor for the still: the photo sizes
   * read again, and the video given up to 2 s to come at the new size. Left
   * as it is if the camera will not change. */
  private async fullForStill(gen: number): Promise<void> {
    const v = this.video;
    await this.constrain(gen, async (track) => {
      try {
        await track.applyConstraints({ ...FULL_STREAM, ...FRAME_RATE, ...this.torchConstraint() });
        this.fast = false;
        const full = 0.9 * Math.max(FULL_STREAM.width.ideal, FULL_STREAM.height.ideal);
        for (let t = 0; t < 2000 && gen === this.gen && Math.max(v.videoWidth, v.videoHeight) < full; t += 50) await new Promise((r) => setTimeout(r, 50));
        if (gen === this.gen && this.capture) this.caps = this.capture.getPhotoCapabilities().catch(() => null);
      } catch (e) {
        this.stats.stream = `full size for the still refused: ${(e as Error).name}`;
      }
    });
  }

  /** Taken while the stream was fast: did the still keep its full size? If not,
   * this camera opens at full size from now on (the still is used all the same). */
  private async checkStill(photo: Blob, camera: string): Promise<void> {
    try {
      const size = stillSize(new Uint8Array(await photo.slice(0, 256 * 1024).arrayBuffer()));
      this.stats.stillSize = size ? `${size.width}×${size.height}` : null;
      if (size && smallStill(size, FULL_STREAM)) this.deps.fullStream?.(camera);
    } catch {
      /* not read: nothing learned */
    }
  }

  private async takePhoto(): Promise<Blob | null> {
    if (!this.capture) return null;
    const t0 = performance.now();
    try {
      const caps = await within(this.caps, 3000).catch(() => null);
      const t1 = performance.now();
      this.steps.caps = t1 - t0;
      const w = caps?.imageWidth?.max, h = caps?.imageHeight?.max;
      // The largest photo size: iPhone's default is 1920×1080 (S2).
      const blob = await within(this.capture.takePhoto(w && h ? { imageWidth: w, imageHeight: h } : undefined), 20_000);
      this.steps.take = performance.now() - t1;
      this.stats.takePhotoMs = Math.round(performance.now() - t0);
      return blob.size ? blob : null;
    } catch (e) {
      this.stats.takePhotoError = `${(e as Error).name}: ${(e as Error).message}`;
      return null;                               // the frame instead
    }
  }

  private grabFrame(): Promise<Blob> {
    const v = this.video;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    return new Promise((resolve, reject) => c.toBlob((b) => {
      c.width = c.height = 0;                    // a 12-megapixel canvas: give it back at once (iOS counts it)
      if (b) resolve(b);
      else reject(new Error("the video frame could not be saved"));
    }, "image/jpeg", 0.95));
  }
}

/** The video inputs, with labels once the camera has been allowed (Chrome remembers that; Safari asks each visit). */
export async function cameras(): Promise<CameraInfo[]> {
  try {
    return (await navigator.mediaDevices.enumerateDevices())
      .filter((d) => d.kind === "videoinput")
      .map((d) => ({ deviceId: d.deviceId, label: d.label }));
  } catch {
    return [];
  }
}

function request(camera: CameraInfo | null, size: StreamSize): Promise<MediaStream> {
  const which = camera?.deviceId ? { deviceId: { exact: camera.deviceId } } : { facingMode: { ideal: "environment" } };
  return navigator.mediaDevices.getUserMedia({ video: { ...which, ...size, ...FRAME_RATE }, audio: false });
}

/** True once the page is visible, or false if it is still hidden after `ms`. */
function visibleWithin(ms: number): Promise<boolean> {
  if (document.visibilityState !== "hidden") return Promise.resolve(true);
  return new Promise((resolve) => {
    const done = (v: boolean) => {
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", seen);
      resolve(v);
    };
    const seen = () => {
      if (document.visibilityState !== "hidden") done(true);
    };
    const timer = setTimeout(() => done(false), ms);
    document.addEventListener("visibilitychange", seen);
  });
}

/** The track's camera has a torch, by its capabilities (S3 found one on the iPhone 16 Pro in Safari; Chrome on Android). */
function hasTorch(track: MediaStreamTrack): boolean {
  try {
    return (track.getCapabilities?.() as { torch?: boolean } | undefined)?.torch === true;
  } catch {
    return false;
  }
}

function stop(stream: MediaStream): void {
  for (const t of stream.getTracks()) t.stop();
}

function within<T>(p: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<T>((_, reject) => (timer = setTimeout(() => reject(new Error(`no answer in ${ms / 1000} s`)), ms)));
  return Promise.race([p, late]).finally(() => clearTimeout(timer));
}

function push(list: number[], v: number): void {
  list.push(Math.round(v * 100) / 100);
  if (list.length > 300) list.shift();
}

/** An arrow `length` long centred on (cx, cy), pointing along the unit vector `dir`: the page's own
 * arrow (the Upload key's icon), a straight shaft under an open right-angled head, square ends and
 * mitred corners, its line a tenth of its length, in `color` outlined all round, its ends included,
 * by a dark edge that keeps it visible on a light table. */
function drawArrow(g: CanvasRenderingContext2D, cx: number, cy: number, dir: Point, length: number, color: string, dpr: number): void {
  const [ux, uy] = dir, [px, py] = [-uy, ux];
  const w = Math.max(4 * dpr, 0.1 * length), edge = 1.5 * dpr;
  const head = 0.336 * length;                                             // the head's bars, along the shaft and across it
  // The mitre stands w/√2 past the corner: the corner is set back by that, so the drawn point is at the end.
  const tx = cx + ux * (length / 2 - w / Math.SQRT2), ty = cy + uy * (length / 2 - w / Math.SQRT2);
  const sx = cx - ux * (length / 2 - w / 2), sy = cy - uy * (length / 2 - w / 2);   // the shaft's end, its butt flush with the length
  // `out` lengthens the three open ends (the shaft's and the bars'): by the edge's width for the edge, so
  // that it is round the ends too, which the square ends of a line as wide as the edge would leave open.
  const path = (out: number) => {
    const o = out / Math.SQRT2;
    g.beginPath();
    g.moveTo(sx - ux * out, sy - uy * out);
    g.lineTo(tx, ty);
    g.moveTo(tx - ux * head + px * head - (ux - px) * o, ty - uy * head + py * head - (uy - py) * o);
    g.lineTo(tx, ty);
    g.lineTo(tx - ux * head - px * head - (ux + px) * o, ty - uy * head - py * head - (uy + py) * o);
  };
  g.save();
  g.lineJoin = "miter";
  g.miterLimit = 4;
  g.lineCap = "butt";
  path(edge);
  g.strokeStyle = "rgba(0,0,0,.55)";
  g.lineWidth = w + 2 * edge;
  g.stroke();
  path(0);
  g.strokeStyle = color;
  g.lineWidth = w;
  g.stroke();
  g.restore();
}

/** A #rrggbb colour at alpha a (any other colour as it is). */
function faded(color: string, a: number): string {
  const m = /^#([0-9a-f]{6})$/i.exec(color);
  if (!m) return color;
  const n = parseInt(m[1]!, 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

function median(v: number[]): number {
  if (!v.length) return 0;
  const s = [...v].sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

function blankStats(): CameraStats {
  return { camera: "", size: "", grabMs: [], blobMs: [], regions: { full: 0, tile: 0, track: 0 }, region: "", workSize: "", grab: "", canvas: "", pageMs: [], frames: 0, skipped: 0, analysed: 0, analyseMs: [], focal: "", work: "", qr: "",
    imageCapture: false, takePhotoMs: null, takePhotoError: null, still: null, stillSize: null, stream: "", closedBy: null, browser: "", arrow: null, breaks: "", loop: "", shows: "grey", opening: "",
    light: "", torch: "", dim: false };
}
