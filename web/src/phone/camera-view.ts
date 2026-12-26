// The phone page's camera (web-build.md D16, step 5): a live view (a card over the page)
// of the rear camera with the chain traced over it, a coach that says what to
// fix, and the still taken when the chain has been steady for a moment. There
// is no shutter: the coach takes the still, the lock-on rings on the pins showing
// the hold (the library picker on the page is the way round it).
// The diagnostics show under the card in debug mode, and not at all otherwise. The card carries the coach's phase (data-phase) and whether the view is
// ready to take a still (data-ready), for the tests.
//
// The decisions are in src/camera/ (which camera, focal lengths for frames),
// src/overlay/ (blobs, coach, the loop) and lenses.ts. This file is the view: opening and closing it,
// the page's events, and what it says. Its parts: the stream, its size, the torch and the light
// (camera/stream-control.ts), the frames (camera/frame-loop.ts), the still (camera/still.ts), the
// overlay's drawing (overlay/draw.ts), a QR code read (its outline and note: code-note.ts) and the figures and debug
// info (camera/info.ts).

import { chooseCamera, labelled, rearCameras, type CameraInfo } from "../camera/choose";
import { estimatingIntervalMs } from "../camera/focal";
import { cameraError, type Failure, NO_ANALYSIS, NO_CHAIN, noAnswerYet, noCameraApi, WAITING_MS } from "../camera/failure";
import { FrameLoop, type VideoWithCallback } from "../camera/frame-loop";
import type { QrRead } from "../camera/qr-scan";
import { blankStats, breaksText, type CameraStats, focalText, infoLines } from "../camera/info";
import { NO_PHOTO, NoPhoto, PartialLock } from "../camera/nudge";
import { stillStepsText, takeStill, type Still, type StillSource } from "../camera/still";
import { cameras, StreamControl, stopStream, type ViewState } from "../camera/stream-control";
import type { FrameAnalysis, FramePoints } from "../core/protocol";
import type { ChainSpec } from "../core/types";
import { ChainOverlay } from "../overlay/draw";
import { OverlaySession, type OverlayView } from "../overlay/session";
import type { CoachState } from "../overlay/types";
import { median } from "../overlay/work-size";
import { pinsText, sayFor } from "../overlay/words";
import { httpsAddress } from "./https";
import type { Toast } from "../ui/toast";
import { browserInfo, uaData, type UAData } from "./browser";
import { CodeNote } from "./code-note";
import { coachFocalPx, frameFocal, ultraWides, type FrameFocal } from "./lenses";
import { liveWorkSize, type Settings } from "./settings";

// What phone/main.ts and the end-to-end tests take from the view.
export { cameras, stillStepsText };
export type { CameraStats, Still };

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
  /** A QR code read in the frames, to act on (a fresh read, code-note.ts): the desktop page's pairing code, a chain
   * card, a debug link. What it did is said with `say`, into the view's note (a toast once the note has gone). */
  code?(text: string, say: Toast): void;
  /** The page's toast: a line about a code that came once its note had gone. */
  toast?: Toast;
  /** This camera's still came back small with the fast stream (camera/stream.ts): open it at full size from now on. */
  fullStream?(cameraLabel: string): void;
}

/** How long a page hidden while the camera was asked for (a permission
 * prompt) may take to show again before the camera is given back, ms. */
const VISIBLE_AGAIN_MS = 1500;

/** The longest the view stays hidden waiting for the camera to settle at its final size (settled()):
 * past this it is shown anyway, so a camera that never reports its size does not leave it waiting. */
const SETTLE_MS = 2500;

/** How long the keys of a card that has just come up over the picture take no tap, ms. */
const SWAPPED_MS = 500;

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
  /** The opening, shared with the stream, the frame loop and the still. */
  private readonly live: ViewState = { gen: 0, shooting: false };
  private readonly stream: StreamControl;
  private readonly frames: FrameLoop;
  private readonly overlay: ChainOverlay;
  /** A QR code read: its outline and the note saying what it did. */
  private readonly codes: CodeNote;
  private readonly source: StillSource;
  private session: OverlaySession | null = null;
  private latest: OverlayView | null = null;
  /** What Chromium tells of the phone when asked (browser.ts): the real Android version and model. */
  private ua: UAData | null = null;
  /** The opening's timeline (stats.opening): when start() began, and what happened since, in ms from then. */
  private openT0 = 0;
  private openEvents: string[] = [];
  private openShownAt: number | null = null;
  /** Until the camera has started: the card that says it is taking long (startWaiting). */
  private waitTimer: ReturnType<typeof setTimeout> | undefined;
  private shown = { title: "", detail: "", pins: "", phase: "", info: "" };
  private infoAt = 0;
  /** The live view half-locked (camera/nudge.ts): the chain in view, the still not taken. */
  private readonly lock = new PartialLock();
  /** The offer to teach the focal length, put away for the rest of the visit. */
  private nudgeDismissed = false;
  /** No still for a long time (camera/nudge.ts): the other ways to a photo. Looked at on a clock of its own too, for a
   * view whose frames or readings never come. */
  private readonly noPhoto = new NoPhoto();
  private offerTimer: ReturnType<typeof setInterval> | undefined;
  /** The card shown now, and since when: the lens one, the other ways', or none. */
  private offered: { is: "lens" | "ways" | null; since: number } = { is: null, since: 0 };
  /** Whether the frames' focal length was known at the last info(): the stream goes fast when it becomes known. */
  private focalWasKnown: boolean | null = null;
  private readonly el: Record<string, HTMLElement>;
  private readonly video: VideoWithCallback;

  constructor(private readonly deps: CameraDeps) {
    void uaData().then((d) => (this.ua = d));
    const $ = (id: string) => document.getElementById(id) as HTMLElement;
    this.el = Object.fromEntries(["cam", "cam-say-title", "cam-say-detail", "cam-count", "cam-info", "cam-fail",
      "cam-fail-title", "cam-fail-text", "cam-fail-https", "cam-fail-system", "cam-fail-lens", "cam-teach", "cam-live", "cam-nudge", "cam-ways"].map((id) => [id, $(id)]));
    this.video = $("cam-video") as VideoWithCallback;
    this.stream = new StreamControl(this.video, this.stats, this.live, () => deps.settings(),
      { torch: $("cam-torch"), dim: $("cam-dim"), live: this.el["cam-live"]! }, () => this.closeBy("the camera stopped"));
    this.frames = new FrameLoop(this.video, this.stats, this.live, this.stream, (r) => this.codeRead(r));
    this.codes = new CodeNote({
      mark: document.getElementById("cam-mark") as unknown as SVGSVGElement,
      shape: document.getElementById("cam-mark-shape") as unknown as SVGPolygonElement,
      note: $("cam-note"), title: $("cam-note-title"), lines: $("cam-note-lines"),
    }, (text, ms, action) => deps.toast?.(text, ms, action));
    this.overlay = new ChainOverlay($("cam-overlay") as HTMLCanvasElement);
    this.source = { video: this.video, stream: this.stream, stats: this.stats, view: this.live, focal: () => this.focal(),
      fullStream: (camera) => deps.fullStream?.(camera) };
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
    // The lens not known (camera/nudge.ts): either answer puts it away for the rest of the visit.
    const lensAnswered = () => {
      this.nudgeDismissed = true;
      this.noPhoto.restart();
      this.showOffer(null);
    };
    $("cam-nudge-teach").onclick = () => {
      lensAnswered();
      deps.teach();
    };
    $("cam-nudge-later").onclick = lensAnswered;
    // No photo taken: Keep scanning puts it away for this opening.
    $("cam-ways-later").onclick = () => {
      this.noPhoto.putAway();
      this.showOffer(null);
    };
    // One card has just taken the other's place: a tap meant for the key that was there does nothing.
    this.el["cam-ways"]!.addEventListener("click", (e) => {
      if (performance.now() - this.offered.since < SWAPPED_MS) e.stopPropagation();
    }, { capture: true });
    for (const id of ["cam-fail-system", "cam-ways-system"]) {
      $(id).onclick = () => {
        this.close();
        deps.systemCamera();
      };
    }
    for (const id of ["cam-fail-upload", "cam-ways-upload"]) {
      $(id).onclick = () => {
        this.close();
        deps.upload();
      };
    }
    window.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Escape" && this.open) this.close();
    });
    // Hidden (another app, the lock button): give the camera back now.
    // Not while the camera is being asked for: iOS's permission prompt (asked
    // once a visit) can report the page hidden, and closing then sent the
    // person back to the page on the first tap. start() looks again once the
    // camera has answered.
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden" && this.open && !this.stream.requesting) this.closeBy("the page was hidden");
    });
    // The phone's back gesture closes the camera, not the page.
    addEventListener("popstate", () => {
      if (this.open) this.close(false);
    });
  }

  get isOpen(): boolean {
    return this.open;
  }

  /** Open the camera view. Failing to get the camera shows why, and the system camera instead. */
  async start(): Promise<void> {
    if (this.open) return;
    this.open = true;
    this.deps.opened?.(true);
    const gen = ++this.live.gen;
    Object.assign(this.stats, blankStats());
    this.live.shooting = false;
    this.latest = null;
    this.shown = { title: "", detail: "", pins: "", phase: "", info: "" };
    this.stream.begin();
    this.lock.reset();
    this.noPhoto.begin();
    this.showOffer(null);
    this.codes.reset();
    this.focalWasKnown = null;
    // What the last opening left on the view goes with it: say() and render() write only what changed
    // from `shown`, so an empty detail or count left the last one showing.
    for (const id of ["cam-say-title", "cam-say-detail", "cam-count", "cam-info"]) this.el[id]!.replaceChildren();
    this.el["cam"]!.hidden = false;
    this.stats.shows = this.deps.settings().liveView;
    // The page's colours read again at the first frame: HELL MODE may have come or gone.
    this.overlay.begin(this.stats.shows);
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
      this.fail(noCameraApi(window.isSecureContext), window.isSecureContext ? null : httpsAddress(location.href));
      return;
    }
    const s = this.deps.settings();
    const avoid = ultraWides(s);
    let devices = await cameras();
    // Labels are there only once the camera has been allowed (Chrome remembers
    // that; Safari asks each visit): then the right camera opens first time.
    const first = labelled(devices) ? chooseCamera(devices, s.camera, avoid) : null;
    if (gen !== this.live.gen) return;
    this.startWaiting(labelled(devices));
    let stream: MediaStream;
    try {
      stream = await this.stream.request(first);
    } catch (e) {
      if (gen === this.live.gen) this.fail(cameraError(e as Error));
      return;
    }
    // Hidden while it was asked for: a permission prompt, which gives the page
    // back in a moment; else the person left, and the camera is given back.
    if (gen === this.live.gen && !(await visibleWithin(VISIBLE_AGAIN_MS))) {
      stopStream(stream);
      this.closeBy("the page stayed hidden after the camera was allowed");
      return;
    }
    if (gen !== this.live.gen) {
      stopStream(stream);
      return;
    }
    this.startWaiting(true);
    await this.stream.attach(stream, gen);
    if (gen !== this.live.gen) return;
    devices = await cameras();
    if (gen !== this.live.gen) return;
    const best = chooseCamera(devices, s.camera, avoid);
    // facingMode may have opened another camera: the virtual triple camera on iPhone,
    // the ultra-wide on a Galaxy S23 Ultra (S3). Kept if the right one will not open.
    try {
      if (best) await this.stream.switchTo(best, gen);
    } catch (e) {
      if (gen === this.live.gen) this.fail(cameraError(e as Error));
      return;
    }
    if (gen !== this.live.gen) return;
    this.listed(devices);
    // Not a camera kept because the right one would not open this time: it would be the first one asked for from now on.
    const now = this.stream.current();
    if (now && (!best || now.deviceId === best.deviceId)) this.deps.saveCamera(now);
    await this.stream.resize(gen);
    if (gen !== this.live.gen) return;
    await this.settled();
    if (gen !== this.live.gen) return;
    this.openNote("settled");
    this.startedWaiting();
    // Shown covered (COVER_MS), so that Safari draws the picture whole before it is seen.
    this.el["cam-live"]!.classList.add("covered");
    this.reveal();
    setTimeout(() => {
      if (gen !== this.live.gen) return;
      this.el["cam-live"]!.classList.remove("covered");
      this.openNote("uncovered");
    }, COVER_MS);
    this.watchOpening(gen);
    this.offerTimer = setInterval(() => this.offer(this.latest?.state ?? null), 500);
    // The chain before the session and its workers: a view closed meanwhile starts none of them.
    const chain = await this.deps.chain().catch(() => null);
    if (gen !== this.live.gen) return;
    if (!chain) {
      this.fail(NO_CHAIN);
      return;
    }
    this.session = new OverlaySession({
      chain,
      focalPx: () => this.coachFocal(),
      // The torch on (the Light key): the coach keeps the pins out of its glare.
      torch: () => this.stream.torchLit,
      analyse: (p) => this.deps.analyse(p),
      failed: () => this.fail(NO_ANALYSIS),
      show: (v) => this.draw(v),
      capture: () => this.shoot(),
      // Estimating the focal length (a camera other than the main one, its lens not known) costs more: three
      // times as long as the last took, a second at most (focal.ts estimatingIntervalMs).
      minIntervalMs: () => (this.coachFocal() ? 0 : estimatingIntervalMs(this.session?.stats.lastAnalyseMs ?? 0)),
      // Standard unless chosen in debug mode (Settings, Live work size).
      workSize: liveWorkSize(this.deps.settings()),
    });
    this.setReady(true);
    this.frames.start(this.session);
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
      const set = this.stream.track?.getSettings();
      const want = set?.width && set?.height ? sides(set.width, set.height) : null;
      if (v.readyState >= 2 && v.videoWidth && (!want || want === sides(v.videoWidth, v.videoHeight))) return;
      await new Promise((r) => requestAnimationFrame(r));
    }
  }

  /** The camera is being asked for, or started (a permission prompt, the switch to the right lens): nothing shows
   * but the Scan key starting, so if it goes on for WAITING_MS a card says what is waited for, with the other ways to
   * a photo. The opening goes on under it. Called again as each step begins: the card goes, and the time starts over.
   * `allowed`: the person has let the page use the camera. */
  private startWaiting(allowed: boolean): void {
    this.startedWaiting();
    this.waitTimer = setTimeout(() => {
      if (!this.open) return;
      this.openNote("waiting");
      this.showCard(noAnswerYet(allowed));
    }, WAITING_MS);
  }

  /** The wait over: its card, if it came, gives way to the camera. */
  private startedWaiting(): void {
    clearTimeout(this.waitTimer);
    if (this.el["cam-fail"]!.hidden) return;
    this.el["cam-fail"]!.hidden = true;
    this.el["cam-live"]!.hidden = false;
    document.documentElement.classList.add("cam-starting");
    this.openShownAt = null;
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
      if (gen !== this.live.gen || this.openShownAt === null || performance.now() - this.openShownAt > 600) return;
      const size = m ? `${m.width}×${m.height}` : "?";
      if (size !== last) this.openNote(`frame ${(last = size)}`);
      v.requestVideoFrameCallback!(each);
    };
    v.requestVideoFrameCallback(each);
  }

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

  /** Release the camera and hide the view. */
  close(fromButton = true): void {
    if (!this.open) return;
    this.open = false;
    this.deps.opened?.(false);
    this.live.gen++;
    clearTimeout(this.waitTimer);
    clearInterval(this.offerTimer);
    this.frames.stop();
    this.stream.release();
    this.session = null;
    this.latest = null;
    this.video.srcObject = null;
    this.overlay.release();
    this.codes.reset();
    this.el["cam"]!.hidden = true;
    this.el["cam-live"]!.classList.remove("covered");
    document.documentElement.classList.remove("cam-on", "cam-starting");
    if (fromButton && (history.state as { camera?: boolean } | null)?.camera) history.back();
  }

  /** The frames' focal length, if this camera's lens is known. */
  focal(): FrameFocal | null {
    const v = this.video;
    if (!v.videoWidth) return null;
    return frameFocal(this.deps.settings(), this.stream.current()?.label ?? null, { width: v.videoWidth, height: v.videoHeight });
  }

  /** The focal length the frames are coached with, px: theirs, or one assumed for a main camera whose lens is not
   * known yet; null to estimate it from the chain (lenses.ts coachFocalPx). */
  private coachFocal(): number | null {
    const v = this.video;
    if (!v.videoWidth) return null;
    return coachFocalPx(this.deps.settings(), this.stream.current()?.label ?? null, { width: v.videoWidth, height: v.videoHeight });
  }

  /** The cameras found, for Settings (the camera is chosen there, not in the view). */
  private listed(devices: CameraInfo[]): void {
    this.rearCount = rearCameras(devices).filter((d) => d.deviceId).length;
    this.deps.camerasListed?.(devices);
  }

  /** A QR code read: outlined, and acted on when the note asks (a fresh read, or another code than the note's). */
  private codeRead(r: QrRead): void {
    if (!this.open) return;
    const say = this.codes.read(r);
    if (!say) return;
    this.noPhoto.restart();                      // the view did what it was opened for: the time to a photo starts over
    this.deps.code?.(r.text, say);
  }

  /** The overlay session's frame: drawn, and what it says. */
  private draw(view: OverlayView): void {
    this.latest = view;
    this.stats.arrow = this.overlay.draw(view, this.video.videoWidth, this.video.videoHeight, performance.now());
    this.render(view);
  }

  private render(view: OverlayView): void {
    const st = view.state;
    this.offer(st);
    const say = this.live.shooting ? { title: "Taking the photo…", detail: "Keep still for a moment." } : sayFor(st, { engineReady: this.deps.engineReady() });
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

  /** The figures brought up to date, and debug mode's info under the card (camera/info.ts). */
  private info(): void {
    const v = this.video, f = this.focal(), st = this.stats, fast = this.stream.fast;
    st.focal = focalText(f);
    st.size = `${v.videoWidth}×${v.videoHeight}${fast ? " (fast)" : ""}`;
    st.breaks = breaksText(this.session?.coach.breaks ?? {});
    st.browser = `${browserInfo(navigator.userAgent, this.ua)} · build ${import.meta.env.BUILD_ID}`;
    const sharpness = this.latest?.blobs.length ? median(this.latest.blobs.map((b) => b.sharpness)) : null;
    const lines = infoLines(st, { fast, sharpness, grab: this.frames.describe() });
    const text = lines.join("\n");
    if (text !== this.shown.info) {
      this.shown.info = text;
      // The opening's timeline wraps too (it is long, and all of it matters).
      this.el["cam-info"]!.replaceChildren(...lines.map((l) => Object.assign(document.createElement("div"), { textContent: l, className: l.startsWith("open ") ? "wrap" : "" })));
    }
    this.el["cam-teach"]!.hidden = !!f || this.offered.is === "lens";
    // Taught while the view is open (the offer below, or the key above): the stream it would have opened at
    // now (stream.ts: fast once the focal length is known), without closing the view.
    const busy = this.live.shooting || this.stream.switching;
    if (f && this.focalWasKnown === false && !busy) void this.stream.resize(this.live.gen);
    if (!busy) this.focalWasKnown = !!f;
  }

  /** No still taken (camera/nudge.ts): with the frames' focal length unknown and the chain in view for a while, offer
   * to teach it from a photo; and after longer without headway, whatever is wrong, the system camera and Upload. */
  private offer(st: CoachState | null): void {
    const t = performance.now(), stuck = !!st && this.lock.update(t, st), long = this.noPhoto.update(t, st);
    const lens = stuck && !this.nudgeDismissed && !this.noPhoto.answered && !this.focal();
    const reading = this.offered.is === "lens" && t - this.offered.since < NO_PHOTO.LENS_MS;
    this.showOffer(this.live.shooting ? null : long && !(lens && reading) ? "ways" : lens ? "lens" : null);
  }

  /** The card over the picture, `is` or none. The lens has its small key under the coach's words when its card is not up. */
  private showOffer(is: "lens" | "ways" | null): void {
    if (is !== this.offered.is) this.offered = { is, since: performance.now() };
    this.el["cam-nudge"]!.hidden = is !== "lens";
    this.el["cam-ways"]!.hidden = is !== "ways";
    if (is === "lens") this.el["cam-teach"]!.hidden = true;
  }

  private say(title: string, detail: string): void {
    if (title !== this.shown.title) this.el["cam-say-title"]!.textContent = this.shown.title = title;
    if (detail !== this.shown.detail) this.el["cam-say-detail"]!.textContent = this.shown.detail = detail;
  }

  /** Whether the view can take a still now (not while one is being taken). */
  private setReady(on: boolean): void {
    this.el["cam-live"]!.dataset.ready = String(on);
  }

  /** The view can't go on: the camera given back, and why in the card's place. */
  private fail(why: Failure, https: string | null = null): void {
    if (!this.open) return;
    this.live.gen++;                             // what the opening had under way ends quietly, as when it closes
    clearTimeout(this.waitTimer);
    clearInterval(this.offerTimer);
    this.frames.stop();
    this.stream.release();
    this.session = null;
    this.setReady(false);
    this.showCard(why, https);
  }

  /** Why there is no picture, in the live view's place, with the system camera and Upload. */
  private showCard({ title, text, none = false }: Failure, https: string | null = null): void {
    this.el["cam-live"]!.hidden = true;
    this.el["cam-fail"]!.hidden = false;
    this.reveal();
    this.el["cam-fail-title"]!.textContent = title;
    this.el["cam-fail-text"]!.textContent = text;
    // A page opened over plain http (the address typed without https://): the same page at https:// is the
    // main key, and the system camera a plain one under it (https.ts).
    const link = this.el["cam-fail-https"] as HTMLAnchorElement;
    link.hidden = !https;
    if (https) link.href = https;
    this.el["cam-fail-system"]!.className = https ? "btn" : "ck scan";
    this.el["cam-fail-system"]!.hidden = this.el["cam-fail-lens"]!.hidden = none;
  }

  /** Take the still now: from the coach after a steady hold (camera/still.ts). */
  async shoot(): Promise<void> {
    if (this.live.shooting || !this.stream.track || !this.open) return;
    const gen = this.live.gen;
    this.live.shooting = true;
    this.setReady(false);
    this.say("Taking the photo…", "Keep still for a moment.");
    this.el["cam"]!.classList.add("flash");
    try {
      const still = await takeStill(this.source, this.latest?.chain ?? []);
      if (!still || gen !== this.live.gen) return;
      this.stats.still = `${still.kind} ${still.file.size} B in ${Math.round(still.ms)} ms` + (still.steps ? ` (${stillStepsText(still.steps)})` : "");
      this.close();
      this.deps.still(still);
    } catch (e) {
      if (gen !== this.live.gen) return;         // closed meanwhile: nothing to say on a closed view
      this.live.shooting = false;
      this.setReady(true);
      this.say("The photo couldn't be taken.", (e as Error).message);
    } finally {
      this.el["cam"]?.classList.remove("flash");
    }
  }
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
