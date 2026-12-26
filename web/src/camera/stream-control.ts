// The live view's camera stream (phone/camera-view.ts): asking for the camera, attaching it to the
// video, switching to the right lens, its size (camera/stream.ts), the changes to its constraints one at
// a time, and the torch and the light meter (camera/light.ts) with the Light key and the Low light note.
//
// The stream is opened once, at the full 4:3 sensor size, so the still's focal
// length applies to the frames unchanged (S3: iPhone 3024×4032) and so that no
// second request at another size is needed: Firefox on a Pixel refused several
// (NotAllowedError). It is released as soon as the still is taken, the view is
// closed or the page is hidden: iOS keeps the camera light on otherwise.

import type { CameraInfo } from "./choose";
import { FrameRate, LightMeter, trackExposure } from "./light";
import { FULL_STREAM, streamFor, type StreamSize } from "./stream";
import type { CameraStats } from "./info";
import { frameFocal } from "../phone/lenses";
import type { Settings } from "../phone/settings";

/** The view's opening, shared by its parts: `gen` moves on at each start and close, so that work begun
 * for one opening (a camera asked for, a frame in a worker) ends quietly in the next; `shooting` while
 * the still is being taken. */
export interface ViewState {
  gen: number;
  shooting: boolean;
}

export interface PhotoCaps {
  imageWidth?: { max?: number };
  imageHeight?: { max?: number };
}
export interface ImageCaptureLike {
  takePhoto(options?: { imageWidth?: number; imageHeight?: number }): Promise<Blob>;
  getPhotoCapabilities(): Promise<PhotoCaps>;
}

/** The frame rate asked for; the size is camera/stream.ts's (the full 4:3 sensor,
 * iPhone and Samsung 4032×3024, Pixel 4080×3072, delivered portrait; or the fast
 * 1440×1920). Ideal, not exact: a camera that cannot still opens. */
const FRAME_RATE = { frameRate: { ideal: 30 } };

/** After a change to the track's constraints, how long a frame of another size than the video's is
 * taken as the stream still changing (skipped) rather than as the frame grab failing. */
const CONSTRAIN_SETTLE_MS = 1500;

/** Waits before asking again for a camera refused as busy just after another was stopped, ms: Android frees the
 * camera a little after the page has. */
const FREED_MS = [300, 700];

/** The phone could not start the camera (another is running, or it is not freed yet), rather than refusing it:
 * NotReadableError in Chrome and Safari, AbortError in Firefox. */
function cameraBusy(e: unknown): boolean {
  return ["NotReadableError", "AbortError"].includes((e as Error)?.name);
}

export class StreamControl {
  stream: MediaStream | null = null;
  track: MediaStreamTrack | null = null;
  /** The open stream was asked for at the fast size (camera/stream.ts). */
  fast = false;
  /** takePhoto, where the browser has it (camera/still.ts), and the photo sizes it offers. */
  capture: ImageCaptureLike | null = null;
  caps: Promise<PhotoCaps | null> = Promise.resolve(null);
  /** The camera is being asked for (getUserMedia): a permission prompt may be up. */
  requesting = false;
  /** Another camera is being opened in place of the open one (switchTo). */
  switching = false;
  /** The video's frame rate, fed by the frame loop (camera/frame-loop.ts). */
  readonly rate = new FrameRate();
  /** Changes to the track's constraints (size, torch), one at a time: each applyConstraints replaces the last. */
  private constraints: Promise<unknown> = Promise.resolve();
  /** A constraint change is under way, or ended at this time (ms): the frames may not match the video's size yet. */
  private constraining = 0;
  private constrainedAt = -Infinity;
  /** Is the light too low (camera/light.ts)? Fed the video's frame rate, the scan's whole frames and the track's settings. */
  private readonly meter = new LightMeter();
  /** When the track's settings and the frame rate were last read into the meter. */
  private lightAt = -Infinity;
  /** The torch, as the person last set it: kept for the next opening while the page is open. */
  private torchOn = false;
  /** The open camera has a torch (its capabilities say so). */
  private torchCan = false;

  /** `el`: the Light key, the Low light note and the live card (its data-dim); `ended`: the camera stopped by itself. */
  constructor(private readonly video: HTMLVideoElement, private readonly stats: CameraStats, private readonly view: ViewState,
    private readonly settings: () => Settings, private readonly el: { torch: HTMLElement; dim: HTMLElement; live: HTMLElement },
    private readonly ended: () => void) {
    el.torch.onclick = () => void this.setTorch(!this.torchOn);
  }

  /** A new opening: the light measured again, and no torch until a camera with one is attached. */
  begin(): void {
    this.meter.reset();
    this.rate.reset();
    this.lightAt = -Infinity;
    this.torchCan = false;
    this.lightShown();
  }

  /** The torch is lit (the coach then keeps the pins out of its glare). */
  get torchLit(): boolean {
    return this.torchCan && this.torchOn;
  }

  /** Tracks still live: 0 once released (the e2e test checks it). */
  liveTracks(): number {
    return this.stream?.getTracks().filter((t) => t.readyState === "live").length ?? 0;
  }

  /** The camera given back. */
  release(): void {
    if (this.stream) stopStream(this.stream);
    this.stream = this.track = null;
    this.capture = null;
  }

  /** The size to open a camera at (camera/stream.ts). */
  private choice(label: string) {
    const s = this.settings();
    return streamFor({
      liveSize: s.liveSize,
      focalKnown: frameFocal(s, label || null, { width: 3024, height: 4032 }) !== null,
      imageCapture: typeof (globalThis as { ImageCapture?: unknown }).ImageCapture === "function",
      refused: s.fullStreamCameras.includes(label),
    });
  }

  /** Ask for `first` (null: the back camera, by facing), at its size; failing that (not for a refusal),
   * the back camera at full size: the remembered camera is gone. Throws the browser's error. */
  async request(first: CameraInfo | null): Promise<MediaStream> {
    this.requesting = true;
    const choice = first ? this.choice(first.label) : null;
    this.fast = !!choice?.fast;
    try {
      return await request(first, choice?.fast ? choice.size : FULL_STREAM);
    } catch (e) {
      if (!first || (e as Error).name === "NotAllowedError") throw e;
      this.fast = false;
      return await request(null, FULL_STREAM);
    } finally {
      this.requesting = false;
    }
  }

  /** The open stream at the size its camera should have (camera/stream.ts): a
   * camera opened before its name was known (the first tap of a visit) opens at
   * full size, and is made smaller here once it is known. Left as it is if the
   * camera will not change. */
  async resize(gen = this.view.gen): Promise<void> {
    await this.constrain(gen, async (track) => {
      const want = this.choice(track.label);
      this.stats.stream = want.why;
      if (want.fast === this.fast) return;
      try {
        await track.applyConstraints({ ...want.size, ...FRAME_RATE, ...this.torchConstraint() });
        if (gen === this.view.gen && track === this.track) this.fast = want.fast;
      } catch (e) {
        this.stats.stream = `${want.why}, not applied: ${(e as Error).name}`;
      }
    });
  }

  /** The fast stream back at the full sensor for the still: the photo sizes
   * read again, and the video given up to 2 s to come at the new size. Left
   * as it is if the camera will not change. */
  async fullForStill(gen: number): Promise<void> {
    const v = this.video;
    await this.constrain(gen, async (track) => {
      try {
        await track.applyConstraints({ ...FULL_STREAM, ...FRAME_RATE, ...this.torchConstraint() });
        this.fast = false;
        const full = 0.9 * Math.max(FULL_STREAM.width.ideal, FULL_STREAM.height.ideal);
        for (let t = 0; t < 2000 && gen === this.view.gen && Math.max(v.videoWidth, v.videoHeight) < full; t += 50) await new Promise((r) => setTimeout(r, 50));
        if (gen === this.view.gen && this.capture) this.caps = this.capture.getPhotoCapabilities().catch(() => null);
      } catch (e) {
        this.stats.stream = `full size for the still refused: ${(e as Error).name}`;
      }
    });
  }

  /** The stream may be changing size (a constraint change under way, or just made, at `now`): the video
   * and its frames may disagree for a moment. */
  settling(now: number): boolean {
    return this.constraining > 0 || now - this.constrainedAt < CONSTRAIN_SETTLE_MS;
  }

  /** Change the open track's constraints, after any change under way (each applyConstraints replaces the
   * last, so two at once can undo each other: a size change dropping the torch, two torch taps crossing).
   * Skipped if the view closed or the track changed while it waited. While one runs, and for a moment
   * after, a frame of another size than the video's is skipped rather than taken as the grab failing. */
  private constrain(gen: number, change: (track: MediaStreamTrack) => Promise<void>): Promise<void> {
    const run = async () => {
      const track = this.track;
      if (gen !== this.view.gen || !track) return;
      await this.changing(() => change(track));
    };
    const next = this.constraints.then(run, run);
    this.constraints = next.catch(() => {});
    return next;
  }

  /** `change` counted as a constraint change under way (settling()). */
  private async changing(change: () => Promise<void>): Promise<void> {
    this.constraining++;
    try {
      await change();
    } finally {
      this.constraining--;
      this.constrainedAt = performance.now();
    }
  }

  /** The open camera. */
  current(): CameraInfo | null {
    if (!this.track) return null;
    return { deviceId: this.track.getSettings().deviceId ?? "", label: this.track.label };
  }

  /** Show `stream` in the video, in place of the one open. */
  async attach(stream: MediaStream, gen: number): Promise<void> {
    if (gen !== this.view.gen) {
      stopStream(stream);                        // the view closed while this camera was asked for
      return;
    }
    const fast = this.fast;
    const old = this.stream;
    this.stream = stream;
    this.track = stream.getVideoTracks()[0] ?? null;
    if (old && old !== stream) stopStream(old);
    const track = this.track;
    if (!track) return;
    // The camera went away (another app took it, or it failed): close. Not
    // while switching cameras: iOS runs one camera at a time and ends the open
    // one as the next opens, and on the first tap of a visit the page switches
    // from the virtual triple camera it was given to the main lens (camera-view.ts start()).
    track.addEventListener("ended", () => {
      if (this.track === track && !this.view.shooting && !this.switching) this.ended();
    });
    // Firefox refused a second request at another size (S3): ask the live
    // track instead, only if it came well short of what it can do.
    try {
      const c = track.getCapabilities?.();
      const set = track.getSettings();
      const longMax = Math.max(c?.width?.max ?? 0, c?.height?.max ?? 0);
      if (!fast && longMax && Math.max(set.width ?? 0, set.height ?? 0) < 0.9 * longMax) {
        await this.changing(() => track.applyConstraints({ width: { ideal: c!.width!.max }, height: { ideal: c!.height!.max }, ...this.torchConstraint() }));
      }
    } catch {
      /* keep the size it gave */
    }
    if (gen !== this.view.gen || this.track !== track) return;   // closed, or another camera attached meanwhile
    const IC = (globalThis as { ImageCapture?: new (t: MediaStreamTrack) => ImageCaptureLike }).ImageCapture;
    this.capture = IC ? new IC(track) : null;
    this.caps = this.capture ? this.capture.getPhotoCapabilities().catch(() => null) : Promise.resolve(null);
    this.stats.imageCapture = !!this.capture;
    this.video.srcObject = stream;
    await this.video.play().catch(() => {});
    if (gen !== this.view.gen || this.track !== track) return;
    this.stats.camera = track.label;
    // Another camera (or the first): its own torch, and its own light.
    this.meter.reset();
    this.rate.reset();
    this.torchCan = hasTorch(track);
    if (this.torchLit) await this.constrain(gen, (t) => this.applyTorch(t));
    if (gen !== this.view.gen || this.track !== track) return;
    this.stats.torch = !this.torchCan ? "none" : this.torchOn ? this.stats.torch || "on" : "off";
    this.lightShown();
  }

  /** Open `camera` in place of the one open, at its own size: beside it if the phone will, else (many Android
   * phones run one camera at a time) with the open one stopped first. If it still cannot be, the one that was open
   * is opened again: the error if that fails too. A browser that refuses the second request for another reason than
   * the camera (Firefox on a Pixel, NotAllowedError) keeps the open one, which was never stopped. */
  async switchTo(camera: CameraInfo, gen: number): Promise<void> {
    if (!camera.deviceId || camera.deviceId === this.current()?.deviceId) return;
    const before = this.current(), wasFast = this.fast, choice = this.choice(camera.label);
    this.switching = true;
    try {
      try {
        const stream = await request(camera, choice.size);
        this.fast = choice.fast;
        await this.attach(stream, gen);                            // stopped there if the view closed meanwhile
        return;
      } catch (e) {
        if (gen !== this.view.gen) return;
        this.fast = wasFast;
        const live = this.track?.readyState === "live";
        if (live && !cameraBusy(e)) return;
        if (live) {
          stopStream(this.stream!);
          if (await this.reopen(camera, choice, gen).then(() => true, () => false)) return;
        }
      }
      if (before) await this.reopen(before, { size: FULL_STREAM, fast: false }, gen);
    } finally {
      this.switching = false;
    }
  }

  /** Open `camera` with no other open, asking again while the phone is still giving back the last one. Nothing once
   * the view has closed. */
  private async reopen(camera: CameraInfo, choice: { size: StreamSize; fast: boolean }, gen: number): Promise<void> {
    for (const wait of [...FREED_MS, null]) {
      if (gen !== this.view.gen) return;
      try {
        const stream = await request(camera, choice.size);
        this.fast = choice.fast;
        return await this.attach(stream, gen);
      } catch (e) {
        if (wait === null || !cameraBusy(e)) throw e;
        await new Promise((r) => setTimeout(r, wait));
      }
    }
  }

  // ---- the light ----

  /** Into the light meter: the scan's whole frame's level and noise when there is one, and at most
   * twice a second the frame rate and what the track reports of its exposure. */
  lightTick(now: number, light?: { level: number; noise: number }): void {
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
    const { torch, dim, live } = this.el;
    torch.hidden = !this.torchCan;
    torch.setAttribute("aria-pressed", String(this.torchOn));
    torch.textContent = this.torchOn ? "Light on" : "Light";
    dim.hidden = !(this.meter.dim && !this.torchLit);
    dim.textContent = "Low light";
    live.dataset.dim = String(this.meter.dim);
  }

  /** What every applyConstraints call carries while the torch is on: a call replaces all the
   * constraints, and one without the torch may turn it off. */
  private torchConstraint(): { advanced?: MediaTrackConstraintSet[] } {
    return this.torchLit ? { advanced: [{ torch: true } as MediaTrackConstraintSet] } : {};
  }

  /** The torch on or off (the key). The meter starts again: the light it measured has changed. */
  private async setTorch(on: boolean): Promise<void> {
    if (!this.track || !this.torchCan) return;
    const gen = this.view.gen;
    this.torchOn = on;
    this.lightShown();
    // In turn with any other change: taps in quick succession end with the torch as the last one set it.
    await this.constrain(gen, (track) => this.applyTorch(track));
    if (gen !== this.view.gen) return;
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

export function stopStream(stream: MediaStream): void {
  for (const t of stream.getTracks()) t.stop();
}

/** The track's camera has a torch, by its capabilities (S3 found one on the iPhone 16 Pro in Safari; Chrome on Android). */
function hasTorch(track: MediaStreamTrack): boolean {
  try {
    return (track.getCapabilities?.() as { torch?: boolean } | undefined)?.torch === true;
  } catch {
    return false;
  }
}
