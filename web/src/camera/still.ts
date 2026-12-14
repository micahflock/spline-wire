// The live view's still (phone/camera-view.ts), taken when the coach calls for it.
//
// ImageCapture.takePhoto() at the largest photo size gives the full sensor with
// its EXIF (S2: iPhone 4032×3024 in 1.3 s, Pixel 0.6 s). Where it is missing
// (Firefox) or fails, the still is the full-resolution video frame, which has
// no EXIF: it is measured with the frame's focal length (lenses.frameFocal)
// and marked so the person can tell.

import type { Point } from "../core/types";
import type { FrameFocal } from "../phone/lenses";
import type { Size } from "./focal";
import type { CameraStats } from "./info";
import { FULL_STREAM, smallStill, stillSize } from "./stream";
import type { ImageCaptureLike, PhotoCaps, StreamControl, ViewState } from "./stream-control";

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

/** What the still is taken from. */
export interface StillSource {
  video: HTMLVideoElement;
  stream: StreamControl;
  stats: CameraStats;
  view: ViewState;
  /** The focal length the frames are analysed with (a frame taken as the still is measured with it). */
  focal(): FrameFocal | null;
  /** This camera's still came back small with the fast stream (camera/stream.ts): open it at full size from now on. */
  fullStream?(camera: string): void;
}

/** Take the still of the open camera, `chain` being the chain the overlay last saw (video pixels): null if
 * the view closed meanwhile. Throws if not even a video frame could be saved. */
export async function takeStill(src: StillSource, chain: readonly Point[]): Promise<Still | null> {
  const { video: v, stream, stats, view } = src;
  const track = stream.track;
  if (!track) return null;
  const gen = view.gen;
  const frameSize = { width: v.videoWidth, height: v.videoHeight };
  const frameChain = chain.map((p) => [p[0], p[1]] as Point);
  const camera = track.label;
  const facing = track.getSettings().facingMode ?? null;
  const t0 = performance.now();
  // The fast stream (camera/stream.ts) goes back to the full sensor for the
  // still: on the owner's iPhone (build 25) takePhoto gave no photo with it,
  // and the still was the 1440×1920 video frame.
  const wasFast = stream.fast;
  if (wasFast) await stream.fullForStill(gen);
  if (gen !== view.gen) return null;              // closed meanwhile: no still
  const steps: StillSteps = { full: performance.now() - t0, caps: 0, take: 0 };
  stats.takePhotoError = null;
  const photo = stream.capture ? await takePhoto(stream.capture, stream.caps, steps, stats) : null;
  if (gen !== view.gen) return null;
  if (!photo && wasFast) src.fullStream?.(camera);
  const stamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
  if (photo) {
    if (wasFast) await checkStill(photo, camera, src);
    const ext = photo.type === "image/png" ? "png" : "jpg";
    return { file: new File([photo], `photo-${stamp}.${ext}`, { type: photo.type || "image/jpeg" }), kind: "photo",
      camera, facing, frameFocal: null, frameChain, frameSize, ms: performance.now() - t0, steps };
  }
  const blob = await grabFrame(v);
  if (gen !== view.gen) return null;
  // The chain as the live view saw it, in this (possibly larger) frame's pixels.
  const k = Math.max(v.videoWidth, v.videoHeight) / Math.max(frameSize.width, frameSize.height);
  return { file: new File([blob], `frame-${stamp}.jpg`, { type: "image/jpeg" }), kind: "frame",
    camera, facing, frameFocal: src.focal(), frameChain: k === 1 ? frameChain : frameChain.map(([x, y]) => [x * k, y * k] as Point),
    frameSize: { width: v.videoWidth, height: v.videoHeight }, ms: performance.now() - t0,
    ...(stats.takePhotoError ? { why: stats.takePhotoError } : {}) };
}

/** Taken while the stream was fast: did the still keep its full size? If not,
 * this camera opens at full size from now on (the still is used all the same). */
async function checkStill(photo: Blob, camera: string, src: StillSource): Promise<void> {
  try {
    const size = stillSize(new Uint8Array(await photo.slice(0, 256 * 1024).arrayBuffer()));
    src.stats.stillSize = size ? `${size.width}×${size.height}` : null;
    if (size && smallStill(size, FULL_STREAM)) src.fullStream?.(camera);
  } catch {
    /* not read: nothing learned */
  }
}

/** takePhoto at the largest photo size, its steps' times into `steps`; null (and why, in the stats) if it gave none. */
async function takePhoto(capture: ImageCaptureLike, caps: Promise<PhotoCaps | null>, steps: StillSteps, stats: CameraStats): Promise<Blob | null> {
  const t0 = performance.now();
  try {
    const c = await within(caps, 3000).catch(() => null);
    const t1 = performance.now();
    steps.caps = t1 - t0;
    const w = c?.imageWidth?.max, h = c?.imageHeight?.max;
    // The largest photo size: iPhone's default is 1920×1080 (S2).
    const blob = await within(capture.takePhoto(w && h ? { imageWidth: w, imageHeight: h } : undefined), 20_000);
    steps.take = performance.now() - t1;
    stats.takePhotoMs = Math.round(performance.now() - t0);
    return blob.size ? blob : null;
  } catch (e) {
    stats.takePhotoError = `${(e as Error).name}: ${(e as Error).message}`;
    return null;                               // the frame instead
  }
}

/** The video's current frame, whole, as a JPEG. */
function grabFrame(v: HTMLVideoElement): Promise<Blob> {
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

function within<T>(p: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<T>((_, reject) => (timer = setTimeout(() => reject(new Error(`no answer in ${ms / 1000} s`)), ms)));
  return Promise.race([p, late]).finally(() => clearTimeout(timer));
}
