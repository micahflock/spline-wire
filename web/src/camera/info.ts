// The live view's figures (phone/camera-view.ts): what it counts and times, kept on window.phone.camera for
// the console and the end-to-end tests, and debug mode's info under the card, which shows them one item a line.
// Pure: the view fills the stats, and infoLines() writes them out.

import type { FrameFocal } from "../phone/lenses";
import type { LiveView } from "../phone/settings";
import { median, regionLine } from "../overlay/work-size";
import type { Region } from "../overlay/region";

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

export function blankStats(): CameraStats {
  return { camera: "", size: "", grabMs: [], blobMs: [], regions: { full: 0, tile: 0, track: 0 }, region: "", workSize: "", grab: "", canvas: "", pageMs: [], frames: 0, skipped: 0, analysed: 0, analyseMs: [], focal: "", work: "", qr: "",
    imageCapture: false, takePhotoMs: null, takePhotoError: null, still: null, stillSize: null, stream: "", closedBy: null, browser: "", arrow: null, breaks: "", loop: "", shows: "grey", opening: "",
    light: "", torch: "", dim: false };
}

/** How many of the latest timings a list keeps. */
const KEPT = 300;

/** A timing onto a list of the latest, to 0.01 ms. */
export function push(list: number[], v: number): void {
  list.push(Math.round(v * 100) / 100);
  if (list.length > KEPT) list.shift();
}

/** The focal length the frames are analysed with, and where it came from: "26.0 mm (Settings)", or "focal estimated". */
export function focalText(f: FrameFocal | null): string {
  if (!f) return "focal estimated";
  return `${f.focal35.toFixed(1)} mm ${f.from === "lens" ? "(this camera's last photo)" : f.from === "override" ? "(override)" : "(Settings)"}`;
}

/** What broke a steady hold (the coach's problems that lasted), most first: "moving 3, pins-missing 1". */
export function breaksText(breaks: Partial<Record<string, number>>): string {
  return Object.entries(breaks).sort((a, b) => b[1]! - a[1]!).map(([p, n]) => `${p} ${n}`).join(", ");
}

/** Debug mode's info: one item a line, always the same lines (a dash until there is a value). Only the
 * last, where frames are grabbed, may wrap (its reason can be long): last, so its wrapping moves no other
 * line. First, what a screenshot sent by someone else must say: the browser, the OS, the phone and the build.
 * `fast`: the stream is at the fast size; `sharpness`: the median of the last frame's blobs; `grab`: the
 * frame grab's own line (camera/grab.ts, FrameGrab.describe), null before there is one. */
export function infoLines(st: CameraStats, o: { fast: boolean; sharpness: number | null; grab: string | null }): string[] {
  const shows = st.shows === "chain" ? ", video hidden" : st.shows === "grey" ? ", video grey" : "";
  const frame = st.grabMs.length ? `${median(st.grabMs.slice(-30)).toFixed(0)}+${median(st.blobMs.slice(-30)).toFixed(0)} ms` : "–";
  return [st.browser, st.camera || "camera", `open ${st.opening || "–"}`,
    st.size + (o.fast || !st.stream ? "" : `, ${st.stream}`) + shows, st.focal,
    `frame ${frame}` + (st.loop.startsWith("animation") ? `, ${st.loop}` : ""),
    regionLine(st.region, st.workSize),
    `analysis ${st.analyseMs.length ? `${Math.round(median(st.analyseMs))} ms` : "–"}`,
    `sharpness ${o.sharpness !== null ? o.sharpness.toFixed(2) : "–"}`,
    `holds broken ${st.breaks || "–"}`,
    `light ${st.light || "–"}, torch ${st.torch || "–"}`,
    `qr ${st.qr || "–"}`,
    o.grab ?? "grab –"];
}
