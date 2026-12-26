// The messages between a page and the core worker (src/core/engine.ts), which
// runs the TypeScript pipeline (decision D18).
//
// One request, one response, matched by id (core/rpc.ts). Photos are named by an id the page chooses (its IndexedDB key), so
// the worker can drop a photo to save memory and the page can open it again.
//
// Memory is the constraint this protocol is shaped by (S1: a 12-megapixel
// photo decoded is 48 MB, and detection needs some 235 MB more). So:
//   - the worker keeps at most MAX_OPEN_PHOTOS sessions and closes the least
//     recently used; a request for a closed photo fails with kind "closed",
//     and CoreClient opens it again from the page's copy and retries;
//   - photo bytes are transferred, not copied.

import type { Problem } from "./remarks";
import type { RpcReply, RpcRequest } from "./rpc";
import type { MeasureOptions, MeasurementDocument, OutputKind, PhotoInfo, Point } from "./types";

export const MAX_OPEN_PHOTOS = 2;

export interface Commands {
  /** Start the worker and say its versions (there is nothing to load). Idempotent. */
  load: { args: Record<string, never>; result: { versions: Record<string, string> } };
  /** Decode a photo. Fails (kind "person") if it is not one. */
  /** With `previews`, also the copies the pages draw, for a photo the browser could
   * not decode (HEIC outside Safari); null for any other photo, which the page draws itself. */
  /** `channel`: what of its colour to read (ChainSpec gray_channel, "luma" by default);
   * a measure whose chain reads another decodes the photo again (the worker keeps its bytes). */
  open: {
    args: { photo: string; name: string; data: ArrayBuffer; previews?: boolean; channel?: "luma" | "r" | "g" | "b" };
    result: { info: PhotoInfo; previews?: EnginePreviews | null };
  };
  /** Measure an open photo. A photo with no chain in it is a document with ok false, not a failure. */
  measure: { args: { photo: string; options: MeasureOptions }; result: MeasurementDocument };
  /** The latest measurement's files, as text, with their download names. */
  outputs: { args: { photo: string }; result: { files: Record<OutputKind, string>; names: Record<string, string> } };
  close: { args: { photo: string }; result: null };
  /** For the live overlay: order and rectify points a frame detector found (pipeline/live.ts, as splinelink/live.py). */
  analyse: { args: FramePoints; result: FrameAnalysis };
  /** The open photos, least recently used first. */
  stats: { args: Record<string, never>; result: { open: string[] } };
}

/** What photo/preview.ts's previews() makes, made by the engine instead (JPEG blobs). */
export interface EnginePreviews {
  /** The photo's size, upright, as the core reads it. */
  pixels: { width: number; height: number };
  previewSize: { width: number; height: number };
  preview: Blob;
  thumb: Blob;
}

/** What goes to the worker and back (core/rpc.ts). */
export type Request = RpcRequest<Commands>;

export interface Failure {
  /** person: the message is for the person, shown as is (a Python ValueError).
   *  closed: the photo is not open in the worker; open it again and retry.
   *  bug: anything else, shown with its type so it can be reported. */
  kind: "person" | "closed" | "bug";
  message: string;
  /** The exception's type, for bugs. */
  type?: string;
  /** What it is, for a person's error the pages have words of their own for. */
  problem?: Problem | null;
}

export type Response = RpcReply<Failure>;

/** Fiducial candidates a frame detector found, in frame pixels. */
export interface FramePoints {
  points: Point[];
  /** Each blob's diameter in px, same order. */
  diameters: number[];
  width: number;
  height: number;
  chain: MeasureOptions["chain"];
  /** In px of this frame; null to estimate from the chain. */
  focal_px: number | null;
}

export interface FrameAnalysis {
  /** Indices into `points`, in chain order. Empty if no chain was found. */
  order: number[];
  gaps: number[];
  /** null when the chain cannot be rectified (too few pins). */
  tilt_deg: number | null;
  link_residual_max_mm: number | null;
  /** A unit vector in the frame's pixel axes (x right, y down) toward the
   * chain's far side: the way to move the phone, still aimed at the chain, to
   * look straight down on it. null with tilt_deg, or straight on. */
  tilt_dir: [number, number] | null;
}

export class CoreError extends Error {
  constructor(readonly failure: Failure) {
    super(failure.kind === "bug" && failure.type ? `${failure.type}: ${failure.message}` : failure.message);
  }
}
