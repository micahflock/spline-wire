// What paired pages say to each other, inside sealed frames (crypto.ts).
//
// The phone sends curves; the desktop stores them. Each side also says what it
// holds in a `state` message: the revision of each curve, its star, and the
// curves deleted (sync.ts has the rules). The relay keeps nothing, so both
// pages send their whole state whenever the other may have appeared, and a
// change at once while both are open; a curve stays in the phone's outbox
// until a state from the desktop shows its revision, so the relay may drop anything.
//
// Versioning: `v` on a curve is bumped when a field changes meaning or goes
// away. A page ignores fields and message types it does not know, and refuses a
// curve of another version or with a remark it does not know (core/remarks.ts):
// the curve waits in the phone's outbox until the desktop page is reloaded.
//
// Everything here is checked on arrival (parseMessage): the sender is
// authenticated by the pairing key, but may be an older or newer build.

import { parseRemarks, type Remark } from "../core/remarks";
import type { Role } from "./crypto";
import { parseFiles, type PackedFiles } from "./files";
import { isPrototypeKey } from "./store";
import { CORNER_MARKS, cleanCorners } from "./sync";

export const CURVE_VERSION = 2;

/** Sanity limits for a curve off the network. */
export const LIMITS = { points: 2000, remarks: 50, textChars: 500, coordMm: 1e5, chainMm: 1000, pins: 10_000 };
/** The latest time a star, name or corners may say (ms; the year 10000): a stamp is that plus one (sync.ts stamp),
 * which must still be a larger number. A later one from a peer would win every merge for ever. */
export const MAX_TIME_MS = Date.UTC(10000, 0, 1);

export type Point = [number, number];

/** One measured curve: decision D5, the curve and its diagnostics, never the photo. */
export interface Curve {
  v: typeof CURVE_VERSION;
  /** Made by the phone, unique for ever, one per photo: an edited photo's curve keeps it. */
  id: string;
  /** Its revision: 1 when first sent, one more each time the photo's curve changes
   * (a pin edit, the object side). The desktop keeps the highest. */
  rev: number;
  /** When it was measured, ISO 8601. */
  measured_at: string;
  /** The photo's file name, for the person to tell curves apart. */
  photo: string;
  chain: { name: string; pitch_mm: number; half_width_mm: number; n_pins: number };
  /** Points on the target curve, mm, in chain order. What Copy points copies. */
  points_mm: Point[];
  /** The chain's pin centres, mm, for drawing. */
  pins_mm: Point[];
  object_side: "inside" | "outside";
  /** Things that may make the measurement wrong. Shown in orange. */
  warnings: Remark[];
  notes: Remark[];
  /** The output files, gzipped (D14, files.ts). Absent when they would not fit in one message. */
  files?: PackedFiles;
  diagnostics: {
    focal_source: "exif" | "override" | "default" | "estimated";
    focal_35mm: number;
    tilt_deg: number;
    missing_pins: number;
    link_residual_rms_mm: number;
    link_residual_max_mm: number;
  };
}

export type Message =
  /** Sent on connecting and whenever a peer joins: who is there, for the status line. */
  | { type: "hello"; role: Role; device: string; app: string }
  | { type: "curve"; curve: Curve }
  /** The desktop has stored these curves. Idempotent. Kept for phones from before `state`. */
  | { type: "ack"; ids: string[] }
  /** What the sender holds (sync.ts). `full`: all of it, else only what just changed. */
  | { type: "state"; full: boolean; curves: CurveState[]; deleted: string[] }
  /** The phone's chain for new photos, a calibrated chain as its card link's cal value
   * (pipeline/chainlink.ts, checked by the desktop against its presets), or null for a preset's
   * nominal numbers; and that design's preset, `base`, which null alone doesn't say (left out by phone pages
   * from before 2026-12-26). Sent on meeting the computer and when either changes (work queue item 14). */
  | { type: "chain"; link: string | null; base?: string }
  /** What the phone is doing, for the desktop's coach before the first curve (for UI review/FLOW.md):
   * the camera view open or closed. Sent when it opens or closes and on meeting the computer. */
  | { type: "activity"; camera: "open" | "closed" }
  /** Whether the phone knows its camera's focal length (a lens taught from a photo, or one typed in: phone/lenses.ts
   * savedFocal), and that length, 35 mm equivalent, for the desktop's Phone column (D38). Sent on meeting the
   * computer and when it changes. Phone pages from before 2026-12-22 leave the length out. */
  | { type: "focal"; known: boolean; focal35?: number };

/** One curve as a page holds it: the revision it has and the star. */
export interface CurveState {
  id: string;
  rev: number;
  /** Starred, and when that was last set (ms since 1970): the later setting wins. */
  star: boolean;
  star_at: number;
  /** A person's name for it ("": the photo's file name) and when it was set; the later wins.
   * Absent from pages before names: no name, never set. */
  name?: string;
  name_at?: number;
  /** The points marked as sharp corners, mm (sync.ts Corners), and when they were set.
   * Absent from pages before corners, and when none were ever marked. */
  corners?: [number, number][];
  corners_at?: number;
}

/** Entries a state message may carry (a full state of a hundred curves and the
 * last deletions is ~15 KB, well inside the relay's 64 K frame). */
export const STATE_LIMITS = { curves: 500, deleted: 500 };
/** The longest chain link a message may carry (a full one is ~60 characters). */
const CHAIN_LINK_CHARS = 300;
/** A camera's focal length, 35 mm equivalent, as the phone's Settings take it (phone/settings.ts FOCAL_RANGE). */
const FOCAL_35 = { min: 5, max: 500 };
/** The longest name a state may carry (sync.ts NAME_CHARS keeps names shorter). */
const NAME_LIMIT = 200;

export type StateMessage = Extract<Message, { type: "state" }>;

/** A state too large for one of the relay's frames, as several that each `fit`, in order: the first keeps `full`
 * (so a full state is answered once), the rest are changes (full: false). Merging is per entry (sync.ts), so the
 * parts say together what the whole said. An entry too large on its own is left out (it cannot be sent). */
export function splitState(m: StateMessage, fits: (part: StateMessage) => boolean): StateMessage[] {
  if (fits(m)) return [m];
  const items: (CurveState | string)[] = [...m.curves, ...m.deleted];
  if (items.length <= 1) return [];
  const part = (xs: (CurveState | string)[], full: boolean): StateMessage => ({
    type: "state", full,
    curves: xs.filter((x): x is CurveState => typeof x !== "string"),
    deleted: xs.filter((x): x is string => typeof x === "string"),
  });
  const half = Math.ceil(items.length / 2);
  const [first, ...rest] = splitState(part(items.slice(0, half), m.full), fits);
  const second = splitState(part(items.slice(half), false), fits);
  // The first entry may itself have been too large: whichever part comes first carries `full`.
  const all = [...(first ? [first] : []), ...rest, ...second];
  if (all[0] && m.full) all[0] = { ...all[0], full: true };
  return all;
}

/** A new curve id: time-ordered, so a list sorted by id is in order of measuring. */
export function newCurveId(now: number = Date.now()): string {
  const rand = crypto.getRandomValues(new Uint8Array(8));
  return now.toString(36).padStart(9, "0") + "-" + Array.from(rand, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** A chain preset's key, as chains.json has them (data/chain-<key>.yaml); whether this build has it, the page looks up. */
const PRESET_KEY = /^[a-z0-9][a-z0-9-]{0,31}$/;

/** A message off the network, checked. null for anything this build does not
 * know or that breaks the limits: ignore it, do not fail. */
export function parseMessage(body: unknown): Message | null {
  if (!isObject(body)) return null;
  switch (body.type) {
    case "hello":
      if ((body.role === "phone" || body.role === "desktop") && isText(body.device) && isText(body.app)) {
        return { type: "hello", role: body.role, device: body.device, app: body.app };
      }
      return null;
    case "ack":
      if (Array.isArray(body.ids) && body.ids.length <= 1000 && body.ids.every(isId)) {
        return { type: "ack", ids: body.ids as string[] };
      }
      return null;
    case "state": {
      const { curves, deleted } = body;
      if (!Array.isArray(curves) || curves.length > STATE_LIMITS.curves) return null;
      if (!Array.isArray(deleted) || deleted.length > STATE_LIMITS.deleted || !deleted.every(isId)) return null;
      const out: CurveState[] = [];
      for (const c of curves) {
        if (!isObject(c) || !isId(c.id) || !isRev(c.rev) || typeof c.star !== "boolean" || !isTime(c.star_at)) return null;
        const named = c.name !== undefined || c.name_at !== undefined;
        if (named && (typeof c.name !== "string" || c.name.length > NAME_LIMIT || !isTime(c.name_at))) return null;
        const cornered = c.corners !== undefined || c.corners_at !== undefined;
        if (cornered && (!Array.isArray(c.corners) || c.corners.length > CORNER_MARKS || !isTime(c.corners_at))) return null;
        out.push({
          id: c.id, rev: c.rev, star: c.star, star_at: c.star_at,
          ...(named ? { name: c.name as string, name_at: c.name_at as number } : {}),
          ...(cornered ? { corners: cleanCorners(c.corners), corners_at: c.corners_at as number } : {}),
        });
      }
      return { type: "state", full: body.full === true, curves: out, deleted: deleted as string[] };
    }
    case "curve": {
      const curve = parseCurve(body.curve);
      return curve && { type: "curve", curve };
    }
    case "chain":
      if (body.link === null || (typeof body.link === "string" && body.link.length > 0 && body.link.length <= CHAIN_LINK_CHARS)) {
        // A base that isn't a preset's key is left out, as an older phone page leaves it.
        const base = typeof body.base === "string" && PRESET_KEY.test(body.base) ? { base: body.base } : {};
        return { type: "chain", link: body.link, ...base };
      }
      return null;
    case "activity":
      return body.camera === "open" || body.camera === "closed" ? { type: "activity", camera: body.camera } : null;
    case "focal":
      if (typeof body.known !== "boolean") return null;
      // A length out of range is left out, as an older page leaves it: the phone still knows its lens.
      return { type: "focal", known: body.known,
        ...(body.known && isNum(body.focal35) && body.focal35 >= FOCAL_35.min && body.focal35 <= FOCAL_35.max ? { focal35: body.focal35 } : {}) };
    default:
      return null;
  }
}

/** A curve off the network or out of a page's store, checked: null for one of another version, too. */
export function parseCurve(c: unknown): Curve | null {
  if (!isObject(c) || c.v !== CURVE_VERSION || !isId(c.id)) return null;
  const chain = c.chain;
  const d = c.diagnostics;
  if (!isObject(chain) || !isObject(d)) return null;
  const points = parsePoints(c.points_mm);
  const pins = parsePoints(c.pins_mm);
  const warnings = parseRemarks(c.warnings, LIMITS);
  const notes = parseRemarks(c.notes, LIMITS);
  if (!points || points.length < 2 || !pins || !warnings || !notes) return null;
  if (!isText(c.measured_at) || Number.isNaN(Date.parse(c.measured_at)) || !isText(c.photo)) return null;
  if (c.object_side !== "inside" && c.object_side !== "outside") return null;
  if (!isText(chain.name) || !isNum(chain.pitch_mm) || !isNum(chain.half_width_mm) || !isNum(chain.n_pins)) return null;
  if (!(chain.pitch_mm > 0 && chain.pitch_mm <= LIMITS.chainMm) || !(chain.half_width_mm >= 0 && chain.half_width_mm <= LIMITS.chainMm)) return null;
  if (!Number.isInteger(chain.n_pins) || chain.n_pins < 0 || chain.n_pins > LIMITS.pins) return null;
  const sources = ["exif", "override", "default", "estimated"] as const;
  const source = sources.find((s) => s === d.focal_source);
  const nums = [d.focal_35mm, d.tilt_deg, d.missing_pins, d.link_residual_rms_mm, d.link_residual_max_mm];
  if (!source || !nums.every(isNum)) return null;
  const files = c.files === undefined ? undefined : parseFiles(c.files);
  if (files === null) return null;
  if (!isRev(c.rev)) return null;
  // Built field by field: unknown fields from a newer build are dropped, not stored.
  return {
    v: CURVE_VERSION,
    id: c.id,
    rev: c.rev,
    measured_at: c.measured_at,
    photo: c.photo,
    chain: { name: chain.name, pitch_mm: chain.pitch_mm, half_width_mm: chain.half_width_mm, n_pins: chain.n_pins },
    points_mm: points,
    pins_mm: pins,
    object_side: c.object_side,
    warnings,
    notes,
    diagnostics: {
      focal_source: source,
      focal_35mm: d.focal_35mm as number,
      tilt_deg: d.tilt_deg as number,
      missing_pins: d.missing_pins as number,
      link_residual_rms_mm: d.link_residual_rms_mm as number,
      link_residual_max_mm: d.link_residual_max_mm as number,
    },
    ...(files ? { files } : {}),
  };
}

/** The clipboard table the Fusion add-in's Paste from splinelink reads (decision D6).
 * Must stay byte for byte what splinelink/output.py points_tsv writes.
 * `corners`: indices of sharp corners (desktop/corners.ts), given as a third
 * column, 1 on a corner, headed "corner"; an add-in that does not know it
 * reads the column as z and ignores it, and fits one spline. */
export function pointsTsv(points_mm: readonly Point[], corners: readonly number[] = []): string {
  if (!corners.length) return ["x_mm\ty_mm", ...points_mm.map(([x, y]) => `${fixed4(x)}\t${fixed4(y)}`)].join("\n") + "\n";
  const rows = points_mm.map(([x, y], i) => `${fixed4(x)}\t${fixed4(y)}\t${corners.includes(i) ? 1 : 0}`);
  return ["x_mm\ty_mm\tcorner", ...rows].join("\n") + "\n";
}

// Python's f"{x:.4f}" and toFixed(4) both round the exact binary value
// (JavaScript's toFixed is exact up to 1e21), so they agree; -0 is the one
// difference: Python writes "-0.0000", toFixed "0.0000" for -0 but "-0.0000"
// for a tiny negative. Match Python.
function fixed4(x: number): string {
  const s = x.toFixed(4);
  return Object.is(x, -0) ? "-" + s : s;
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}
function isText(v: unknown): v is string {
  return typeof v === "string" && v.length <= LIMITS.textChars;
}
function isRev(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 1 && v <= 1e9;
}
/** A curve id. Ids are keys of the pages' maps (inbox.ts, desktop/fusion.ts): none may be one of
 * Object.prototype's names ("constructor", "toString", "__proto__"). */
export function isId(v: unknown): v is string {
  return typeof v === "string" && /^[A-Za-z0-9_-]{8,64}$/.test(v) && !isPrototypeKey(v);
}
function isTime(v: unknown): v is number {
  return typeof v === "number" && Number.isSafeInteger(v) && v >= 0 && v <= MAX_TIME_MS;
}
function parsePoints(v: unknown): Point[] | null {
  if (!Array.isArray(v) || v.length > LIMITS.points) return null;
  const out: Point[] = [];
  for (const p of v) {
    if (!Array.isArray(p) || p.length !== 2 || !isNum(p[0]) || !isNum(p[1])) return null;
    if (Math.abs(p[0]) > LIMITS.coordMm || Math.abs(p[1]) > LIMITS.coordMm) return null;
    out.push([p[0], p[1]]);
  }
  return out;
}
