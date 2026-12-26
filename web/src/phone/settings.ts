// The phone page's settings, kept in localStorage (store.ts) on this phone.
//
// The camera's focal length decides how well perspective is removed. Its
// sources, in the order the core uses them (session.Options): an override
// (debug mode), the photo's EXIF, the focal length saved here for photos that
// arrive without EXIF (iOS often strips it, S2), and last the estimate from
// the chain. So that the person rarely has to look the number up, the page
// remembers the focal length of every lens a photo with EXIF came from
// (lenses.ts, D17), and with none typed the saved value is the newest main
// camera's (lenses.savedFocal).
//
// Settings for testing, not for using the page, are shown only in debug mode
// (`?debug`, or its link scanned with the Scan key; remembered until Leave debug mode): the live stream's size, the focal override and the
// chain-only live view. The live view's work size too, which applies only in debug mode (liveWorkSize).
// The rest, the colours and the colour channel included, are on the ordinary page (D34).

import type { CameraInfo } from "../camera/choose";
import type { ChainLink } from "../pipeline/chainlink";
import {
  calKey, calLabel, chainLabel, findChain, photoCalibration, rememberChain, storedCalibration,
  type Calibration, type PhotoCalibration,
} from "./calibration";
import type { ChainSpec, Side } from "../core/types";
import { readJson, type KeyValueStore } from "../relay/store";
import { KEEP_PHOTOS } from "./photos";
import type { CameraMemory, LensMemory, LensState } from "./lenses";
import { isHellColor, type HellColor } from "./hell";
import { isWorkSize, type WorkSize } from "../overlay/work-size";

export interface Settings extends LensState {
  /** Key of the chain preset in chains.json. */
  chain: string;
  /** The phone's calibrated chains (calibration.ts), newest first: from chain cards or typed in. */
  chains: Calibration[];
  /** The calibrated chain new photos are measured with (calibration.calKey), over the preset;
   * null for the preset's nominal numbers. */
  cal: string | null;
  /** Pins in the chain for new photos; null means the preset's own count. */
  pins: number | null;
  /** This phone's main camera in 35 mm terms, used for photos without EXIF. */
  savedFocal35: number | null;
  /** Used for every photo, EXIF or not. For a lens the EXIF gets wrong (debug mode). */
  focalOverride35: number | null;
  /** The object side new photos start with. */
  side: Side;
  /** The live view's camera, as last chosen (O10). */
  camera: CameraInfo | null;
  /** The chain's colours: light dots or rims on dark links (as the presets print),
   * or dark ones on light links (ChainSpec fiducial_shade). */
  shade: Shade;
  /** What of a photo's colour detection reads (ChainSpec gray_channel): the gray (luma),
   * or red, green or blue alone, for coloured rims. */
  channel: GrayChannel;
  /** The live camera's stream: "fast" (1440×1920 once the camera's focal length
   * is known, camera/stream.ts) or always the "full" sensor. */
  liveSize: "fast" | "full";
  /** How finely the live view's regions are drawn (overlay/work-size.ts), for a slow
   * phone: debug mode only, kept but not used outside it (liveWorkSize). */
  liveWork: WorkSize;
  /** Cameras (by label) whose takePhoto still came back small with the fast stream: full size for them. */
  fullStreamCameras: string[];
  /** What the live camera shows under the chain it finds: the video in colour, the video
   * grey and dimmed (the default: the trace stands out), or nothing ("chain"). */
  liveView: LiveView;
  /** How many of the newest photos keep their photo; older ones keep only their curve (photos.ts cleanupPlan). */
  keepPhotos: number;
  /** Debug mode: the settings for testing are shown (`?debug`). */
  debug: boolean;
  /** HELL MODE's colour while it is on (hell.ts), else null. */
  hell: HellColor | null;
}

/** The choices for Settings, Photos kept. */
export const KEEP_PHOTO_CHOICES = [1, 3, 10, 30] as const;

export type Shade = "light" | "dark";
export type LiveView = "color" | "grey" | "chain";
const LIVE_VIEWS: readonly LiveView[] = ["color", "grey", "chain"];

export const DEFAULT_SETTINGS: Settings = {
  chain: "snap",               // the snap-fit chain is the default (splinelink.chain.DEFAULT_PRESET)
  chains: [],
  cal: null,
  pins: null,
  savedFocal35: null,
  focalOverride35: null,
  side: "inside",
  lenses: [],
  cameras: {},
  camera: null,
  shade: "light",
  channel: "luma",
  liveSize: "fast",
  liveWork: "standard",
  fullStreamCameras: [],
  liveView: "grey",
  keepPhotos: KEEP_PHOTOS,
  debug: false,
  hell: null,
};

/** session._focal accepts 5 to 500 mm. */
export const FOCAL_RANGE = { min: 5, max: 500 };
/** chain.ChainSpec needs at least 3; more than this is a typing slip. */
export const PIN_RANGE = { min: 3, max: 999 };

export { chainLabel };

const KEY = "phone-settings";

/** Settings from storage, every field checked: anything odd falls back to its default. */
export function loadSettings(store: KeyValueStore): Settings {
  const raw = readJson<Record<string, unknown>>(store, KEY, {});
  const s = { ...DEFAULT_SETTINGS };
  if (typeof raw.chain === "string" && raw.chain) s.chain = raw.chain;
  s.chains = Array.isArray(raw.chains)
    ? raw.chains.map((c) => storedCalibration(c, null)).filter((c): c is Calibration => c !== null).slice(0, 10) : [];
  s.cal = typeof raw.cal === "string" && s.chains.length ? raw.cal : null;
  s.pins = isPins(raw.pins) ? raw.pins : null;
  s.savedFocal35 = isFocal(raw.savedFocal35) ? raw.savedFocal35 : null;
  s.focalOverride35 = isFocal(raw.focalOverride35) ? raw.focalOverride35 : null;
  if (raw.side === "inside" || raw.side === "outside") s.side = raw.side;
  // Before D17 the page kept one focal length, `lastExif`, with the phone's
  // make and model but not the lens. It may have come from a selfie, and no
  // lens can be named for it, so it is dropped (with `declinedFocal35`, the
  // answer to its offer). A value the person saved stays in savedFocal35.
  // Earlier builds also kept `declinedOffer` (the offer of a learned lens
  // as the saved value, now taken without asking) and `photoMode` (the
  // Live/Upload switch the redesign replaced with two keys): both dropped.
  s.lenses = Array.isArray(raw.lenses) ? raw.lenses.filter(isLens) : [];
  s.cameras = {};
  if (raw.cameras && typeof raw.cameras === "object") {
    for (const [label, c] of Object.entries(raw.cameras as Record<string, unknown>)) if (isCameraMemory(c)) s.cameras[label] = c;
  }
  const cam = raw.camera as CameraInfo | null;
  s.camera = cam && typeof cam === "object" && typeof cam.deviceId === "string" && typeof cam.label === "string"
    ? { deviceId: cam.deviceId, label: cam.label } : null;
  if (raw.shade === "dark") s.shade = "dark";
  if (isChannel(raw.channel)) s.channel = raw.channel;
  if (raw.liveSize === "full") s.liveSize = "full";
  if (isWorkSize(raw.liveWork)) s.liveWork = raw.liveWork;
  // Builds 31-32 kept `liveShows` ("video" or "chain"), saved whether chosen or not:
  // only a "chain" was chosen, so "video" takes the new default.
  if (LIVE_VIEWS.includes(raw.liveView as LiveView)) s.liveView = raw.liveView as LiveView;
  else if (raw.liveShows === "chain") s.liveView = "chain";
  s.fullStreamCameras = Array.isArray(raw.fullStreamCameras) ? raw.fullStreamCameras.filter((c): c is string => typeof c === "string").slice(0, 20) : [];
  if ((KEEP_PHOTO_CHOICES as readonly unknown[]).includes(raw.keepPhotos)) s.keepPhotos = raw.keepPhotos as number;
  s.debug = raw.debug === true;
  if (isHellColor(raw.hell)) s.hell = raw.hell;
  return s;
}

export function saveSettings(store: KeyValueStore, s: Settings): boolean {
  return store.set(KEY, JSON.stringify(s));
}

/** The settings as one open page holds them, with what other pages of the site write meanwhile: a second tab (a phone's
 * camera app opens each code it reads in a new one) or the calibration wizard at /phone/calibrate/. A page left open,
 * or brought back whole by the browser's Back, would otherwise write its old copy over theirs, and lose the chain. */
export class SharedSettings {
  /** The stored text this page has read or written last; a save that failed leaves the text before it. */
  private seen: string | null;
  /** The last save was kept; false in a browser that stores nothing for this site, where settings last for the visit. */
  kept = true;

  constructor(private readonly store: KeyValueStore) {
    this.seen = store.get(KEY);
  }

  /** What another page has stored since, or null. */
  news(): Settings | null {
    const now = this.store.get(KEY);
    if (now === null || now === this.seen) return null;
    this.seen = now;
    return loadSettings(this.store);
  }

  /** Keep `next`, made from `before`: only what it changes, if another page has stored other settings meanwhile. */
  save(before: Settings, next: Settings): Settings {
    const theirs = this.news();
    if (theirs) {
      const changed = Object.fromEntries(Object.entries(next).filter(([k, v]) => v !== before[k as keyof Settings]));
      next = { ...theirs, ...changed };
    }
    this.kept = saveSettings(this.store, next);
    this.seen = this.store.get(KEY);
    return next;
  }
}

/** Debug mode from the page's address: `?debug` turns it on, `?debug=0` off;
 * null when the address does not say. */
export function debugFromQuery(search: string): boolean | null {
  const q = new URLSearchParams(search);
  if (!q.has("debug")) return null;
  return !["0", "false", "off"].includes(q.get("debug")!.toLowerCase());
}

/** The debug-only settings that differ from their defaults, in words: said
 * outside debug mode, where they cannot be seen but still apply. */
export function debugLeftovers(s: Settings): string[] {
  const out: string[] = [];
  if (s.focalOverride35 !== null) out.push(`focal override ${s.focalOverride35} mm`);
  if (s.liveSize === "full") out.push("full-resolution live stream");
  if (s.liveView === "chain" && !s.hell) out.push("chain-only live view");   // HELL MODE's own view
  return out;
}

/** The live view's work size: the one chosen in debug mode, else the standard
 * one. Unlike the settings in debugLeftovers it does not apply outside debug
 * mode: it is for comparing speeds on a slow phone, and a smaller size reaches
 * less far, which someone outside debug mode could not tell. */
export function liveWorkSize(s: Settings): WorkSize {
  return s.debug ? s.liveWork : "standard";
}

/** A focal length typed by the person: a number in range, empty for none, or "invalid". */
export function parseFocal(text: string): number | null | "invalid" {
  const t = text.trim().replace(",", ".");
  if (!t) return null;
  const f = Number(t);
  return isFocal(f) ? f : "invalid";
}

export function parsePins(text: string): number | "invalid" {
  const n = Number(text.trim());
  return isPins(n) ? n : "invalid";
}

/** The preset to use: the chosen one if this build has it, else the first
 * (chains.json lists the default, the snap-fit chain, first). A setting saved
 * before the presets were renamed ("default", the O-ring chain) is not in it,
 * and so follows the default. */
export function presetKey(chains: Record<string, ChainSpec>, wanted: string): string {
  return wanted in chains ? wanted : Object.keys(chains)[0] ?? wanted;
}

/** Pins for a new photo: the setting, else the preset's own count. */
export function defaultPins(s: Settings, chains: Record<string, ChainSpec>): number {
  return s.pins ?? chains[presetKey(chains, s.chain)]?.n_pins ?? 13;
}

/** The chain the core measures a photo with: the preset, with the photo's pin
 * count, colours and channel (a photo stored before the colours could be chosen
 * is light on dark, and one stored before the channel could be, gray), and a
 * calibrated chain's pitch and half width over the preset's. */
export function chainSpec(chains: Record<string, ChainSpec>, preset: string, pins: number, shade: Shade = "light",
  channel: GrayChannel = "luma", cal: PhotoCalibration | null = null): ChainSpec {
  const spec = chains[presetKey(chains, preset)];
  if (!spec) throw new Error("no chain presets in this build (chains.json is empty)");
  const numbers = cal ? { pitch_mm: cal.pitch_mm, half_width_mm: cal.half_width_mm } : {};
  return { ...spec, ...numbers, n_pins: pins, fiducial_shade: shade, gray_channel: channel };
}

/** The calibrated chain in use, if any (and if this build has its preset). */
export function activeChain(s: Settings, chains: Record<string, ChainSpec>): Calibration | undefined {
  const c = findChain(s.chains, s.cal, chains);
  return c && c.base in chains ? c : undefined;
}

/** The chain a new photo is measured with: the preset, and the calibration's numbers if one is in use. */
export function newPhotoChain(s: Settings, chains: Record<string, ChainSpec>): { chain: string; cal?: PhotoCalibration } {
  const c = activeChain(s, chains);
  return c ? { chain: c.base, cal: photoCalibration(c, chains) } : { chain: presetKey(chains, s.chain) };
}

/** Settings with a calibrated chain in use: made the newest of the phone's chains, its preset
 * chosen, and the colours, channel and pins it gives copied into the settings (a card that
 * gives none leaves them; a chain brings its own pin count, as choosing a preset does). */
export function useChain(s: Settings, c: Calibration, chains: Record<string, ChainSpec>, now = Date.now()): Settings {
  const entry = { ...c, at: now };
  return {
    ...s,
    chain: c.base,
    chains: rememberChain(s.chains, entry, chains),
    cal: calKey(c, chains),
    pins: c.n_pins ?? null,
    shade: c.fiducial_shade ?? s.shade,
    channel: c.gray_channel ?? s.channel,
  };
}

/** The desktop page: the paired phone's chain arrived (its link, or null for a preset's numbers).
 * It joins the list, marked as the phone's, and is used here too; back on a preset's numbers,
 * the phone's chain stops being used here, and a calibrated chain chosen here is left alone. `base`: the preset
 * whose numbers they are (null: the phone didn't say, or this build hasn't got it), used here in its place. */
export function withPhoneChain(s: Settings, link: ChainLink | null, chains: Record<string, ChainSpec>, now = Date.now(),
  base: string | null = null): Settings {
  if (link) return useChain(s, { ...link, via: "phone", at: now }, chains, now);
  const own = activeChain(s, chains), known = base !== null && Object.hasOwn(chains, base);
  if (own && own.via !== "phone") return s;
  if (known && (own || base !== presetKey(chains, s.chain))) return { ...s, chain: base, cal: null, pins: null };
  return own ? { ...s, cal: null } : s;
}

/** Whether `link` is the chain in use already, with the pins it gives, if it gives them (they can be changed in Settings since). */
export function inUse(s: Settings, link: ChainLink, chains: Record<string, ChainSpec>): boolean {
  return s.cal !== null && s.cal === calKey(link, chains) && (link.n_pins === undefined || link.n_pins === defaultPins(s, chains));
}

/** The phone: a chain measured with the computer's calibration wizard (a pairing code's `use=`, D37) made the one
 * new photos are measured with, marked as calibrated, whatever chains the phone holds; null when it already is that
 * one (the computer's code carries it until the phone reports it back, so the same code can come again). */
export function withComputerChain(s: Settings, link: ChainLink, chains: Record<string, ChainSpec>, now = Date.now()): Settings | null {
  if (activeChain(s, chains)?.via === "calibrated" && inUse(s, link, chains)) return null;
  return useChain(s, { ...link, via: "calibrated", at: now }, chains, now);
}

/** The label of the chain new photos are measured with. */
export function settingsChainLabel(s: Settings, chains: Record<string, ChainSpec>): string {
  const c = activeChain(s, chains);
  return c ? calLabel(c, chains) : chainLabel(presetKey(chains, s.chain));
}

export type GrayChannel = NonNullable<ChainSpec["gray_channel"]>;
export const GRAY_CHANNELS: readonly GrayChannel[] = ["luma", "r", "g", "b"];

/** How the channels are called on the page. */
export const CHANNEL_TEXT: Record<GrayChannel, string> = { luma: "Gray", r: "Red", g: "Green", b: "Blue" };

function isChannel(v: unknown): v is GrayChannel {
  return (GRAY_CHANNELS as readonly unknown[]).includes(v);
}

/** How the colours are called on the page. */
export const SHADE_TEXT: Record<Shade, string> = {
  light: "Light rims on dark links",
  dark: "Dark rims on light links",
};

function isFocal(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v >= FOCAL_RANGE.min && v <= FOCAL_RANGE.max;
}

function isPins(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= PIN_RANGE.min && v <= PIN_RANGE.max;
}

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const numOrNull = (v: unknown) => v === null || num(v);

function isLens(v: unknown): v is LensMemory {
  const l = v as LensMemory;
  return !!l && typeof l === "object" && typeof l.key === "string" && typeof l.name === "string" && isFocal(l.focal35)
    && numOrNull(l.focalMm) && num(l.width) && num(l.height) && typeof l.ultraWide === "boolean" && num(l.at);
}

function isCameraMemory(v: unknown): v is CameraMemory {
  const c = v as CameraMemory;
  return !!c && typeof c === "object" && (c.key === null || typeof c.key === "string") && numOrNull(c.focal35)
    && numOrNull(c.focalMm) && typeof c.ultraWide === "boolean" && num(c.at);
}
