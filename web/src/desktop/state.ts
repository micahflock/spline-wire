// What the desktop page knows: its settings from the address, its store, the pairing and the relay link, the
// inbox of curves, which curve is on show, the photo measured here, and the Fusion add-in (?fusion); with the
// lookups the views draw from. The views draw everything from here (main.ts draw, through refresh()); the modules
// beside this one change it and call refresh().

import { pageRelaySetting, phonePageUrl, relayAddress } from "../relay/config";
import type { Inbox } from "../relay/inbox";
import type { LinkStatus, RelayLink } from "../relay/link";
import type { Curve } from "../relay/messages";
import { desktopSecret, pairingUrl } from "../relay/pairing";
import { LocalStore, MemoryStore, readJson, type KeyValueStore } from "../relay/store";
import { DESKTOP_PREFIX, USE_CHAIN_KEY } from "../relay/stores";
import { activeChain, chainLabel, debugFromQuery, loadSettings, presetKey } from "../phone/settings";
import type { ChainLook } from "../drawing/chain-art";
import type { ChainSpec } from "../core/types";
import { fmtMm, parseLink } from "../pipeline/chainlink";
import { $ } from "../ui/dom";
import { toaster } from "../ui/toast";
import { readPick } from "./cad";
import { shape, type Shaped } from "./corners";
import { InsertLog, fusionMode, type FusionBridge, type FusionStatus } from "./fusion";
import type { Draft } from "./here";
import { Selection } from "./selection";
import type { ChainNow, Lens } from "./setup";
import type { PhoneSeen } from "./status";
import { swapped } from "./swap";
import { UnseenTitle } from "./title";
import { CurveEdits } from "./undo";

export const APP = `splinelink ${import.meta.env.APP_VERSION}`;
export const BUILD = import.meta.env.BUILD_ID;
/** In Fusion's palette (?fusion). */
export const FUSION = fusionMode(location.search);
export const DEBUG = debugFromQuery(location.search) === true;
export const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform);
export const UNDO = IS_MAC ? "⌘Z" : "Ctrl+Z";
// This page is the site's root (index.html); the phone page is phone/ under it.
export const SITE_ROOT = new URL("./", location.href).href;

/** Where "a phone has paired" is remembered, so the big QR code does not come back on every visit. */
export const PHONE_KEY = "phone";
/** The paired phone's chain, as its card's link: Measure a photo uses it, and the pairing code carries it. */
export const PHONE_CHAIN_KEY = "phone-chain";
/** The preset whose own numbers the phone's chain is, while PHONE_CHAIN_KEY is "" (its `chain` message's base). */
export const PHONE_DESIGN_KEY = "phone-design";
/** The paired phone's lens as it last said: its 35 mm focal length, "0" while it knows none, "1" when it only said
 * that it knows one (a phone page from before 2026-12-22). For the Phone column (setup.ts). */
export const PHONE_FOCAL_KEY = "phone-focal";
/** The Into CAD panel is shown until dismissed, or a first Copy points or download (kept), while no CAD program is
 * picked. */
export const INTO_CAD_KEY = "into-cad-done";
/** The CAD programs picked (cad.ts readPick). */
export const CAD_KEY = "cad";
/** The chain the calibration wizard measured, carried by the pairing code until the phone reports it (relay/stores.ts). */
export { USE_CHAIN_KEY } from "../relay/stores";

// Its own prefix: a phone page open in the same browser (testing on one
// computer) keeps its own pairing apart from this one, and so does the Fusion
// mode (its palette is a pairing of its own).
export const PREFIX = FUSION ? "splinelink-fusion:" : DESKTOP_PREFIX;
export const persistent = storageWorks();
export const store: KeyValueStore = persistent ? new LocalStore(PREFIX) : new MemoryStore();
export const relaySetting = pageRelaySetting();
export const relayUrl = relayAddress(relaySetting);
export const selection = new Selection();
export const unseen = new UnseenTitle("splinelink");
/** In Fusion: where each curve went (fusion.ts). */
export const marks = new InsertLog(store);
/** Undo and Reset of the corners and side changed here, per curve. */
export const edits = new CurveEdits(() => page.inbox);
export const toast = toaster($("toast"), { ms: 3200 });

interface PageState {
  secret: string;
  link: RelayLink | null;
  /** The curves, read from the store (link.ts loadInbox, again when another tab changes them). */
  inbox: Inbox;
  linkStatus: LinkStatus;
  retryAt: number;
  /** The phone in the room now, from its hello. */
  phoneHere: PhoneSeen | null;
  /** The phone's camera view is open now, for the coach. */
  phoneCamera: boolean;
  /** The chain presets (chains.json), once in: the chains drawn, and the calibrated readouts. */
  chains: Record<string, ChainSpec>;
  /** The tile that flashes: a curve that has just arrived, changed or been added. */
  flash: string | null;
  /** A photo being measured on this computer, not yet added to the list; one at a time. */
  draft: Draft | null;
  /** Whether the draft, rather than a curve, is on show. */
  showingDraft: boolean;
  /** The curve whose name is being edited in its heading, if any. */
  renaming: string | null;
  /** The add-in, once adsk has appeared (Fusion mode). */
  bridge: FusionBridge | null;
  fusionStatus: FusionStatus | null;
  /** Why the page can't insert, for the person; null when it can. */
  fusionProblem: string | null;
  /** The pairing link is shown under its code, to copy by hand: the browser wouldn't copy it (clipboard.ts). */
  linkShown: boolean;
}

export const page: PageState = {
  secret: desktopSecret(store),
  link: null,
  inbox: null as unknown as Inbox,          // link.ts loadInbox, before anything is drawn
  linkStatus: { state: "off", peers: 0 },
  retryAt: 0,
  phoneHere: null,
  phoneCamera: false,
  chains: {},
  flash: null,
  draft: null,
  showingDraft: false,
  renaming: null,
  bridge: null,
  fusionStatus: null,
  fusionProblem: null,
  linkShown: false,
};

// ---- drawing again ------------------------------------------------------------

let draw = () => {};

/** main.ts's draw, which draws every view from this state. */
export function onRefresh(fn: () => void): void {
  draw = fn;
}

/** Draw the page again from its state, at once: each view changes only what changed. */
export function refresh(): void {
  draw();
}

// ---- what is drawn from it -------------------------------------------------------

/** What a curve is called: the person's name for it, else its photo's. */
export function title(c: Curve): string {
  return page.inbox.nameOf(c.id) || c.photo;
}

export function ids(): string[] {
  return page.inbox.curves.map((c) => c.id);
}

/** The curve on show, as shown (its side swapped here, if it was); null when there is none, or the draft is on show. */
export function current(): Curve | null {
  if (page.showingDraft) return null;
  const c = page.inbox.curves.find((x) => x.id === selection.id);
  return c ? shown(c) : null;
}

/** Each curve's other side, worked out once (swap.ts): the same object while the curve is, so what is drawn from
 * it can be kept. */
const otherSides = new WeakMap<Curve, Curve | null>();

/** A curve's other side, or null where it can't be worked out here. */
export function otherSide(c: Curve): Curve | null {
  if (!otherSides.has(c)) otherSides.set(c, swapped(c));
  return otherSides.get(c)!;
}

/** A curve as the page shows and gives it out: on the other side of the chain when the person swapped it here (swap.ts). */
export function shown(c: Curve): Curve {
  return page.inbox.isSwapped(c.id) ? otherSide(c) ?? c : c;
}

let shapedMemo: { c: Curve; marks: string; s: Shaped } | null = null;

/** The curve with the corners marked on it made sharp (corners.ts). */
export function shapedOf(c: Curve): Shaped {
  const marks = page.inbox.cornersOf(c.id);
  const key = JSON.stringify(marks);
  if (shapedMemo?.c !== c || shapedMemo.marks !== key) {
    shapedMemo = { c, marks: key, s: shape(c.points_mm, c.pins_mm, c.chain.half_width_mm, marks) };
  }
  return shapedMemo.s;
}

/** The chain a curve was measured with, by its name (the phone sends the preset's name, chainLabel), with the
 * curve's own pitch and width; null for a chain this build does not know, or before the presets are in.
 * The curve does not say which colours its chain is printed in: drawn as the presets print them. */
export function lookOf(c: Curve): ChainLook | null {
  const key = presetOf(c);
  return key ? { ...page.chains[key]!, pitch_mm: c.chain.pitch_mm, half_width_mm: c.chain.half_width_mm } : null;
}

function presetOf(c: Curve): string | undefined {
  return Object.keys(page.chains).find((k) => chainLabel(k) === c.chain.name);
}

/** ", calibrated" after a curve's pitch or half width when it is not its preset's (a calibrated chain, item 14). */
export function calibrated(c: Curve, field: "pitch_mm" | "half_width_mm"): string {
  const key = presetOf(c);
  return key && fmtMm(page.chains[key]![field]) !== fmtMm(c.chain[field]) ? ", calibrated" : "";
}

/** The phone that last said hello or sent a curve on this pairing; null before any has. */
export function lastPhone(): { device: string; at: string } | null {
  return readJson<{ device: string; at: string } | null>(store, PHONE_KEY, null);
}

export function paired(): boolean {
  return lastPhone() !== null;
}

interface Numbers { pitch_mm: number; half_width_mm: number }

/** A chain card's link value read, with its preset's half width where it gives none; undefined for none, before the
 * presets are in, or for a chain this build cannot read. */
function numbersOf(link: string | null): Numbers | undefined {
  if (!link || !Object.keys(page.chains).length) return undefined;
  try {
    const { base, pitch_mm, half_width_mm } = parseLink(link, page.chains);
    return { pitch_mm, half_width_mm: half_width_mm ?? page.chains[base]!.half_width_mm };
  } catch {
    return undefined;
  }
}

/** The paired phone's chain as it last said: its calibrated numbers, null for the design's, undefined while unknown
 * (no phone, or it hasn't said, or this build can't read it). */
export function phoneChain(): Numbers | null | undefined {
  const stored = store.get(PHONE_CHAIN_KEY);
  return stored === "" ? null : numbersOf(stored);
}

/** The chain in use, for the Chain column (setup.ts): one measured here that no phone has yet, else the phone's, else
 * the one this computer has kept. null while none is known. */
export function chainNow(): ChainNow | null {
  const { chains } = page;
  const wizard = numbersOf(store.get(USE_CHAIN_KEY));
  if (wizard) return { ...wizard, from: "wizard" };
  const phone = paired() ? phoneChain() : undefined;
  if (phone) return { ...phone, from: "phone" };
  const s = loadSettings(store);
  if (phone === null) {
    const design = chains[presetKey(chains, store.get(PHONE_DESIGN_KEY) ?? s.chain)];
    return design ? { pitch_mm: design.pitch_mm, half_width_mm: design.half_width_mm, from: "design" } : null;
  }
  const kept = activeChain(s, chains);
  return kept ? { pitch_mm: kept.pitch_mm, half_width_mm: kept.half_width_mm ?? chains[kept.base]!.half_width_mm,
    from: kept.via === "phone" ? "earlier" : "card" } : null;
}

/** The paired phone's lens as it last said (PHONE_FOCAL_KEY); undefined before it has. */
export function phoneLens(): Lens | undefined {
  const said = Number(store.get(PHONE_FOCAL_KEY) ?? NaN);
  if (Number.isNaN(said)) return undefined;
  return said === 0 ? { known: false } : { known: true, focal35: said === 1 ? null : said };
}

/** The pairing code's address: with the chain measured here with the calibration wizard (USE_CHAIN_KEY, as `use=`,
 * which the phone makes its active chain) until the phone reports it back (link.ts phoneChainArrived), else with the
 * paired phone's chain (its card's link, kept as PHONE_CHAIN_KEY, as `chain=`), so a phone that has lost its chains
 * (a private tab, a wiped Safari) gets it back by pairing again. Every code this page shows or copies is this one. */
export function pairUrl(): string {
  return pairingUrl(phonePageUrl(SITE_ROOT, location.search, relaySetting), page.secret,
    store.get(PHONE_CHAIN_KEY) || null, store.get(USE_CHAIN_KEY) || null);
}

/** The Into CAD panel above Copy points, until it is done with, and only while no CAD program is picked (it offers
 * the pick; a pick shows its hints there instead). */
export function intoCadOpen(): boolean {
  return !FUSION && !store.get(INTO_CAD_KEY) && readPick(store.get(CAD_KEY)).length === 0;
}

/** Done with the Into CAD panel: its Done key, a first Copy points or a first download, whether it is on show or
 * not (something picked), so that it doesn't come back once the curves are going into CAD. */
export function intoCadDone(): void {
  if (FUSION || store.get(INTO_CAD_KEY)) return;
  store.set(INTO_CAD_KEY, "1");
  refresh();
}

let presets: Promise<Record<string, ChainSpec>> | null = null;

/** The chain presets (chains.json), read for the chains drawn: the header's, and each curve's (lookOf). */
export function loadPresets(): Promise<Record<string, ChainSpec>> {
  presets ??= fetch(new URL("chains.json", SITE_ROOT)).then(async (r) => {
    if (!r.ok) throw new Error(`chains.json: HTTP ${r.status}`);
    return page.chains = (await r.json()) as Record<string, ChainSpec>;
  }).catch((e: Error) => {
    presets = null;                // the drawings go without their chains; the next call tries again
    throw e;
  });
  return presets;
}

function storageWorks(): boolean {
  try {
    const k = "splinelink-desktop:probe";
    localStorage.setItem(k, "1");
    localStorage.removeItem(k);
    return true;
  } catch {
    return false;
  }
}
