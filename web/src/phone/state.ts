// The phone page's state, shared by its modules, and refresh(): the one way a change reaches the views.
//
// The page is plain TypeScript (D10). Its state is `state` below, changed in place by the module that owns each
// part (library.ts the photos, photo-edit.ts the selected photo's edits, link.ts the pairings, settings-view.ts the
// settings). Its views are functions that draw a part of the page from it (with lit-html where they build DOM,
// src/ui/html.ts), each registered with onRefresh() for the topics it reads. A module that changes state calls
// refresh() with the topics it changed, and every view that reads one of them is drawn again, synchronously,
// before refresh returns: no view is drawn by hand from elsewhere, and none is missed.

import { CoreClient } from "../core/client";
import { makeCoreWorker } from "../core/make-worker";
import type { ChainSpec, Edits } from "../core/types";
import { EditHistory } from "../editor/edits";
import type { Pt } from "../editor/viewport";
import type { LinkStatus, RelayLink } from "../relay/link";
import type { Outbox } from "../relay/outbox";
import { chainFromHash, secretFromHash, useFromHash } from "../relay/pairing";
import { LocalStore } from "../relay/store";
import { PHONE_PREFIX } from "../relay/stores";
import { $ } from "../ui/dom";
import { toaster } from "../ui/toast";
import { calLabel } from "./calibration";
import type { CameraView } from "./camera-view";
import { savedFocal } from "./lenses";
import { loadPairings, type PairingEntry } from "./pairings";
import type { PhotoRecord, PhotoStore } from "./photos";
import { chainLabel, chainSpec, debugFromQuery, loadSettings, saveSettings, SharedSettings, type Settings } from "./settings";
import type { VisitOnly } from "./wording";

// ---- refresh ----

/** What changed: "photos" the list (a photo added, gone, measured, starred, renamed; the selection), which implies
 * "photo", the selected photo alone (its edits, a key's state); "pairing" the computers and their outboxes;
 * "settings" the settings and the chains' presets. */
export type Topic = "photos" | "photo" | "pairing" | "settings";

/** Views and the topics each reads; refresh draws those that read any topic given. A refresh asked for from inside
 * a view's update (a view that changes state as it is drawn) is drawn in a second round of the same call. */
export function refresher<T extends string>(implied: Partial<Record<T, readonly T[]>> = {}) {
  const views: { topics: readonly T[]; update: () => void }[] = [];
  let queued: Set<T> | null = null;
  const add = (set: Set<T>, t: T) => {
    set.add(t);
    for (const i of implied[t] ?? []) set.add(i);
  };
  return {
    /** Draw `update` again whenever one of `topics` changes. */
    on(topics: readonly T[], update: () => void): void {
      views.push({ topics, update });
    },
    refresh(...topics: T[]): void {
      if (queued) {
        for (const t of topics) add(queued, t);
        return;
      }
      queued = new Set();
      for (const t of topics) add(queued, t);
      try {
        for (let round = 0; queued.size; round++) {
          if (round === 4) throw new Error(`refresh: views keep changing ${[...queued].join(", ")}`);
          const now = queued;
          queued = new Set();
          for (const v of views) if (v.topics.some((t) => now.has(t))) v.update();
        }
      } finally {
        queued = null;
      }
    },
  };
}

const views = refresher<Topic>({ photos: ["photo"] });
export const onRefresh = views.on;
export const refresh = views.refresh;

// ---- the state ----

/** One computer this phone is paired with: its link, outbox and status (pairings.ts keeps the list). */
export interface Pairing {
  secret: string;
  room: string;
  link: RelayLink;
  outbox: Outbox;
  status: LinkStatus;
  /** When this visit last saw a curve delivered there: the pill's "sent 18:42". */
  lastSent: number | null;
  deliveredSeen: number;
}

export const store = new LocalStore(PHONE_PREFIX);

function startSettings(): Settings {
  const s = loadSettings(store);
  // `?debug` turns debug mode on (and `?debug=0` off) and the phone remembers it (settings.ts).
  const asked = debugFromQuery(location.search);
  if (asked === null || asked === s.debug) return s;
  const next = { ...s, debug: asked };
  saveSettings(store, next);
  return next;
}

export const state = {
  settings: startSettings(),
  /** The chains' presets (chains.json); empty until loaded. */
  chains: {} as Record<string, ChainSpec>,
  /** Resolves once the presets are in (loadChains); a photo taken before then waits for it. */
  chainsLoaded: null as Promise<void> | null,
  /** Load the presets, again if that failed (main.ts sets it): Try again and startEngine. */
  loadChains: (): void => {},

  // The photos (library.ts).
  records: new Map<string, PhotoRecord>(),
  /** Photo ids, newest first. */
  order: [] as string[],
  /** null: IndexedDB unavailable; photos then last for the visit. */
  photos: null as PhotoStore | null,
  /** Why photos last for this visit only (photos is then null), or null when they are kept on the phone. */
  visitOnly: null as VisitOnly | null,
  /** The photos are read from storage: until then a full state would say nothing, and the setup card waits. */
  recordsLoaded: false,
  /** Photos' files kept in memory: those that could not be stored, under "<id>:<kind>". */
  memBlobs: new Map<string, Blob>(),

  // The selected photo (photo-edit.ts).
  selected: null as string | null,
  /** Where a tap just edited, drawn until the measurement comes back. */
  pending: null as Pt | null,
  histories: new Map<string, EditHistory>(),
  /** Photos whose measurement under way carries an edit just committed to the history. */
  editing: new Set<string>(),
  /** Undos being measured: the edits each took off its photo's history, put back if the core refuses them. */
  undoing: new Map<string, Edits>(),
  /** Other chosen in a Colours menu: its two raw settings stay shown even while they match a name. */
  otherOpen: { settings: false, photo: null as string | null },
  /** The photo Find colours is trying, and how far it has got. */
  finding: null as { id: string; text: string } | null,
  /** The photo whose name is being edited, and where: beside the card's star or the expanded view's. */
  renaming: null as { id: string; where: "card" | "view"; text: string } | null,
  /** The photo whose curve Send to computer is sending. */
  sending: null as string | null,
  /** The expanded view is open (expanded.ts). */
  expanded: false,

  // The computers (link.ts).
  /** The computers this phone is paired with (stored), and those whose links have started, in the same order. */
  pairings: loadPairings(store) as PairingEntry[],
  computers: [] as Pairing[],
  /** The chain the computer's pairing code carried, read before pairing strips it from the address (restoreChain);
   * dropped if the person turns the pairing down (startPairing). */
  arrivedChain: secretFromHash(location.hash) ? chainFromHash(location.hash) : null,
  /** The chain the computer's calibration wizard put in its pairing code (`use=`, D37), read and dropped as
   * arrivedChain is; made the active chain (useComputerChain). */
  arrivedUse: secretFromHash(location.hash) ? useFromHash(location.hash) : null,
  /** Whether the camera view is open: the computer's coach says so before the first curve (FLOW.md). */
  cameraOpen: false,
};

const shared = new SharedSettings(store);

/** Keep new settings, without drawing them (settings-view.ts setSettings draws them too). */
export function keepSettings(next: Settings): void {
  state.settings = shared.save(state.settings, next);
}

/** The settings changed last are stored, not only held for this visit. */
export const settingsKept = (): boolean => shared.kept;

/** The settings another tab or the calibration wizard has stored since, taken over; whether there were any. */
export function takeSharedSettings(): boolean {
  const theirs = shared.news();
  if (theirs) state.settings = theirs;
  return theirs !== null;
}

export const core = new CoreClient(() => makeCoreWorker());

/** For the end-to-end tests, and for looking at a phone's timings and memory from its console:
 * phone.core.call("stats", {}). */
export const debug = {
  core,
  timings: [] as { id: string; status: string; ms: number }[],
  engine: null as null | { readyAt: number },
  link: [] as (LinkStatus & { t: number })[],
  camera: null as null | CameraView["stats"],
  cameraView: null as null | CameraView,
};
Object.assign(window, { phone: debug });

export const toast = toaster($("toast"), { ms: 3500 });

// ---- reading it ----

export const NO_EDITS: Edits = { add: [], remove: [] };
export const hasEdits = (e: Edits) => e.add.length > 0 || e.remove.length > 0;

export const selectedRecord = (): PhotoRecord | undefined => (state.selected ? state.records.get(state.selected) : undefined);
/** The photos, newest first. */
export const allRecords = (): PhotoRecord[] => state.order.map((id) => state.records.get(id)!);
/** Paired with a computer (stored: its link may still be starting). */
export const paired = () => state.pairings.length > 0;
export const presetsIn = () => Object.keys(state.chains).length > 0;

/** The focal length settings a photo is measured with: a photo measured with others is measured again when opened. */
export function focalKey(): string {
  return JSON.stringify([savedFocal(state.settings)?.focal35 ?? null, state.settings.focalOverride35]);
}

/** The chain a photo is measured with: its preset, pins, colours and channel, and its calibration's numbers. */
export function specOf(r: PhotoRecord): ChainSpec {
  return chainSpec(state.chains, r.chain, r.pins, r.shade, r.channel, r.cal ?? null);
}

/** What the page calls a photo's chain. */
export function photoChainLabel(r: PhotoRecord): string {
  return r.cal ? calLabel({ base: r.chain, ...r.cal }, state.chains) : chainLabel(r.chain);
}

/** The chain a photo was measured with, in its colours, as the drawings show it; null until the presets are loaded. */
export function lookOf(r: PhotoRecord): ChainSpec | null {
  return presetsIn() ? chainSpec(state.chains, r.chain, r.pins, r.shade ?? "light", "luma", r.cal ?? null) : null;
}

/** A photo's pin edits, for Undo. */
export function historyOf(id: string): EditHistory {
  let h = state.histories.get(id);
  if (!h) state.histories.set(id, (h = new EditHistory()));
  return h;
}

/** The photos are shown grey unless the live camera is in colour (the chain-only view counts as grey). */
export const photosGrey = (): boolean => state.settings.liveView !== "color";

/** Thrown inside a task on a photo that was deleted meanwhile: the task ends without a word. */
export class PhotoGone extends Error {}
