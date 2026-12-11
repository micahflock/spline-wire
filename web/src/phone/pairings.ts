// The computers this phone is paired with (for UI review/FLOW.md, "Pairing with both").
//
// A phone pairs by scanning a computer's code (relay/pairing.ts). Until 2026-12-11 it held one
// pairing, and a new code replaced it. Now it can hold two, at most one of each kind: the
// splinewire website and the Fusion add-in's palette. They are two browsers with two secrets, so
// two rooms on the relay; each pairing has its own link and outbox (main.ts), and a photo's curve
// goes to both with one id (send.ts). Two pairings are for debug mode until the owner promotes
// them: outside it, a new code replaces the pairing as before, its queued curves going on to the
// new computer.
//
// The kind is learned from the computer's hello (the palette says "Fusion"); a pairing of a kind
// the phone already has replaces that one. The first pairing is mirrored in the one-pairing keys
// ("pairing", "computer"), which older open tabs of the page still read.
//
// Pure, apart from the store: main.ts starts and stops the links.

import { isSecret } from "../relay/crypto";
import { readJson, type KeyValueStore } from "../relay/store";

export type ComputerKind = "site" | "fusion";

export interface PairingEntry {
  secret: string;
  /** The store key of its outbox (relay/outbox.ts). The first pairing's is the one-pairing "outbox". */
  outbox: string;
  /** The computer's name, from its hello ("" or absent until it has said). */
  name?: string;
  kind?: ComputerKind;
}

const KEY = "pairings";
const ONE_SECRET = "pairing";
const ONE_NAME = "computer";
export const FIRST_OUTBOX = "outbox";
export const MAX_PAIRINGS = 2;

/** The computer's kind, from the name its hello gives: the palette's is "Fusion". */
export const kindOf = (device: string): ComputerKind => (device === "Fusion" ? "fusion" : "site");

export function loadPairings(store: KeyValueStore): PairingEntry[] {
  const list = readJson<unknown>(store, KEY, null);
  if (Array.isArray(list)) return list.filter(isEntry).slice(0, MAX_PAIRINGS);
  // A phone from before two pairings: its one.
  const secret = store.get(ONE_SECRET);
  if (!isSecret(secret)) return [];
  const name = store.get(ONE_NAME) ?? "";
  return [{ secret, outbox: FIRST_OUTBOX, ...(name ? { name, kind: kindOf(name) } : {}) }];
}

export function savePairings(store: KeyValueStore, list: readonly PairingEntry[]): void {
  store.set(KEY, JSON.stringify(list));
  const first = list[0];
  if (first) store.set(ONE_SECRET, first.secret);
  else store.remove(ONE_SECRET);
  if (first?.name) store.set(ONE_NAME, first.name);
  else store.remove(ONE_NAME);
}

export interface Change {
  list: PairingEntry[];
  /** Pairings no longer held: stop their links; their outboxes go unless `list` still uses the key. */
  dropped: PairingEntry[];
}

/** A computer's code scanned. `keepOthers` (debug mode): it joins the pairings, the oldest going past
 * MAX_PAIRINGS; otherwise it replaces them, and takes over the first one's outbox, so curves queued
 * for the old computer go to the new one, as they always have. A code already held changes nothing. */
export function addPairing(list: readonly PairingEntry[], secret: string, keepOthers: boolean): Change {
  if (list.some((p) => p.secret === secret)) return { list: [...list], dropped: [] };
  if (!keepOthers) return { list: [{ secret, outbox: list[0]?.outbox ?? FIRST_OUTBOX }], dropped: [...list] };
  const next = [...list, { secret, outbox: freeOutbox(list) }];
  return { list: next.slice(-MAX_PAIRINGS), dropped: next.slice(0, -MAX_PAIRINGS) };
}

/** A computer's hello: its name and kind kept; another pairing of the same kind is replaced by this one. */
export function learnComputer(list: readonly PairingEntry[], secret: string, device: string): Change {
  const kind = kindOf(device);
  const me = list.find((p) => p.secret === secret);
  if (!me) return { list: [...list], dropped: [] };
  const named = { ...me, ...(device ? { name: device } : {}), kind };
  const dropped = list.filter((p) => p !== me && p.kind === kind);
  return { list: list.filter((p) => !dropped.includes(p)).map((p) => (p === me ? named : p)), dropped };
}

/** Forget this computer (its key on the phone). */
export function forget(list: readonly PairingEntry[], secret: string): Change {
  return { list: list.filter((p) => p.secret !== secret), dropped: list.filter((p) => p.secret === secret) };
}

/** An outbox key no pairing in `list` uses: the first pairing's, else "outbox-1", … */
function freeOutbox(list: readonly PairingEntry[]): string {
  for (let i = 0; ; i++) {
    const key = i ? `${FIRST_OUTBOX}-${i}` : FIRST_OUTBOX;
    if (!list.some((p) => p.outbox === key)) return key;
  }
}

function isEntry(v: unknown): v is PairingEntry {
  if (typeof v !== "object" || v === null) return false;
  const p = v as Record<string, unknown>;
  return isSecret(p.secret) && typeof p.outbox === "string" && p.outbox.startsWith(FIRST_OUTBOX)
    && (p.name === undefined || typeof p.name === "string") && (p.kind === undefined || p.kind === "site" || p.kind === "fusion");
}
