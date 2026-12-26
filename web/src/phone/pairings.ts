// The computers this phone is paired with (for UI review/FLOW.md, "Pairing with both").
//
// A phone pairs by scanning a computer's code (relay/pairing.ts). It can hold two pairings, at most
// one of each kind: the splinelink website and the Fusion add-in's palette. They are two browsers
// with two secrets, so two rooms on the relay; each pairing has its own link and outbox (link.ts),
// and a photo's curve goes to both with one id (send.ts).
//
// The kind is learned from the computer's hello (the palette says "Fusion"); a pairing of a kind
// the phone already has replaces that one.
//
// Pure, apart from the store: link.ts starts and stops the links.

import { isSecret } from "../relay/crypto";
import { readJson, type KeyValueStore } from "../relay/store";

export type ComputerKind = "site" | "fusion";

export interface PairingEntry {
  secret: string;
  /** The store key of its outbox (relay/outbox.ts). */
  outbox: string;
  /** The computer's name, from its hello ("" or absent until it has said). */
  name?: string;
  kind?: ComputerKind;
}

/** The pairings' key in the store (link.ts follows what another tab writes under it). */
export const PAIRINGS_KEY = "pairings";
const FIRST_OUTBOX = "outbox";
export const MAX_PAIRINGS = 2;

/** The computer's kind, from the name its hello gives: the palette's is "Fusion". */
export const kindOf = (device: string): ComputerKind => (device === "Fusion" ? "fusion" : "site");

export function loadPairings(store: KeyValueStore): PairingEntry[] {
  return readJson<unknown[]>(store, PAIRINGS_KEY, []).filter(isEntry).slice(0, MAX_PAIRINGS);
}

export function savePairings(store: KeyValueStore, list: readonly PairingEntry[]): void {
  store.set(PAIRINGS_KEY, JSON.stringify(list));
}

export interface Change {
  list: PairingEntry[];
  /** Pairings no longer held: stop their links; their outboxes go unless `list` still uses the key. */
  dropped: PairingEntry[];
}

/** A computer's code scanned: it joins the pairings, the oldest going past MAX_PAIRINGS (its hello then
 * drops another of its kind, learnComputer). A code already held changes nothing. */
export function addPairing(list: readonly PairingEntry[], secret: string): Change {
  if (list.some((p) => p.secret === secret)) return { list: [...list], dropped: [] };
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
