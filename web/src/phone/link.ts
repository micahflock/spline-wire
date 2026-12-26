// Pairing with the computers and keeping their curves in step (send.ts, D26): the links through the relay, the
// outboxes, each measurement's curve sent once measured, stars, names and deletions both ways, the chain new
// photos are measured with, and codes the camera or the address brings. What it changes it says with
// refresh("pairing") (and "photos" for the records).

import { codeMeaning, debugMeaning, unusedCodeText } from "../camera/qr";
import type { MeasurementDocument } from "../core/types";
import { hasLink } from "../pipeline/chainlink";
import { pageRelaySetting, relayAddress, relayOverride, warnOtherRelay } from "../relay/config";
import { deriveKeys } from "../relay/crypto";
import { deviceName } from "../relay/device";
import { pack } from "../relay/files";
import { greets, RelayLink } from "../relay/link";
import type { Message } from "../relay/messages";
import { Outbox, OUTBOX_CAP, revOf } from "../relay/outbox";
import { chainFromHash, hashWithoutPairing, secretFromHash, useFromHash } from "../relay/pairing";
import { DeletedIds } from "../relay/sync";
import type { Toast } from "../ui/toast";
import { linkText } from "./calibration";
import { curveFrom } from "./curve";
import { titleOf } from "./labels";
import { outputsOf, persist, removePhoto } from "./library";
import { addPairing, forget as forgetPairingEntry, learnComputer, loadPairings, PAIRINGS_KEY, savePairings, type Change } from "./pairings";
import type { PhotoRecord } from "./photos";
import {
  applyState, curveIdOf, curveKey, delivery, deliveryText, displayName, forgetRoom, isLost, nextRevision, phoneState, sendOffer, setSync,
  syncOf, syncsOf, type CurveSync,
} from "./send";
import { activeChain, chainLabel, presetKey } from "./settings";
import { readCard, restoreChain, scannedDebug, useComputerChain } from "./settings-view";
import { focalReporter, focalSaid } from "./setup";
import { debug, onRefresh, paired, presetsIn, refresh, selectedRecord, specOf, state, store, takeSharedSettings, toast, type Pairing } from "./state";

export const relayUrl = relayAddress(pageRelaySetting());
/** Curves deleted on this phone or on a computer (relay/sync.ts). */
export const deletedIds = new DeletedIds(store, "deleted");

/** A computer's name, as its page says in its hello ("" until it has). */
export const nameOfPairing = (p: Pairing): string => state.pairings.find((e) => e.secret === p.secret)?.name ?? "";
export const linked = (p: Pairing): boolean => p.status.state === "open" && !!p.status.other;

/** The pairings' stored text this page read or wrote last: other text there is another tab's (followPairings). */
let storedPairings = store.get(PAIRINGS_KEY);

/** Keep a change to the pairings: stop the links of those dropped, and drop their queued curves unless a
 * pairing still uses their outbox (a new code of a kind already paired takes over that one's). */
function applyPairings(change: Change): void {
  state.pairings = change.list;
  savePairings(store, state.pairings);
  storedPairings = store.get(PAIRINGS_KEY);
  for (const gone of change.dropped) {
    stopLink(gone.secret);
    if (!state.pairings.some((e) => e.outbox === gone.outbox)) store.remove(gone.outbox);
  }
}

function stopLink(secret: string): void {
  const p = state.computers.find((x) => x.secret === secret);
  p?.link.stop();
  state.computers = state.computers.filter((x) => x !== p);
}

/** Another tab of this page paired or forgot a computer (a phone's camera app opens each code it reads in a new tab):
 * this one follows, once it is looked at. */
function followPairings(): void {
  const now = store.get(PAIRINGS_KEY);
  if (now === null || now === storedPairings) return;
  storedPairings = now;
  state.pairings = loadPairings(store);
  for (const p of [...state.computers]) if (!state.pairings.some((e) => e.secret === p.secret)) stopLink(p.secret);
  refresh("pairing");
  if (relayUrl) for (const e of state.pairings) void connect(e.secret);
}

/** What other pages of the site stored while this one was open or put away: the settings (the calibration wizard's
 * chain, a card's opened in another tab) and the pairings. */
function followOthers(): void {
  const { cal, chain } = state.settings;
  if (takeSharedSettings()) {
    refresh("settings");
    if (state.settings.cal !== cal || state.settings.chain !== chain) sendChain();
  }
  if (document.visibilityState === "visible") followPairings();
}

/** Pair from `hash` (#pair=<secret>): the page's address, or a code the camera saw (which is not in the
 * address; what it did is said with `say`, into the camera's note); then start the link of each pairing that has none. A new code joins the pairings (one
 * website and one Fusion palette, pairings.ts). A code that came in the address is asked about first: a
 * link anyone sent would otherwise pair this phone with their computer, which would then receive every
 * curve measured here. The code's chain (`chain`, or `use`: the computer's calibration) is taken only with the
 * pairing; one in the address at page load is state.arrivedChain or arrivedUse, taken by main.ts. */
export async function startPairing(hash = location.hash, chain: string | null = null, use: string | null = null,
  say: Toast = toast): Promise<void> {
  const scanned = secretFromHash(hash);
  if (scanned) {
    const fromAddress = hash === location.hash;
    if (fromAddress) history.replaceState(null, "", location.pathname + location.search + hashWithoutPairing(hash));
    const known = state.pairings.some((e) => e.secret === scanned);
    if (!known && fromAddress && !confirm(pairQuestion())) {
      state.arrivedChain = null;
      state.arrivedUse = null;
      toast("Not paired.");
    } else {
      if (!known) {
        say("Paired. Curves measured on this phone are sent to the computer.", 10000, {
          label: "Undo",
          run: () => {
            applyPairings(forgetPairingEntry(state.pairings, scanned));
            refresh("pairing");
            say("This phone is no longer paired with that computer.");
          },
        });
      } else if (!fromAddress) say(`This phone is already paired with ${pairingName(scanned)}.`);
      applyPairings(addPairing(state.pairings, scanned));
      takeCodeChain(chain, use, say);
    }
  }
  refresh("pairing");
  if (!relayUrl) return;
  await Promise.all(state.pairings.filter((e) => !state.computers.some((p) => p.secret === e.secret)).map((e) => connect(e.secret)));
}

/** Start one pairing's link. Two quick scans may start the same one: the second finds it computers and stops. */
async function connect(secret: string): Promise<void> {
  const keys = await deriveKeys(secret);
  const entry = state.pairings.find((e) => e.secret === secret);
  if (!entry || state.computers.some((p) => p.secret === secret) || !relayUrl) return;
  const p = { secret, room: keys.room, status: { state: "off", peers: 0 }, lastSent: null, deliveredSeen: 0 } as Pairing;
  const hello = () => void p.link.send({ type: "hello", role: "phone", device: deviceName(navigator.userAgent), app: import.meta.env.APP_VERSION });
  p.link = new RelayLink({
    relayUrl, keys, role: "phone",
    events: {
      status: (s) => {
        const before = p.status;
        p.status = s;
        debug.link.push({ ...s, t: Math.round(performance.now()) });
        p.outbox.onStatus(s, before);
        if (greets(s, before)) {
          hello();
          sendFullState(p);
          sendChain(p);
          sendActivity(p);
          sendFocal(p);
        }
        refresh("pairing");
      },
      message: (m) => {
        // What the computer holds goes into the records before the outbox lets the curve go: a curve in neither is lost.
        if (m.type === "ack") onAck(m.ids, p);
        if (m.type === "state") onState(m, p);
        p.outbox.onMessage(m);
        if (m.type === "state" && m.full) void resendLost(p);
        if (m.type === "hello" && m.role === "desktop") {
          sendFullState(p);
          sendChain(p);
          sendActivity(p);
          sendFocal(p);
          const change = learnComputer(state.pairings, p.secret, m.device);
          if (JSON.stringify(change.list) !== JSON.stringify(state.pairings)) {
            applyPairings(change);
            refresh("pairing");
          }
          if (m.device) nameWaits.get(p.secret)?.(m.device);
        }
      },
    },
  });
  p.outbox = new Outbox(store, p.link, () => outboxChanged(p), entry.outbox);
  const at = (x: Pairing) => state.pairings.findIndex((e) => e.secret === x.secret);
  state.computers = [...state.computers, p].sort((a, b) => at(a) - at(b));
  p.link.start();
  refresh("pairing");
}

/** The chain new photos are measured with, for the computer's Measure a photo (item 14): a calibrated
 * chain as its card link, or null for a preset's numbers, and its preset. To one computer, or to all. */
export function sendChain(only?: Pairing): void {
  if (!presetsIn()) return;
  const c = activeChain(state.settings, state.chains);
  const link = c ? linkText(c, state.chains) : null, base = c?.base ?? presetKey(state.chains, state.settings.chain);
  for (const p of only ? [only] : state.computers) void p.link.send({ type: "chain", link, base });
}

/** Whether the camera view is open, for the computer's coach. To one computer, or to all. */
export function sendActivity(only?: Pairing): void {
  for (const p of only ? [only] : state.computers) void p.link.send({ type: "activity", camera: state.cameraOpen ? "open" : "closed" });
}

/** Whether the phone knows its focal length, and which, for the computer's Phone column (D38). To one computer on meeting it;
 * to all only when it changes (a lens learned, a focal length typed or cleared): `focalNews`. */
function sendFocal(only?: Pairing): void {
  const focal35 = focalSaid(state.settings);
  for (const p of only ? [only] : state.computers) void p.link.send(focal35 === null ? { type: "focal", known: false } : { type: "focal", known: true, focal35 });
}
let focalNews: (focal35: number | null) => boolean;

/** Everything this phone holds of its curves on that pairing: the computer answers with all it holds. */
export function sendFullState(p: Pairing): void {
  if (!state.recordsLoaded) return;
  void p.link.send(phoneState(state.records.values(), deletedIds.recent(), p.room, true));
}

/** A change to some curves (a star, a deletion), at once, to every computer; the next meeting repeats it if it is lost. */
export function sendChange(ids: string[], deleted: string[] = []): void {
  for (const p of state.computers) void p.link.send(phoneState(state.records.values(), deleted, p.room, false, ids));
}

/** What a computer holds: revisions it has, stars set there, curves deleted there. A deletion there
 * deletes the photo here, and so on the other computer too (the same curve id). */
function onState(m: Extract<Message, { type: "state" }>, p: Pairing): void {
  const { records, computers } = state;
  const { changed, deleted, behind } = applyState(records.values(), m, p.room);
  for (const r of changed) persist(r);
  // The other computer hears of a star or name set on this one.
  const elsewhere = changed.map(curveIdOf).filter((id): id is string => id !== null);
  if (behind.length) void p.link.send(phoneState(records.values(), [], p.room, false, behind));
  for (const other of computers) if (other !== p && elsewhere.length) void other.link.send(phoneState(records.values(), [], other.room, false, elsewhere));
  for (const r of deleted) {
    const id = curveIdOf(r)!;
    deletedIds.add([id]);
    for (const x of computers) x.outbox.forget(id);
    for (const other of computers) if (other !== p) void other.link.send(phoneState(records.values(), [id], other.room, false, []));
    void removePhoto(r.id);
    toast(`${displayName(r)} was deleted on ${computers.length > 1 && nameOfPairing(p) ? nameOfPairing(p) : "the computer"}.`);
  }
  if (changed.length || deleted.length) refresh("photos");
}

/** Curves the computer has stored: it holds the revision this phone sent last. (A build older than `state` says only this.) */
function onAck(ids: readonly string[], p: Pairing): void {
  for (const id of ids) {
    const item = p.outbox.items.find((i) => i.curve.id === id), r = item && recordOfCurve(id), s = r && syncOf(r, p.room);
    if (!s || s.remoteRev >= revOf(item.curve)) continue;
    s.remoteRev = revOf(item.curve);
    persist(r);
  }
}

/** A photo's sync under way, and the measurement it sends: a second call for the same measurement
 * (Send tapped as the measurement's own sync starts) joins it rather than take a second revision. */
const syncing = new Map<string, { doc: MeasurementDocument | null; done: Promise<SyncResult> }>();

/** What a sync did: queued the curve for at least one computer, had nothing to send (none paired, sent
 * already, or measured again meanwhile, which sends its own), or failed (and said why). */
type SyncResult = "sent" | "nothing" | "failed";

/** After a measurement: the photo's curve to each computer it goes to (send.ts), with one id on all.
 * One at a time for a photo: a later measurement's sync waits for the one under way. `quiet`: a failure isn't said
 * (nobody asked for this one, and the photo's Send key says that the curve hasn't arrived). */
export function syncCurve(r: PhotoRecord, quiet = false): Promise<SyncResult> {
  const now = syncing.get(r.id);
  if (now && now.doc === (r.doc ?? null)) return now.done;
  const done = (now ? now.done.catch((): SyncResult => "failed") : Promise.resolve<SyncResult>("nothing")).then(() => syncCurveNow(r, quiet));
  const entry = { doc: r.doc ?? null, done };
  syncing.set(r.id, entry);
  void done.finally(() => {
    if (syncing.get(r.id) === entry) syncing.delete(r.id);
  });
  return done;
}

async function syncCurveNow(r: PhotoRecord, quiet: boolean): Promise<SyncResult> {
  const doc = r.doc;
  if (!state.computers.length || !doc?.ok) return "nothing";
  const todo = state.computers.map((p) => ({ p, next: nextRevision(r, p.room, p.outbox.items) })).filter((t): t is { p: Pairing; next: CurveSync } => t.next !== null);
  if (!todo.length) return "nothing";
  const id = curveIdOf(r) ?? todo[0]!.next.id;
  try {
    const out = await outputsOf(r.id);
    // Measured again meanwhile (another tap): that measurement sends its own.
    if (r.doc !== doc || !state.records.has(r.id)) return "nothing";
    const spec = specOf(r);
    const curve = curveFrom(doc, { chainName: chainLabel(r.chain), pitch_mm: spec.pitch_mm, half_width_mm: spec.half_width_mm, n_pins: r.pins },
      await pack(out.files));
    if (!curve || r.doc !== doc) return "nothing";
    const going = todo.filter((t) => state.computers.includes(t.p));
    if (!going.length) return "nothing";               // unpaired meanwhile
    for (const { p, next } of going) setSync(r, p.room, { ...next, id, remoteRev: syncOf(r, p.room)?.remoteRev ?? 0 });
    r.autoSend = true;
    persist(r);
    for (const { p, next } of going) await p.outbox.put({ ...curve, id, rev: next.rev });
    return "sent";
  } catch (e) {
    if (!quiet) toast(`The curve couldn't be sent. ${(e as Error).message}`);
    return "failed";
  } finally {
    refresh("pairing");
  }
}

/** Curves this computer never confirmed that its outbox no longer holds (send.ts isLost), sent again: when the two meet,
 * and once the photos are read. One at a time, no more than the outbox has room for (its cap would drop others): the
 * rest at the next meeting, or with the photo's Send key. */
async function resendLost(p: Pairing): Promise<void> {
  if (!state.recordsLoaded || !linked(p)) return;
  const lost = [...state.records.values()].filter((r) => {
    const s = syncOf(r, p.room);
    return !!s && isLost(s, p.outbox.items) && r.doc !== null && curveKey(r.doc) === s.key;
  });
  for (const r of lost.slice(0, OUTBOX_CAP - p.outbox.items.length)) {
    if (!state.computers.includes(p) || !linked(p)) return;
    await syncCurve(r, true);
  }
}

function outboxChanged(p: Pairing): void {
  if (p.outbox.delivered.length > p.deliveredSeen) p.lastSent = Date.now();
  p.deliveredSeen = p.outbox.delivered.length;
  refresh("pairing");
}

/** A curve a paired computer hasn't got: one from before that pairing, waiting for Send to computer. */
export function unsent(r: PhotoRecord): boolean {
  return state.computers.some((p) => sendOffer(p.room, r, p.outbox.items).kind === "send");
}

/** Send to computer (a key on the photo, next to Swap side; an icon on the card, with its words in the expanded
 * view), shown while the curve is unsent to a paired computer; and the sheet's line on where the curve is. */
export function sendState(r: PhotoRecord): { shown: boolean; note: string } {
  const offers = state.computers.map((p) => ({ p, offer: sendOffer(p.room, r, p.outbox.items) }));
  const toSend = offers.filter((o) => o.offer.kind === "send");
  const now = r.doc && curveKey(r.doc);
  const said = (p: Pairing, s: CurveSync): string =>
    now && now !== s.key && (r.status === "done" || r.status === "error")
      ? "The computer has the last curve measured from this photo."
      : deliveryText(delivery(s, p.outbox.items, p.status), s.rev);
  const synced = (o: (typeof offers)[number]) => (o.offer as { sync: CurveSync }).sync;
  const again = toSend.some((o) => o.offer.kind === "send" && o.offer.again);
  const note = again
    ? `The curve hasn't reached ${toSend.map((o) => nameOfPairing(o.p) || "the computer").join(" or ")}. Send the curve again.`
    : toSend.length
    ? toSend.length === offers.length
      ? "This photo was taken before the phone was paired. Send the curve, and later changes are sent to the computer too."
      : `This photo was taken before the phone was paired with ${toSend.map((o) => nameOfPairing(o.p) || "the other computer").join(" or ")}. Send the curve, and later changes are sent there too.`
    : offers.length === 1 && offers[0]!.offer.kind === "synced" ? said(offers[0]!.p, synced(offers[0]!))
    : offers.length > 1 ? offers.filter((o) => o.offer.kind === "synced").map((o) => `${nameOfPairing(o.p) || "Computer"}: ${said(o.p, synced(o))}`).join(" ")
    : !paired() && r.status === "done" ? "No computer paired"
    : "";
  return { shown: toSend.length > 0, note };
}

/** Send to computer pressed. */
export async function sendNow(): Promise<void> {
  const r = selectedRecord();
  if (!r?.doc?.ok || !state.computers.length || state.sending) return;
  state.sending = r.id;
  r.autoSend = true;
  refresh("photo");
  try {
    // Said only when it went: a failure has said why (syncCurve), and nothing to send says nothing.
    if ((await syncCurve(r)) === "sent") toast("Sent to the computer. Changes you make to the curve on this phone are sent too.");
  } finally {
    state.sending = null;
    refresh("photo");                                     // the keys as they now are
  }
}

/** Don't send: a curve the computer has never had, held back. */
export function dontSend(p: Pairing, curveId: string): void {
  p.outbox.forget(curveId);
  const r = recordOfCurve(curveId);
  if (r) {
    setSync(r, p.room, null);
    if (!syncsOf(r).length) r.autoSend = false;
    persist(r);
  }
  refresh("pairing");
}

export function recordOfCurve(id: string): PhotoRecord | undefined {
  for (const r of state.records.values()) if (syncsOf(r).some((s) => s.id === id) || r.sent?.some((s) => s.id === id)) return r;
  return undefined;
}

/** What the outbox calls a curve: as the page does (its name, else "Curve 18:42"), or the photo's file name once it is gone from the phone. */
export function nameOfSent(id: string, photo = "a curve"): string {
  const r = recordOfCurve(id);
  return r ? titleOf(r) : photo;
}

/** Forget one computer: its link stops and its queued curves are dropped. */
export function forgetComputer(secret: string): void {
  if (!confirm("Forget this computer? Curves that haven't been delivered yet won't be sent. To pair again, scan the code on the computer.")) return;
  const room = state.computers.find((p) => p.secret === secret)?.room;
  applyPairings(forgetPairingEntry(state.pairings, secret));
  if (room) for (const r of state.records.values()) if (forgetRoom(r, room)) persist(r);
  refresh("pairing", "photos");
}

/** Pair with the computer whose code this is: beside the current pairing, or in place of one of the same kind (pairings.ts). */
function pairAgain(hash: string, chain: string | null = null, use: string | null = null, say: Toast = toast): void {
  const scanned = secretFromHash(hash);
  if (scanned && state.computers.some((p) => p.secret === scanned)) {
    say(`This phone is already paired with ${pairingName(scanned)}.`);
    if (hash === location.hash) history.replaceState(history.state, "", location.pathname + location.search + hashWithoutPairing(hash));
    takeCodeChain(chain, use, say);
    return;
  }
  void startPairing(hash, chain, use, say).catch((e: Error) => say(`The phone couldn't be paired. ${e.message}`));
}

/** A paired computer as the phone calls it: its name, once its page has said it in a hello. */
function pairingName(secret: string): string {
  return state.pairings.find((e) => e.secret === secret)?.name || "this computer";
}

/** Pairings the camera's note waits to name (a code just read pairs with a computer not met yet): called with the
 * computer's name from its hello. */
const nameWaits = new Map<string, (name: string) => void>();
/** How long the camera's note waits for a new computer's name, ms. */
const NAME_WAIT_MS = 10_000;

/** Say which computer this is, once its page says its name in its hello (within NAME_WAIT_MS). */
function sayNameWhenKnown(secret: string, say: Toast): void {
  const timer = setTimeout(() => nameWaits.delete(secret), NAME_WAIT_MS);
  nameWaits.set(secret, (name) => {
    clearTimeout(timer);
    nameWaits.delete(secret);
    say(`The computer is ${name}.`);
  });
}

/** The chain a pairing code carried, taken with its pairing: `chain` brought back only to a phone that has none of its
 * own; `use`, measured with the computer's calibration wizard, made the active chain whatever the phone holds (D37).
 * Before the new pairing's link starts (connect waits for its keys), so it meets the computer with this chain. */
function takeCodeChain(chain: string | null, use: string | null, say: Toast = toast): void {
  if (chain) void restoreChain(chain, say);
  if (use) void useComputerChain(use, say);
}

/** What a pairing code in the address asks the person (startPairing). */
function pairQuestion(): string {
  const names = state.pairings.map((e) => e.name || "a computer");
  return paired()
    ? `Pair this phone with another computer too?\n\nThis phone is paired with ${names.join(" and ")}. Curves you measure on `
      + "this phone will also be sent to the computer whose code you opened. A phone pairs with one website and one Fusion palette, so a second "
      + "one replaces the first. Pair only with a code from your own computer's screen."
    : "Pair this phone with the computer whose code you scanned?\n\nCurves you measure on this phone will be sent to that computer. "
      + "Pair only with a code from your own computer's screen.";
}

/** A QR code the camera read: the desktop page's pairing code pairs here, without leaving the camera
 * (the address is not changed: that would close it). A debug link (this page's address with ?debug)
 * turns debug mode on in place; one with a pairing code or a card in it does both, as opening it would.
 * Whatever it did, or why it did nothing, is said with `say`, into the camera's note (code-note.ts). */
export function cameraCode(text: string, say: Toast = toast): void {
  const m = codeMeaning(text, location.href);
  const debugAsked = debugMeaning(text, location.href);
  if (debugAsked !== null) scannedDebug(debugAsked, say);
  if (m.kind === "pair") {
    const known = state.pairings.some((e) => e.secret === m.secret);
    pairAgain(`#pair=${m.secret}`, m.chain, m.use, say);
    if (!known) sayNameWhenKnown(m.secret, say);
  } else if (m.kind === "card") void readCard(m.hash, say);
  else if (m.kind === "elsewhere") say(`That pairing code is for another copy of the website (${m.where}). Open ${location.host} on the computer.`, 6000);
  else if (debugAsked === null) say(unusedCodeText(text, location.href));
}

export function mountLink(): void {
  focalNews = focalReporter(focalSaid(state.settings));
  onRefresh(["settings"], () => {
    if (focalNews(focalSaid(state.settings))) sendFocal();
  });
  if (relayOverride(pageRelaySetting())?.warn) warnOtherRelay(relayUrl!);
  // A code scanned while this page is already open in the browser: the address
  // differs from the open one only in its #fragment, so the browser does not load
  // the page again, it only changes location.hash. Pair here instead.
  addEventListener("hashchange", () => {
    const hash = location.hash;
    if (secretFromHash(hash)) pairAgain(hash, chainFromHash(hash), useFromHash(hash));       // its chain comes with the pairing
    if (hasLink(hash)) void readCard(hash);
  });
  const back = () => {
    followOthers();
    for (const p of state.computers) p.link.retryNow();
  };
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") back();
  });
  window.addEventListener("pageshow", (e) => { if (e.persisted) back(); });     // brought back whole, by Back
  addEventListener("storage", followOthers);
  addEventListener("online", () => { for (const p of state.computers) p.link.retryNow(); });
}
