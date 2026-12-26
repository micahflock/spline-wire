// The pairing and the relay: joining the pairing's room, what the phone says (hello, its chain, its camera, whether it
// knows its focal length), the curves the inbox receives, changes and deletes (relay/inbox.ts), a chain card's link in
// the address, Unpair, and another tab of this page changing the same store.

import { deriveKeys } from "../relay/crypto";
import { deviceName } from "../relay/device";
import { INBOX_KEYS, Inbox } from "../relay/inbox";
import { greets, RelayLink, type LinkStatus } from "../relay/link";
import type { Curve, Message } from "../relay/messages";
import { forgetPairing, desktopSecret, hashWithout, storedSecret } from "../relay/pairing";
import { ChainLinkError, hasLink, linkValue, parseLink } from "../pipeline/chainlink";
import { cardErrorText } from "../phone/card-error";
import { loadSettings, saveSettings, settingsChainLabel, useChain, withPhoneChain } from "../phone/settings";
import { $ } from "../ui/dom";
import { confirmBox } from "./confirm";
import { AUTO_KEY, autoInsert } from "./fusion";
import { insertCurve } from "./fusion-ui";
import { flashTile } from "./list-view";
import {
  APP, BUILD, CAD_KEY, DEBUG, FUSION, INTO_CAD_KEY, PHONE_CHAIN_KEY, PHONE_DESIGN_KEY, PHONE_FOCAL_KEY, PHONE_KEY, PREFIX, USE_CHAIN_KEY, edits, ids, lastPhone,
  loadPresets, marks, page, refresh, relayUrl, selection, store, title, toast, unseen,
} from "./state";
import { reportsUseChain } from "./use-chain";
import { droppedText } from "./wording";

/** Join the pairing's room (again, after unpairing). */
export async function connect(): Promise<void> {
  page.link?.stop();
  page.link = null;
  page.phoneHere = null;
  // The list first: the page shows its curves and measures photos without a relay.
  loadInbox();
  let keys;
  try {
    keys = await deriveKeys(page.secret);
  } catch (e) {
    // No Web Crypto: an address that is not https or localhost (http://192.168.…), where browsers leave
    // crypto.subtle out. The rest of the page works; pairing can't.
    console.warn("pairing:", (e as Error).message);
    const note = $("relay-note");
    note.textContent = window.isSecureContext
      ? `Pairing doesn't work in this browser: ${(e as Error).message}.`
      : "Pairing only works on a secure address. To pair a phone, open this page at an address that starts with https:// (or at http://localhost). You can still measure a photo on this page.";
    note.hidden = false;
    return;
  }
  // Only the current link speaks: a frame the old one was still opening when it
  // stopped must not mark the new pairing as paired.
  const next: RelayLink | null = relayUrl
    ? new RelayLink({ relayUrl, keys, role: "desktop", events: {
        status: (s) => void (page.link === next && onStatus(s)),
        message: (m) => void (page.link === next && onMessage(m)),
      } })
    : null;
  page.link = next;
  next?.start();
}

/** The inbox reads its list from the store, so a new one keeps every curve. */
function loadInbox(): void {
  page.inbox = new Inbox(store, { send: (m) => page.link?.send(m) ?? Promise.resolve(false) }, {
    arrived, removed: removedOnPhone, edited: editedOnPhone,
    unstored: (c) => toast(`The browser's storage for this site is full, so ${title(c)} couldn't be saved. Delete curves you no longer need, and the phone will send the curve again.`, 10000),
  });
}

function onStatus(s: LinkStatus): void {
  const before = page.linkStatus;
  page.linkStatus = s;
  if (s.state !== "open" || !s.other) {
    page.phoneHere = null;
    page.phoneCamera = false;
  }
  if (s.state === "waiting") page.retryAt = Date.now() + (s.retryInMs ?? 0);
  // Say hello whenever a phone may have appeared: its outbox sends what it holds on hearing it.
  if (greets(s, before)) {
    void page.link?.send({ type: "hello", role: "desktop", device: FUSION ? "Fusion" : deviceName(navigator.userAgent), app: `${APP} (${BUILD})` });
  }
  refresh();
}

function onMessage(m: Message): void {
  if (m.type === "hello" && m.role === "phone") {
    page.phoneHere = { device: m.device, app: m.app };
    rememberPhone(m.device);
    refresh();
  }
  page.inbox.onMessage(m);
  if (m.type === "chain") void phoneChainArrived(m.link, m.base).then(refresh);
  if (m.type === "focal") phoneFocalArrived(m.known, m.focal35);
  if (m.type === "activity") {
    page.phoneCamera = m.camera === "open";
    refresh();
  }
  // A phone that says all it holds hears all this computer holds: stars set and curves deleted here while it was away.
  if (m.type === "state" && m.full) void page.link?.send(page.inbox.fullState());
}

function arrived(curve: Curve, updated: boolean, dropped: readonly string[]): void {
  page.phoneHere ??= { device: "" };
  rememberPhone(page.phoneHere.device);
  if (updated) {
    changedOnPhone(curve);
    return;
  }
  // A photo being measured here is the person's own pick: a curve arriving does not take its place.
  const shown = !page.showingDraft && selection.arrived(curve.id, Date.now());
  unseen.arrived(document.hidden);
  document.title = unseen.title;
  flashTile(curve.id);
  marks.keepOnly(ids());
  refresh();
  if (FUSION && page.bridge && autoInsert(store)) {
    void insertCurve(curve, "auto");
    return;
  }
  toast([`New curve: ${title(curve)}${shown && !dropped.length ? "" : "."}`, shown ? "" : "The curve is at the top of the list.", droppedText(dropped)]
    .filter(Boolean).join(" "), dropped.length ? 10000 : undefined);
}

/** A newer revision of a curve in the list: the person changed it on the phone (a pin, the side). */
function changedOnPhone(curve: Curve): void {
  edits.forget(curve.id);                 // a new revision: its side is the phone's again
  flashTile(curve.id);
  refresh();
  if (FUSION) {
    const mark = marks.get(curve.id);
    if (mark?.state === "inserted") {
      // The sketch keeps what was inserted; this revision is not in it.
      marks.forget(curve.id);
      refresh();
      toast(`${title(curve)} changed on the phone. ${mark.sketch} still has the earlier curve. Click Insert to add this one.`, 6000);
      return;
    }
    if (page.bridge && autoInsert(store) && mark?.state !== "inserting") {
      void insertCurve(curve, "auto");
      return;
    }
  }
  toast(`${title(curve)} changed on the phone.`);
}

/** The phone deleted these. */
function removedOnPhone(curves: Curve[]): void {
  marks.keepOnly(ids());
  selection.keepIn(ids());
  refresh();
  // Their names went with them (the inbox forgets a deleted curve's name): the photos' names.
  toast(curves.length === 1 ? `${curves[0]!.photo} was deleted on the phone.` : `${curves.length} curves were deleted on the phone.`);
}

function editedOnPhone(changed: string[]): void {
  for (const id of changed) edits.forget(id);  // its corners changed there
  refresh();
}

function rememberPhone(device: string): void {
  const had = lastPhone();
  store.set(PHONE_KEY, JSON.stringify({ device: device || had?.device || "", at: new Date().toISOString() }));
  if (!had) refresh();
}

// ---- calibrated chains (work queue item 14) ----------------------------------

/** A chain card's link in this page's address (#cal=…): Measure a photo uses its chain, as the
 * phone page does. */
async function readCard(hash: string): Promise<void> {
  history.replaceState(history.state, "", location.pathname + location.search + hashWithout(hash, "cal"));
  try {
    const all = await loadPresets();
    const next = useChain(loadSettings(store), { ...parseLink(hash, all), via: "card", at: Date.now() }, all);
    saveSettings(store, next);
    refresh();
    toast(`${settingsChainLabel(next, all).replace(" · ", " set up · ")}. Photos measured on this computer use this chain.`, 8000);
  } catch (e) {
    toast(e instanceof ChainLinkError ? cardErrorText(e, DEBUG) : `The chain card couldn't be loaded. ${(e as Error).message}`, 8000);
  }
}

/** The phone's chain for new photos (its card link, or null): Measure a photo uses it too. Taken
 * when it changes, so a chain chosen here stays until the phone's changes again. Once it is the chain measured here
 * with the wizard (USE_CHAIN_KEY), the pairing code no longer carries that one (`use=`) but the phone's (`chain=`):
 * checked even when the phone's chain is unchanged (it may have had that chain before the wizard's was stored). */
async function phoneChainArrived(link: string | null, base?: string): Promise<void> {
  if (link === null && store.get(PHONE_CHAIN_KEY) === null) store.set(PHONE_CHAIN_KEY, "");   // it has said: the design's numbers
  // The design whose numbers they are, when the phone says (an older phone page doesn't).
  const design = link === null ? base ?? null : null;
  const sameDesign = design === null || store.get(PHONE_DESIGN_KEY) === design;
  const unchanged = sameDesign && (store.get(PHONE_CHAIN_KEY) ?? "") === (link ?? "");
  if (unchanged && !store.get(USE_CHAIN_KEY)) return;
  try {
    const all = await loadPresets();
    if (reportsUseChain(store.get(USE_CHAIN_KEY), link, all)) store.remove(USE_CHAIN_KEY);   // redrawn by onMessage
    if (unchanged) return;
    const card = link === null ? null : parseLink(link, all);
    // Kept as this build writes it, not as it came: it goes into the pairing code (pairUrl), and nothing a phone
    // sends may add parameters there.
    const value = card ? linkValue(card, all) : "";
    if (sameDesign && (store.get(PHONE_CHAIN_KEY) ?? "") === value) return;
    const before = loadSettings(store), next = withPhoneChain(before, card, all, Date.now(), design);
    store.set(PHONE_CHAIN_KEY, value);
    if (design !== null && Object.hasOwn(all, design)) store.set(PHONE_DESIGN_KEY, design);
    saveSettings(store, next);
    refresh();                      // the header's chain, and the pairing code, which carries the phone's chain
    if (link !== null || next.chain !== before.chain) toast(`Photos measured on this computer use the phone's chain: ${settingsChainLabel(next, all).replace(" · from the phone", "")}.`, 6000);
  } catch (e) {
    // A chain this build cannot read (a newer phone's preset): Measure a photo keeps its own.
    console.warn("the phone's chain:", (e as Error).message);
  }
}

/** The phone's lens, or that it knows none: kept for the Phone column (state.ts phoneLens). */
function phoneFocalArrived(known: boolean, focal35?: number): void {
  const value = known ? String(focal35 ?? 1) : "0";
  if (store.get(PHONE_FOCAL_KEY) === value) return;
  store.set(PHONE_FOCAL_KEY, value);
  refresh();
}

export async function unpair(): Promise<void> {
  const sure = await confirmBox("Unpair every phone?",
    "This computer gets a new pairing code. Phones that used the old code can't send curves here until they scan the new one. Curves already on this computer are kept.",
    "Unpair");
  if (!sure) return;
  forgetPairing(store);
  store.remove(PHONE_KEY);
  store.remove(PHONE_CHAIN_KEY);              // the old phone's chain stays out of the new code
  store.remove(PHONE_DESIGN_KEY);
  store.remove(PHONE_FOCAL_KEY);
  // The wizard's chain (USE_CHAIN_KEY) stays: it is this computer's chain, not the pairing's, so the new code carries
  // it as the old one did, until a phone reports it.
  page.secret = desktopSecret(store);
  await connect();
  refresh();
  toast("Unpaired. To pair a phone again, scan the new code with the phone.");
}

/** The page-wide events of the link: a chain card's link, the network and the tab coming back, Retry now, and
 * another tab of this page. */
export function wireLink(): void {
  if (hasLink(location.hash)) void readCard(location.hash);
  addEventListener("hashchange", () => { if (hasLink(location.hash)) void readCard(location.hash); });
  // Back on the network or back to the tab: try the relay now, not at the end of a 30 s wait.
  window.addEventListener("online", () => page.link?.retryNow());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    page.link?.retryNow();
    unseen.seen();
    document.title = unseen.title;
  });
  $("retry").addEventListener("click", () => page.link?.retryNow());
  window.addEventListener("storage", otherTab);
}

/** Another tab of this page unpaired, received or deleted: follow it, so the two never disagree and neither
 * writes back a list the other has changed. */
function otherTab(ev: StorageEvent): void {
  if (!ev.key?.startsWith(PREFIX)) return;
  const key = ev.key.slice(PREFIX.length);
  if (key === "pairing") {
    // Only a new secret: between the other tab's forget and its new one there is none,
    // and making one here would start a second pairing.
    const now = storedSecret(store);
    if (!now || now === page.secret) return;
    page.secret = now;
    void connect().then(refresh);
    return;
  }
  // Another tab's settings that this one only draws (the wizard's chain, from /print/, among them): drawn again from the store.
  if ([PHONE_CHAIN_KEY, PHONE_DESIGN_KEY, PHONE_FOCAL_KEY, INTO_CAD_KEY, AUTO_KEY, CAD_KEY, USE_CHAIN_KEY].includes(key)) {
    refresh();
    return;
  }
  // Any of the inbox's keys (its stars, names, corners, swaps and deletions too, not only its list):
  // otherwise this tab's next save writes its old copy over the other tab's change.
  if (!INBOX_KEYS.includes(key) && key !== PHONE_KEY) return;
  loadInbox();
  selection.keepIn(ids());
  refresh();
}
