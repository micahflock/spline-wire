// The computer pill and its box: a lamp, the computer's name and how it is (linked; off, with curves queued; not
// paired), and each pairing's sentence and outbox (curves still on their way, then those delivered during this
// visit, each with Don't send while the computer has never had it). With two computers (the website and Fusion's
// palette, pairings.ts), both: the lamp green only when both are linked, and the second's sentence, outbox and
// Forget under the first's.

import { $ } from "../ui/dom";
import { html, nothing, render } from "../ui/html";
import { dontSend, forgetComputer, linked, nameOfSent, recordOfCurve, relayUrl } from "./link";
import type { PairingEntry } from "./pairings";
import { delivery, deliveryText, syncOf } from "./send";
import { onRefresh, state, type Pairing } from "./state";

/** How one pairing is: the lamp's class, the pill's few words and the sentence in its details. */
export function pairingState(p: Pairing | undefined, relay = !!relayUrl): [string, string, string] {
  if (!relay) return ["bad", "No relay", "Paired, but this build of the site has no relay address, so curves can't be sent. Copy points, Share and the downloads still work."];
  if (!p) return ["", "Connecting…", "Paired. Connecting to the relay…"];
  const s = p.status;
  const queued = p.outbox.items.length;
  const waiting = queued ? ` · ${queued === 1 ? "1 curve" : `${queued} curves`} queued` : "";
  const at = p.lastSent ? ` · sent ${new Date(p.lastSent).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" })}` : "";
  return linked(p) ? ["ok", `Linked${waiting || at}`, "Paired. The computer's page is open: each photo's curve goes there once measured, and your changes follow."]
    : s.state === "open" ? ["chk", `Off${waiting}`, "Paired. The computer's page is not open: curves wait here until it is."]
    : s.state === "waiting" ? ["bad", `Can't reach the relay${waiting}`, `Paired, but the relay can't be reached${s.problem ? ` (${s.problem})` : ""}. Curves wait here and go when it is back.`]
    : ["", "Connecting…", "Paired. Connecting to the relay…"];
}

const OUTBOX_WORD: Record<ReturnType<typeof delivery>, string> = {
  "queued-no-computer": "Queued", "queued-offline": "Queued", sent: "Sent", delivered: "Delivered",
};

/** One pairing's outbox, a line a curve: its name, a word for where it is (the sentence is in the text above and
 * in the sheet), Don't send. */
export function outboxRows(p: Pairing | undefined) {
  if (!p) return nothing;
  const items = p.outbox.items;
  const rows = [
    ...items.map((i) => ({ id: i.curve.id, name: nameOfSent(i.curve.id, i.curve.photo), rev: i.curve.rev ?? 1,
      d: delivery({ id: i.curve.id, room: "", rev: 1, key: "", remoteRev: 0 }, items, p.status) })),
    ...[...new Set(p.outbox.delivered)].slice(-10).reverse().filter((id) => !items.some((i) => i.curve.id === id))
      .map((id) => ({ id, name: nameOfSent(id), rev: 1, d: "delivered" as const })),
  ];
  return rows.map((row) => {
    const r = recordOfCurve(row.id);
    const s = r ? syncOf(r, p.room) : null;
    // A curve the computer has never had can be held back; a change to one it has goes with the next.
    const holdable = row.d !== "delivered" && (!s || s.remoteRev === 0);
    return html`<li data-curve=${row.id} data-state=${row.d}><span class="what">${row.name}</span><span
      class=${row.d === "delivered" ? "state ok" : "state"} title=${deliveryText(row.d, row.rev)}>${OUTBOX_WORD[row.d]}</span>${holdable
      ? html`<button type="button" class="btn plain" aria-label=${`Don't send the curve from ${row.name}`} @click=${() => dontSend(p, row.id)}>Don't send</button>`
      : nothing}</li>`;
  });
}

function update(): void {
  const { pairings, computers } = state;
  const livePairing = (e: PairingEntry) => computers.find((p) => p.secret === e.secret);
  const lamp = $("lamp"), chip = $("link-text");
  $("unpair").hidden = !pairings.length;
  $("link-who").textContent = pairings.map((e) => e.name ?? "").filter(Boolean).join(" + ");
  const first = pairings[0];
  if (!first) {
    lamp.className = "lamp";
    chip.textContent = "Not paired · tap to pair a computer";
    $("pair-text").textContent = "Not paired. To send curves to a computer, open the splinelink site on the computer and point Scan (or the phone's Camera app) at the code it shows. Pairing is done once per phone. Copy points, Share and the downloads work without it.";
  } else {
    const states = pairings.map((e) => pairingState(livePairing(e)));
    const [cls, short, long] = states[0]!;
    if (states.length === 1) {
      lamp.className = `lamp ${cls}`;
      chip.textContent = short;
    } else {
      const classes = states.map((s) => s[0]);
      lamp.className = `lamp ${classes.every((c) => c === "ok") ? "ok" : classes.includes("bad") ? "bad" : classes.some((c) => c === "ok" || c === "chk") ? "chk" : ""}`;
      chip.textContent = pairings.map((e, i) => `${e.name || `Computer ${i + 1}`} ${states[i]![1].split(" · ")[0]!.toLowerCase()}`).join(" · ");
    }
    $("pair-text").textContent = states.length === 1 ? long : `${first.name || "Computer 1"}: ${long}`;
  }
  render(first ? outboxRows(livePairing(first)) : nothing, $("outbox"));
  // A second computer (pairings.ts): its own sentence, outbox and Forget.
  render(pairings.slice(1).map((e, i) => {
    const p = livePairing(e);
    return html`<div class="pair-one" data-secret-index=${i + 1}><p>${e.name || `Computer ${i + 2}`}: ${pairingState(p)[2]}</p><ul
      class="outbox" aria-label=${`Curves sent to ${e.name || "the other computer"}`}>${outboxRows(p)}</ul><button type="button"
      class="btn plain" @click=${() => forgetComputer(e.secret)}>Forget ${e.name || "this computer"}</button></div>`;
  }), $("pair-more"));
}

export function mountPairing(): void {
  $("link-chip").onclick = () => {
    const box = $("pair-box");
    box.hidden = !box.hidden;
    $("link-chip").setAttribute("aria-expanded", String(!box.hidden));
  };
  $("unpair").onclick = () => {
    if (state.pairings[0]) forgetComputer(state.pairings[0].secret);
  };
  // The outbox names curves as the page does: a rename shows there too.
  onRefresh(["pairing", "photos"], update);
}
