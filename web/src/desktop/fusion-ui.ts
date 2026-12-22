// The page in Fusion's splinelink palette (?fusion; fusion.ts is the bridge and its contract with
// fusion/splinelink/palette.py): the add-in's status (the sketch being edited), Insert, Paste points, the bar
// under the header and each curve's mark.

import type { Curve } from "../relay/messages";
import { $ } from "../ui/dom";
import { html, type TemplateResult } from "../ui/html";
import {
  AUTO_KEY, FusionBridge, PASTE_ADDIN, addinAtLeast, addinHasCorners, autoInsert, markText, waitForSend, type How, type Inserted,
} from "./fusion";
import { FUSION, UNDO, current, marks, page, refresh, shapedOf, store, title, toast } from "./state";
import { plural } from "./wording";

/** In Fusion: the add-in pushes how each insert ended (palette.sendInfoToHTML), and the bar's setting. */
export function wireFusion(): void {
  if (!FUSION) return;
  document.body.classList.add("fusion");
  $("pick-label").hidden = true;
  // Fusion wants a string back.
  Object.assign(window, { fusionJavaScriptHandler: { handle: (a: string, d: string) => page.bridge?.handle(a, d) ?? "OK" } });
  $<HTMLInputElement>("auto-insert").addEventListener("change", (ev) => {
    store.set(AUTO_KEY, (ev.target as HTMLInputElement).checked ? "on" : "off");
    refresh();
  });
  void startFusion();
}

/** Wait for adsk, then keep the add-in's status (the sketch being edited) fresh. */
async function startFusion(): Promise<void> {
  const send = await waitForSend(window as { adsk?: { fusionSendData?: unknown } }, 5000);
  if (!send) {
    page.fusionProblem = "This page works only in the splinelink palette in Fusion. To open the palette, click the splinelink logo on the Solid or Sketch toolbar.";
    refresh();
    return;
  }
  page.bridge = new FusionBridge(send, onInserted);
  await refreshStatus();
  refresh();
  setInterval(() => void (!document.hidden && refreshStatus()), 2000);
}

async function refreshStatus(): Promise<void> {
  const bridge = page.bridge;
  if (!bridge) return;
  try {
    const s = await bridge.status();
    const was = page.fusionStatus;
    const changed = s.sketch !== was?.sketch || s.addin !== was?.addin || page.fusionProblem !== null;
    page.fusionStatus = s;
    page.fusionProblem = null;
    if (changed) refresh();
  } catch (e) {
    page.fusionStatus = null;
    page.fusionProblem = (e as Error).message;
    refresh();
  }
}

/** Into the sketch being edited, or a new one (`how`: "auto" as it arrived, "ask" from Insert). */
export async function insertCurve(c: Curve, how: How): Promise<void> {
  const bridge = page.bridge;
  if (!bridge) {
    toast(page.fusionProblem ?? "Fusion isn't answering.");
    return;
  }
  marks.set(c.id, { state: "inserting" });
  refresh();
  try {
    // A new sketch is named after the photo with its extension cut off (palette.py
    // sketch_name): a person's name gets a final dot, so all of it is kept.
    const named = page.inbox.nameOf(c.id);
    const s = shapedOf(c);
    if (s.corners.length && page.fusionStatus && !addinHasCorners(page.fusionStatus.addin)) {
      toast("This version of the add-in ignores sharp corners and inserts one smooth spline. Download the current add-in from splinelink.com.", 7000);
    }
    const shaped = { ...c, points_mm: s.points, corners: s.corners };
    if (await bridge.insert(named ? { ...shaped, photo: `${named}.` } : shaped, how) === "no-sketch") {
      marks.set(c.id, { state: "waiting" });
      toast(`New curve: ${title(c)}. Open a sketch and click Insert to add the curve.`, 5000);
    }
  } catch (e) {
    const error = (e as Error).message;
    marks.set(c.id, { state: "failed", error, cancelled: false });
    toast(`The curve wasn't inserted. ${error}`, 6000);
  }
  refresh();
}

function onInserted(r: Inserted): void {
  marks.set(r.id, r.ok ? { state: "inserted", sketch: r.sketch, at: new Date().toISOString() }
    : { state: "failed", error: r.error, cancelled: r.cancelled });
  refresh();
  if (r.ok) toast(`Inserted ${plural(r.points, "point")} into ${r.sketch}. Press ${UNDO} to undo.`, 5000);
  else if (!r.cancelled) toast(`The curve wasn't inserted. ${r.error}`, 6000);
  void refreshStatus();
}

/** Whether the add-in takes the palette's Paste points (PASTE_ADDIN on). */
function canPaste(): boolean {
  return !!page.bridge && !!page.fusionStatus && addinAtLeast(page.fusionStatus.addin, PASTE_ADDIN);
}

/** Paste points, in the palette: the add-in's Paste from splinelink on the clipboard. */
async function pastePoints(): Promise<void> {
  if (!canPaste()) return;
  try {
    await page.bridge!.paste();
  } catch (e) {
    toast(`The points weren't pasted. ${(e as Error).message}`, 6000);
  }
}

/** The bar under the header: the sketch being edited and the setting; the note when the page can't insert. */
export function renderFusionBar(): void {
  if (!FUSION) return;
  const { bridge, fusionStatus, fusionProblem } = page;
  $("fusion-note").hidden = !fusionProblem;
  $("fusion-note").textContent = fusionProblem ?? "";
  $("fusion-bar").hidden = !bridge;
  const sketch = fusionStatus?.sketch ?? null;
  $("fusion-sketch").textContent = sketch ? `Editing ${sketch}` : "No sketch is open. New curves wait here.";
  $<HTMLInputElement>("auto-insert").checked = autoInsert(store);
  $("addin-name").textContent = fusionStatus ? `add-in ${fusionStatus.addin}` : "";
}

/** The curve view's foot in Fusion, in place of Copy points and the downloads: Insert and Paste points. */
export function fusionOut(c: Curve): TemplateResult {
  const sketch = page.fusionStatus?.sketch;
  const paste = canPaste();
  return html`<div class="out">
      <button type="button" class="copy" data-act="insert" ?disabled=${!page.bridge}
        @click=${() => { const now = current(); if (now) void insertCurve(now, "ask"); }}><span>${sketch ? `Insert into ${sketch}` : "Insert into a new sketch…"}</span></button>
      <div class="then" id="insert-hint">${markText(marks.get(c.id))
        || (sketch ? `The curve is added as one undo step (${UNDO}).` : "Fusion asks for a plane or face. If you don't pick one, Fusion uses the XY plane.")}</div>
      <button type="button" class="btn paste" data-act="paste" ?hidden=${!paste} @click=${() => void pastePoints()}>Paste points</button>
      <div class="then paste-hint" ?hidden=${!paste}>This pastes the points that Copy points put on the clipboard.</div>
    </div>`;
}

/** In the list: where the curve went, in a word or two. */
export function markTag(id: string): TemplateResult | string {
  const m = marks.get(id);
  if (!m) return "";
  const [cls, text] = m.state === "inserted" ? ["tag-in", m.sketch]
    : m.state === "inserting" ? ["tag-in", "inserting…"]
    : ["tag-wait", m.state === "waiting" ? "waiting" : "not inserted"];
  return html`<span class="badge ${cls}" title=${markText(m)}>${text}</span>`;
}
