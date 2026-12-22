// This curve's Copy points and downloads (the expanded view's sheet): the core's files of the photo
// (library.ts outputsOf), named after the person's name for the curve.

import type { OutputKind } from "../core/types";
import { renamedFile } from "../desktop/names";
import { pointsTsv } from "../relay/messages";
import { $, el } from "../ui/dom";
import { html, render } from "../ui/html";
import { measurer, outputsOf, type Outputs } from "./library";
import { nameOf } from "./send";
import { onRefresh, selectedRecord, state, toast } from "./state";

const DOWNLOADS: [OutputKind, string][] = [["dxf", "DXF"], ["svg", "SVG 1:1"], ["csv", "CSV"], ["json", "JSON"], ["fusion_csv", "Fusion CSV"]];

const TYPES: Partial<Record<OutputKind, string>> = {
  dxf: "application/dxf", svg: "image/svg+xml", csv: "text/csv", json: "application/json", fusion_csv: "text/csv",
};

async function copyPoints(): Promise<void> {
  const doc = selectedRecord()?.doc;
  if (!doc?.ok || !doc.curve) return;
  try {
    await copyText(pointsTsv(doc.curve.points));
    toast(`Copied ${doc.curve.points.length} points. In Fusion, choose Insert → Paste from splinelink.`);
  } catch (e) {
    toast(`The points couldn't be copied. ${(e as Error).message}`);
  }
}

async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  // No async clipboard (a plain-http address on the local network).
  const ta = el("textarea", { value: text, readOnly: true });
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  const done = document.execCommand("copy");
  ta.remove();
  if (!done) throw new Error("this browser doesn't allow it here");
}

/** A file's name: the core's (after the photo's), or after the person's name for the curve. */
function fileName(id: string, out: Outputs, kind: OutputKind): string {
  const r = state.records.get(id), given = out.names[kind] ?? `curve.${kind}`;
  return r ? renamedFile(given, r.name, nameOf(r).text) : given;
}

async function download(id: string, kind: OutputKind): Promise<void> {
  try {
    const out = await outputsOf(id);
    const name = fileName(id, out, kind);
    const url = URL.createObjectURL(new File([out.files[kind]], name, { type: TYPES[kind] ?? "text/plain" }));
    const a = el("a", { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
  } catch (e) {
    toast(`The file couldn't be made. ${(e as Error).message}`);
  }
}

function update(): void {
  const r = selectedRecord();
  if (!r) return;
  const ok = r.status === "done" && !!r.doc?.ok, busy = measurer.busy(r.id);
  $<HTMLButtonElement>("copy").disabled = !ok || busy;
  render(ok ? DOWNLOADS.map(([kind, label]) => html`<button type="button" class="btn" aria-label=${`Download the ${label} file`}
    ?disabled=${busy} @click=${() => void download(r.id, kind)}>${label}</button>`) : [], $("downloads"));
}

export function mountOutputs(): void {
  $("copy").onclick = () => void copyPoints();
  onRefresh(["photo"], update);
}
