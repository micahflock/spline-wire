// /print/: the model files (public/models/files.json, written by npm run assets from models/). Its calibration
// calculator became the calibration wizard (src/calibrate/, D37), which /print/ links to.

import { esc } from "../ui/dom";

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;

$("build").textContent = `splinelink ${import.meta.env.APP_VERSION} · build ${import.meta.env.BUILD_ID}`;

interface FileList { files: { file: string; bytes: number; what: string }[]; license: string }

async function renderFiles(): Promise<void> {
  const list = $("file-list");
  try {
    const r = await fetch(new URL("../models/files.json", location.href));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const got = (await r.json()) as FileList;
    list.innerHTML = got.files.map((f) => `<li>
      <a class="btn" href="../models/${encodeURIComponent(f.file)}" download>${esc(f.file)}</a>
      <span class="mono small">${Math.round(f.bytes / 1024)} KB · STEP</span>
      <span class="what">${esc(f.what)}</span></li>`).join("");
  } catch (e) {
    list.innerHTML = `<li class="small">The file list didn't load (${esc((e as Error).message)}): reload the page.</li>`;
  }
}

void renderFiles();
