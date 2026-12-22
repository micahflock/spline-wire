// /print/: the files' sizes (public/models/files.json, written by npm run assets from models/) and, on a computer, the
// calibration wizard (src/calibrate/computer.ts). A phone gets the key to its own (print.css).

import { startCalibrating } from "../calibrate/computer";
import { $ } from "../ui/dom";

interface FileList { files: { file: string; bytes: number }[] }

/** " · 104 KB" beside each file's key; without the list the keys work as they are. */
async function sizes(): Promise<void> {
  const r = await fetch(new URL("../models/files.json", location.href));
  if (!r.ok) throw new Error(`files.json: HTTP ${r.status}`);
  const { files } = (await r.json()) as FileList;
  for (const key of document.querySelectorAll<HTMLAnchorElement>("[data-file]")) {
    const f = files.find((x) => key.href.endsWith(`/${x.file}`)), at = document.querySelector(`[data-size="${key.dataset.file}"]`);
    if (f && at) at.textContent = ` · ${Math.round(f.bytes / 1024)} KB`;
  }
}

void sizes().catch((e: Error) => console.warn(e.message));
void startCalibrating($("wizard")).then(() => {
  // Opened at the wizard (/print/#calibrate): it has just been drawn, so the page is there again.
  if (location.hash === "#calibrate") $("calibrate").scrollIntoView();
});
