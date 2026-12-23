// /print/: how many pins to print, with the length they make and the files that print them; the files' sizes
// (public/models/files.json, written by npm run assets from models/); and, on a computer, the calibration wizard
// (src/calibrate/computer.ts), which has the same count. A phone gets the key to its own (print.css), with the count
// picked here.
//
// The default chain is one file, laid out to print. Any other count shows each part's own file instead.

import { startCalibrating } from "../calibrate/computer";
import { loadPresets, type Presets } from "../calibrate/design";
import type { PinCount } from "../calibrate/view";
import { $ } from "../ui/dom";
import { chainLength, cm, nearestPins, partCounts, PINS, readPins } from "./length";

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

/** The picker: `changed` after each new count picked in it. Gives the count, and what sets it from the wizard. */
function pickPins({ design, chains }: Presets, changed: () => void): PinCount {
  const usual = chains[design.base]!.n_pins;
  const input = $<HTMLInputElement>("pins");
  const keys = document.querySelectorAll<HTMLButtonElement>(".pins [data-step]");
  let pins = usual;

  const draw = () => {
    $("length").textContent = cm(chainLength(pins, design));
    for (const [part, n] of Object.entries(partCounts(pins))) {
      for (const at of document.querySelectorAll(`[data-count="${part}"]`)) at.textContent = `${n}×`;
    }
    $("plate").hidden = pins !== usual;
    $("own").hidden = pins === usual;
    for (const k of keys) k.disabled = readPins(String(pins + Number(k.dataset.step))) === null;
  };
  // A count picked here goes to the phone's wizard, in place of the phone's own; the usual one, untouched, does not.
  const tell = () => { $<HTMLAnchorElement>("calibrate-phone").hash = `pins=${pins}`; };
  const take = (n: number) => {
    pins = n;
    tell();
    draw();
  };
  const set = (n: number) => {
    if (n === pins) return;
    take(n);
    changed();
  };
  for (const k of keys) {
    k.onclick = () => {
      set(Math.max(PINS.min, Math.min(PINS.max, pins + Number(k.dataset.step))));
      input.value = String(pins);
    };
  }
  // As it is typed, once it is a count in range; left as anything else, the nearest one.
  input.oninput = () => set(readPins(input.value) ?? pins);
  input.onchange = () => {
    set(nearestPins(input.value) ?? pins);
    input.value = String(pins);
  };
  // A browser that reloads the page may have kept what was typed.
  pins = readPins(input.value) ?? usual;
  input.value = String(pins);
  if (pins !== usual) tell();
  draw();
  return {
    get: () => pins,
    set: (n) => {
      // The parts' files open and close above the wizard: keep it where it is on the screen.
      const wizard = $("wizard"), at = wizard.getBoundingClientRect().top;
      take(n);
      input.value = String(pins);
      scrollBy({ top: wizard.getBoundingClientRect().top - at, behavior: "instant" });
    },
  };
}

void sizes().catch((e: Error) => console.warn(e.message));

const presets = loadPresets(new URL("../chains.json", location.href)).catch((e: Error) => {
  console.warn(e.message);
  return null;
});
void presets.then((p) => {
  let redraw = () => {};
  const pins = p ? pickPins(p, () => redraw()) : { get: () => 0, set: () => {} };
  redraw = startCalibrating($("wizard"), p, pins);
  // Opened at the wizard (/print/#calibrate): it has just been drawn, so the page is there again.
  if (location.hash === "#calibrate") $("calibrate").scrollIntoView();
});
