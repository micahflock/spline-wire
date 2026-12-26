// The phone page (web-build.md, step 2): take or pick a photo, measure it in the core worker, fix the pins by
// touch, then copy, download or send the curve. Laid out as for UI review/phone/BRIEF.md says (header with the
// chain's pins, Scan and Upload, the computer pill, the working curve card and its expanded view, the history
// grid, Settings). This file starts it: the views are mounted (each module's mount…), then the presets, the
// pairings, the engine and the stored photos are loaded.
//
// The modules: state.ts the page's state and refresh(); library.ts the photos, their storage, measuring and files;
// photo-edit.ts the selected photo and its edits; result-view.ts the card and the expanded view's sheet;
// expanded.ts opening and closing the expanded view; history-view.ts the tiles; outputs.ts copy and download;
// link.ts pairing and sync, pairing-view.ts the computer pill; intro.ts the opening of a first visit, setup-view.ts the setup card; settings-view.ts
// Settings and the chain strip; capture.ts Scan and Upload. The decisions live in the tested modules beside them
// (photos, measurer, settings, send, wording, labels, ...), in src/editor/ and src/photo/ (the photo editor, shared
// with the desktop page).

import "./phone.css";
import "../photo/photo.css";
import "./hell.css";
import type { ChainSpec } from "../core/types";
import { hasLink } from "../pipeline/chainlink";
import { $ } from "../ui/dom";
import { mountCapture } from "./capture";
import { mountExpanded } from "./expanded";
import { mountHistory } from "./history-view";
import { mountIntro } from "./intro";
import { footer, giveChains, loadPhotos, startEngine, tidySoon } from "./library";
import { mountLink, sendChain, sendFullState, startPairing } from "./link";
import { mountOutputs } from "./outputs";
import { mountPairing } from "./pairing-view";
import { mountPhotoEdit, select } from "./photo-edit";
import { mountResult } from "./result-view";
import { mountSettings, readCard, restoreChainNow, useComputerChainNow } from "./settings-view";
import { mountSetup } from "./setup-view";
import { refresh, state, toast } from "./state";

async function main(): Promise<void> {
  // The views, in the order a refresh draws them.
  mountHistory();
  mountResult();
  mountPhotoEdit();
  mountOutputs();
  mountPairing();
  mountIntro();
  mountSetup();
  mountSettings();
  mountExpanded();
  mountCapture();
  mountLink();
  $("engine-retry").onclick = () => void startEngine();

  footer();
  refresh("settings");
  state.loadChains = () => {
    state.chainsLoaded = fetch(new URL("../chains.json", location.href)).then(async (r) => {
      if (!r.ok) throw new Error(`chains.json: HTTP ${r.status}`);
      state.chains = (await r.json()) as Record<string, ChainSpec>;
      refresh("settings");
      if (state.arrivedChain) restoreChainNow(state.arrivedChain);
      if (state.arrivedUse) useComputerChainNow(state.arrivedUse);
      if (hasLink(location.hash)) void readCard(location.hash);
      giveChains();                     // photos added while the presets were missing
      sendChain();                      // a link that opened before the presets were in
      refresh("photos");                // the drawings, now with their chains
    });
    state.chainsLoaded.catch(() => {});  // startEngine says so, with Try again
  };
  state.loadChains();
  void startPairing().catch((e: Error) => toast(`The phone couldn't be paired. ${e.message}`));
  void startEngine();
  await loadPhotos();
  for (const p of state.computers) sendFullState(p);
  if (state.order[0]) await select(state.order[0]);
  tidySoon();
}

void main();
