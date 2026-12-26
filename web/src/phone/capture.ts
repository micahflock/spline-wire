// Taking a photo: Scan (the page's live camera, camera-view.ts, used through its API), Upload and the system
// camera's file inputs. Each photo goes to library.ts addFiles.

import type { CameraInfo } from "../camera/choose";
import { LiveAnalyser } from "../pipeline/live-client";
import { $ } from "../ui/dom";
import { CameraView } from "./camera-view";
import { addFiles, againIfFailed } from "./library";
import { cameraCode, sendActivity } from "./link";
import { chainSpec, defaultPins, newPhotoChain } from "./settings";
import { listCameras, setSettings } from "./settings-view";
import { debug, state, toast } from "./state";

/** The live camera; made by mountCapture. */
export let cameraView: CameraView;

export function mountCapture(): void {
  const live = new LiveAnalyser(() => new Worker(new URL("../pipeline/live-worker.ts", import.meta.url), { type: "module" }));
  cameraView = new CameraView({
    chain: async () => {
      againIfFailed();                       // Scan after its card said that they couldn't be loaded
      await state.chainsLoaded;
      const { settings, chains } = state;
      const { chain, cal } = newPhotoChain(settings, chains);
      return chainSpec(chains, chain, defaultPins(settings, chains), settings.shade, settings.channel, cal ?? null);
    },
    settings: () => state.settings,
    camerasListed: listCameras,
    saveCamera: (camera: CameraInfo) => {
      const was = state.settings.camera;
      if (camera.deviceId !== was?.deviceId || camera.label !== was?.label) setSettings({ ...state.settings, camera });
    },
    // The overlay's analysis runs in TypeScript in its own small worker (src/pipeline/live.ts):
    // it needs no measuring engine, so coaching starts with the first frame.
    engineReady: () => true,
    analyse: (points) => live.analyse(points),
    still: (still) => void addFiles([still.file], "camera", still).catch((e: Error) => toast(`The photo couldn't be added. ${e.message}`)),
    systemCamera: () => $("take").click(),
    upload: () => $("choose").click(),
    teach: () => $("s-teach").click(),
    // Said, so that a camera view that closes unexpectedly tells the person (and us) why.
    closedBy: (why) => toast(`The camera closed because ${why}.`, 6000),
    opened: (open) => {
      state.cameraOpen = open;
      sendActivity();
    },
    code: cameraCode,
    toast,
    fullStream: (label) => {
      const s = state.settings;
      if (!s.fullStreamCameras.includes(label)) setSettings({ ...s, fullStreamCameras: [...s.fullStreamCameras, label] });
    },
  });
  debug.cameraView = cameraView;
  debug.camera = cameraView.stats;
  $("take-camera").onclick = () => void cameraView.start();

  // Upload stays pressed while the phone's photo menu is open: from the tap until a photo is chosen, the menu is
  // cancelled, or the page has the focus again (browsers without the cancel event), or failing all of those the
  // next tap anywhere.
  const key = $("upload"), choose = $<HTMLInputElement>("choose");
  const release = () => key.classList.remove("held");
  choose.addEventListener("click", () => {
    key.classList.add("held");
    setTimeout(() => {
      addEventListener("focus", release, { once: true });
      document.addEventListener("pointerdown", release, { once: true });
    }, 0);
  });
  choose.addEventListener("cancel", release);
  choose.addEventListener("change", release);
  for (const [id, via] of [["take", "take"], ["choose", "choose"]] as const) {
    const input = $<HTMLInputElement>(id);
    input.onchange = () => {
      const files = [...(input.files ?? [])];
      input.value = "";                             // the same photo can be picked again
      if (files.length) void addFiles(files, via).catch((e: Error) => toast(`The photo couldn't be added. ${e.message}`));
    };
  }
}
