import { describe, expect, it } from "vitest";
import type { ChainSpec } from "../core/types";
import { MemoryStore } from "../relay/store";
import { learn } from "./lenses";
import {
  DEFAULT_SETTINGS, chainLabel, chainSpec, debugFromQuery, debugLeftovers, defaultPins, liveWorkSize, loadSettings, parseFocal, parsePins,
  presetKey, saveSettings, SharedSettings,
} from "./settings";

const chains: Record<string, ChainSpec> = {
  snap: { pitch_mm: 13, half_width_mm: 4.68, fiducial_mm: 7.2, n_pins: 11, fiducial: "ring" },
  oring: { pitch_mm: 10, half_width_mm: 4, fiducial_mm: 5, n_pins: 13 },
};

describe("settings", () => {
  it("start from the defaults and survive a round trip", () => {
    const store = new MemoryStore();
    expect(loadSettings(store)).toEqual(DEFAULT_SETTINGS);
    const s = { ...DEFAULT_SETTINGS, chain: "snap", pins: 9, savedFocal35: 26, side: "outside" as const,
      shade: "dark" as const, keepPhotos: 3, liveView: "color" as const, debug: true };
    saveSettings(store, s);
    expect(loadSettings(store)).toEqual(s);
  });

  it("drop fields that are out of range or of the wrong type", () => {
    const store = new MemoryStore();
    store.set("phone-settings", JSON.stringify({
      chain: 3, pins: 2, savedFocal35: 4, focalOverride35: "26", side: "left", lenses: [{ key: "x" }], cameras: { a: 1 }, camera: "Back Camera",
      keepPhotos: 7, liveView: "none", debug: "yes",
    }));
    expect(loadSettings(store)).toEqual(DEFAULT_SETTINGS);
    store.set("phone-settings", "{not json");
    expect(loadSettings(store)).toEqual(DEFAULT_SETTINGS);
  });

  it("drop the fields of earlier builds: the Live/Upload switch and the declined focal offer", () => {
    const store = new MemoryStore();
    store.set("phone-settings", JSON.stringify({ photoMode: "upload", declinedOffer: "Google Pixel 7 Pro @ 6.81 mm=24", savedFocal35: 26 }));
    expect(loadSettings(store)).toEqual({ ...DEFAULT_SETTINGS, savedFocal35: 26 });
  });

  it("take debug mode from the address, and name the debug settings left on outside it", () => {
    expect(debugFromQuery("")).toBeNull();
    expect(debugFromQuery("?relay=x")).toBeNull();
    expect(debugFromQuery("?debug")).toBe(true);
    expect(debugFromQuery("?relay=x&debug=1")).toBe(true);
    expect(debugFromQuery("?debug=0")).toBe(false);
    expect(debugFromQuery("?debug=off")).toBe(false);
    expect(debugLeftovers(DEFAULT_SETTINGS)).toEqual([]);
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, chain: "default" })).toEqual([]);   // an old name follows the default
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, chain: "oring", focalOverride35: 25, liveSize: "full", liveView: "chain" }))
      .toEqual(["focal override 25 mm", "full-resolution live stream", "chain-only live view"]);   // the chain is in Settings for everyone
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, liveView: "color" })).toEqual([]);  // colour is a setting for everyone
    // The colour channel is an ordinary setting since 2026-12-11 (D34): not a leftover.
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, channel: "b" })).toEqual([]);
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, focalOverride35: 25, channel: "r" })).toEqual(["focal override 25 mm"]);
  });

  it("keep the live view's work size, used only in debug mode (standard unless chosen there)", () => {
    const store = new MemoryStore();
    expect(DEFAULT_SETTINGS.liveWork).toBe("standard");
    expect(loadSettings(store).liveWork).toBe("standard");
    expect(liveWorkSize(DEFAULT_SETTINGS)).toBe("standard");
    expect(liveWorkSize({ ...DEFAULT_SETTINGS, debug: true })).toBe("standard");
    for (const liveWork of ["small", "smaller", "auto"] as const) {
      saveSettings(store, { ...DEFAULT_SETTINGS, debug: true, liveWork });
      expect(loadSettings(store).liveWork).toBe(liveWork);
      expect(liveWorkSize(loadSettings(store))).toBe(liveWork);
      // Debug mode left: kept for next time, but the live view reads at the standard size, and no note names it.
      saveSettings(store, { ...DEFAULT_SETTINGS, debug: false, liveWork });
      expect(loadSettings(store).liveWork).toBe(liveWork);
      expect(liveWorkSize(loadSettings(store))).toBe("standard");
      expect(debugLeftovers(loadSettings(store))).toEqual([]);
    }
    for (const odd of ["tiny", 0.5, null, true]) {
      store.set("phone-settings", JSON.stringify({ debug: true, liveWork: odd }));
      expect(loadSettings(store).liveWork).toBe("standard");
    }
  });

  it("keep the colour channel detection reads (gray unless chosen; anything else is gray)", () => {
    const store = new MemoryStore();
    expect(loadSettings(store).channel).toBe("luma");
    for (const ch of ["r", "g", "b", "luma"] as const) {
      saveSettings(store, { ...DEFAULT_SETTINGS, channel: ch });
      expect(loadSettings(store).channel).toBe(ch);
    }
    store.set("phone-settings", JSON.stringify({ channel: "blue" }));
    expect(loadSettings(store).channel).toBe("luma");
    expect(chainSpec(chains, "snap", 7, "dark", "b")).toEqual({ ...chains.snap, n_pins: 7, fiducial_shade: "dark", gray_channel: "b" });
  });

  it("show the live camera grey by default, keeping a chain-only view chosen before (liveShows)", () => {
    const store = new MemoryStore();
    expect(loadSettings(store).liveView).toBe("grey");
    store.set("phone-settings", JSON.stringify({ liveShows: "video" }));
    expect(loadSettings(store).liveView).toBe("grey");
    store.set("phone-settings", JSON.stringify({ liveShows: "chain" }));
    expect(loadSettings(store).liveView).toBe("chain");
    store.set("phone-settings", JSON.stringify({ liveShows: "chain", liveView: "color" }));
    expect(loadSettings(store).liveView).toBe("color");
  });

  it("parse focal lengths as the core accepts them (5 to 500 mm), comma or point", () => {
    expect(parseFocal("")).toBeNull();
    expect(parseFocal(" 26 ")).toBe(26);
    expect(parseFocal("24,5")).toBe(24.5);
    expect(parseFocal("4")).toBe("invalid");
    expect(parseFocal("abc")).toBe("invalid");
    expect(parsePins("12")).toBe(12);
    expect(parsePins("2")).toBe("invalid");
    expect(parsePins("12.5")).toBe("invalid");
  });

  it("measure with the preset and the photo's pin count", () => {
    expect(chainSpec(chains, "snap", 7)).toEqual({ ...chains.snap, n_pins: 7, fiducial_shade: "light", gray_channel: "luma" });
    expect(chainSpec(chains, "snap", 7, "dark")).toEqual({ ...chains.snap, n_pins: 7, fiducial_shade: "dark", gray_channel: "luma" });
    expect(chainSpec(chains, "gone", 7).pitch_mm).toBe(13);          // a preset this build lacks: the first, the default
    expect(presetKey(chains, "gone")).toBe("snap");
    expect(presetKey(chains, "default")).toBe("snap");                // saved before the rename: the default now
    expect(DEFAULT_SETTINGS.chain).toBe("snap");
    expect(defaultPins(DEFAULT_SETTINGS, chains)).toBe(11);
    expect(defaultPins({ ...DEFAULT_SETTINGS, chain: "oring" }, chains)).toBe(13);
    expect(defaultPins({ ...DEFAULT_SETTINGS, pins: 20 }, chains)).toBe(20);
    expect(chainLabel("snap")).toBe("Snap-fit chain");
    expect(chainLabel("oring")).toBe("O-ring chain");
    expect(chainLabel("mine")).toBe("mine");
  });
});

describe("the remembered focal lengths", () => {
  it("keep each lens and the chosen camera across a reload", () => {
    const store = new MemoryStore();
    const s = learn({ ...DEFAULT_SETTINGS, camera: { deviceId: "d1", label: "Back Camera" } },
      { make: "Apple", model: "iPhone 16 Pro", lens: "iPhone 16 Pro back camera 6.765mm f/1.78", focalMm: 6.765, focal35: 24 },
      { width: 4032, height: 3024 }, { cameraLabel: "Back Camera", now: 5 });
    saveSettings(store, s);
    expect(loadSettings(store)).toEqual(s);
  });

  it("drop the single value kept before D17, whose lens is unknown, and keep the person's saved one", () => {
    const store = new MemoryStore();
    store.set("phone-settings", JSON.stringify({ savedFocal35: 26, lastExif: { focal35: 30, camera: "Apple iPhone 13" }, declinedFocal35: 26 }));
    const s = loadSettings(store);
    expect(s).toEqual({ ...DEFAULT_SETTINGS, savedFocal35: 26 });
    expect("lastExif" in s).toBe(false);
  });
});

describe("settings that another page of the site writes too", () => {
  const cal = { base: "snap", pitch_mm: 12.94, via: "calibrated" as const, at: 5 };

  it("are followed, and a change made here keeps what the other page set", () => {
    const store = new MemoryStore();
    saveSettings(store, DEFAULT_SETTINGS);
    const shared = new SharedSettings(store);
    let mine = loadSettings(store);
    expect(shared.news()).toBeNull();
    // The calibration wizard, in another tab; then Swap side here, in a page that holds the settings from before.
    saveSettings(store, { ...DEFAULT_SETTINGS, chains: [cal], cal: "x", pins: 20 });
    mine = shared.save(mine, { ...mine, side: "outside" });
    expect(mine).toMatchObject({ side: "outside", pins: 20, chains: [cal] });
    expect(loadSettings(store)).toEqual(mine);
    expect(shared.news()).toBeNull();                         // its own write is no news
    // The other page again: taken over once.
    saveSettings(store, { ...mine, pins: 9 });
    expect(shared.news()).toMatchObject({ pins: 9 });
    expect(shared.news()).toBeNull();
    // Cleared by the browser: what the page holds stays.
    store.remove("phone-settings");
    expect(shared.news()).toBeNull();
  });

  it("say whether they were kept, and go on for the visit when they weren't", () => {
    const store = new MemoryStore();
    store.set = () => false;
    const shared = new SharedSettings(store);
    const next = shared.save(DEFAULT_SETTINGS, { ...DEFAULT_SETTINGS, pins: 9 });
    expect([next.pins, shared.kept]).toEqual([9, false]);
    expect(shared.save(next, { ...next, side: "outside" })).toMatchObject({ pins: 9, side: "outside" });
  });
});
