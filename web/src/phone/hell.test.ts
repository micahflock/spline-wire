import { describe, expect, it } from "vitest";
import { MemoryStore } from "../relay/store";
import { HELL_PINS, isHellColor, withHell } from "./hell";
import { DEFAULT_SETTINGS, PIN_RANGE, debugLeftovers, loadSettings, saveSettings } from "./settings";

describe("HELL MODE", () => {
  it("is turned on by a pin count the field accepts, so typing it reaches the page", () => {
    expect(HELL_PINS).toBeGreaterThanOrEqual(PIN_RANGE.min);
    expect(HELL_PINS).toBeLessThanOrEqual(PIN_RANGE.max);
  });

  it("starts in the chain-only live view and keeps the view chosen while on", () => {
    const on = withHell(DEFAULT_SETTINGS, "red");
    expect(on).toMatchObject({ hell: "red", liveView: "chain" });
    expect(withHell({ ...on, liveView: "color" }, "green")).toMatchObject({ hell: "green", liveView: "color" });
  });

  it("leaves the chain-only view when turned off, but not in debug mode, where the view can be chosen", () => {
    const on = withHell(DEFAULT_SETTINGS, "red");
    expect(withHell(on, null)).toMatchObject({ hell: null, liveView: DEFAULT_SETTINGS.liveView });
    expect(withHell({ ...on, debug: true }, null)).toMatchObject({ hell: null, liveView: "chain" });
    expect(withHell({ ...on, liveView: "color" }, null)).toMatchObject({ hell: null, liveView: "color" });
  });

  it("is kept in the settings, and an unknown colour is dropped", () => {
    const store = new MemoryStore();
    saveSettings(store, withHell(DEFAULT_SETTINGS, "pink"));
    expect(loadSettings(store).hell).toBe("pink");
    store.set("phone-settings", JSON.stringify({ hell: "mauve" }));
    expect(loadSettings(store).hell).toBeNull();
    expect(isHellColor("toString")).toBe(false);
  });

  it("does not count its chain-only view as a debug setting left on", () => {
    expect(debugLeftovers(withHell(DEFAULT_SETTINGS, "red"), {})).toEqual([]);
    expect(debugLeftovers({ ...DEFAULT_SETTINGS, liveView: "chain" }, {})).toEqual(["chain-only live view"]);
  });
});
