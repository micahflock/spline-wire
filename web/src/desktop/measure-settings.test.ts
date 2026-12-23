// @vitest-environment happy-dom
// Measure a photo's settings under Advanced (measure-settings.ts), drawn in a DOM: what each field shows and stores,
// and none of them while a photo is open (they are beside it then). The page's state is replaced by a store.
import { beforeEach, expect, it, vi } from "vitest";
import type { ChainSpec } from "../core/types";
import { ORING, SNAP } from "../drawing/test-looks";

const { MemoryStore } = await import("../relay/store");
const store = new MemoryStore();
// Not public/chains.json, which `npm run assets` makes: CI runs the unit tests before it.
const rest = { n_pins: 13, max_bend_deg: 110, fiducial_shade: "light", gray_channel: "luma" } as const;
const chains: Record<string, ChainSpec> = { snap: { ...SNAP, ...rest }, oring: { ...ORING, ...rest } };
const page = { chains, draft: null as object | null };
const refresh = vi.fn();
vi.mock("./state", () => ({ store, refresh, page }));

const { chainFields, focalRow } = await import("./measure-settings");
const { loadSettings, saveSettings, useChain } = await import("../phone/settings");
const { html, render } = await import("../ui/html");

const box = document.createElement("div");
const draw = () => render(html`${chainFields()}<table><tbody>${focalRow()}</tbody></table>`, box);
const field = <T extends HTMLElement = HTMLSelectElement>(name: string) => box.querySelector<T>(`[data-set="${name}"]`)!;
const set = (name: string, value: string) => {
  field<HTMLInputElement>(name).value = value;
  field(name).dispatchEvent(new Event("change"));
};

beforeEach(() => {
  store.remove("phone-settings");
  page.draft = null;
  refresh.mockImplementation(draw);
  draw();
});

it("the chain: a style, or a calibrated one with its pins; the colours by name, or the two readings under Other", () => {
  saveSettings(store, useChain(loadSettings(store), { base: "snap", pitch_mm: 12.94, n_pins: 15, via: "phone", at: 1 }, chains));
  draw();
  expect([...field("chain").querySelectorAll("option")].map((o) => o.textContent)).toEqual(
    ["Snap-fit chain", "O-ring chain", "Calibrated snap-fit chain · pitch 12.94 mm · 15 pins · from the phone"]);
  // (Which one is chosen: desktop-paired.spec.ts; happy-dom's select does not follow its options as a browser's does.)
  expect(field<HTMLInputElement>("pins").value).toBe("15");
  set("chain", "oring");
  expect(loadSettings(store)).toMatchObject({ chain: "oring", cal: null, pins: null });
  set("colours", "orange");
  expect(loadSettings(store)).toMatchObject({ shade: "dark", channel: "b" });
  expect(field("channel")).toBeNull();
  set("colours", "other");
  set("channel", "g");
  expect(loadSettings(store)).toMatchObject({ shade: "dark", channel: "g" });
  set("colours", "light");
  expect(field("channel")).toBeNull();
});

it("the pins and the focal length: what can't be is not stored", () => {
  set("pins", "14");
  expect(loadSettings(store).pins).toBe(14);
  set("pins", "1");
  expect(loadSettings(store).pins).toBe(14);
  expect(field<HTMLInputElement>("pins").value).toBe("14");
  set("focal", "26");
  expect(loadSettings(store).savedFocal35).toBe(26);
  set("focal", "3");
  expect(loadSettings(store).savedFocal35).toBe(26);
  expect(box.textContent).toContain("between 5 and 500");
  set("focal", "");
  expect(loadSettings(store).savedFocal35).toBeNull();
  expect(box.textContent).not.toContain("between 5 and 500");
});

it("none of them while a photo is open: they are beside it", () => {
  page.draft = {};
  draw();
  expect(box.querySelectorAll("[data-set]")).toHaveLength(0);
  expect(box.textContent).toContain("These settings are beside the photo you're measuring.");
});
