import { describe, expect, it } from "vitest";
import type { ChainSpec } from "../core/types";
import { type ChainLinkError, linkValue, parseLink } from "../pipeline/chainlink";
import { MemoryStore } from "../relay/store";
import {
  MAX_CHAINS, calKey, calLabel, findChain, forgetChain, linkText, photoCalibration, rememberChain, storedCalibration, typedChain,
  type Calibration,
} from "./calibration";
import {
  DEFAULT_SETTINGS, activeChain, chainSpec, debugLeftovers, inUse, loadSettings, newPhotoChain, saveSettings, settingsChainLabel, useChain,
  withComputerChain, withPhoneChain,
} from "./settings";

const chains: Record<string, ChainSpec> = {
  snap: { pitch_mm: 13, half_width_mm: 4.39, fiducial_mm: 8.79, ring_inner_mm: 7.07, n_pins: 13, fiducial: "ring", contact: "round",
    max_bend_deg: 110, fiducial_shade: "light", gray_channel: "luma" },
  oring: { pitch_mm: 10, half_width_mm: 4, fiducial_mm: 5, n_pins: 13 },
};
const card = (text: string, at = 1): Calibration => ({ ...parseLink(text, chains), via: "card", at });
const A = card("1;base=snap;p=12.987;h=4.39;k=k");

describe("the phone's calibrated chains", () => {
  it("are their numbers: a link with the preset's half width written out is the same chain", () => {
    const short = card("1;base=snap;p=12.987;k=u");
    expect(calKey(short, chains)).toBe(calKey(A, chains));
    expect(rememberChain([A], { ...short, at: 2 }, chains)).toEqual([{ ...short, at: 2 }]);
    expect(calKey(card("1;base=snap;p=13.1;k=v"), chains)).not.toBe(calKey(A, chains));
  });

  it("keep the newest ten, the one used last first", () => {
    let list: Calibration[] = [];
    for (let i = 0; i < 12; i++) list = rememberChain(list, { base: "snap", pitch_mm: 12.9 + i / 100, via: "typed", at: i }, chains);
    expect(list).toHaveLength(MAX_CHAINS);
    expect(list[0]!.pitch_mm).toBeCloseTo(13.01);
    expect(findChain(list, calKey(list[3]!, chains), chains)).toBe(list[3]);
    expect(forgetChain(list, calKey(list[3]!, chains), chains)).toHaveLength(9);
    expect(findChain(list, null, chains)).toBeUndefined();
  });

  it("are called by their preset and numbers, the half width only when it is not the preset's", () => {
    expect(calLabel(A, chains)).toBe("Calibrated snap-fit chain · pitch 12.987 mm");
    expect(calLabel({ base: "snap", pitch_mm: 13.1, half_width_mm: 4.2 }, chains)).toBe("Calibrated snap-fit chain · pitch 13.1 mm · half width 4.2 mm");
  });

  it("can be typed: a pitch, and a half width if it was measured, checked as a card's", () => {
    expect(typedChain("snap", "12,98", "", chains, 5)).toEqual({ base: "snap", pitch_mm: 12.98, via: "typed", at: 5 });
    expect(typedChain("snap", " 12.9874 ", "4.4", chains, 5)).toEqual({ base: "snap", pitch_mm: 12.987, half_width_mm: 4.4, via: "typed", at: 5 });
    const refused = (p: string, h = "") => { try { typedChain("snap", p, h, chains, 0); } catch (e) { return (e as ChainLinkError).message; } return null; };
    expect(refused("")).toBe("Enter the chain's pitch in millimeters, measured over several links.");
    expect(refused("14")).toMatch(/^The pitch, 14 mm, is more than 2% from the snap chain's 13 mm/);
    expect(refused("13", "5")).toMatch(/^The half width, 5 mm, is more than 10%/);
    expect(refused("13 mm")).toBe("The pitch (13 mm) isn't a number of millimeters, such as 12.987.");
  });

  it("are read back from storage only if whole", () => {
    expect(storedCalibration(A, chains)).toEqual(A);
    expect(storedCalibration({ ...A, via: "qr" }, null)).toBeNull();
    expect(storedCalibration({ ...A, pitch_mm: 15 }, chains)).toBeNull();
    expect(storedCalibration({ ...A, pitch_mm: 15 }, null)).not.toBeNull();     // checked against the presets once they are loaded
    expect(storedCalibration("1;base=snap", null)).toBeNull();
  });

  it("give a photo their numbers to keep", () => {
    expect(photoCalibration(card("1;base=snap;p=13.1;k=v"), chains)).toEqual({ key: "snap|13.1|4.39|||", pitch_mm: 13.1, half_width_mm: 4.39 });
  });
});

describe("settings with a calibrated chain", () => {
  it("use it: preset, colours, channel and pins from the card; its numbers over the preset's", () => {
    const s = useChain({ ...DEFAULT_SETTINGS, pins: 9 }, card("1;base=snap;p=13.2;h=4.4;shade=dark;ch=b;n=40;k=g"), chains, 7);
    expect([s.chain, s.shade, s.channel, s.pins, s.chains.length, s.chains[0]!.at]).toEqual(["snap", "dark", "b", 40, 1, 7]);
    expect(activeChain(s, chains)?.pitch_mm).toBe(13.2);
    const photo = newPhotoChain(s, chains);
    expect(photo).toEqual({ chain: "snap", cal: { key: s.cal, pitch_mm: 13.2, half_width_mm: 4.4 } });
    expect(chainSpec(chains, photo.chain, 40, "dark", "b", photo.cal)).toEqual({ ...chains.snap, pitch_mm: 13.2, half_width_mm: 4.4,
      n_pins: 40, fiducial_shade: "dark", gray_channel: "b" });
    expect(settingsChainLabel(s, chains)).toBe("Calibrated snap-fit chain · pitch 13.2 mm · half width 4.4 mm · 40 pins");
  });

  it("leave the colours a card does not give, and bring the preset's pin count", () => {
    const s = useChain({ ...DEFAULT_SETTINGS, shade: "dark", channel: "r", pins: 9 }, A, chains);
    expect([s.shade, s.channel, s.pins]).toEqual(["dark", "r", null]);
  });

  it("measure with the preset's numbers when none is in use", () => {
    expect(newPhotoChain(DEFAULT_SETTINGS, chains)).toEqual({ chain: "snap" });
    const s = { ...useChain(DEFAULT_SETTINGS, A, chains), cal: null };
    expect(activeChain(s, chains)).toBeUndefined();
    expect(settingsChainLabel(s, chains)).toBe("Snap-fit chain");
  });

  it("survive a round trip, and are not a debug setting (Settings shows them to everyone)", () => {
    const store = new MemoryStore();
    const s = useChain(DEFAULT_SETTINGS, A, chains, 3);
    saveSettings(store, s);
    expect(loadSettings(store)).toEqual(s);
    expect(debugLeftovers(s)).toEqual([]);
    store.set("phone-settings", JSON.stringify({ ...s, chains: [{ base: "snap" }, "x"] }));
    expect(loadSettings(store)).toEqual({ ...s, chains: [], cal: null });
  });
});

describe("a chain from the computer's calibration (a pairing code's use=, D37)", () => {
  // The value the e2e tests put in a pairing code, its check character as the builder writes it.
  const value = "1;base=snap;p=12.94;h=4.44;k=l";
  const measured = parseLink(value, chains);

  it("is the e2e tests' link value, check character and all", () => {
    expect(linkValue({ base: "snap", pitch_mm: 12.94, half_width_mm: 4.44 }, chains)).toBe(value);
  });

  it("is made the chain in use, marked as calibrated, over a chain of the phone's own", () => {
    const own = useChain({ ...DEFAULT_SETTINGS, pins: 9 }, A, chains, 1);
    const s = withComputerChain(own, measured, chains, 5)!;
    expect(activeChain(s, chains)).toEqual({ ...measured, via: "calibrated", at: 5 });
    expect(s.chains).toHaveLength(2);                                  // the card's chain stays listed
    expect(settingsChainLabel(s, chains)).toBe("Calibrated snap-fit chain · pitch 12.94 mm · half width 4.44 mm");
  });

  it("changes nothing when it is the chain in use already, as calibrated; the same numbers from a card become calibrated", () => {
    const s = withComputerChain(DEFAULT_SETTINGS, measured, chains, 5)!;
    expect(withComputerChain({ ...s, pins: 20, shade: "dark" }, parseLink(value, chains), chains, 6)).toBeNull();
    // In the list but not in use: used again.
    expect(activeChain(withComputerChain({ ...s, cal: null }, measured, chains, 6)!, chains)?.at).toBe(6);
    // The same numbers set from a card: now calibrated, the one entry.
    const fromCard = useChain(DEFAULT_SETTINGS, { ...measured, via: "card", at: 1 }, chains);
    const again = withComputerChain(fromCard, measured, chains, 7)!;
    expect(again.chains).toEqual([{ ...measured, via: "calibrated", at: 7 }]);
    // Other numbers: changed.
    expect(activeChain(withComputerChain(s, { ...measured, pitch_mm: 12.95 }, chains, 8)!, chains)?.pitch_mm).toBe(12.95);
  });
});

describe("a chain's pins, which the calibration wizard's codes always give", () => {
  const chain = (n_pins?: number) => ({ base: "snap", pitch_mm: 12.94, ...(n_pins !== undefined ? { n_pins } : {}) });

  it("the design's own count is the same chain as none given; another count is another chain, and its label says so", () => {
    expect(chains.snap!.n_pins).toBe(13);
    expect(calKey(chain(13), chains)).toBe(calKey(chain(), chains));
    expect(calKey(chain(15), chains)).not.toBe(calKey(chain(), chains));
    expect(calLabel(chain(13), chains)).toBe("Calibrated snap-fit chain · pitch 12.94 mm");
    expect(calLabel(chain(15), chains)).toBe("Calibrated snap-fit chain · pitch 12.94 mm · 15 pins");
  });

  it("are set again by the same code once they were changed in Settings", () => {
    const s = withComputerChain(DEFAULT_SETTINGS, chain(15), chains, 5)!;
    expect(s.pins).toBe(15);
    expect(withComputerChain(s, chain(15), chains, 6)).toBeNull();
    const changed = { ...s, pins: 12 };
    expect(inUse(changed, chain(15), chains)).toBe(false);
    expect(withComputerChain(changed, chain(15), chains, 6)).toMatchObject({ pins: 15, chains: [{ n_pins: 15 }] });
    // The count changed in the wizard, back to the design's.
    expect(withComputerChain(s, chain(13), chains, 7)).toMatchObject({ pins: 13 });
  });
});

describe("the phone's chain on the desktop page", () => {
  it("goes as its card link, and is used there, marked as the phone's", () => {
    const sent = linkText(A, chains);
    expect(sent).toBe("1;base=snap;p=12.987;h=4.39;k=k");
    const desk = withPhoneChain(DEFAULT_SETTINGS, parseLink(sent, chains), chains, 9);
    expect(activeChain(desk, chains)).toMatchObject({ pitch_mm: 12.987, via: "phone", at: 9 });
    expect(settingsChainLabel(desk, chains)).toBe("Calibrated snap-fit chain · pitch 12.987 mm · from the phone");
    // The phone back on the preset's numbers: the phone's chain is no longer used here, but stays listed.
    const back = withPhoneChain(desk, null, chains);
    expect([back.cal, back.chains.length]).toEqual([null, 1]);
    // A chain chosen here is left alone.
    const own = useChain(DEFAULT_SETTINGS, { ...A, pitch_mm: 13.1, via: "typed" }, chains);
    expect(withPhoneChain(own, null, chains)).toBe(own);
    expect(withPhoneChain(own, null, chains, 9, "oring")).toBe(own);
  });

  it("on a design's own numbers, the design the phone names is used there with its pin count; without a name as before", () => {
    const twenty = { ...DEFAULT_SETTINGS, pins: 20 };
    const oring = withPhoneChain(twenty, null, chains, 9, "oring");
    expect([oring.chain, oring.cal, oring.pins]).toEqual(["oring", null, null]);
    expect(withPhoneChain(oring, null, chains, 9, "oring")).toBe(oring);
    expect(withPhoneChain(twenty, null, chains, 9, "snap")).toBe(twenty);       // the design in use already: its pins stay
    expect(withPhoneChain(twenty, null, chains, 9, "a-newer-design")).toBe(twenty);
    expect(withPhoneChain(twenty, null, chains)).toBe(twenty);
    // The phone's calibrated chain in use here, then the phone goes to the other design.
    const cal = withPhoneChain(DEFAULT_SETTINGS, parseLink(linkText(A, chains), chains), chains, 9);
    expect(withPhoneChain(cal, null, chains, 10, "oring")).toMatchObject({ chain: "oring", cal: null, chains: cal.chains });
  });
});
