import { describe, expect, it } from "vitest";
import { PROGRAMS, pickNames, readPick, togglePick, writePick } from "./cad";
import { HERO_LOOP_MS, HERO_PHASES, HERO_STILL_MS, heroFrame, heroPhase } from "./hero";
import { WHEEL_OPEN_PX, WheelIntent, opensOnLoad, setupCards, showsHero, wheelPixels, type SetupInput } from "./setup";

const base: SetupInput = { haveChain: false, phoneChain: undefined, phone: null, focalKnown: undefined, cad: [] };
const card = (i: Partial<SetupInput>, key: string) => setupCards({ ...base, ...i }).find((c) => c.key === key)!;

describe("the Setup page's cards", () => {
  it("are Chain, Link, Calibrate and CAD, none done on a first visit", () => {
    const cards = setupCards(base);
    expect(cards.map((c) => c.label)).toEqual(["Chain", "Link", "Calibrate", "CAD"]);
    expect(cards.every((c) => !c.done)).toBe(true);
    expect(cards.map((c) => c.text)).toEqual([
      "Buy one, or print your own.",
      "Scan this code with the phone's Camera app and open the page.",
      "Pair your phone first.",
      "Pick the software you'll use. It decides which export buttons you see.",
    ]);
  });

  it("Chain: done by its button, or by the phone's calibrated chain, which says its pitch", () => {
    expect(card({ haveChain: true }, "chain")).toMatchObject({ done: true, text: "You have a chain. Calibrate it on your phone." });
    expect(card({ haveChain: true, phoneChain: { pitch_mm: 12.94 } }, "chain")).toMatchObject({ done: true, text: "From the phone · pitch 12.94 mm" });
    // The design's numbers are not a calibrated chain.
    expect(card({ phoneChain: null, phone: { device: "iPhone" } }, "chain").done).toBe(false);
  });

  it("Link: done once a phone has paired, named if it said", () => {
    expect(card({ phone: { device: "iPhone, Safari" } }, "link")).toMatchObject({ done: true, text: "Paired · iPhone, Safari" });
    expect(card({ phone: { device: "" } }, "link")).toMatchObject({ done: true, text: "Paired" });
  });

  it("Calibrate: waits for the phone, then for its chain and its focal length", () => {
    const phone = { device: "iPhone" };
    expect(card({ phone }, "calibrate")).toMatchObject({ done: false, text: "Finish on your phone." });
    expect(card({ phone, phoneChain: null, focalKnown: true }, "calibrate")).toMatchObject({ done: false, text: "Finish on your phone." });
    expect(card({ phone, phoneChain: { pitch_mm: 13.02 } }, "calibrate"))
      .toMatchObject({ done: false, text: "Chain set. Finish the focal length on your phone." });
    expect(card({ phone, phoneChain: { pitch_mm: 13.02 }, focalKnown: true }, "calibrate"))
      .toMatchObject({ done: true, text: "Pitch 13.02 mm · focal length set" });
    // Without a phone there's nothing to show, whatever is kept.
    expect(card({ phoneChain: { pitch_mm: 13 }, focalKnown: true }, "calibrate").text).toBe("Pair your phone first.");
  });

  it("CAD: done with at least one program, named in the list's order", () => {
    expect(card({ cad: ["fusion", "openscad"] }, "cad")).toMatchObject({ done: true, text: "Fusion, OpenSCAD" });
  });
});

describe("when it opens", () => {
  it("on load only until it has been closed once, and not for someone who already has curves", () => {
    expect(opensOnLoad(false, 0)).toBe(true);
    expect(opensOnLoad(true, 0)).toBe(false);
    expect(opensOnLoad(false, 3)).toBe(false);
    expect(showsHero(false)).toBe(true);
    expect(showsHero(true)).toBe(false);
  });

  it("scrolling down: a deliberate run of wheel steps, each over somewhere that can't scroll down itself", () => {
    const w = new WheelIntent();
    expect(w.step(40, 0, true)).toBe(false);
    expect(w.step(40, 50, true)).toBe(true);           // 80 px in one run
    expect(w.step(WHEEL_OPEN_PX - 1, 1000, true)).toBe(false);
    expect(w.step(10, 1600, true)).toBe(false);        // a pause starts a new run
    expect(w.step(100, 1700, false)).toBe(false);      // over the photo, or a list that scrolls: not ours
    expect(w.step(-100, 1750, true)).toBe(false);      // up never opens it
    expect(w.step(100, 1800, true)).toBe(true);
  });

  it("reads a wheel's lines and pages as pixels", () => {
    expect(wheelPixels(3, 0, 800)).toBe(3);
    expect(wheelPixels(3, 1, 800)).toBe(48);
    expect(wheelPixels(1, 2, 800)).toBe(800);
  });
});

describe("the CAD pick", () => {
  it("is kept in the programs' order, each once, unknown keys dropped", () => {
    expect(readPick("openscad,fusion,fusion,someday")).toEqual(["fusion", "openscad"]);
    expect(readPick(null)).toEqual([]);
    expect(writePick(["inkscape", "fusion"])).toBe("fusion,inkscape");
    expect(togglePick(["fusion"], "blender")).toEqual(["fusion", "blender"]);
    expect(togglePick(["fusion", "blender"], "fusion")).toEqual(["blender"]);
    expect(pickNames(["solidworks", "nx"])).toBe("SOLIDWORKS, NX");
  });

  it("names the ten programs today's help names", () => {
    expect(PROGRAMS.map((p) => p.name)).toEqual(
      ["Fusion", "Onshape", "FreeCAD", "Blender", "SOLIDWORKS", "AutoCAD", "NX", "Creo", "Inkscape", "OpenSCAD"]);
    expect(PROGRAMS.filter((p) => p.addon).map((p) => p.key)).toEqual(["fusion", "onshape", "freecad", "blender"]);
  });
});

describe("the hero's demo", () => {
  it("runs its four phases in order inside the loop", () => {
    expect(HERO_PHASES.at(-1)![1]).toBeLessThanOrEqual(HERO_LOOP_MS);
    expect([0, 3000, 5000, 7000, 9800].map((t) => heroPhase(t).phase)).toEqual([0, 1, 2, 3, -1]);
    expect(heroPhase(1300).progress).toBeCloseTo(0.5);
  });

  it("draws the pipe, then the curve and the sketch window", () => {
    expect(heroFrame(0)).toContain("--hero-obj");
    expect(heroFrame(0)).not.toContain("--curve");
    const still = heroFrame(HERO_STILL_MS);
    expect(still).toContain("var(--curve)");
    expect(still).toContain("PASTE FROM SPLINELINK");
    expect(still).not.toContain("--hero-obj");
  });
});

describe("the exports the pick shows", () => {
  it("Copy points, DXF and SVG always; a Copy as only with the program that pastes it", async () => {
    const { shownExports } = await import("./cad");
    expect(shownExports([])).toEqual(["copy-points", "dxf", "svg"]);
    expect(shownExports(["fusion", "solidworks"])).toEqual(["copy-points", "dxf", "svg"]);
    expect(shownExports(["openscad", "fusion"])).toEqual(["copy-points", "dxf", "svg", "copy-scad"]);
    expect(shownExports(["openscad", "inkscape"])).toEqual(["copy-points", "dxf", "svg", "copy-svg", "copy-scad"]);
  });
});
