import { describe, expect, it } from "vitest";
import { pasteStep, PROGRAMS, readPick, shownExports, togglePick, writePick } from "./cad";
import { cells, chainStep, firstToDo, phoneStep, showsHello, type ChainNow, type SetupInput } from "./setup";

const base: SetupInput = { chain: null, phone: null, lens: undefined, cad: [] };
const chain = (from: ChainNow["from"], pitch_mm = 12.94): ChainNow => ({ pitch_mm, half_width_mm: 4.44, from });
const phone = { device: "iPhone, Safari" };
const cell = (i: Partial<SetupInput>, key: string) => cells({ ...base, ...i }).find((c) => c.key === key)!;

describe("the strip under the tool", () => {
  it("is Chain, Phone and CAD, nothing set on a first visit", () => {
    expect(cells(base).map((c) => [c.label, c.text, c.state])).toEqual(
      [["Chain", "Not set", "todo"], ["Phone", "Not paired", "todo"], ["CAD", "Not picked", "todo"]]);
  });

  it("Chain: its pitch, wherever it is from; half done on the design's numbers, or measured here and not yet on the phone", () => {
    for (const from of ["phone", "card", "earlier"] as const) expect(cell({ chain: chain(from) }, "chain")).toMatchObject({ state: "done", text: "12.94 mm" });
    expect(cell({ chain: chain("design", 13), phone }, "chain")).toMatchObject({ state: "half", text: "13 mm · not calibrated" });
    expect(cell({ chain: chain("wizard"), phone }, "chain")).toMatchObject({ state: "half", text: "12.94 mm · not on the phone" });
    expect(cell({ chain: chain("wizard") }, "chain").state).toBe("done");            // the pairing code brings it along
  });

  it("Phone: its name and its lens; half done until the lens is known", () => {
    expect(cell({ phone, lens: { known: true, focal35: 26 } }, "phone")).toMatchObject({ state: "done", text: "iPhone · 26 mm lens", short: "iPhone" });
    expect(cell({ phone, lens: { known: true, focal35: 24.25 } }, "phone").text).toBe("iPhone · 24.3 mm lens");
    expect(cell({ phone, lens: { known: true, focal35: null } }, "phone")).toMatchObject({ state: "done", text: "iPhone · lens set" });
    expect(cell({ phone, lens: { known: false } }, "phone")).toMatchObject({ state: "half", text: "iPhone · lens not set", short: "Lens not set" });
    expect(cell({ phone }, "phone")).toMatchObject({ state: "half", text: "iPhone" });
    expect(cell({ phone: { device: "" }, lens: { known: true, focal35: 26 } }, "phone").text).toBe("Paired · 26 mm lens");
  });

  it("CAD: the programs picked, the first and how many more where there is no room", () => {
    expect(cell({ cad: ["fusion", "openscad", "nx"] }, "cad")).toMatchObject({ state: "done", text: "Fusion, OpenSCAD, NX", short: "Fusion +2" });
    expect(cell({ cad: ["fusion"] }, "cad").short).toBe("Fusion");
  });
});

describe("the step at the top of each column", () => {
  it("Chain: get one, then calibrate it, or send the phone the one measured here", () => {
    expect(chainStep(base)).toBe("get");
    expect(chainStep({ ...base, phone, chain: chain("design") })).toBe("calibrate");
    expect(chainStep({ ...base, phone, chain: chain("wizard") })).toBe("send");
    expect(chainStep({ ...base, chain: chain("wizard") })).toBeNull();
    expect(chainStep({ ...base, phone, chain: chain("phone") })).toBeNull();
  });

  it("Phone: pair it, then teach it its lens once it has said it knows none", () => {
    expect(phoneStep(base)).toBe("pair");
    expect(phoneStep({ ...base, phone })).toBeNull();
    expect(phoneStep({ ...base, phone, lens: { known: false } })).toBe("lens");
    expect(phoneStep({ ...base, phone, lens: { known: true, focal35: null } })).toBeNull();
  });

  it("a narrow window opens the first column with something left to do", () => {
    expect(firstToDo(cells(base))).toBe("chain");
    expect(firstToDo(cells({ ...base, phone, chain: chain("phone"), lens: { known: false } }))).toBe("phone");
    expect(firstToDo(cells({ chain: chain("phone"), phone, lens: { known: true, focal35: 26 }, cad: ["fusion"] }))).toBeNull();
  });
});

it("the opening words are there until there is a phone, a curve or a photo", () => {
  const none = { paired: false, curves: 0, draft: false };
  expect(showsHello(none)).toBe(true);
  for (const i of [{ paired: true }, { curves: 1 }, { draft: true }]) expect(showsHello({ ...none, ...i })).toBe(false);
});

describe("the CAD pick", () => {
  it("is kept in the programs' order, each once, unknown keys dropped", () => {
    expect(readPick("openscad,fusion,fusion,someday")).toEqual(["fusion", "openscad"]);
    expect(readPick(null)).toEqual([]);
    expect(writePick(["inkscape", "fusion"])).toBe("fusion,inkscape");
    expect(togglePick(["fusion"], "blender")).toEqual(["fusion", "blender"]);
    expect(togglePick(["fusion", "blender"], "fusion")).toEqual(["blender"]);
  });

  it("names the ten programs, those with an add-on of ours marked", () => {
    expect(PROGRAMS.map((p) => p.name)).toEqual(
      ["Fusion", "Onshape", "FreeCAD", "Blender", "SOLIDWORKS", "AutoCAD", "NX", "Creo", "Inkscape", "OpenSCAD"]);
    expect(PROGRAMS.filter((p) => p.addon).map((p) => p.key)).toEqual(["fusion", "onshape", "freecad", "blender"]);
  });

  it("says where the copied points go only for the one picked program that reads them", () => {
    expect(pasteStep([])).toBe("");
    expect(pasteStep(["solidworks"])).toBe("");
    expect(pasteStep(["fusion"])).toBe("In Fusion, choose Insert → Paste from splinelink.");
    expect(pasteStep(["freecad", "openscad"])).toBe("In FreeCAD, choose Edit → Paste from splinelink.");
    expect(pasteStep(["fusion", "blender"])).toBe("");
    for (const p of PROGRAMS) expect(pasteStep([p.key]) !== "", p.key).toBe(p.addon);
  });

  it("shows Copy points, DXF and SVG always; a Copy as only with the program that pastes it", () => {
    expect(shownExports([])).toEqual(["copy-points", "dxf", "svg"]);
    expect(shownExports(["fusion", "solidworks"])).toEqual(["copy-points", "dxf", "svg"]);
    expect(shownExports(["openscad", "fusion"])).toEqual(["copy-points", "dxf", "svg", "copy-scad"]);
    expect(shownExports(["openscad", "inkscape"])).toEqual(["copy-points", "dxf", "svg", "copy-svg", "copy-scad"]);
  });
});
