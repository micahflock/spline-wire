// @vitest-environment happy-dom
// The CAD pick's chips (cad-pick.ts), drawn in a DOM: each program's key pressed as picked, a click storing the
// pick and drawing the page again, and only a program just picked opening its steps. cad-pick.ts imports the page's
// state, which reads the page's elements and address: replaced here by a store and a redraw.
import { describe, expect, it, vi } from "vitest";

const { MemoryStore } = await import("../relay/store");
const store = new MemoryStore();
const refresh = vi.fn();
vi.mock("./state", () => ({ CAD_KEY: "cad", store, refresh }));

const { cadChips, cadPick, onPicked } = await import("./cad-pick");
const { render } = await import("../ui/html");

describe("the CAD pick", () => {
  it("draws every program, pressed as picked; a click picks or unpicks it, and one just picked opens its steps", () => {
    const shown: string[] = [];
    onPicked((key) => shown.push(key));
    const box = document.createElement("div");
    const draw = () => render(cadChips(cadPick()), box);
    refresh.mockImplementation(draw);
    draw();
    const chip = (key: string) => box.querySelector<HTMLButtonElement>(`.chip[data-prog="${key}"]`)!;
    expect(box.querySelectorAll(".chip")).toHaveLength(10);
    expect([...box.querySelectorAll(".chip")].map((c) => c.textContent)).toEqual(
      ["Fusion", "Onshape", "FreeCAD", "Blender", "SOLIDWORKS", "AutoCAD", "NX", "Creo", "Inkscape", "OpenSCAD"]);
    expect(box.querySelectorAll('.chip[aria-pressed="true"]')).toHaveLength(0);

    chip("openscad").click();
    chip("fusion").click();
    expect(store.get("cad")).toBe("fusion,openscad");          // in the programs' order
    expect(chip("fusion").getAttribute("aria-pressed")).toBe("true");
    expect(chip("openscad").getAttribute("aria-pressed")).toBe("true");
    expect(shown).toEqual(["openscad", "fusion"]);
    expect(refresh).toHaveBeenCalledTimes(2);

    chip("fusion").click();                                    // unpicked: nothing opens
    expect(store.get("cad")).toBe("openscad");
    expect(chip("fusion").getAttribute("aria-pressed")).toBe("false");
    expect(shown).toEqual(["openscad", "fusion"]);
  });
});
