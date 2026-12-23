// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { drawnDemo } from "./drawn";
import { T } from "./motion";
import { DRAW, type ThingKey } from "./things";

const keys = Object.keys(DRAW) as ThingKey[];
/** The demo at second t: the things' pictures on the page, and what a selector finds in the first. */
function at(key: ThingKey, times: readonly number[], next = key) {
  const box = document.createElement("div"), draw = drawnDemo(box);
  return times.map((t) => {
    draw(key, next, t);
    const layers = [...box.children].filter((e) => e.localName === "div" && (e as HTMLElement).style.display !== "none") as HTMLElement[];
    const found = layers[0]!.querySelector(".found")!, trace = found.parentElement!, svg = layers[0]!.querySelector("svg")!;
    return { box, layers, found, trace, svg };
  });
}
const shown = (e: Element) => e.getAttribute("visibility") === "visible" && Number(e.getAttribute("opacity"));

describe.each(keys)("the %s, drawn", (key) => {
  it("keeps the curve found in the photo as the sketch's: one line, shown throughout, where it was", () => {
    const steps = Array.from({ length: 30 }, (_, i) => T.photo - 0.3 + i * 0.05), box = document.createElement("div"), draw = drawnDemo(box);
    let last: { line: Element; x: number; y: number; w: number } | null = null;
    for (const t of steps) {
      draw(key, key, t);
      const lines = box.querySelectorAll(".found"), line = lines[0]!, trace = line.parentElement!;
      expect(lines).toHaveLength(1);
      expect(shown(trace), `at ${t.toFixed(2)} s`).toBe(1);
      const [x, y] = trace.getAttribute("transform")!.match(/-?[\d.]+(e-\d+)?/g)!.map(Number), v = line.closest("svg")!.getAttribute("viewBox")!.split(" ").map(Number);
      // Where it is in the picture, in parts of its width: a hundredth in a twentieth of a second at most.
      const now = { line, x: (x! - v[0]!) / v[2]!, y: (y! - v[1]!) / v[2]!, w: v[2]! };
      if (last) {
        expect(line).toBe(last.line);
        for (const k of ["x", "y"] as const) expect(Math.abs(now[k] - last[k]), `${k} at ${t.toFixed(2)} s`).toBeLessThan(0.03);
        expect(now.w / last.w).toBeLessThan(1.12);
      }
      last = now;
    }
  });

  it("draws nothing that isn't a number, all through", () => {
    for (const { box } of at(key, [0, 1, 2, 3, 4, 5, 6, 7, 7.8, 9, T.end - 0.01])) expect(box.innerHTML).not.toMatch(/NaN|undefined|Infinity/);
  });
});

it("one thing turns into the next: the next one's picture comes over it", () => {
  const [middle] = at("ukulele", [T.end - 0.2], "dashboard");
  expect(middle!.layers).toHaveLength(2);
  expect(Number(middle!.layers[1]!.style.opacity)).toBeGreaterThan(0.1);
  expect(at("ukulele", [5], "dashboard")[0]!.layers).toHaveLength(1);
});

it("what the drawings define has names of its own", () => {
  const box = document.createElement("div"), draw = drawnDemo(box);
  for (const k of keys) draw(k, k, 0);
  const ids = [...box.querySelectorAll("[id]")].map((e) => e.id), used = [...box.innerHTML.matchAll(/url\(#([\w-]+)\)/g)].map((m) => m[1]!);
  expect(new Set(ids).size).toBe(ids.length);
  expect(used.filter((u) => !ids.includes(u))).toEqual([]);
});
