// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { drawnDemo } from "./drawn";
import { T, ease } from "./motion";
import { DRAW, type ThingKey } from "./things";

const keys = Object.keys(DRAW) as ThingKey[];
type Draw = ReturnType<typeof drawnDemo>;
const demo = () => {
  const box = document.createElement("div");
  return { box, draw: drawnDemo(box) };
};
const layers = (box: Element) => [...box.children].filter((e) => e.localName === "div" && (e as HTMLElement).style.display !== "none") as HTMLElement[];
const opacity = (e: Element) => e.getAttribute("visibility") === "hidden" ? 0 : Number(e.getAttribute("opacity") ?? 1);

/** Everything in a thing's picture as it is on the screen: where its own origin is (a circle's: its middle), in
 * hundredths of the picture's width, and how much of it is seen (what lies under the paper isn't, once that is there). */
function seen(layer: Element): Map<Element, { x: number; y: number; o: number }> {
  const out = new Map<Element, { x: number; y: number; o: number }>();
  for (const svg of layer.querySelectorAll(":scope > svg")) {
    const [x0, y0, w] = svg.getAttribute("viewBox")!.split(" ").map(Number) as [number, number, number], paper = [...svg.children].find((g) => g.querySelector(":scope > .grid"));
    const walk = (e: Element, x: number, y: number, o: number) => {
      if (e.localName === "defs" || e.localName.endsWith("Gradient")) return;
      const m = e.getAttribute("transform")?.match(/^translate\((\S+) (\S+)\)$/), at = (k: string) => Number(e.getAttribute(k) ?? 0);
      if (m) [x, y] = [x + Number(m[1]), y + Number(m[2])];
      o *= opacity(e);
      out.set(e, { x: (x + at("cx") - x0) / w * 100, y: (y + at("cy") - y0) / w * 100, o });
      for (const c of e.children) walk(c, x, y, o);
    };
    let under = !!paper;
    for (const g of svg.children) {
      if (g === paper) under = false;
      walk(g, 0, 0, opacity(svg) * (under ? 1 - opacity(paper!) : 1));
    }
  }
  return out;
}

/** What jumps from one picture to the next at 60 a second: a place that changes otherwise than it did just before and
 * does just after, by more than half a hundredth of the width; and so what is seen of a thing, by more than a sixth. */
function jumps(draw: Draw, box: Element, pictures: readonly Parameters<Draw>[]): string[] {
  const bad = new Set<string>(), all = pictures.map((p) => {
    draw(...p);
    return seen(layers(box)[0]!);
  });
  for (let i = 1; i < all.length; i++) for (const [e, b] of all[i]!) {
    if (e.localName === "g") continue;                                                  // what is in it is looked at
    const a = all[i - 1]!.get(e), z = all[i - 2]?.get(e) ?? a, q = all[i + 1]?.get(e) ?? b;
    if (!a || !z) continue;
    const name = `${e.parentElement!.localName} > ${e.localName} at ${(i / 60).toFixed(2)} s`;
    if (Math.min(Math.abs(b.o - 2 * a.o + z.o), Math.abs(q.o - 2 * b.o + a.o)) > 0.17) bad.add(`${name}: ${a.o.toFixed(2)} to ${b.o.toFixed(2)} of it seen`);
    if (Math.min(a.o, b.o) < 0.02) continue;
    const v = [b.x - a.x, b.y - a.y], off = (u: number[]) => Math.hypot(v[0]! - u[0]!, v[1]! - u[1]!);
    if (Math.min(off([a.x - z.x, a.y - z.y]), off([q.x - b.x, q.y - b.y])) > 0.5) bad.add(`${name}: moves ${Math.hypot(v[0]!, v[1]!).toFixed(1)} % at once`);
  }
  return [...bad];
}
const FRAMES = Math.round(T.end * 60);

describe.each(keys)("the %s, drawn", (key) => {
  it("moves and fades all through, and back to its start: nothing jumps, nothing pops up", () => {
    const { box, draw } = demo();
    expect(jumps(draw, box, Array.from({ length: FRAMES + 30 }, (_, i) => [{ key, t: (i % FRAMES) / 60, alone: true }]))).toEqual([]);
  });

  it("keeps the curve found in the photo as the sketch's: one line, wholly there, on paper that goes with it", () => {
    const { box, draw } = demo(), all = (t: number) => {
      draw({ key, t });
      const lines = box.querySelectorAll(".found");
      expect(lines).toHaveLength(1);
      const s = seen(layers(box)[0]!), line = s.get(lines[0]!)!, sheet = box.querySelector(".grid")!, grid = { ...s.get(sheet)!, half: 400 / Number(sheet.closest("svg")!.getAttribute("viewBox")!.split(" ")[2]) * 100 };
      expect(line.o, `at ${t.toFixed(2)} s`).toBe(1);
      expect([grid.x, grid.y], `at ${t.toFixed(2)} s`).toEqual([line.x, line.y]);
      expect(Math.max(grid.x - grid.half, grid.y - grid.half), "the grid goes past the picture's edges").toBeLessThan(0);
      expect(grid.x + grid.half).toBeGreaterThan(100);
      return lines[0];
    };
    const line = all(T.photo - 0.3);
    for (let t = T.photo - 0.25; t < T.extrude; t += 0.05) expect(all(t)).toBe(line);
  });

  it("finds the pins and draws the line from left to right", () => {
    const { box, draw } = demo();
    for (const t of [4.45, 4.6, 4.75]) {
      draw({ key, t });
      const rings = [...layers(box)[0]!.querySelectorAll("svg:last-of-type circle")].map((c) => ({ x: Number(c.getAttribute("cx")), o: opacity(c) })).sort((a, b) => a.x - b.x);
      expect(rings.length).toBeGreaterThan(10);
      expect(rings[0]!.o).toBeGreaterThan(rings[rings.length - 1]!.o);
      rings.slice(1).forEach((r, i) => expect(r.o).toBeLessThanOrEqual(rings[i]!.o));
    }
    const x = box.querySelector(".found")!.getAttribute("d")!.slice(1).split("L").map((p) => Number(p.split(" ")[0]));
    expect(x[0]).toBeLessThan(x[x.length - 1]! - 50);
  });

  it("draws nothing that isn't a number, all through", () => {
    const { box, draw } = demo();
    for (const t of [0, 1, 2, 3, 4, 5, 6, 7, 7.8, 9, T.end - 0.01]) {
      draw({ key, t });
      expect(box.innerHTML).not.toMatch(/NaN|undefined|Infinity/);
    }
  });

  it("asks nothing of the browser while it stands still", async () => {
    const { box, draw } = demo();
    draw({ key, t: T.fit + 0.2 });
    let changes = 0;
    const watch = new MutationObserver((m) => { changes += m.length; });
    watch.observe(box, { attributes: true, childList: true, subtree: true });
    for (let i = 1; i < 30; i++) draw({ key, t: T.fit + 0.2 + i / 60 });
    await new Promise((r) => setTimeout(r));
    expect(changes).toBe(0);
    draw({ key, t: 1 });
    await new Promise((r) => setTimeout(r));
    expect(changes).toBeGreaterThan(0);
    watch.disconnect();
  });
});

it("one thing turns into the next: the next one's picture comes over it, made ready before", () => {
  const { box, draw } = demo(), over = (k: number) => {
    draw({ key: "ukulele", t: T.end - 0.2 }, { key: "dashboard", t: 0, k });
    return layers(box).map((l) => Number(l.style.opacity));
  };
  expect([over(0), over(ease(0.4)), over(1)]).toEqual([[1, 0], [1, ease(0.4)], [1, 1]]);
  // The next one's start then stands alone, just as it was over the last.
  const was = layers(box)[1]!.innerHTML;
  draw({ key: "dashboard", t: 0 });
  expect(layers(box).map((l) => l.innerHTML)).toEqual([was]);
});

it("what the drawings define has names of its own", () => {
  const { box, draw } = demo();
  for (const key of keys) draw({ key, t: 0 });
  const ids = [...box.querySelectorAll("[id]")].map((e) => e.id), used = [...box.innerHTML.matchAll(/(?:url\(|href=")#([\w-]+)/g)].map((m) => m[1]!);
  expect(new Set(ids).size).toBe(ids.length);
  expect(used.filter((u) => !ids.includes(u))).toEqual([]);
});
