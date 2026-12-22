// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SNAP } from "../drawing/test-looks";
import { HERO_CHAIN, HERO_PINS, HERO_STEPS, THINGS, heroFrames, layChain, startHero } from "./hero";

describe("the demo's things", () => {
  it("are the five, each with what is made to fit it", () => {
    expect(THINGS.map((t) => `${t.name}: ${t.makes}`)).toEqual(
      ["Shoulder: armour", "Dashboard: a gauge pod", "Canoe: a drink holder", "Forearm: a brace", "Moulding: a matching piece"]);
  });

  it("are drawn with the snap-fit chain as it is", () => {
    expect(HERO_CHAIN).toEqual(SNAP);
  });

  it.each(THINGS.map((t) => [t.name, t] as const))("%s: the whole chain lies along it, a pitch a link, in the picture, no sharper than it bends", (_name, t) => {
    const { pins, touch } = layChain(t.edge, t.from);
    expect(pins).toHaveLength(HERO_PINS);
    const heading: number[] = [];
    for (let i = 1; i < pins.length; i++) {
      const [a, b] = [pins[i - 1]!, pins[i]!];
      expect(Math.abs(Math.hypot(b[0] - a[0], b[1] - a[1]) - HERO_CHAIN.pitch_mm)).toBeLessThan(0.05);
      heading.push(Math.atan2(b[1] - a[1], b[0] - a[0]));
    }
    for (let i = 1; i < heading.length; i++) {
      const turn = Math.abs(Math.atan2(Math.sin(heading[i]! - heading[i - 1]!), Math.cos(heading[i]! - heading[i - 1]!))) * 180 / Math.PI;
      expect(turn).toBeLessThan(60);
    }
    pins.forEach((p, i) => expect(Math.hypot(p[0] - touch[i]![0], p[1] - touch[i]![1])).toBeCloseTo(HERO_CHAIN.half_width_mm, 1));
    const [x, y, w, h] = t.view ?? [0, 0, 196, 110];
    for (const [px, py] of pins) {
      expect(px - 5.2).toBeGreaterThanOrEqual(x);
      expect(px + 5.2).toBeLessThanOrEqual(x + w);
      expect(py - 5.2).toBeGreaterThanOrEqual(y);
      expect(py + 5.2).toBeLessThanOrEqual(y + h);
    }
  });

  it.each(THINGS.map((t) => [t.name, t] as const))("%s: the curve from the photograph on, and the thing faded behind the sketch", (_name, t) => {
    const [wrap, lift, photo, cad] = heroFrames(t);
    for (const s of [wrap, lift]) expect(s).not.toContain("--curve");
    for (const s of [photo, cad]) expect(s).toContain("--curve");
    expect(photo!.match(/stroke="var\(--link\)"/g)).toHaveLength(HERO_PINS);
    expect(cad).toContain('class="ghost"');
    for (const s of [wrap, lift, photo, cad]) expect(s).not.toMatch(/NaN|undefined/);
  });
});

describe("running it", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    document.body.innerHTML = `<div id="demo">${THINGS.map((t) => `<button data-thing="${t.name}"></button>`).join("")}<div data-hero="picture"></div>
      <span data-hero="makes"></span><div data-hero="steps">${HERO_STEPS.map(() => "<span></span>").join("")}</div></div>`;
    return () => vi.useRealTimers();
  });
  const demo = () => document.getElementById("demo")!;
  const makes = () => demo().querySelector('[data-hero="makes"]')!.textContent;
  const on = () => [...demo().querySelector('[data-hero="steps"]')!.children].findIndex((s) => s.className === "on");

  it("goes through the four steps of each thing in turn; one that is picked stays", () => {
    startHero(demo(), false);
    expect([makes(), on()]).toEqual(["Shoulder → armour", 0]);
    vi.advanceTimersByTime(3 * 1800);
    expect([makes(), on()]).toEqual(["Shoulder → armour", 3]);
    vi.advanceTimersByTime(1800);
    expect([makes(), on()]).toEqual(["Dashboard → a gauge pod", 0]);
    demo().querySelector<HTMLElement>('[data-thing="Forearm"]')!.click();
    vi.advanceTimersByTime(4 * 1800);
    expect([makes(), on()]).toEqual(["Forearm → a brace", 0]);
  });

  it("stands still at the sketch with reduced motion, and stops once it has left the page", () => {
    startHero(demo(), true);
    expect(on()).toBe(3);
    expect(vi.getTimerCount()).toBe(0);
    startHero(demo(), false);
    expect(vi.getTimerCount()).toBe(1);
    document.body.innerHTML = "";
    vi.advanceTimersByTime(1800);
    expect(vi.getTimerCount()).toBe(0);
  });
});
