// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Pace, THINGS, startHero } from "./hero";
import { STEPS, T } from "./motion";
import { DRAW } from "./things";

it("the demo has every thing that is drawn, once", () => {
  expect(THINGS.map((t) => t.key).sort()).toEqual(Object.keys(DRAW).sort());
});

describe("running it", () => {
  let now = 0, frames = new Map<number, FrameRequestCallback>(), id = 0, see: (on: boolean) => void = () => undefined, stop: () => void = () => undefined;
  beforeEach(() => {
    [now, id, frames] = [1000, 0, new Map()];
    vi.stubGlobal("requestAnimationFrame", (f: FrameRequestCallback) => (frames.set(++id, f), id));
    vi.stubGlobal("cancelAnimationFrame", (i: number) => frames.delete(i));
    vi.stubGlobal("IntersectionObserver", class {
      constructor(f: (e: { isIntersecting: boolean }[]) => void) { see = (on) => f([{ isIntersecting: on }]); }
      observe() {}
      disconnect() {}
    });
    document.body.innerHTML = `<div id="demo">${THINGS.map((t) => `<button data-thing="${t.name}"></button>`).join("")}<div data-hero="picture"></div>
      <span data-hero="makes"></span><button data-hero="hold"></button><div data-hero="steps">${STEPS.map(() => "<span></span>").join("")}</div></div>`;
  });
  afterEach(() => {
    stop();
    vi.unstubAllGlobals();
  });
  const demo = () => document.getElementById("demo")!;
  const part = (s: string) => demo().querySelector<HTMLElement>(`[data-hero="${s}"]`)!;
  const step = () => [...part("steps").children].findIndex((s) => s.className === "on");
  const run = (seconds: number, ms = 40) => {
    for (const end = now + seconds * 1000; now < end;) {
      now += ms;
      const due = [...frames.values()];
      frames.clear();
      due.forEach((f) => f(now));
    }
  };

  it("a thing's four steps, then the next thing's", () => {
    stop = startHero(demo(), false);
    expect([part("makes").textContent, step()]).toEqual(["Ukulele → a stand", 0]);
    run(3);
    expect(step()).toBe(1);
    run(2);
    expect(step()).toBe(2);
    run(2);
    expect(step()).toBe(3);
    run(3);
    expect([part("makes").textContent, step()]).toEqual(["Dashboard → a gauge pod", 0]);
    run(3 * T.end);
    expect(part("makes").textContent).toBe("Ukulele → a stand");
    expect(part("picture").innerHTML).not.toMatch(/NaN|undefined/);
  });

  it("a thing that is picked comes at once and stays", () => {
    stop = startHero(demo(), false);
    run(4);
    demo().querySelector<HTMLElement>('[data-thing="Molding"]')!.click();
    expect([part("makes").textContent, step()]).toEqual(["Molding → a matching piece", 0]);
    run(20);
    expect(part("makes").textContent).toBe("Molding → a matching piece");
  });

  it("on a slow device, goes evenly at 30 a second", () => {
    stop = startHero(demo(), false);
    const picture = part("picture"), pictures = (seconds: number, ms: number) => {
      let n = 0, was = "";
      for (let i = 0; i < seconds * 1000 / ms; i++) {
        run(ms / 1000, ms);
        const is = [...picture.querySelectorAll("svg[viewBox]")].map((e) => e.outerHTML).join("");
        if (is !== was) n++;
        was = is;
      }
      return n / seconds;
    };
    demo().querySelector<HTMLElement>('[data-thing="Banister"]')!.click();
    expect(pictures(1.5, 1000 / 60)).toBeGreaterThan(50);
    run(3, 40);                                                                         // it falls behind
    demo().querySelector<HTMLElement>('[data-thing="Banister"]')!.click();
    expect(pictures(1.5, 1000 / 60)).toBeLessThan(32);
  });

  it("stands still with reduced motion until Play, and Pause holds it", () => {
    stop = startHero(demo(), true);
    expect([frames.size, step(), part("hold").textContent]).toEqual([0, 3, "Play"]);
    part("hold").click();
    run(1);
    expect([step(), part("hold").textContent]).toEqual([0, "Pause"]);
    part("hold").click();
    expect(frames.size).toBe(0);
  });

  it("rests while it is out of sight, and is over once stopped", () => {
    stop = startHero(demo(), false);
    see(false);
    expect(frames.size).toBe(0);
    see(true);
    expect(frames.size).toBe(1);
    stop();
    expect(frames.size).toBe(0);
    see(true);
    expect(frames.size).toBe(0);
  });
});

it("a pace of 60 a second is kept, 40 is not, and the first pictures don't count", () => {
  const p = new Pace(), frames = (n: number, ms: number) => Array.from({ length: n }, () => p.slow(ms)).some(Boolean);
  expect(frames(5, 900)).toBe(false);
  expect(frames(300, 1000 / 60)).toBe(false);
  expect(frames(200, 1000 / 40)).toBe(true);
});
