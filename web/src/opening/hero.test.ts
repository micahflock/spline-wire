// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Pace, THINGS, startHero } from "./hero";
import type { LiveKey } from "./live";
import { STEPS, T } from "./motion";
import banister from "./scenes/banister.json";
import dashboard from "./scenes/dashboard.json";
import molding from "./scenes/molding.json";
import ukulele from "./scenes/ukulele.json";

/** Stands in for the 3D scene, which needs graphics: what it was asked to draw, and when it is there. */
const fake = vi.hoisted(() => ({
  drawn: [] as string[], stopped: 0, fails: false, lighter: true, lost: null as (() => void) | null, open: null as (() => void) | null,
}));
vi.mock("./live", () => ({
  Live: {
    open: async (_box: unknown, first: LiveKey, lost: () => void) => {
      await new Promise<void>((go) => fake.open = go);
      if (fake.fails) throw new Error("no graphics");
      fake.lost = lost;
      const there = new Set([first]);
      return {
        has: (k: LiveKey) => there.has(k), load: async (k: LiveKey) => void there.add(k), draw: (k: LiveKey, next: LiveKey) => void fake.drawn.push(`${k} ${next}`),
        lighter: () => fake.lighter && !(fake.lighter = false), stop: () => void fake.stopped++,
      };
    },
  },
}));

describe("the demo's things", () => {
  it("are named as their scenes are", () => {
    const scenes = { ukulele, dashboard, banister, molding };
    for (const t of THINGS) expect([t.name, t.makes]).toEqual([scenes[t.key].label, scenes[t.key].makes]);
    expect(THINGS).toHaveLength(4);
  });
});

describe("running it", () => {
  let now = 0, frames = new Map<number, FrameRequestCallback>(), id = 0, see: (on: boolean) => void = () => undefined, stop: () => void = () => undefined;
  beforeEach(() => {
    Object.assign(fake, { drawn: [], stopped: 0, fails: false, lighter: true, lost: null, open: null });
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
  const look = () => demo().dataset["look"];
  const run = (seconds: number, ms = 40) => {
    for (const end = now + seconds * 1000; now < end;) {
      now += ms;
      const due = [...frames.values()];
      frames.clear();
      due.forEach((f) => f(now));
    }
  };
  const settle = () => new Promise((r) => setTimeout(r));
  const ready = async () => {
    await vi.waitFor(() => expect(fake.open).not.toBeNull());
    fake.open!();
    await settle();
  };

  it("drawn alone: a thing's four steps, then the next thing's", () => {
    stop = startHero(demo(), false, false);
    expect(look()).toBe("drawn");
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

  it("drawn alone: a thing that is picked comes at once and stays", () => {
    stop = startHero(demo(), false, false);
    run(4);
    demo().querySelector<HTMLElement>('[data-thing="Molding"]')!.click();
    expect([part("makes").textContent, step()]).toEqual(["Molding → a matching piece", 0]);
    run(20);
    expect(part("makes").textContent).toBe("Molding → a matching piece");
  });

  it("live: takes over from the first picture, and goes on to the next thing", async () => {
    stop = startHero(demo(), false, true);
    run(1);
    expect(part("steps").children[0]!.getAttribute("style")).toContain("--k: 0");       // waiting
    await ready();
    expect(look()).toBe("live");
    run(9.5);
    await settle();
    expect(fake.drawn.at(-1)).toBe("ukulele dashboard");
    run(0.5);
    expect(part("makes").textContent).toBe("Dashboard → a gauge pod");
  });

  it("live, but late: the drawing runs, and the live one takes over where its next round begins", async () => {
    stop = startHero(demo(), false, true);
    run(5);
    await ready();
    expect([look(), step()]).toEqual(["drawn", 1]);
    await settle();
    run(8);
    expect([look(), part("makes").textContent]).toEqual(["live", "Dashboard → a gauge pod"]);
  });

  it("a thing that is picked comes at once and stays", async () => {
    stop = startHero(demo(), false, true);
    await ready();
    run(1);
    demo().querySelector<HTMLElement>('[data-thing="Banister"]')!.click();
    await settle();
    expect(part("makes").textContent).toBe("Banister → a gate mount");
    run(20);
    expect(fake.drawn.at(-1)).toBe("banister banister");
    expect(demo().querySelector('[aria-pressed="true"]')!.getAttribute("data-thing")).toBe("Banister");
  });

  it("falls back to the drawing if the live one fails, is too slow even with less work, or loses its graphics", async () => {
    fake.fails = true;
    stop = startHero(demo(), false, true);
    await ready();
    expect(look()).toBe("drawn");
    stop();

    Object.assign(fake, { fails: false, open: null });
    part("picture").innerHTML = "";
    stop = startHero(demo(), false, true);
    await ready();
    run(4, 90);
    expect([fake.lighter, look()]).toEqual([false, "live"]);                            // less work first
    run(4, 90);
    expect([fake.stopped, look()]).toEqual([1, "drawn"]);
    stop();

    fake.open = null;
    stop = startHero(demo(), false, true);
    await ready();
    fake.lost!();
    expect(look()).toBe("drawn");
  });

  it("stands still with reduced motion until Play, and Pause holds it", () => {
    stop = startHero(demo(), true, false);
    expect([frames.size, step(), part("hold").textContent]).toEqual([0, 3, "Play"]);
    part("hold").click();
    run(1);
    expect([step(), part("hold").textContent]).toEqual([0, "Pause"]);
    part("hold").click();
    expect(frames.size).toBe(0);
  });

  it("rests while it is out of sight, and is over once stopped", async () => {
    stop = startHero(demo(), false, true);
    await ready();
    see(false);
    expect(frames.size).toBe(0);
    see(true);
    expect(frames.size).toBe(1);
    stop();
    expect([frames.size, fake.stopped]).toEqual([0, 1]);
  });
});

it("a pace of 30 a second is fine, 20 is not, and the first pictures don't count", () => {
  const p = new Pace(), frames = (n: number, ms: number) => Array.from({ length: n }, () => p.slow(ms)).some(Boolean);
  expect(frames(5, 900)).toBe(false);
  expect(frames(200, 1000 / 30)).toBe(false);
  expect(frames(200, 1000 / 20)).toBe(true);
});
