// The demo beside the page's opening words, on a first visit (opening.ts): the chain wrapped on a thing, lifted off,
// photographed, and its curve in CAD with the part made from it, as one shot (motion.ts) of four things in turn,
// drawn by drawn.ts.

import { drawnDemo } from "./drawn";
import { STEPS, STILL, T, clamp } from "./motion";
import type { ThingKey } from "./things";

export const THINGS: readonly { key: ThingKey; name: string; makes: string }[] = [
  { key: "ukulele", name: "Ukulele", makes: "a stand" },
  { key: "dashboard", name: "Dashboard", makes: "a gauge pod" },
  { key: "banister", name: "Banister", makes: "a gate mount" },
  { key: "molding", name: "Molding", makes: "a matching piece" },
];

/** Watches how fast the demo runs, a couple of seconds at a time: a phone slows down as it gets warm. */
export class Pace {
  private frames = -5;                 // the first few carry the page's loading
  private ms = 0;
  /** One more picture, `dt` ms after the last: true when a stretch of them came at fewer than 45 a second. */
  slow(dt: number): boolean {
    if (++this.frames <= 0) return false;
    this.ms += dt;
    if (this.ms < 2000) return false;
    const each = this.ms / this.frames;
    this.frames = this.ms = 0;
    return each > 1000 / 45;
  }
}

/** Run the demo in `root` (opening.ts: the things' keys, the picture, its caption, its Pause key and the steps): each
 * thing in turn, or only the one picked. It goes at the screen's own rate, or evenly at 30 a second on a device that
 * can't keep that up. With reduced motion it stands still on the finished part until Play. What comes back stops it
 * for good. */
export function startHero(root: HTMLElement, reduced: boolean): () => void {
  const part = (s: string) => root.querySelector<HTMLElement>(`[data-hero="${s}"]`)!;
  const keys = [...root.querySelectorAll<HTMLButtonElement>("[data-thing]")], steps = [...part("steps").children] as HTMLElement[], hold = part("hold");
  const draw = drawnDemo(part("picture"));
  let thing = 0, next = 0, picked = false, t = reduced ? STILL : 0;
  let playing = !reduced, seen = true, stopped = false, half = false, pace = new Pace(), frame = 0, last = 0;

  const show = () => {
    draw(THINGS[thing]!.key, THINGS[next]!.key, t);
    let from = 0;
    STEPS.forEach(([, end], i) => {
      steps[i]!.className = t >= end ? "done" : t >= from ? "on" : "";
      steps[i]!.style.setProperty("--k", String(clamp((t - from) / (end - from))));
      from = end;
    });
  };
  const label = () => {
    part("makes").textContent = `${THINGS[thing]!.name} → ${THINGS[thing]!.makes}`;
    keys.forEach((k, i) => k.setAttribute("aria-pressed", String(i === thing)));
    hold.textContent = playing ? "Pause" : "Play";
  };
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    const dt = last ? now - last : 0;
    if (half && dt < 30 && last) return;
    last = now;
    t += Math.min(dt, 100) / 1000;
    next = t < T.fit || picked ? thing : (thing + 1) % THINGS.length;
    if (t >= T.end) {
      t %= T.end;
      thing = next;
      label();
    }
    show();
    if (dt && pace.slow(dt)) half = true;
  };
  const run = () => {
    cancelAnimationFrame(frame);
    last = 0;
    pace = new Pace();
    if (playing && seen && !stopped) frame = requestAnimationFrame(tick);
  };

  keys.forEach((k, i) => k.addEventListener("click", () => {
    [thing, next, picked] = [i, i, true];
    if (playing) t = 0;
    label();
    show();
  }));
  hold.addEventListener("click", () => {
    playing = !playing;
    if (playing && reduced && t === STILL) t = 0;
    label();
    run();
  });
  const watch = new IntersectionObserver((e) => {
    seen = e[e.length - 1]!.isIntersecting;
    run();
  });
  watch.observe(root);
  label();
  show();
  run();
  return () => {
    stopped = true;
    watch.disconnect();
    cancelAnimationFrame(frame);
  };
}
