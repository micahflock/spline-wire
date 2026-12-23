// The demo beside the page's opening words, on a first visit (opening.ts): the chain wrapped on a thing, lifted off,
// photographed, and its curve in CAD with the part made from it, as one shot (motion.ts) of four things in turn,
// drawn by drawn.ts.

import { drawnDemo } from "./drawn";
import { STEPS, STILL, T, clamp, ease } from "./motion";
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

/** How long the end of one thing's shot takes to turn into the next's start (motion.ts `out`), and a picked thing to
 * come over the one before, seconds. */
const TURN = 0.45, PICKED = 0.3;

/** Run the demo in `root` (opening.ts: the things' keys, the picture, its caption, its Pause key and the steps): each
 * thing in turn, or only the one picked. It goes at the screen's own rate, or evenly at 30 a second on a device that
 * can't keep that up. With reduced motion it stands still on the finished part until Play. What comes back stops it
 * for good. */
export function startHero(root: HTMLElement, reduced: boolean): () => void {
  const part = (s: string) => root.querySelector<HTMLElement>(`[data-hero="${s}"]`)!;
  const keys = [...root.querySelectorAll<HTMLButtonElement>("[data-thing]")], steps = [...part("steps").children] as HTMLElement[], hold = part("hold");
  const draw = drawnDemo(part("picture"));
  let thing = 0, next = 0, picked = false, t = reduced ? STILL : 0, named = -1;
  /** The picture a picked thing comes over, and for how long it has. */
  let left: { key: ThingKey; t: number } | null = null, since = 0;
  let playing = !reduced, seen = true, stopped = false, half = false, pace = new Pace(), frame = 0, last = 0;

  const show = () => {
    const now = { key: THINGS[thing]!.key, t, alone: next === thing }, turn = ease((t - T.end + TURN) / TURN);
    if (left) draw(left, { ...now, k: ease(since / PICKED) });
    else draw(now, next === thing ? undefined : { key: THINGS[next]!.key, t: 0, k: turn });
    if (named !== (turn < 0.5 ? thing : next)) name(turn < 0.5 ? thing : next);
    part("steps").style.setProperty("--o", String(1 - turn));
    let from = 0;
    STEPS.forEach(([, end], i) => {
      steps[i]!.className = t >= end ? "done" : t >= from ? "on" : "";
      steps[i]!.style.setProperty("--k", String(clamp((t - from) / (end - from))));
      from = end;
    });
  };
  const name = (i: number) => {
    named = i;
    part("makes").textContent = `${THINGS[i]!.name} → ${THINGS[i]!.makes}`;
    keys.forEach((k, j) => k.setAttribute("aria-pressed", String(i === j)));
  };
  const label = () => hold.textContent = playing ? "Pause" : "Play";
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
    }
    since += dt / 1000;
    if (since >= PICKED) left = null;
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
    // The one that is on stays and goes on; another comes over it, from its start.
    if (playing && i !== thing) {
      left = i === named ? null : { key: THINGS[named]!.key, t: named === thing ? t : 0 };
      [t, since] = [0, 0];
    }
    [thing, next, picked] = [i, i, true];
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
