// The demo beside the page's opening words, on a first visit (opening.ts): the chain wrapped on a thing, lifted off,
// photographed, and its curve in CAD with the part made from it, as one shot (motion.ts) of four things in turn. It is
// live 3D (live.ts) or, where that can't run or would run badly, drawn (drawn.ts).
//
// The drawing is on the page at once and waits a moment on its first picture; the live one, loaded after the page,
// takes its place there, or where the next round begins if it comes later.

import type { Live, LiveKey } from "./live";
import { drawnDemo } from "./drawn";
import { SLOW_MS, STEPS, STILL, T, clamp } from "./motion";

export const THINGS: readonly { key: LiveKey; name: string; makes: string }[] = [
  { key: "ukulele", name: "Ukulele", makes: "a stand" },
  { key: "dashboard", name: "Dashboard", makes: "a gauge pod" },
  { key: "banister", name: "Banister", makes: "a gate mount" },
  { key: "molding", name: "Molding", makes: "a matching piece" },
];

/** How long the drawing waits on its first picture for the live one, ms. */
const WAIT_MS = 2500;

const askedFor = () => new URLSearchParams(location.search).get("demo");

/** Whether this device should try the live one: WebGL 2 on real graphics hardware, not asked to save data.
 * `?demo=live` and `?demo=drawn` decide it, for trying either anywhere. */
export function canLive(asked = askedFor()): boolean {
  if (asked === "drawn" || typeof DecompressionStream === "undefined") return false;
  if (asked !== "live" && (navigator as { connection?: { saveData?: boolean } }).connection?.saveData) return false;
  const gl = document.createElement("canvas").getContext("webgl2", { failIfMajorPerformanceCaveat: asked !== "live" });
  if (!gl) return false;
  // Chromium's own software drawing doesn't count as a caveat.
  const info = gl.getExtension("WEBGL_debug_renderer_info"), by = info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : "";
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return asked === "live" || !/swiftshader|llvmpipe|software|basic render/i.test(by);
}

/** Watches how fast it runs, a couple of seconds at a time: a phone slows down as it gets warm. */
export class Pace {
  private frames = -5;                 // the first few carry the loading
  private ms = 0;
  /** `limit`: a picture that takes longer is too slow, ms. */
  constructor(private readonly limit = SLOW_MS) {}
  /** One more picture, `dt` ms after the last: true when a stretch of them was too slow. */
  slow(dt: number): boolean {
    if (++this.frames <= 0) return false;
    this.ms += dt;
    if (this.ms < 2000) return false;
    const each = this.ms / this.frames;
    this.frames = this.ms = 0;
    return each > this.limit;
  }
}

/** The drawing goes at the screen's own rate, or evenly at 30 a second on a device that can't keep that up. */
const STEADY_MS = 1000 / 45;

const loaded = () => document.readyState === "complete" ? Promise.resolve() : new Promise((done) => addEventListener("load", done, { once: true }));

/** Run the demo in `root` (opening.ts: the things' keys, the picture, its caption, its Pause key and the steps): each
 * thing in turn, or only the one picked. With reduced motion it stands still on the finished part until Play. What
 * comes back stops it for good. */
export function startHero(root: HTMLElement, reduced: boolean, live3d = canLive()): () => void {
  const part = (s: string) => root.querySelector<HTMLElement>(`[data-hero="${s}"]`)!;
  const keys = [...root.querySelectorAll<HTMLButtonElement>("[data-thing]")], steps = [...part("steps").children] as HTMLElement[], hold = part("hold");
  const layer = () => part("picture").appendChild(document.createElement("div"));
  const drawn = drawnDemo(layer()), liveBox = layer();
  let live: Live | null = null, pace = new Pace(), onLive = false, half = false, stopped = false;
  let thing = 0, next = 0, picked = false, wanted: number | null = null, t = reduced ? STILL : 0;
  let playing = !reduced, seen = true, waiting = live3d && !reduced, frame = 0, last = 0, since = 0;

  const show = () => {
    (onLive ? live!.draw.bind(live) : drawn)(THINGS[thing]!.key, THINGS[next]!.key, t);
    let from = 0;
    STEPS.forEach(([, end], i) => {
      steps[i]!.className = t >= end ? "done" : t >= from ? "on" : "";
      steps[i]!.style.setProperty("--k", String(clamp((t - from) / (end - from))));
      from = end;
    });
  };
  const label = () => {
    part("makes").textContent = `${THINGS[thing]!.name} → ${THINGS[thing]!.makes}`;
    keys.forEach((k, i) => k.setAttribute("aria-pressed", String(i === (wanted ?? thing))));
    hold.textContent = playing ? "Pause" : "Play";
  };
  const start = (i: number) => {
    [thing, next, wanted] = [i, i, null];
    if (playing) t = 0;
    label();
    show();
  };
  const takeOver = () => {
    onLive = true;
    waiting = false;
    root.dataset["look"] = "live";
    pace = new Pace();
    show();
  };
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    const dt = last ? now - last : 0;
    if (!onLive && half && dt < 30 && last) return;
    last = now;
    since += dt;
    if (waiting && since < WAIT_MS) return;
    waiting = false;
    t += Math.min(dt, 100) / 1000;
    const after = picked ? thing : (thing + 1) % THINGS.length;
    if (t > T.hold) prepare(after);
    if (t < T.fit) next = thing;
    else if (!onLive || has(after)) next = after;
    if (t >= T.end) {
      t %= T.end;
      if (next !== thing) {
        thing = next;
        label();
      }
      if (!onLive && has(thing)) takeOver();
    }
    show();
    if (!dt || !pace.slow(dt)) return;
    if (!onLive) half = true;
    else if (askedFor() !== "live" && !live!.lighter()) flat();
  };
  const run = () => {
    cancelAnimationFrame(frame);
    last = 0;
    pace = new Pace(onLive ? SLOW_MS : STEADY_MS);
    if (playing && seen && !stopped) frame = requestAnimationFrame(tick);
  };
  /** The drawing alone. */
  const flat = () => {
    if (stopped) return;
    const was = live, from = onLive ? wanted ?? thing : thing;
    [live, onLive, waiting] = [null, false, false];
    was?.stop();
    root.dataset["look"] = "drawn";
    pace = new Pace(STEADY_MS);
    if (was) start(from);
  };
  const has = (i: number) => !!live?.has(THINGS[i]!.key);
  const asked = new Set<number>();
  const prepare = (i: number) => {
    if (!live || asked.has(i)) return;
    asked.add(i);
    live.load(THINGS[i]!.key).catch(() => undefined);         // not there in time: the one before plays again
  };
  const pick = async (i: number) => {
    [picked, waiting] = [true, false];
    if (!onLive) return start(i);                             // the live one takes over at its next round
    wanted = i;
    label();
    try {
      await live!.load(THINGS[i]!.key);
      if (wanted === i && live) start(i);
    } catch {
      if (wanted === i) wanted = null;
      label();
    }
  };
  const open = async () => {
    await loaded();
    const { Live } = await import("./live");
    if (stopped) return;
    const it = await Live.open(liveBox, THINGS[0]!.key, () => live && flat(), askedFor() === "live");
    if (stopped) return it.stop();
    live = it;
    if (waiting || (!playing && has(thing))) takeOver();
  };

  keys.forEach((k, i) => k.addEventListener("click", () => void pick(i)));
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
  root.dataset["look"] = "drawn";
  if (live3d) open().catch(flat);
  label();
  show();
  run();
  return () => {
    stopped = true;
    watch.disconnect();
    cancelAnimationFrame(frame);
    const was = live;
    live = null;
    was?.stop();
  };
}
