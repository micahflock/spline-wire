// The comparison page: one player for the four looks, the subjects and the picks to copy.
import { drawn } from "./drawn.js";
import { live3d } from "./live3d.js";

const $ = (id) => document.getElementById(id);
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const [s, now, facts, bin] = await Promise.all([fetch("ukulele.json").then((r) => r.json()), fetch("now.json").then((r) => r.json()), fetch("facts.json").then((r) => r.json()),
  fetch("ukulele.bin").then((r) => r.arrayBuffer())]);
const T = s.times, ENDS = [T.hold, T.slide, T.photo, T.end], STEP = 1.8;

/** Today's demo as it is: a picture a step. */
function today(box, thing) {
  const d = make("div", { className: "now" });
  box.replaceChildren(d);
  let at = -1;
  return { ends: [STEP, STEP * 2, STEP * 3, STEP * 4], draw(t) { const i = Math.min(3, Math.floor(t / STEP)); if (i !== at) d.innerHTML = now[thing].frames[at = i]; }, stop() {} };
}
function film(box, name) {
  const v = make("video", { src: `${name}.mp4`, poster: `${name}.jpg`, muted: true, loop: true, playsInline: true, preload: "auto" });
  v.setAttribute("aria-label", `The chain measuring a ${name}`);
  box.replaceChildren(v);
  return { video: v, draw() {}, stop() { v.pause(); } };
}
const FILMS = facts.films.map((f) => f.name);
const LOOKS = [
  { name: "Today", things: now.map((n) => n.name), makes: (i) => now[i].makes, start: (i) => today($("stage"), i), says: () => "3 KB, a new picture every 1.8 s" },
  { name: "Drawn", things: [s.label], makes: () => s.makes, start: () => drawn($("stage"), s), says: () => `${facts.drawn} KB, sharp at any size` },
  { name: "Live 3D", things: [s.label], makes: () => s.makes, start: () => live3d($("stage"), s, bin), says: () => `${facts.live} KB, ${fps} frames a second on this device` },
  { name: "Film", things: facts.films.map((f) => f.label), makes: (i) => facts.films[i].makes, start: (i) => film($("stage"), FILMS[i]), says: (i) => `${facts.films[i].kb} KB, ${facts.films[i].size}` },
];
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
let look = 3, thing = 0, run = null, t = still ? 9 : 0, playing = !still, last = 0, fps = "…", frames = 0, since = 0, turn = 0;

const ends = () => run?.ends ?? ENDS, total = () => ends()[3];
async function open(l, i) {
  const mine = ++turn, part = run ? t / total() : 0;
  run?.stop();
  run = null;
  [look, thing] = [l, i];
  buttons();
  const r = await LOOKS[l].start(i);
  if (mine !== turn) return r.stop();
  run = r;
  t = part * total();
  if (r.video) { r.video.currentTime = t; if (playing) play(); }
  r.draw(t);
  readout();
}
function play() { run?.video?.play().catch(() => { playing = false; labels(); }); }
function buttons() {
  [...$("looks").children].forEach((b, i) => b.setAttribute("aria-pressed", i === look));
  $("things").replaceChildren(...LOOKS[look].things.map((n, i) => { const b = make("button", { type: "button", textContent: n, onclick: () => { t = 0; open(look, i); } }); b.setAttribute("aria-pressed", i === thing); return b; }));
  $("makes").textContent = `${LOOKS[look].things[thing]} → ${LOOKS[look].makes(thing)}`;
}
function labels() { $("pause").textContent = playing ? "Pause" : "Play"; }
function readout() { $("read").textContent = LOOKS[look].says(thing); }
$("looks").append(...LOOKS.map((l, i) => make("button", { type: "button", textContent: l.name, onclick: () => open(i, 0) })));
$("pause").onclick = () => { playing = !playing; labels(); if (run?.video) playing ? play() : run.video.pause(); };
$("small").onclick = () => { const on = $("demo").classList.toggle("small"); $("small").setAttribute("aria-pressed", on); };

function tick(ms) {
  const dt = Math.min(0.1, (ms - last) / 1000);
  last = ms;
  frames++;
  if (ms - since > 1000) { fps = Math.round(frames * 1000 / (ms - since)); [since, frames] = [ms, 0]; if (look === 2) readout(); }
  if (run) {
    if (run.video) t = run.video.currentTime;
    else if (playing) { t += dt; if (t >= total()) t %= total(); run.draw(t); }
    const e = ends();
    [...$("steps").children].forEach((x, i) => {
      const a = i ? e[i - 1] : 0, k = Math.min(1, Math.max(0, (t - a) / (e[i] - a)));
      x.style.setProperty("--k", k);
      x.className = k > 0 && k < 1 ? "on" : "";
    });
  }
  requestAnimationFrame(tick);
}
labels();
open(3, 0);
requestAnimationFrame(tick);

// ---- how they compare, the subjects, the picks ----------------------------------------------------------------------
$("cmp").append(...facts.compare.map((c) => make("article", { className: c.best ? "best" : "" }, make("h3", { textContent: c.name }), make("p", { textContent: c.says }),
  make("dl", {}, ...c.facts.flatMap(([a, b]) => [make("dt", { textContent: a }), make("dd", { textContent: b })])))));
const ANSWERS = ["Keep", "Maybe", "Drop"], picks = {};
function ask(name, options, chosen) {
  const f = make("fieldset", { className: "pick" });
  f.setAttribute("aria-label", name);
  picks[name] = chosen;
  f.append(...options.map((o) => { const i = make("input", { type: "radio", name, value: o, id: `${name}-${o}`.replaceAll(" ", "-"), checked: o === chosen, onchange: () => { picks[name] = o; write(); } }); return make("label", {}, i, o); }));
  return f;
}
$("cards").append(...facts.subjects.map((c) => {
  const pair = make("div", { className: "pair" });
  if (c.now !== undefined) for (const k of [0, 3]) pair.append(make("div", { innerHTML: now[c.now].frames[k] }));
  else for (const [k, alt] of [["wrap", `The chain pressed along the ${c.name.toLowerCase()}`], ["fit", `${c.makes}, fitted to the ${c.name.toLowerCase()}`]]) pair.append(make("img", { src: `${c.file}-${k}.jpg`, alt, loading: "lazy", width: 800, height: 450 }));
  return make("article", {}, pair, make("h3", { textContent: `${c.name} → ${c.makes}` }), make("p", { textContent: c.says }), ask(c.name, ANSWERS, c.pick));
}));
$("cmp").after(make("section", {}, make("h2", { textContent: "Which look" }), make("p", { textContent: "My recommendation is chosen; change it if you see it differently." }), ask("Look", ["Drawn", "Live 3D", "Film"], "Film")));
function write() { $("out").value = `Demo picks\n${Object.entries(picks).map(([k, v]) => `${k}: ${v}`).join("\n")}`; }
write();
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("out").value); $("copy").textContent = "Copied"; } catch { $("out").select(); $("copy").textContent = "Select and copy the text above"; }
  setTimeout(() => { $("copy").textContent = "Copy my picks"; }, 2500);
};
