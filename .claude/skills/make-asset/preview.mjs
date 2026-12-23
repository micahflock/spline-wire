#!/usr/bin/env node
// Look at a drawing as the site shows it: PNGs at the widths, themes and scale asked for, and a check of its markup.
// Needs `npm ci` in web/ and Chromium (see `launch`). Writes only into --out.
//
//   node preview.mjs --out DIR [options] [FILE ...]
//
// What to draw, either or both:
//   FILE ...               .svg, .png, .webp, .jpg files, each a picture; an .html file, shown as it is
//   --module M --export E  E from a TypeScript or JavaScript module, run in the browser (so it may use the DOM):
//                          a function giving an SVG string or an element, called with each set of --args;
//                          or an array or object of strings or elements, each a picture
//   --args JSON            the sets: '[["mark"], [3]]' calls E("mark"), then E(3). Default: one call, no arguments
// How to show it:
//   --widths 858,390       the space the picture has on the page, CSS px (default 858,390); also the window's width
//   --themes light,dark    default light
//   --scale 2              device pixels to a CSS px
//   --bg COLOR             behind it; default var(--page). The pictures' own gray is #c9c9c5
//   --css FILE,FILE        the page's sheets; tokens.css (colors, fonts) is always there
//   --wrap HTML            what is round it on the page, {} where it goes: '<div class="pic">{}</div>'

import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "../../../web");
const fail = (why) => {
  console.error(why);
  process.exit(1);
};

let opts, files;
try {
  ({ values: opts, positionals: files } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: "string" }, module: { type: "string" }, export: { type: "string" }, args: { type: "string", default: "[[]]" },
      widths: { type: "string", default: "858,390" }, themes: { type: "string", default: "light" }, scale: { type: "string", default: "2" },
      bg: { type: "string", default: "var(--page)" }, css: { type: "string", default: "" }, wrap: { type: "string", default: "{}" },
    },
  }));
} catch (e) {
  fail(e.message);
}
const list = (s) => s.split(",").map((x) => x.trim()).filter(Boolean);
const widths = list(opts.widths).map(Number), themes = list(opts.themes), scale = Number(opts.scale);
if (!opts.out) fail("--out DIR is missing: the folder for the PNGs.");
if (!files.length && !opts.module) fail("Nothing to draw: give a file, or --module and --export.");
if (!!opts.module !== !!opts.export) fail("--module and --export go together.");
if (![...widths, scale].every((x) => x > 0)) fail("--widths and --scale are numbers above 0.");
if (!themes.every((t) => t === "light" || t === "dark")) fail("--themes: light, dark or both.");
if (!opts.wrap.includes("{}")) fail("--wrap needs {} where the picture goes.");
let args;
try {
  args = JSON.parse(opts.args);
} catch (e) {
  fail(`--args isn't JSON: ${e.message}`);
}
if (!Array.isArray(args) || !args.every(Array.isArray)) fail("--args is a list of lists, one for each call: '[[\"outside\", 10], [\"inside\", 10]]'.");
for (const f of [...files, ...list(opts.css), ...(opts.module ? [opts.module] : [])]) if (!existsSync(f)) fail(`No such file: ${f}`);
if (!existsSync(join(WEB, "node_modules"))) fail(`Run npm ci in ${WEB} first.`);

const need = createRequire(join(WEB, "package.json"));
const { build } = need("esbuild"), { chromium } = need("@playwright/test");
const FONTS = { ".woff2": "dataurl", ".webp": "dataurl", ".png": "dataurl", ".svg": "dataurl" };
/** Bundled in memory: nothing is written beside the source. */
const bundle = async (entry, more) => (await build({ entryPoints: [resolve(entry)], bundle: true, write: false, logLevel: "error", loader: FONTS,
  nodePaths: [join(WEB, "node_modules")], ...more })).outputFiles[0].text;

/** Playwright's own Chromium, else the one Claude's cloud machines come with. */
async function launch() {
  try {
    return await chromium.launch();
  } catch (e) {
    const theirs = "/opt/pw-browsers/chromium";
    if (existsSync(theirs)) return chromium.launch({ executablePath: theirs });
    throw e;
  }
}

/** In the page: the picture put where {} is. Gives what is wrong with its markup. */
function show({ markup, at }) {
  const slot = document.querySelector("[data-slot]");
  const made = markup ?? window.pictures[at];
  if (typeof made === "string") slot.outerHTML = made;
  else slot.replaceWith(made);
  const text = typeof made === "string" ? made : made.outerHTML, wrong = [];
  const bad = text.match(/[^\s"=]*="[^"]*(?:NaN|undefined|Infinity)[^"]*"/);
  if (bad) wrong.push(`a value that isn't a number: ${bad[0].slice(0, 120)}`);
  const strict = new DOMParser().parseFromString(text.replaceAll("&nbsp;", " "), "image/svg+xml").querySelector("parsererror");
  if (text.trimStart().startsWith("<svg") && strict) wrong.push(`not well formed (is a label unescaped?): ${strict.textContent.replace(/\s+/g, " ").slice(0, 200)}`);
  const ids = [...document.querySelectorAll("[id]")].map((e) => e.id);
  for (const id of new Set(ids.filter((x, i) => ids.indexOf(x) !== i))) wrong.push(`id="${id}" is there more than once`);
  for (const [, id] of text.matchAll(/(?:url\(|href=")#([^)"]+)/g)) if (!ids.includes(id)) wrong.push(`#${id} is used and isn't there`);
  const svg = document.querySelector(".case svg");        // a file's own: its page names it
  if (svg && markup === undefined && !svg.closest("[aria-hidden=true]") && !svg.hasAttribute("aria-label")) wrong.push("no aria-label, and not aria-hidden");
  return [...new Set(wrong)];
}

const MIME = { ".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg" };
const pictures = files.map((f) => {
  const ext = extname(f).toLowerCase(), name = basename(f, extname(f));
  if (ext === ".html") return { name, url: pathToFileURL(resolve(f)).href };
  if (ext === ".svg") return { name, markup: readFileSync(f, "utf8").replace(/^[\s\S]*?(?=<svg)/, "") };
  if (MIME[ext]) return { name, markup: `<img alt="" src="data:${MIME[ext]};base64,${readFileSync(f).toString("base64")}">` };
  return fail(`${f}: only .svg, .html, .png, .webp and .jpg.`);
});

const out = resolve(opts.out);
mkdirSync(out, { recursive: true });
const code = opts.module ? await bundle(opts.module, { format: "iife", globalName: "drawn", platform: "browser" }) : "";
const css = (await Promise.all([join(WEB, "src/styles/tokens.css"), ...list(opts.css)].map((f) => bundle(f)))).join("\n");
// The rules here weigh nothing (:where), so the page's own sheets win.
const frame = `<!doctype html><meta charset="utf-8"><style>${css}
body { margin: 0; } .case { background: ${opts.bg}; color: var(--ink); overflow: hidden; }
:where(.case svg, .case img) { display: block; width: 100%; height: auto; }</style><div class="case">${opts.wrap.replace("{}", "<i data-slot></i>")}</div>`;

const browser = await launch();
let failed = false;
const said = new Set();
const say = (name, why) => {
  failed = true;
  if (!said.has(name + why)) console.error(`${name}: ${why}`);
  said.add(name + why);
};
try {
  for (const theme of themes) {
    for (const width of widths) {
      const page = await browser.newPage({ viewport: { width, height: 600 }, deviceScaleFactor: scale, colorScheme: theme });
      const shoot = async (name, target, more) => {
        const path = join(out, `${name}-${width}${themes.length > 1 ? `-${theme}` : ""}.png`);
        await target.screenshot({ path, ...more });
        console.log(path);
      };
      const all = pictures.map((p) => ({ ...p }));
      if (code) {
        await page.setContent("<body></body>");
        await page.addScriptTag({ content: code });
        const n = await page.evaluate(([key, sets]) => {
          const made = window.drawn[key];
          if (made === undefined) throw new Error(`no export ${key}; the module has ${Object.keys(window.drawn).join(", ")}`);
          return typeof made === "function" ? sets.length : Object.keys(made).length;
        }, [opts.export, args]).catch((e) => fail(e.message.split("\n")[0]));
        for (let i = 0; i < n; i++) all.push({ name: `${opts.export}-${i}`, at: i });
      }
      for (const p of all) {
        if (p.url) {
          await page.goto(p.url);
          await shoot(p.name, page, { fullPage: true });
          continue;
        }
        // Each picture alone on its page, so that one's ids can't answer for another's.
        await page.setContent(frame);
        if (p.at !== undefined) {
          await page.addScriptTag({ content: code });
          await page.evaluate(([key, sets]) => {
            const made = window.drawn[key];
            window.pictures = typeof made === "function" ? sets.map((s) => made(...s)) : Object.values(made);
          }, [opts.export, args]);
        }
        for (const why of await page.evaluate(show, { markup: p.markup, at: p.at })) say(p.name, why);
        await page.evaluate(() => document.fonts.ready);
        await shoot(p.name, page.locator(".case"));
      }
      await page.close();
    }
  }
} finally {
  await browser.close();
}
if (failed) process.exitCode = 1;
