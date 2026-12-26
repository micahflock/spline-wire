---
name: make-asset
description: Make or replace a picture in this repo, from the request to a checked file in the right place. Use for any illustration on the site's pages, a drawing of a part, a tool or the chain, a render of the chain, a figure for the docs or README, or an icon; and when asked to make an existing graphic better looking or more realistic.
---

# Make an asset

Paths are from the repo's root. `preview.mjs` and `facets.py` are in this skill's folder.

## 1. Find what makes it

Most pictures here are made by code. Change the maker, not its output.

| Picture | Made by | To change it |
|---|---|---|
| The chain on the pages (header strip, thumbnails, plots) | `web/src/drawing/chain-art.ts`, from the chain preset's numbers | Edit it. It is drawn very small in places: keep it plain, and draw a detailed chain in the picture that needs one |
| The calibration wizard's drawings | `web/src/calibrate/jaws.ts`, one SVG string a step (the chain, and where the jaws go), and `calipers.ts`, the calipers in mm | Edit them |
| The opening's four things and the chain on them | `web/src/opening/things.ts` (each drawn once, in mm), `drawn.ts` | Edit them. Their edges are `scenes/*.json`, written by `uv run python experiments/demo_video/export_web.py`: never edit those by hand |
| Phone page tiles and strip; the curve's drawing; QR codes | `web/src/phone/drawings.ts`; `web/src/desktop/plot.ts`; `web/src/desktop/qr.ts` | Edit them |
| Renders of the parts on `/print/` and `/buy/` | `experiments/site_renders.py`, from `models/`, into `web/src/print/img/` and `web/src/pages/img/` | See *Renders*, below |
| Every icon (favicons, add-in buttons, stores) | `brand/logo.svg` and `brand/logo-dark.svg`, by `npm run icons` in `web/` | Replace the two masters, run it, commit what changed (`brand/README.md`). The Paste icon is drawn in `web/scripts/icons.ts` |
| `web/public/models/`, `chains.json`, the zips | `npm run assets` in `web/` | Not in git: change `models/`, `data/` or the add-on |
| Figures in `docs/img/` | Two have a script: `environments.jpg` (`experiments/contact_sheet.py`) and `fiducials-printed.png` (`experiments/fiducial_study.py --figure`) | Run the script |

For a new picture on a page, prefer an SVG string from a pure TypeScript function: sharp at any size, light, tested
without a browser, and able to follow what the person enters. Put it beside the page that shows it. Use webp for a
photograph or a true 3D render.

The owner plans to replace the renders with photographs (`docs/open-items.md`, *Before launch*). Never pass a render or a drawing off
as a photograph, or make up a number that a picture shows; what is missing is marked `PLACEHOLDER` in the code.

## 2. Get the facts before drawing

- **The chain:** `data/chain-snap.yaml` and `docs/snap-chain.md`. The shape itself, seen from any side, with each face's
  outline in mm, in about two seconds:

  ```bash
  uv run python .claude/skills/make-asset/facets.py --out out/facets --view top      # also front, left, bottom ...
  uv run --with cadquery-ocp python experiments/snap_link_geometry.py                # radii by height (downloads ~200 MB)
  ```

  The links snap together only folded, the next link's pin pointing into the opening of the hook with its arm straight behind
  (`docs/snap-chain.md`, *Snapping together*): don't show two links in a straight line about to join.
  Draw from the untilted reference link. `3DP_Link_Ver_MF_deskew.step` is tilted 1° for the printer and looks twisted.
- **Something else** (a tool, a phone, an object): find the maker's dimension drawing or data sheet and read lengths off
  it against one known length. If no source is found, say so and ask for one or call the drawing approximate.
- **Another maker's product is a reference for its form only.** Leave out its name, logo, model number and any of its
  trade marks, and don't imitate them with a lookalike. A plain description ("DIGITAL CALIPER") can go where the name was.
  `TRADEMARKS.md` covers splinelink's own mark.
- Look at the picture being replaced, and at where it appears, before changing it. Keep what it teaches: which edges
  touch, what is counted, what is typed.

## 3. Draw

1. Write the object in millimeters, y down, from an origin that means something (the first pin, a jaw's face). Give each
   number its place: `const BEAM = 16`, or a comment.
2. Place it with one `translate(...) scale(...)`. True scale first; if something has to be out of scale, keep the parts that
   touch exact and say in a comment what gives.
3. Shade with a few gradients and thin edge lines. Draw in this order: shadow, far parts, near parts, highlights, marks.
4. Round the numbers (`Math.round(x * 100) / 100`), and draw repeats with `<use>`: the string is rebuilt on each keystroke
   in some views.
5. The same input gives the same picture. For irregular detail use a seeded sequence (`dice` in `things.ts`), not
   `Math.random`.

House rules:

- **One color, one job** (`web/src/styles/tokens.css`): orange (`#ff5a14`, `--cap`) only for the
  one main action (D39), and in a picture for the one place to act, such as the faces of the jaws that touch; blue
  (`--curve`) only for the measured curve; green (`--link`) for paired and done (`docs/web-build.md`, *The look of the pages*).
  Don't use them as decoration.
- **Fixed or themed:** a picture of a real thing keeps fixed colors in both themes and sits on the pictures' gray,
  `#c9c9c5` (`.pic`, `.wizard .draw`). A diagram that is part of the page uses the variables (`--ink`, `--rule-2`,
  `--ca-link`, `--ca-mark`), which change in dark mode.
- **Light comes from the upper left;** shadows fall to the lower right.
- **Blur only shadows.** Put an SVG filter on a separate shadow shape, never on the artwork: what is filtered is turned into
  pixels first and can come out soft.
- **Ids are page-wide.** Prefix gradient, clip and filter ids for the picture (`d-` is the opening's, so take another).
- **Content security policy** (`web/vite.config.ts`, `securityHeaders`): no scripts or handlers in the SVG, nothing from
  another site, no fonts but the page's. Inline `style` is allowed.
- **Escape every string** put into markup with `esc` (`web/src/ui/dom.ts`): `unsafeSVG` and `innerHTML` don't.
- **Names:** `role="img"` and an `aria-label` that says what the picture shows; `aria-hidden="true"` or `alt=""` when a
  caption beside it says the same. If a value is drawn as shapes instead of text, put it in a `data-` attribute too, so that
  tests can read it.
- **Words in a picture** follow D41 (`docs/web-build.md`, *The words on the site*): American spelling, the page's own terms
  (pins; rims only for the white rings), complete sentences except in labels. Text is `--f-data` in the pages' SVGs, by
  a rule in `pages.css`; to use another face set `style="font-family:…"`, because an attribute loses to the rule.

## 4. Look at it

After `npm ci` in `web/` (and `npx playwright install chromium` there, on a machine without Chromium; not in the cloud):

```bash
# a function in a module, called with each set of arguments, inside the page's own markup and sheets
node .claude/skills/make-asset/preview.mjs --out out/preview \
  --module web/src/calibrate/jaws.ts --export jawsSvg \
  --args '[["outside","label",10,125.16],["inside","label",2,null]]' \
  --css web/src/pages/pages.css,web/src/calibrate/calibrate.css \
  --wrap '<section class="wizard"><div class="draw">{}</div></section>'
# files: a render on the pictures' gray, a master in both themes
node .claude/skills/make-asset/preview.mjs --out out/preview --bg '#c9c9c5' --widths 700 web/src/print/img/snap-b.webp
node .claude/skills/make-asset/preview.mjs --out out/preview --widths 180 --themes light,dark brand/logo.svg
```

It writes PNGs at 2x for each width (858 and 390 by default) and exits 1 with the reason for `NaN` in an attribute, markup
that isn't well formed, an id used twice or missing, or a drawing without a name. For arguments that aren't JSON, write a
small module in the scratch folder that exports the pictures as an array or object, importing the repo's by absolute path.
`out/` is ignored by git.

Open the PNGs and judge them, every round:

- Does it read at a glance at 390 px? Is the smallest text that matters legible there?
- Do parts that touch really touch, with nothing passing through anything? Zoom in: `--scale 6`.
- The ends of its inputs: fewest, most, nothing typed, a very long value. The defaults: does it look right before the
  person has done anything?
- Dark mode, if it uses the theme's colors.

Then see it once on the real page (`npm run assets` once, then `npm run dev`).

## 5. Check and record

From `web/`, for a change to the site: `npx vitest run src/<folder>` while working, then `npm test`, `npm run typecheck`,
`npm run lint`, `npm run knip`, and the end-to-end spec of the page (`npm run e2e -- e2e/pages.spec.ts` for the small pages; needs
`npm run assets`). From the root, `uv run ruff check .` for any Python and `uv run pytest tests/test_brand.py` for icons.

- Test what the picture claims, not its markup: that the jaws land on the rims' edges, that the value typed is shown. Change
  a test that read the old drawing's markup; don't drop what it checked.
- Update `web/README.md` (the folder's row in the code map; *Pictures*, if a file under `img/` changed). Log only
  a decision, a measurement or a surprise (`docs/web-build-log.md`). Look first for an unmerged branch that touches the same files (`CLAUDE.md`, *Conventions*).
- Show the owner the PNGs, before and after, and say what is approximate.

## Renders

The eight webps are orthographic renders of the parts in `models/`: near-black parts, white rims, thin gray lines on the
edges, a soft shadow to the lower right, transparent background. One script makes them, without Blender; the same input
gives the same bytes:

```bash
uv run --with cadquery-ocp python experiments/site_renders.py snap-a wrap --out out/renders    # look at these first
uv run --with cadquery-ocp python experiments/site_renders.py                                  # all eight, into the site (~1 min)
```

- **Change one:** `PICTURES` holds each picture's scene, the eye's height, the scale and the light; the scenes are the
  functions above it, in mm. The chain's pose is `S_HEADINGS`, one heading a link.
- **Add one:** write a scene that returns `Solid`s (`parts()` has the link, the start link and the end pin; `.at(heading, x, y)`
  places one; `solid()` takes any trimesh mesh) and add it to `PICTURES`.
- **Change the look** (`ALBEDO`, `LINE`, the light): redo all eight, so that they stay one set.
- **After a change to `models/`:** run it again.

In the page, set the `<img>`'s `width` and `height` to the size the script prints, so that nothing moves as it loads;
`tests/test_site_renders.py` fails if they differ. `side` is drawn to scale under the print bed's line, so it is cut to the
part exactly. For a film or a scene with a real material, `experiments/demo_video/render.py` uses Blender (about 1.1 GB; its
README has the setup).
