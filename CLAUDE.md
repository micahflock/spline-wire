# CLAUDE.md

## What splinelink is

A ruler for curves. A person wraps a stiff chain around a real object (a pipe, a molding), lifts it off, lays it flat and photographs it with a phone; the website https://splinelink.com turns the photo into points and a curve in CAD, Autodesk Fusion first. It aims to be sub-millimeter and fast, with few steps between the chain and the sketch.

The chain's joints (**pins**) are a fixed **pitch** apart, and each has an unlabeled round **fiducial** on one face: a thin white **rim** on the default snap-fit chain. Classical computer vision finds the fiducials (`detect`), geometry puts them in chain order (`order`), and the equal pitch with the photo's focal length gives the plane they lie on, which removes the perspective without a reference object (`rectify`). The object touches the chain's edge, not its pin line, so the curve is offset by the **half width** (`contact`). The phone page measures in the browser; only the curve goes, end-to-end encrypted through a relay, to the paired computer page or Fusion palette.

## Start and end of a session

- **Start:** read *Status* in `docs/web-build.md` (its *Decisions* are what D34 and the like refer to), then `docs/open-items.md`, whose sections are cited by name.
- **Look for unmerged work** before reworking a file: finished branches are sometimes left on the remote without a pull request (`git ls-remote --heads origin`).
- **End:** bring *Status* and any changed decision up to date in place, and take finished items off `docs/open-items.md`. A check that needs a phone, a Mac or a CAD program is the owner's: say there exactly what to try. Log only decisions, measurements and surprises, a few lines each, in `docs/web-build-log.md`.

## Rules

- **Every accuracy claim has a number behind it.** Confirm a suspected problem with an experiment before changing code for it. Check a change to `detect`, `order`, `rectify`, `contact` or `pipeline` with `experiments/cv_benchmark.py --baseline <rev>` (the snap-fit chain in realistic simulated scenes), `experiments/gauge_simulation.py` (the chain on known shapes) and the golden tests.
- **Python is the reference, and the browser runs a TypeScript port** (`splinelink/` ↔ `web/src/pipeline/`; D3, D18). A change to a ported module goes into both. Then rewrite the golden files (`npm run golden` and `web/scripts/golden_*.py`; the order is in `web/README.md`), and `npm test` shows where the two differ.
- **Errors for people are `ValueError`s** whose message says what to do. Any other exception is a bug and is shown with its type.
- **The pages word warnings, notes and errors by code, never by matching text.** The codes are in `splinelink/remarks.py` and `web/src/core/remarks.ts`, the pages' words in `web/src/phone/wording.ts` and `web/src/desktop/wording.ts`.
- **A contract changes on both sides at once:** page ↔ worker, Python ↔ TypeScript, phone ↔ desktop, page ↔ relay, page ↔ Fusion add-in. The files are listed in `web/README.md`, *Rules of the road*.
- **Tell the owner before a change to the relay's messages is deployed.** The owner's iPhone app, whose code is not in this repository, uses the same relay, encryption and messages (D44). That is `web/src/relay/messages.ts` (and the remark codes in it), `web/src/relay/crypto.ts` and `web/relay/rules.ts`.
- **No backward compatibility for now** (D45): the owner is the only user, so stored data, messages between page versions and schemas change without migrations. Old data must be dropped cleanly and never crash a page.
- **Never change a chain preset in place once a printed card names it** (`data/chain-snap.yaml`; D30), its bend limit aside. Cards are permanent and rely on the preset for what they leave out. A revised design gets a preset of its own.
- **The snap-fit chain (`snap`) is the default everywhere** (D23), also for tests by hand. `oring` (`data/chain.yaml`) is an earlier chain that some tests still use.
- **User-facing features go on the ordinary pages,** even before they are fully tried (D34). `?debug` holds only data capture for testing and its controls. When it is unclear whether something is user-facing, ask.
- **Shipping:** everything goes to `main` once the Web workflow passes. Deploy is started by hand, and its first job waits for Web (`.github/scripts/web-passed.sh`). There is no staging. To undo a bad deploy, revert on `main` and run Deploy again.
- **Privacy and secrets:** a photo never leaves the device that measures it, and the relay can't read what it forwards. Keys, prices and the iPhone app's code stay out of the repository.

**Made or copied files; change the source instead:**

| Files | Made by |
|---|---|
| `web/public/chains.json`, `web/public/models/`, the add-ons' downloads (not in git) | `npm run assets`, from `data/`, `models/` and the add-ons. A new `data/chain-<name>.yaml` reaches the pages by itself |
| `web/src/pipeline/golden/`, `web/src/pipeline/targets.json` | `npm run golden`, `web/scripts/golden_*.py` |
| `dxf_template.py`, `dxf-template.ts` | `web/scripts/dxf_template.py` |
| Every icon | `npm run icons`, from the master logo in `brand/` |
| `web/src/opening/scenes/` | `experiments/demo_video/export_web.py` |
| The renders on `/print/` and `/buy/` | `experiments/site_renders.py`, from `models/` |
| `curvedata.py` in `freecad/` and `blender/` | copied from `fusion/splinelink/curvedata.py` |

## When touching…

- **Words a visitor reads** (the pages, their messages, the README): `docs/web-build.md`, *The words on the site (D41)*. Complete, impersonal sentences in American spelling; "the website", never "the app". Names in the code may keep British spelling.
- **The look of a page:** `docs/web-build.md`, *The look of the pages*. **A picture, drawing, render or icon:** the `make-asset` skill.
- **The chain or `models/`:** `docs/snap-chain.md`. Render and calculate from the untilted `3DP_Link_Ver_MF.step`. `3DP_Link_Ver_MF_deskew.step` is for printing: its sleeve is tilted 1° to correct the print, so it looks twisted assembled. Only the start link and end pin are taken from it.
- **Licensing:** the code is MIT, `models/` is CC BY-NC-SA 4.0 with an additional permission (`models/LICENSE`), and the name and logo are under `TRADEMARKS.md`.
- **CAD import steps:** `docs/cad-import.md` and `web/src/desktop/help.ts` say the same thing; change both.
- **The Fusion App Store bundle:** `docs/fusion-app-store.md`.

## Where things are

| Folder | What |
|---|---|
| `splinelink/` | The Python pipeline and CLI, the photo simulators (`synthetic`, `scene`), the test targets, their scoring and their printable files |
| `web/` | The website, its pipeline port, the relay (`relay/`) and the stock count (`stock/`). Code map, contracts and deploying: `web/README.md` |
| `fusion/`, `freecad/`, `blender/`, `onshape/` | The CAD add-ons. The Fusion API's units are cm; `fusion/SplineWirePaletteSpike/` is a test add-in |
| `data/`, `models/`, `brand/` | Chain presets, the link's model files, the master logo |
| `tests/`, `experiments/` | pytest suite; standalone studies, each described at its top or in its README |
| `for UI review/` | `FLOW.md`, the first-time flow, and mock-ups kept on purpose |

| Question (in `docs/`) | Document |
|---|---|
| How does the measurement work, and why? | `architecture.md` |
| How well does detection hold up in simulation? | `cv-robustness.md` |
| How accurate is it on real objects? | `real-world-tests.md` |
| What is on a chain card? | `chain-link.md` |
| How do curves get into Fusion? Into other programs? | `fusion-import.md`, `fusion-palette.md`; `cad-targets.md`, `cad-import.md` |
| What does the browser keep, and when is it lost? | `storage.md` |
| What might come later? | `future-work.md` |

## Commands

```bash
uv sync                                   # install
uv run splinelink synth --shape pipe      # synthetic photo + truth -> out/synth/ (--env shadow: a realistic scene)
uv run splinelink measure out/synth/pipe.jpg --truth out/synth/pipe-truth.json    # a calibrated chain: --pitch, --half-width
uv run splinelink score PHOTO... --target plaque-s    # test photos against a plaque or gauge (or --report FILE)
uv run splinelink fixed-chain --pose plaque-s         # test prints; also test-gauges, test-plaque, test-part
uv run splinelink chain-link --pitch 12.987 --qr out/card.svg       # a chain card
uv run python experiments/cv_benchmark.py --baseline HEAD           # detection, against a revision (renders cached)
uv run python experiments/gauge_simulation.py

cd web && npm install && npm install --prefix relay
npm run assets && npm run dev             # the site, locally (more in web/README.md)
```

Before finishing, run what the change touches; CI runs all of it:

```bash
uv run ruff check . && uv run pytest      # Python (~2 min); lint only, never `ruff format`
cd web && npm run typecheck && npm run lint && npm run knip && npm test    # the website
cd web && npm run assets && npm run e2e   # the pages in Chromium, against Python (needs relay/'s packages)
cd web/relay && npm run typecheck && npm test && npm run test:worker    # after a change to the relay
```

## Priority

Launch. What is left is in `docs/open-items.md`, in risk order: the owner's checks on real photos and phones (Android first), what the pages still need, and the add-ons in their own programs. Accuracy with the snap-fit chain is good enough for a ruler (radius within 0.33 mm on a 60.4 mm cylinder), and tighter repeatability is for later chain designs.
