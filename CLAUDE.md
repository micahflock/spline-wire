# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Curve Capture (spline-wire)

## Overview

Capture arbitrary real-world curves — pipe profiles, molding, doorknob silhouettes, anything awkward for a ruler or calipers — and drop them into CAD as reference geometry. The user wraps a stiff, self-holding planar chain around the target curve, lifts it off (the chain keeps its shape), lays it flat and photographs it with a phone. Software turns the photo into points on the target curve for a CAD sketch.

Primary CAD target: **Autodesk Fusion**. Minimize user interaction between "measure with chain" and "points in CAD."

## How it works

- **Hardware:** a chain of rigid links of fixed pitch (pin-to-pin distance, ~10 mm), with enough joint friction to hold a pose. One unlabeled fiducial, a light dot (a ring is also supported), sits on every pin, on one face only. A chain printed the other way round (dark fiducials on light links) is a setting, `fiducial_shade: dark` (Colours in the apps, `--dark-fiducials` on the CLI): detection reads its photo inverted. Coloured rims that read poorly in gray (orange on off-white links) are read through one colour channel, `gray_channel: luma | r | g | b` (Channel in the apps, debug mode for now; `--channel` on the CLI): orange on off-white is `b` with dark fiducials.
- **Detection:** classical CV (OpenCV) finds dot centers to ~0.1–0.2 px. No LLM, no labels.
- **Ordering:** pins are put in chain order geometrically (walk ~one pitch at a time, turning as little as possible).
- **Deskew:** all pins lie on one plane and consecutive pins are exactly one pitch apart. With the camera focal length from EXIF, that fixes the plane's tilt and distance, so perspective is removed without any reference object in the photo.
- **Contact offset:** the target touches the chain's edge, not its pin line. Offset by the link half-width at link midpoints (convex bends) or at pins (concave bends).
- **Output:** curve points (JSON/CSV), a mm DXF and a 1:1 SVG, plus Copy points (desktop page) → Fusion add-in Paste from splinewire (Insert menu) for a two-click path into a sketch, or the add-in's palette (the splinewire logo on the Solid and Sketch toolbars), paired with the phone, which puts each curve straight into the open sketch.
- **App:** a website (`web/`). The phone page photographs and measures in the browser; only the curve goes, through a relay, to the paired desktop page.

## Repo layout

- `splinewire/` — the pipeline: `detect` → `order` → `rectify` → `contact`, glued by `pipeline`; `edits` holds a person's corrections to the detections (pins removed or added by clicking the photo, snapped to the dot under the click, then fitted to the pitch); `process` measures one photo and writes its files for `cli`; `session` does the same from photo bytes to one JSON document (each photo with its own pin count and object side), and is what the website's TypeScript session (`web/src/pipeline/session.ts`) is checked against. `chainlink` builds and reads a chain card's link (one chain's calibrated pitch and half width, `#cal=…`; `docs/chain-link.md`, ported to `web/src/pipeline/chainlink.ts`, one set of test vectors for both). `synthetic` renders ideal test photos and `scene` realistic ones (FDM print defects for a 0.4 mm nozzle, tables, clutter, glare, shadows, defocus, noise, JPEG; named `PRESETS`); `fiducials` defines the dot, the ring and the alternative fiducial designs compared in `docs/cv-robustness.md`. `targets` defines the real-world test targets (contact gauges, fixed-chain plaque poses), `scoring` scores measurements against them (`splinewire score`), `gauges` prints the gauges and `fixed_chain` the plaque (the real link from `models/snap-link.stl.gz`, posed and fused). `testpart` renders a paper test chain and `plaque` a 3D-printable one (black/white, one filament swap). The print-in-place and O-ring chain generators were retired on 2026-11-18 (`docs/printed-chain.md` keeps their design).
- `fusion/splinewire/` — Fusion add-in: the **splinewire logo** (`palette.py`; where the buttons go: `toolbar.py`, icons from `brand/` by `web/scripts/icons.ts`) shows a palette with the desktop page in its `?fusion` mode (`web/src/desktop/fusion.ts`, the contract), paired with the phone, and inserts each curve into the sketch being edited as one command; **Paste from splinewire** (Insert menu) reads the table the desktop page's Copy points puts on the clipboard (mm). Both add sketch points plus a fitted spline (`sketch.py`; API units are cm); `curvedata.py` checks everything the palette sends. The desktop page offers it as a zip (`npm run assets`), installed by dragging its folder into Fusion's AddIns folder. `fusion/app_store.py` builds it as an Autodesk App Store `.bundle` (`docs/fusion-app-store.md`; its UpgradeCode never changes). Feasibility notes: `docs/fusion-import.md`. `fusion/SplineWirePaletteSpike/` is a throwaway add-in for the palette spike (`docs/fusion-palette.md`; its page is `web/spikes/fusion-palette/`).
- `web/` — the website: phone and desktop pages, the TypeScript port of the pipeline, the relay (`web/relay/`), and the small pages `/print/` (the model files, the print guide and the calibration calculator, `web/src/print/calibrate.ts`) and `/buy/` (a calibrated chain; its checkout link comes from the `BUY_URL` repository variable), D33. Code map: `web/README.md`. `.github/workflows/web.yml` tests it (`python.yml` runs pytest); `deploy.yml` (run by hand) puts the site on https://splinewire.com and the relay on `wss://relay.splinewire.com`, both Cloudflare Workers (D32). The Windows app (`SplineWire.exe`, `packaging/`, `splinewire/webapp/`) was retired on 2026-11-18 (D24 in `docs/web-build.md`): don't build, test or document it.
- **The snap-fit chain is the default** (the owner's choice, 2026-11-18): `data/chain-snap.yaml` (a hand-designed one-part link, 13 mm pitch, currently 3DP_Link_Ver_MF: `contact: round`, since its round sleeves and heads at the pins touch the target rather than a link edge, and a thin white rim round each head's top edge that `detect_rims` finds by its hole; `synthetic.render_snap_photo` draws it with its relief; `experiments/snap_link_geometry.py` reads the numbers from the link's STEP file, kept in `models/`; the owner prints `3DP_Link_Ver_MF_deskew.step`, whose sleeve is tilted 1° to correct the print, so it looks twisted assembled: render and calculate from the untilted `3DP_Link_Ver_MF.step`, taking only the start link and end pin from the deskew file). `chain.DEFAULT_PRESET` is `snap`: the CLI's `measure` and `synth`, the web pages, the decode-check page and the end-to-end tests start with it. Use it for anything tested by hand or on a phone; don't default to the O-ring chain. `data/chain.yaml` is the O-ring dot chain (preset `oring`, `chain.oring_chain_path()`): pitch, half-width, fiducial type and size, pin count, the sharpest bend the ordering accepts (125° for the O-ring chain, 80° for the print-in-place one). The printed test plaque, the realistic scenes (`synth --env`), the benchmark and the regression tests are built around it, so it stays as it is.
- `brand/` — the master logo, `logo.svg` and `logo-dark.svg` (a stand-in: the add-in's three pins), the one source of every icon (the add-in's, the site's favicons, the App Store's and the iOS app's in `brand/generated/`): replace them, run `npm run icons` from `web/`; `tests/test_brand.py` fails if a made file is stale (`brand/README.md`).
- `models/` — the snap-fit link's model files: the reference `3DP_Link_Ver_MF.step`, the print file `3DP_Link_Ver_MF_deskew.step` and the mesh `snap-link.stl.gz` that `fixed_chain` reads (from the checkout: the wheel ships only `splinewire/`). They are CC BY-NC-SA 4.0 with an additional permission (`models/LICENSE`); everything else is MIT.
- `for UI review/` — UI concept work, kept for reference: `phone/` (the phone page's approved redesign: `BRIEF.md`, `PLAN.md`, `mockup.html`, the owner's sketch) and `desktop/` (a maximalist draft of the desktop page as the site's landing, with the flight into the paired tool: `BRIEF.md`, `mockup.html`, screenshots; not approved, for the owner to cut down). Open a `mockup.html` in a browser from its folder. Don't delete it in a cleanup.
- `tests/` — pytest suite; end-to-end tests run on synthetic photos with known geometry.
- `experiments/` — standalone studies: `cv_benchmark` (detection across simulated environments, current code vs a git revision), `fiducial_study` (fiducial designs), `lens_distortion`, `self_rectification`, `relief_bias`, `gauge_simulation` (the snap-fit chain on the test gauges), `live_view` (the camera view's detector: cost and reach by work resolution), `colour_channel` (coloured rims read through each colour channel, still and live), `ellipticity` (the cylinder photos' ~1% ellipticity: fit noise, not the focal length), `qr_scan` (the Scan key's QR read rate by pixels a module and read scale; Node, run from `web/`), `low_light` (the camera view in a dim room: noise, blur and darkening on simulated frames; why the scan lost the chain, and the light meter's readings).
- `docs/architecture.md` — design and rationale.
- `docs/cv-robustness.md` — simulated environments, benchmark results, fiducial options for a 0.4 mm nozzle.
- `docs/printed-chain.md` — design record of the retired print-in-place and O-ring chains.
- `docs/snap-chain.md` — the snap-fit chain: the link, what it changes in contact, detection and ordering, open items.
- `docs/web-build.md` — the move from the .exe to a hosted website (measuring in the browser on the phone, curve relayed to the desktop page): decisions, steps, status and a session log. Read it first when asked to continue the web build, and update its Status and Log before finishing.
- `docs/open-items.md` — what should be done, in risk order (the one list of open items).
- `docs/future-work.md` — what might be done later.
- `docs/chain-link.md` — a chain card's link: grammar, check character, worked examples.
- `docs/fusion-app-store.md` — the add-in on the Autodesk App Store: what the store needs, the bundle `fusion/app_store.py` builds, what only the owner can do.
- `docs/fusion-palette.md` — design notes for a Fusion add-in paired with the phone directly (a palette loading the hosted page), and its spike.
- `docs/cad-targets.md` — CAD packages beyond Fusion (Onshape, FreeCAD, SOLIDWORKS): market and how each would integrate, against the Fusion add-in.
- `docs/real-world-tests.md` — the planned real-world test series (open item 1): what to build, the phases, pass criteria.
- `docs/storage.md` — what the pages keep in the browser, when Safari clears it (the ITP rule as documented and as coded), what a wipe costs, mitigations.

## Conventions

- **Errors for people are `ValueError`s.** The pipeline raises `ValueError` with a message a person can act on ("found 4 pins in a row…"); the CLI prints it and exits 1, the pages show it on the photo. Anything else is a bug and is shown with its type.
- **Every accuracy claim has a number behind it.** Check a suspected problem with an experiment before changing the code, and a change to `detect`/`order`/`pipeline` with `experiments/cv_benchmark.py --baseline <rev>` (per-photo records with `--json`). The benchmark's figures in the docs were measured at `max_bend_deg: 80`.
- **The browser measures with a TypeScript port** of the pipeline (`web/src/pipeline/`, decision D18 in `docs/web-build.md`); Python stays the reference (it no longer runs in the browser: Pyodide was removed on 2026-11-25, D29). A change to `detect`, `order`, `rectify`, `contact`, `edits`, `pipeline`, `session` or `output` must be made in the port too: regenerate the golden files (`npm run golden` and `web/scripts/golden_*.py`, from `web/`) and `npm test` shows where the two differ.
- **User-facing features ship on the ordinary pages, not behind debug mode** (D34 in `docs/web-build.md`, replacing D31's debug-first rule), even before they are fully tried: there is one user, the owner, and a hidden feature makes it unclear what the site does. Debug mode (`?debug`) holds only data capture for testing (diagnostics, logs, traces, timings, settings that exist to test the pipeline, such as the chain preset or the live stream size) and the controls for those. When unsure whether something is user-facing, ask. There is no staging address; everything goes to `main` once the Web workflow passes, and a bad deploy is undone by reverting on `main`.
- **Look for unmerged work first.** Finished branches are sometimes left on the remote without a pull request (`git ls-remote --heads origin`). Before reworking a file, check whether one of them changes it, and keep them mergeable (`git merge-tree --write-tree HEAD <branch>`).

## Commands

```bash
uv sync                                   # install
uv run pytest                             # tests (~2 min)
uv run splinewire synth --shape pipe      # synthetic photo of the default (snap-fit) chain + truth -> out/synth/
uv run splinewire synth --env shadow      # realistic printed plaque (the O-ring dot chain) in a simulated environment
uv run splinewire synth --chain data/chain.yaml --shape pipe        # the O-ring dot chain (also on measure)
uv run python experiments/cv_benchmark.py --baseline HEAD   # detection benchmark, ~10 min first run (renders cached)
uv run splinewire measure out/synth/pipe.jpg --truth out/synth/pipe-truth.json
uv run splinewire test-part               # printable paper SVG + truth -> out/test-part/
uv run splinewire test-plaque             # 3D-printable plaque STLs + truth -> out/test-plaque/
uv run splinewire test-gauges             # contact gauge STLs + shapes -> out/test-gauges/
uv run splinewire fixed-chain --pose plaque-s     # the snap-fit chain posed and fused (STLs + truth) -> out/fixed-chain/
uv run splinewire score PHOTO... --target convex-r40   # test photos against a gauge or plaque (or --report)
uv run splinewire chain-link --pitch 12.987 --qr out/card.svg   # a chain card's link and QR code (measure --chain-link URL, --pitch)
cd web && npm install && npm test        # the website's unit tests (more in web/README.md: assets, dev, e2e, golden)
```

The pages show the version and CI build in their footers. `npm run assets` bundles every `data/chain*.yaml` into `chains.json`, so a new `chain-<name>.yaml` preset reaches the pages without listing it.

## Priority

Real-world accuracy with the snap-fit chain is characterized (2026-11-30, open item 1, closed by the owner for the current workflow): on a 60.4 mm cylinder, with the chain's card, the radius came out within 0.33 mm on every photo, every point within 0.40 mm of its own fitted circle and within about 0.6 mm of the true one (0.50–0.61 mm worst); handling spreads the radius ~0.3 mm, the camera ~0.1 mm (`docs/real-world-tests.md`, phase 3). The tool aims to be a ruler for curves, sub-millimetre and fast into CAD, not calipers; tighter repeatability is for later chain designs. What remains: the real-phone checks and the end-to-end run into Fusion (`docs/open-items.md` items 4 and 5). The test tools stay (plaque and gauge generators, `splinewire score`, the test page `web/spikes/accuracy/`). `targets.py`/`scoring.py` changes go to the port too: `web/scripts/golden_scoring.py` rewrites `targets.json` and the golden scores.
