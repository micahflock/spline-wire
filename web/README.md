# web/ — the hosted build

The website that replaced `SplineWire.exe` (retired 2026-11-18). The plan, decisions and session log are in
[docs/web-build.md](../docs/web-build.md); this file is the code map.

```bash
npm install
npm test            # vitest: relay, overlay and core client logic, no browser needed
npm run typecheck
npm run lint        # Biome's lint rules (biome.jsonc: the rules turned off say why; no formatter)
npm run knip        # unused files, exports and dependencies, here and in relay/ (knip.jsonc, relay/knip.jsonc)
npm run assets      # chains.json, the add-ins' zips (Fusion, FreeCAD, Blender), the Onshape feature and the chain's model files -> public/ (needs uv)
npm run dev         # the desktop page at /, the phone page at /phone/, /print/, /buy/, /privacy/ and /support/ (relay: cd relay && npm run relay)
npm run build       # dist/, after tsc (refuses to build code that does not typecheck)
npm run build:site  # dist/ with vite build alone, for CI, whose Typecheck step has run tsc
npm run golden      # Python's detections and measurements on 191 scenes (the 167 benchmark renders
                    # and 24 snap-fit renders) -> src/pipeline/golden/scenes.json.gz, for the
                    # TypeScript port's tests (~1 min once cv_benchmark has rendered its scenes);
                    # scripts/golden_cv.py, golden_detect.py, golden_dxf.py, golden_edits.py,
                    # golden_heif.py, golden_scoring.py and golden_session.py write the others
npx vite-node scripts/trace-golden.ts -- --out trace.json.gz [--all] [--options o.json --photo p.png]...
                    # the engine traced (src/pipeline/trace.ts) over the golden inputs: its
                    # decisions near their thresholds and each stage's result, one gzipped JSON
npm run e2e         # Playwright: builds, serves dist/, measures synthetic photos in Chromium
                    # against native Python through the core worker, the desktop page and the
                    # phone page; prints timings as [core], [desktop], [phone] and [camera] lines.
                    # Also the relay's demo pages, the desktop page paired with a test phone and
                    # the phone-capabilities spike page (needs npm install in relay/).
                    # E2E_PREBUILT=1 serves the dist/ there is instead of building (CI does).
```

`npm run assets` (`scripts/assets.py`) must run before `dev`, `build` or `e2e`, and again after a
change to `data/`, `models/` or an add-on it packages (`fusion/splinelink/`, `freecad/splinelink/`,
`blender/splinelink/`, `onshape/splinelink.fs`). It also checks that `package.json`'s version, which the
pages show, is `splinelink.__version__`: bump both together. CI: `.github/workflows/web.yml` runs every check
above and the relay's (`relay/README.md`); `deploy.yml` deploys, by hand only (see Deploying).

`npm run icons` (`scripts/icons.ts`) renders every icon from the master logo in `../brand/` (its README): the site's
`public/favicon.svg`, `favicon.ico` and `apple-touch-icon.png`, which `vite.config.ts` links from every page's `<head>`,
the web app manifests' `icon-192.png`, `icon-512.png` and `icon-maskable-512.png` (the manifests themselves,
`public/manifest.webmanifest` for the desktop page and `public/phone/manifest.webmanifest`, are written by hand),
the add-in's logo buttons and the store icons; `tests/test_brand.py` fails if they are older than the masters.

## How the parts fit

```
phone page                                              desktop page
──────────                                              ────────────
photo ─▶ engine worker (TS)   ─▶ measurement doc       curve list, drawing,
           src/core/                  │                 Copy points, downloads
                                      ▼                        ▲
camera ─▶ overlay ─▶ still      relay/outbox ══ relay ══▶ relay/inbox
          src/overlay/          (sealed frames, the relay cannot read them)
```

| Folder | What it is | State |
|---|---|---|
| `src/core/` | The page's side of the measuring engine. `types.ts` mirrors `splinelink/session.py`'s documents; `protocol.ts` is the worker's message contract; `rpc.ts` carries it (one request, one reply, matched by id: `RpcClient` on the page, `serve()` in the worker; the live analysis and frame grab workers use it too, the QR worker keeps its own messages); `client.ts` makes typed calls; `make-worker.ts` starts the worker. `engine.ts` answers with the TypeScript port in `src/pipeline/`; a HEIC photo the browser cannot decode (every browser but Safari) is decoded there with libheif in WebAssembly (`src/pipeline/heif.ts`, D28), loaded only then; `src/pipeline/photo-info.ts` is what it reports of a photo. It keeps at most two photos open, the least recently used closed first. | Tested with a fake worker (`client.test.ts`, `rpc.test.ts`) and end to end in Chromium (`e2e/core.spec.ts`). |
| `index.html`, `src/desktop/` | The desktop page, at the site's root (step 3): the pairing QR code, the newest curve's chain across the header, the curves as tiles, the curve drawn in mm (`plot.ts`, `spline.ts`) in the phone's expanded view's corners, with sharp corners a person marks by clicking its points (`corners.ts`, D27: rebuilt from the walls either side; `wrap-sim.ts` presses the snap-fit chain onto stepped profiles for its tests) and Swap side worked out here from the curve alone (`swap.ts`), Undo and Reset, Copy points, Copy as SVG and OpenSCAD (`copy-as.ts`: the drawn spline as exact Béziers, `spline.ts` splineBeziers; docs/cad-targets.md), beside Copy points one hint for each CAD program picked in the CAD column and the exports they use, every export in a More exports fold (`cad.ts` shownExports, D37), the downloads (`names.ts`), the link status (`status.ts`), and with `?debug` a test chain card to scan off the screen (`test-card.ts`, the owner's chain by default), with the phone page's debug link as a second code for its Scan key. `coach.ts` the coach between pairing and the first curve, ticked from what the phone says, and an Into CAD panel at the first curve (never in Fusion; `for UI review/FLOW.md`). `setup.ts` and `setup-view.ts` what is round the tool (D38; never in Fusion): on a first visit the opening words and the demo in the tool's place (`src/opening/`, which the phone page shows too: `opening.ts` the words, `hero.ts` the demo), the strip that says how the chain, the phone and the CAD pick stand, and under it the settings in three columns, each with its next setup step on top; `fold.ts` a heading that opens, `measure-settings.ts` Measure a photo's settings under Advanced while no photo is open. Each setting is in one place. `cad.ts` the CAD programs a person picks there and the exports each pick shows; `cad-pick.ts` the pick as keys, in the CAD column and in the Into CAD panel, which shows at the first curve only while nothing is picked. The page is split by feature, every view drawn from state with lit-html (`src/ui/html.ts`) after each change, synchronously: `state.ts` what the page knows (the store, the pairing, the inbox, the curve on show, the draft, the add-in) and the lookups drawn from it, with `refresh()`, which redraws the page (`main.ts` draw); `main.ts` starts the page, measures a photo here (the draft) and takes the page-wide events (a photo dropped or picked, Ctrl+C and Ctrl+Z); `link.ts` the relay, what the phone says, the inbox's events, a chain card's link, Unpair and another tab; the pairing code (`state.ts` pairUrl) carries the chain calibrated on `/print/` (its `use-chain`) as `use=` until the phone reports that chain back (`use-chain.ts`, the same base, pitch and half width, its colours aside), then the phone's own as `chain=` (Unpair keeps it: it is the computer's chain, not the pairing's); `list-view.ts` the tiles (keyed by curve, `selection.ts` which is shown, `title.ts` the tab title) and their keys; `curve-view.ts` `#main`: the curve, its name and star, the downloads (the SVG and the files of points with the sharp corners), and before a curve the welcome, coach or waiting; `side-view.ts` the status, Fusion's pairing box, the header's chain and the test card; `help.ts` each program's install or import steps (the CAD column's headings), its one-line hint beside the exports, and Into CAD; `curve-edits.ts` Undo, Reset, Swap side, corners and Delete (`undo.ts` the per-curve history); `clipboard.ts` Copy points, Copy as and the link; `fusion-ui.ts` the palette's status, Insert and Paste points; `confirm.ts` the question before Delete and Unpair. `here.ts` measures a photo dropped on the page or picked with its button (D9) with the phone page's logic and the core worker, its view drawn from its state with lit-html around the shared photo editor's SVG; main.ts loads it with `import()` only then, so a visit that only receives curves loads none of the engine. Its curves join the list, "on this computer" in their readout (`Inbox.addLocal`). With `?fusion` it is the page in the Fusion add-in's palette (`fusion.ts`, the bridge and its contract with `fusion/splinelink/palette.py`): its own pairing, curves into the sketch being edited, Insert, no clipboard or downloads. | Tested in Node (`list-view.test.ts`, `test-card.test.ts`, `measure-settings.test.ts` and the demo's `src/opening/hero.test.ts` in happy-dom, `undo.test.ts`, `use-chain.test.ts`), end to end with a test phone through the dev relay (`e2e/desktop-paired.spec.ts`, the wizard's chain from `/calibrate/` in a second tab included) and measuring a dropped photo in Chromium (`e2e/desktop.spec.ts`); the opening words, the strip and the columns (`e2e/desktop-setup.spec.ts`); the test card (`e2e/test-card.spec.ts`); the `?fusion` mode with a stubbed add-in and a phone in Node (`e2e/fusion.spec.ts`). |
| `phone/index.html`, `src/phone/` | The phone page (step 2). `photos.ts` keeps photos in IndexedDB under the core's photo ids (a request that takes over 10 s stalls the store, and the page keeps photos in memory for the visit), with each measurement's output files, so that a photo can be deleted to save space and its curve kept (`cleanupPlan`: past Settings, Keep photos of, and with Delete photos, keep curves; Clear history deletes everything); `measurer.ts` is each photo's status (loading, queued, measuring, done, error) and the one-at-a-time queue; `settings.ts` the settings (those for testing only in debug mode, `?debug`; `SharedSettings` keeps an open page in step with what another tab or the calibration wizard stores); `storage.ts` whether this looks like a private tab (photos then kept in memory, and Settings, Photos, Stored says so), and debug mode's Storage line and Keep this phone's data (whether the browser keeps the page's data: `navigator.storage`, [docs/storage.md](../docs/storage.md)); `hell.ts` and `hell.css` HELL MODE, the hidden black-and-one-colour look without hints (666 as the pins turns it on or off); `calibration.ts` the phone's calibrated chains, from chain cards' links (docs/chain-link.md), typed in, measured with the calibration wizard, or from the computer's wizard by its pairing code's `use=` (`settings.ts` withComputerChain, `settings-view.ts` useComputerChain); `exif.ts` and `lenses.ts` the focal length per lens (D17); `camera-view.ts` the live camera with the overlay (D16), the diagnostics behind Debug (debug mode only): opening and closing it and what it says, its parts in `src/camera/` and `src/overlay/draw.ts`; `drawings.ts` the page's drawings (the chain strip under the header, the chosen chain drawn by `src/drawing/`, the history's tiles, the working curve card's crop of the photo); `taps.ts` the expanded view's double tap (fit) in front of the shared editor's taps; `colours.ts` the chain's colours by name (Colours), from filament colours (the print page) and from a photo (Find colours: each reading measured in turn); `intro.ts` the opening in the tool's place on a phone with no chain set, no paired computer and no curve, until Continue to setup or a chain card's or pairing code's link (D42; `e2e/phone-intro.spec.ts`; the other tests go past it with `e2e/skip-intro.ts`); `setup.ts` the setup card before the first photo (a computer as optional, the chain with Measure my chain and a hint to Colours, the focal length with Choose photo; D37; and whether the focal length is known, reported to the computer; `for UI review/FLOW.md`); `pairings.ts` the computers the phone is paired with (one website and one Fusion palette at most, each with its own outbox); `send.ts` when a photo's curve goes to the computer and how it stays in step there (D26: sent once measured, each change a new revision of the same curve, stars, names and deletions both ways; one curve id across computers, a sync state per room; delivered only once the computer has said so, and a curve that left the outbox without that goes again when the two meet: `isLost`); `wording.ts` what is shown (in touch or mouse words: the desktop page uses it too), `labels.ts` what a photo is called and its tag. The page itself, laid out as `for UI review/phone/BRIEF.md` says (header with the chain's pins, Scan and Upload, the computer pill, the working curve card and its expanded view, the history grid, Settings), is split by feature: `state.ts` the page's state and `refresh(...topics)`, the one way a change reaches the views (each view registers for the topics it reads, "photos", "photo", "pairing" or "settings", and is drawn again synchronously); `library.ts` the photos, their storage, measuring, output files and the engine's start; `photo-edit.ts` the selected photo, the shared editor and its controls (Undo, Reset, Swap side, its pins, chain and colours, Find colours); `result-view.ts` the working curve card and the expanded view's sheet, the card's and the view's corners drawn by one template; `expanded.ts` opening and closing the expanded view (view transitions); `history-view.ts` the tiles; `outputs.ts` Copy points and the downloads; `link.ts` pairing and sync, `pairing-view.ts` the computer pill and outboxes; `setup-view.ts` the setup card; `settings-view.ts` Settings and the chain strip; `capture.ts` Scan (`camera-view.ts`) and Upload; `main.ts` mounts them and loads. The views that build DOM use lit-html (`src/ui/html.ts`); the editor, the canvas and the animations stay imperative. | Tested in Node and in Chromium at phone size (`e2e/phone.spec.ts`, which also needs `npm install` in `relay/`; `e2e/camera.spec.ts`, with Chromium's fake camera). On a phone: iPhone Safari, the checklist passed (2026-12-02, docs/web-build.md Log); Android not yet (docs/open-items.md item 4). |
| `src/ui/` | What both pages share for their DOM. `dom.ts`: `$` (an element of the page's HTML by id), `el` (a new element), `esc` (text made safe for the HTML and SVG still written as strings: the drawings, the QR code, the print page), `reducedMotion`. `html.ts`: lit-html (Lit's templating alone: no components, no shadow DOM; BSD-3-Clause, in `public/third-party-notices.txt`), re-exported for the views drawn from state (`html`, `render`, `nothing`, `noChange`, `live`, `ref`, `repeat`, `unsafeSVG`; add a directive there when a view needs one), apart from `dom.ts` so that only the pages that draw with it carry it. `toast.ts`: the pages' toast (`toaster(box, {ms})`, shown by the class `on`, a new toast replacing the last, with an optional key such as Undo). | In Node with happy-dom (`dom.test.ts`, `html.test.ts`, `toast.test.ts`: `// @vitest-environment happy-dom` at a test file's top gives it a DOM), and through both pages' end-to-end tests. |
| `src/drawing/` | `chain-art.ts`: the chain as the pages draw it, from the chosen preset and its colours (the phone's strip under its header, its history tiles and the card of a curve whose photo was deleted; the desktop page's header, its list's thumbnails and the drawing in mm, where each curve's chain is faded behind it): the snap-fit link as seen from above (a head on every pin, the last hook's included, its rim a light ring edged dark on both sides; arms stepping down) for `contact: round` ring chains, link plates with a dot or ring on each pin for the others. | In Node (`chain-art.test.ts`, its test chains checked against `data/chain*.yaml`). |
| `src/photo/` | The photo editor both pages show: `view.ts` wires an SVG (the photo as its `<image>`, the markers of `draw.ts` over it) to `src/editor/`, for touch and mouse alike; `preview.ts` makes the downscaled copy it draws (for a HEIC the browser cannot decode, the engine makes it instead, with `downscale.ts`, and `CoreClient.onPreviews` hands it over); `photo.css` the markers' look. | Through both pages' end-to-end tests; `draw.ts` also in Node. |
| `src/styles/`, `src/fonts/` | What every page's look starts from: `tokens.css` the IBM Plex faces (`src/fonts/`, OFL), the palette in light and dark, the font stacks, the corners (`--radius`, `--radius-2`, `--radius-pill`) and the menus' arrow (`--chevron`); `base.css` the box model, the page's colours, `[hidden]`, the focus ring, `.mono` and the lamps' `pulse`. `src/phone/phone.css`, `src/desktop/style.css` and `src/pages/pages.css` `@import` both first (Vite inlines them into each page's CSS) and add or override their own tokens after (the phone its iOS font fallbacks and photo grey, the desktop its drawing's graticule); `photo.css`, `here.css`, `hell.css` and `print.css` use them through those. `public/404.css` is served as it is and copies the few it uses. | No test of its own: a change here shows in every page's end-to-end tests and screenshots. |
| `e2e/`, `scripts/` | The Playwright tests (`core.spec.ts` the worker through the desktop page's `desktop.engine()`, `desktop.spec.ts`, `phone.spec.ts`; `native.py` makes the photos and the native reference; `desktop-paired.spec.ts` the desktop page with a test phone, `desktop-phone-entry.ts`, through the dev relay; `relay-demo.spec.ts` the relay's demo pages) and the assets script. | |
| `src/relay/` | Pairing and delivery between the phone and desktop pages: `crypto.ts` (one secret → room id + AES-GCM key), `messages.ts` (the versioned curve message, the phone's chain as a card link and its design, checked on arrival, whether it knows its focal length and which it is (`focal`, for the strip and the Phone column), and the clipboard table), `link.ts` (the reconnecting socket; `LinkStatus.other`, whether a page of the other role is there: a second tab of the same page isn't one), `outbox.ts` / `inbox.ts` (at-least-once sending of each curve's latest revision, the desktop keeping the highest, and 100 curves: past that the oldest that nobody starred, named or measured there goes first, and the page says so; an outbox's storage key is per pairing), `sync.ts` (stars, names and deletions kept in step: the later star or name wins, a deletion stays), `pairing.ts` (the QR link, with the paired phone's chain as `chain=` for a phone that has lost its own, or the calibration wizard's as `use=`, which the phone always makes active, carried until the phone reports it back (D37); it strips `pair`, `chain` and `use` from the fragment, which a chain card's `cal` may share), `store.ts`, and `stores.ts` the pages' storage prefixes and the keys two pages share. | Written; tested against `relay/memory-relay.ts` (`delivery.test.ts`; `sync.test.ts` with a model phone, the pages open together and apart), and over real sockets against both relays and in two Chromium pages (`relay/README.md`). |
| `relay/` | The relay server, its own package (`relay/README.md`). `rules.ts` is its whole behaviour as pure functions; `memory-relay.ts` runs them in memory for tests; `worker.ts` is the Cloudflare Worker (a Durable Object per room, hibernating), `dev-relay.ts` the same in Node. | Deployed by `deploy.yml`, at `wss://relay.splinelink.com` (D32). |
| `stock/` | How many chains are left, beside `/buy/`'s button (D42): `worker.ts`, a Cloudflare Worker at `splinelink.com/api/stock` that asks Stripe with a restricted key and answers with the number alone, or null; `src/buy/stock.ts` is the page's side. Its README has the setup. | In Node (`worker.test.ts`, `src/buy/buy.test.ts`) and once under Cloudflare's runtime with a stand-in for Stripe. Not deployed: it needs the payment link and the key. |
| `src/pipeline/` | The pipeline in TypeScript (D18), with no Python and no OpenCV: what `engine.ts` runs. `decode.ts` (the browser decodes, Pillow's gray formula, or one colour channel alone: the chain's `gray_channel`, which the engine reads a photo again for); `cv.ts` (the OpenCV operations detection uses, as OpenCV 5.0 computes them); `detect.ts` (dots, the snap-fit chain's thin rims, a click snapped to one); `order.ts`, `rectify.ts` (with `lm.ts`, MINPACK's Levenberg–Marquardt as SciPy runs it), `contact.ts`, `chain.ts`, `chainlink.ts` (a chain card's link, `#cal=…`: docs/chain-link.md), `edits.ts`, `measure.ts` (`pipeline.measure`); `session.ts` (`PhotoSession`: options, the document, the editor's view with `drawing.ts`, the truth comparison in `truth.ts`); the files in `output.ts` (the JSON with `JSON.stringify`: the same document as Python's, `1` for its `1.0`) and `dxf.ts` (the same small DXF as `splinelink/dxf.py`); `live.ts` with `live-worker.ts` and `live-client.ts` (the overlay's analysis); `trace.ts`, a trace of one run for debugging and for checking another implementation stage by stage: off by default (each hook then one branch), on inside `traced()`, it records every threshold decision (`decide()`, keyed by position: a candidate's rounded centre, a pin's place on the chain) with its value and margin, and what each stage ended with (`stage()`), `scripts/trace-golden.ts` writing it for the golden inputs. Not ported: thick ring fiducials (no preset uses them). | Against Python, cv2 and Pillow: `cv.test.ts`, `detect.test.ts` (all 191 scenes from pixels with `SPLINELINK_FULL_GOLDEN=1`), `golden.test.ts`, `edits.test.ts`, `live.test.ts`, `session.test.ts` (documents and every file), `dxf.test.ts` (byte for byte), `chainlink.test.ts` (the vectors `tests/test_chainlink.py` reads too), and in Chromium `e2e/decode.spec.ts`. `npm run golden` and `scripts/golden_*.py` write the files. |
| `src/opening/` | The opening of a first visit, on both pages (D42), and its demo (D43): `opening.ts` the words and the demo's frame, `hero.ts` the controller (the things in turn, Pause, 30 pictures a second on a device that can't keep up more), `motion.ts` the shot (9.9 s: where the chain, the view and the part are at each second; pure), `things.ts` the four things as SVG drawings (each drawn once, in mm, with the chain's plane as the picture's own), `drawn.ts` the chain, the curve and the part moving over them, `overlay.ts` the phone's frame and rings. `drawn.test.ts` follows everything on the screen, 60 pictures a second, and fails on a jump or on something that appears at once. `scenes/` is generated by `experiments/demo_video/export_web.py`, which refuses a thing that the chain can't be lifted off; `motion.test.ts` checks the shipped ones too. | `hero.test.ts`, `motion.test.ts`, `drawn.test.ts`; `e2e/desktop-setup.spec.ts`. |
| `src/overlay/`, `src/camera/` | The live camera overlay: `blobs.ts` (fast dot and rim detector for video frames), `region.ts` (which part of the frame it reads and how finely: the region round the tracked chain, its rims a set size, else the whole frame or a quarter of it), `work-size.ts` (debug mode's Live work size: those sizes scaled down for a slow phone, or Auto), `reading.ts`, `coach.ts` (what to tell the person, when to take the still; limits calibrated on S5's renders, `minSpan` on the snap-fit chain), `session.ts` (the loop), `words.ts` (what the camera view says), `trace.ts` (the chain drawn over the video), `animate.ts` (the arrow eased and faded, the lock-on rings closing on the pins as the hold fills), `draw.ts` (all of it drawn on the camera view's canvas). `snap-frames.ts` draws the snap-fit chain into any region of a phone's frame, for the tests. `camera/qr-scan.ts` with `qr-worker.ts` (jsQR) looks for the desktop page's pairing code or a chain card in one frame every 30 video frames (about once a second), chain tracked or not, read at the stream's resolution (up to 2048 px) and then at half, the frame handed to the worker as a VideoFrame and drawn there where the live view grabs in a worker (else, or if that fails, drawn on the page as before; `?grab=main`), and `qr.ts` says whether a code is one for this page (it pairs without leaving the camera; the phone page's own address with `?debug` turns debug mode on in place, with Undo, the Home Screen app's way in). Every read comes with the code's corners in the video's pixels; `phone/code-note.ts` outlines the code in the camera view and says in a note what reading it did (or why nothing was done), the Undo keys included. `camera/choose.ts` picks the camera (O10), `camera/stream.ts` the stream's size (the full sensor, or 1440×1920 once the focal length is known), `camera/focal.ts` carries focal lengths between stills and frames, `camera/grab.ts` with `grab-worker.ts` grabs frames and finds their blobs in a worker (a VideoFrame handed over, drawn into the faster of two kinds of canvas; checked against the page's own grab first, and the page grabs where that fails or with `?grab=main`). The camera view's own parts: `camera/stream-control.ts` (asking for the camera, the lens switch, the stream's size, its constraints changed one at a time, the torch and the light meter), `camera/frame-loop.ts` (each frame to the grab worker or grabbed on the page, or to the QR scan), `camera/still.ts` (takePhoto, or a video frame) and `camera/info.ts` (its figures, `window.phone.camera`, and debug mode's info lines). `camera/nudge.ts` says when the live view half-locks (the chain in view 6 s, no still; with the focal length unknown, the camera view then offers to teach it). `camera/light.ts` says whether the light is too low (the exposure time Chrome on Android reports, the video's frame rate, the scan's whole frame's level and noise; with hysteresis); the camera view then says Low light and shows a Light key (the torch) where the camera has one (experiments/low_light). The chain's order and tilt come from `src/pipeline/live.ts` in its own small worker, so coaching starts with the first frame. | Tested in Node, and in Chromium with a fake camera (`e2e/camera.spec.ts`, `e2e/camera-snap.spec.ts` at three distances, `e2e/camera-qr.spec.ts` pairing from a code). On a phone: iPhone Safari, the camera view checklist passed (2026-12-02); Android partly (docs/open-items.md item 4). |
| `spikes/phone-capabilities/` | The S2/S3 test page for a real phone. | Done and tried on four phones; in Chromium with a fake camera (`e2e/phone-capabilities.spec.ts`). |
| `spikes/decode-check/` | A test page for a real phone: does the browser decode a phone's JPEG to Pillow's pixels (Safari uses its own decoder), and how fast is the TypeScript engine there. | In Chromium: Pillow's pixels and Python's pins exactly (`e2e/decode-check.spec.ts`). On an iPhone (docs/web-build.md Log): Safari decodes to within 2 gray levels of Pillow's. |
| `spikes/fusion-palette/` | The Fusion palette spike (S6, docs/fusion-palette.md): what a Fusion palette's browser can do, opened by the throwaway add-in `fusion/SplineWirePaletteSpike/`. A classic-script watchdog (user agent, Chromium, `adsk`, errors, the summary) and a module with the site's crypto, the live relay, localStorage across restarts and the add-in's round trips. | In Chromium with a stubbed `adsk.fusionSendData` (`e2e/fusion-palette.spec.ts`); the add-in in pytest with a fake `adsk`. Run in Fusion on Windows (2026-11-19, docs/fusion-palette.md); macOS deferred (D25). |
| `spikes/accuracy/`, `src/testbench/` | The accuracy test page for the real-world test series (docs/real-world-tests.md): a photo of a fixed-chain plaque or a contact gauge measured and scored at once against its known shape (`src/pipeline/scoring.ts` and `targets.ts`, ports of `splinelink/scoring.py` and `targets.py`), kept on the phone with its photo, and a report `splinelink score --report` reads. | In Node (`scoring.test.ts` against Python's scores, `bench.test.ts`) and in Chromium (`e2e/accuracy.spec.ts`). Used on an iPhone for the real-world tests (docs/real-world-tests.md). |
| `print/`, `buy/`, `privacy/`, `support/`, `phone/calibrate/`, `calibrate/`, `start/`, `src/print/`, `src/calibrate/`, `src/buy/`, `src/pages/` | The small pages beside the tool (D33, D39), in the tool's look (`src/pages/pages.css`) and with none of its code. Their header and footer are one file, `src/pages/shell.ts`, put in by the build (`vite.config.ts` pageShell); `public/404.html`, served as it is, repeats them. **`/print/`**, print your own: how many pins and the length they make (`src/print/length.ts`, D40), the default chain as one file laid out to print, or for any other count each part's own file, all made from `models/` by `npm run assets` (`scripts/step_parts.py`; `models/files.json` has the sizes the page shows, and the license is beside it), the colour change, the print guide, and the calibration wizard. **The wizard** (D37, D39, `src/calibrate/`): the calculator (`src/print/calibrate.ts`: the pitch from the outside and inside spans over N rims, the half width from widths across the chain, the checks with what most likely went wrong) one reading a step, three steps (`wizard.ts`, pure, with the pitch as it is typed; `view.ts`; `jaws.ts` draws the chain, to its link's outline, and the calipers with their jaws on the rims' edges; `calipers.ts` the calipers themselves, in mm at a real pair's sizes, with no maker's name), a refusal sending the person back to the step it is about. The pins in the chain are over every step and on the result (`view.ts` `PinCount`: `/print/`'s own count, or on a phone the one its link carries, `#pins=`, else the phone's), and go with the chain into both codes and the phone's settings. On a computer (`computer.ts`, on `/print/`) it ends in a pairing QR code for this computer whose `use=` carries the chain (`relay/pairing.ts`; stored as the desktop page's `use-chain`, `relay/stores.ts`) and Print a card (the chain card's own `#cal=` code, an 85 × 55 mm card, `@media print`); on a phone (`phone.ts`, **`/phone/calibrate/`**, inside the phone page's scope) it saves the chain in the phone page's settings as Calibrated and makes it the active chain. **`/buy/`**, a calibrated chain: the open run's checkout button, from the build's `VITE_BUY_URL` (`src/buy/buy.ts`), else "no run is open"; no price in the code. **`/privacy/`**: what the site, the relay and Cloudflare see and keep, each statement checked against the code (its comment lists where). **`/start/`** and **`/calibrate/`** are old addresses that lead on, to the tool and to `/print/#calibrate` (`src/pages/moved.ts`). `public/to-phone.js` sends a phone that opens `/` to `/phone/`. | In Node (`calibrate.test.ts`, the owner's measurements; `calibrate/wizard.test.ts`; `buy.test.ts`; `pages/shell.test.ts`) and in Chromium (`e2e/pages.spec.ts`: the wizard on a computer and on a phone, the addresses that lead on). |

## Rules of the road

- **Python is the reference** (decisions D2, D3). Anything computed here that Python also computes
  (`messages.pointsTsv`, `blobs.ts` against `detect.py`) has a test pinning it to Python's output.
- **Contracts live in one file each** and say so at the top: `src/core/protocol.ts` (page ↔ worker),
  `src/core/types.ts` (↔ `splinelink/session.py`), `relay/rules.ts` (page ↔ relay),
  `src/relay/messages.ts` (phone ↔ desktop). Change a contract and its other side together.
- **Logic is kept apart from the browser.** WebSocket, Worker, storage, timers and the camera are
  passed in, so every module here has tests that run in Node. Pages are thin.
- **Errors for people** follow the repo's rule: a Python `ValueError`'s message is shown as is
  (`Failure.kind === "person"`); anything else is a bug and is shown with its type.
- **Memory decides the shape of the core** (a 12-megapixel photo is 48 MB decoded, and detection takes some 235 MB more):
  few photos open in the worker at once, bytes transferred not copied, `CoreClient.restart()` to
  give the memory back.

## Deploying

`.github/workflows/deploy.yml` builds the site and deploys it, and the relay, to Cloudflare Workers
(D32 and D35 in `docs/web-build.md`): the site at `https://splinelink.com` (`wrangler.toml` in this folder:
`dist/` as static assets, no script), the relay at `wss://relay.splinelink.com` (`relay/wrangler.toml`;
`relay/README.md`, "Deploying", has the account steps). It runs only when started by hand (Actions,
Deploy, Run workflow), after the Web workflow has passed on the same commit.
There is no staging address (D31 in `docs/web-build.md`). User-facing features ship on the ordinary
pages, even before they are fully tried; debug mode (`?debug`) holds only data capture for testing and
its controls (D34). Everything is deployed only after the Web workflow passes. To undo a bad deploy, revert the change on `main` and run Deploy again.

Before the first run the owner sets up, once:

1. **The domain on Cloudflare.** Add `splinelink.com` to the Cloudflare account that runs the relay
   (free plan) and point its nameservers there at the registrar. Both Workers attach to it as custom
   domains (`routes` in each `wrangler.toml`); Cloudflare makes their DNS records and certificates.
   A deploy fails until the zone is active. `www.splinelink.com` is a Redirect Rule in the dashboard
   (Rules, Redirect Rules: *Custom filter expression* `http.host eq "www.splinelink.com"`; *Dynamic*,
   `concat("https://splinelink.com", http.request.uri.path)`, 301, query kept), with a proxied DNS record
   for `www` (`AAAA`, `100::`) so the rule sees its requests.
   In SSL/TLS, Edge Certificates: **Always Use HTTPS** on (an address typed without `https://` may open
   over plain http, where the browser gives the page no camera and the relay refuses it; the 301 keeps the
   path and the browser keeps the `#…`), and **HSTS** on (max-age 1 month, include subdomains, no preload;
   raise the max-age once nothing on the domain needs plain http, and preload only for good: leaving
   browsers' preload list takes months). Both set on 2026-12-19. Should a page still open over http, the
   camera's failure card offers the same page at `https://` (`src/phone/https.ts`).
2. **Secrets** (Settings, Secrets and variables, Actions, Secrets): `CLOUDFLARE_API_TOKEN`, a token
   made from Cloudflare's *Edit Cloudflare Workers* template, and `CLOUDFLARE_ACCOUNT_ID`, the
   account id shown in the Cloudflare dashboard. If a deploy is refused when it attaches a custom
   domain, give the token *Zone, DNS, Edit* on `splinelink.com` as well. Both jobs fail without the
   token. The token needs rights on both zones, `splinelink.com` and `splinewire.com`, while the relay
   answers at both (below): if it was made for one zone only (*Zone Resources*: a specific zone), add
   `splinelink.com` to it.
3. **Variable** (same page, Variables): `RELAY_URL = wss://relay.splinelink.com`, no trailing slash.
   The build bakes it into the pages as `VITE_RELAY_URL` (`src/relay/config.ts`). It is not a secret:
   every page carries it. Without it the pages say they have no relay.
   `BUY_URL`, optional: the Stripe payment link's address (https), baked into `/buy/` as `VITE_BUY_URL`
   (`src/buy/buy.ts`). Unset, the page's Buy button is off. A new payment link changes the variable and is
   deployed again. Once it is set, Deploy also puts up the stock count's Worker (`stock/README.md` has its
   steps: the payment link's id, and the Stripe key as a Cloudflare secret, never in this repository).
4. **Guards on the cost** (in place since 2026-12-21). The site's files are free; only the Workers are billed, and
   almost all of the relay's cost is Durable Objects. The risk is abuse, not visitors: hibernated sockets cost
   nothing, and a pairing takes a handful of requests.
   - *Spend limits* (Billing): one for Workers and a separate one for Durable Objects, since neither counts the
     other. At a limit Cloudflare stops that product until the limit is raised or the month turns: the site stays up
     and pairing stops. Metering can lag, so a little overspend is possible.
   - *A rate limiting rule* (Security, WAF) in each zone: `starts_with(http.request.uri.path, "/room/")`, by IP,
     30 requests per 10 seconds, Block. The free zone plan allows one rule a zone, and only the path in its
     expression, not the host; `/room/` is only the relay's. The one in the `splinewire.com` zone covers the relay's
     old address. Blocked requests never reach the Worker and are not billed. Inside a connection the relay limits
     itself (`relay/README.md`).
   - *The budget alert*, Cloudflare's default at $10.
5. **Email.** `contact@` and `support@splinelink.com`, which the pages name, are forwarded by Cloudflare's Email
   Routing (in the zone: Email, Email Routing). Sending is open (`docs/open-items.md`, *The move to splinelink.com*).

The relay accepts pages from `ALLOWED_ORIGINS` in `relay/wrangler.toml` only (`https://splinelink.com`,
and `https://splinewire.com` until 2027-01-31; scheme and host, no path). Pages served from anywhere else, `localhost` included, are refused: point a
development page at a local relay instead (`npm run relay` in `relay/`, which the pages use by default in development).

### The old address, splinewire.com (D35)

The site was at `https://splinewire.com` until 2026-12-12. The zone stays registered and on the same
Cloudflare account, and only redirects. The Workers kept their names (`splinewire-site`,
`spline-wire-relay`): a new name would make a new Worker and leave the old one holding its domain.
`wrangler deploy` replaces a Worker's custom domains with its `routes`, so the first deploy after the
rename detached `splinewire.com` from the site and deleted its DNS record. Then, once, in the
`splinewire.com` zone:

1. **DNS:** a proxied record for the apex so Cloudflare sees its requests: type `AAAA`, name `@`,
   content `100::`, proxied (orange cloud). `www` keeps its proxied record.
2. **Rules, Redirect Rules,** one rule in place of the old `www` one: *Custom filter expression*
   `(http.host eq "splinewire.com") or (http.host eq "www.splinewire.com")`; *Dynamic*,
   `concat("https://splinelink.com", http.request.uri.path)`, status **301**, *Preserve query string* on.
   Every path goes to the same path on the new address in one hop. A redirect rule rather than a
   Worker on the old domain: no code to deploy or keep, no Worker requests, and it stays in place
   whatever the repo deploys; it needs nothing from the site.
3. **Check:** `curl -sI https://splinewire.com/phone/?x=1` answers `301` with
   `location: https://splinelink.com/phone/?x=1`. A browser keeps the `#…` part across the redirect,
   so a printed card's `https://splinewire.com/phone/#cal=…` opens the new phone page with its chain
   (`e2e/redirect.spec.ts` proves it with a server answering as the rule does).

`relay.splinewire.com` is not redirected: the relay Worker keeps it as a second custom domain, with
`https://splinewire.com` in `ALLOWED_ORIGINS`, until **2027-01-31**, for pages loaded from the old
address before the move and still open (they carry the old relay address and send the old origin;
the pairing protocol is unchanged, so they meet new pages in the same rooms). Then take that route
and that origin out of `relay/wrangler.toml` and deploy (`docs/open-items.md`, *The old relay address*).

The site needs no server configuration:

- **Paths.** `vite.config.ts` has `base: "./"`, so every address in the built pages is relative and
  the site works under any path without a rebuild. The phone page is `phone/` under it; `/phone`
  answers with a redirect to `/phone/` (`html_handling` in `wrangler.toml`), and browsers keep the
  `#…` part of a pairing or chain card's link across it. A missing file is a 404 with the site's
  `404.html` (`public/`, absolute URLs, so it works at any depth). The retired service worker
  `sw.js` (D29) is gone: no page has registered it since 2026-11-25, before the site had its own
  domain, so the phone page no longer looks for one (removed with the move to splinelink.com, D35). `robots.txt` keeps `spikes/` out of search, and
  `third-party-notices.txt` lists the libraries and fonts the site ships, with their licenses.
- **Headers.** The site is not cross-origin isolated (COOP/COEP), and does not need to be: nothing in
  it uses `SharedArrayBuffer` (checked in `src/`, the built pages and libheif's `libheif.js`, a build
  without threads), and the end-to-end tests run against `vite preview`, which sends no such headers
  either (`e2e/desktop.spec.ts` asserts `crossOriginIsolated` is false).
- **Size.** `dist/` is about 4.5 MB in about 50 files, the largest libheif's wasm (1.5 MB, fetched only
  for a HEIC photo) and the decode-check spike's test image (1.5 MB), well within Workers static
  assets' limits (25 MiB a file, 20,000 files on the free plan).

## Pictures

The pictures on `/print/` and `/buy/` (`src/print/img/`, `src/pages/img/`) are renders of the link's own files in
`models/`, not photographs: the three parts, the side view, the snap and the chain flat and wrapped. One script makes
them all, in about a minute, from the repository's root (run it again after a change to `models/`):

```bash
uv run --with cadquery-ocp python experiments/site_renders.py                             # all eight, into the site
uv run --with cadquery-ocp python experiments/site_renders.py side wrap --out out/renders  # some, to look at first
```

It prints each picture's size: set the `<img>`'s `width` and `height` to it (`tests/test_site_renders.py` checks). Replace
them with photographs of a real chain when there are some (docs/open-items.md). Everything else drawn on the pages is SVG made in code, most of it from the chain's numbers
(`src/drawing/chain-art.ts`; the wizard's chain and calipers, `src/calibrate/`). To make or replace a picture, follow the
`make-asset` skill (`.claude/skills/make-asset/`), whose `preview.mjs` shows one at the widths it has on the page.
