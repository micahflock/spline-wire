# web/ — the website

The code map of https://splinelink.com, how its parts fit and how it is deployed. The design, the decisions (D34 and the like) and the
current status are in [docs/web-build.md](../docs/web-build.md), the dated record in [its log](../docs/web-build-log.md).

```bash
npm install
npm test            # vitest: every unit test, no browser needed
npm run typecheck
npm run lint        # Biome's lint rules (biome.jsonc: the rules turned off say why; no formatter)
npm run knip        # unused files, exports and dependencies, here and in relay/ (knip.jsonc, relay/knip.jsonc)
npm run assets      # chains.json, the add-ons' downloads and the chain's model files -> public/ (needs uv)
npm run dev         # the desktop page at /, the phone page at /phone/, and the small pages (relay: cd relay && npm run relay)
npm run build       # dist/, after tsc (refuses to build code that does not typecheck)
npm run build:site  # dist/ with vite build alone, for CI, whose Typecheck step has run tsc
npm run golden      # Python's detections and measurements on simulated photos ->
                    # src/pipeline/golden/scenes.json.gz, for the TypeScript port's tests (Golden files, below)
npx vite-node scripts/trace-golden.ts -- --out trace.json.gz [--all] [--options o.json --photo p.png]...
                    # the engine traced (src/pipeline/trace.ts) over the golden inputs: its
                    # decisions near their thresholds and each stage's result, one gzipped JSON
npm run e2e         # Playwright: builds, serves dist/ and tests every page in Chromium, measuring
                    # synthetic photos against native Python (End-to-end tests, below; needs npm install
                    # in relay/). E2E_PREBUILT=1 serves the dist/ there is instead of building (CI does).
```

`npm run assets` (`scripts/assets.py`) must run before `dev`, `build` or `e2e`, and again after a
change to `data/`, `models/` or an add-on it packages (`fusion/splinelink/`, `freecad/splinelink/`,
`blender/splinelink/`, `onshape/splinelink.fs`). It also checks that `package.json`'s version, which the
pages show, is `splinelink.__version__`: bump both together. CI: `.github/workflows/web.yml` runs every check
above and the relay's (`relay/README.md`); `deploy.yml` deploys, by hand only (see Deploying).

**Golden files.** After a change to the pipeline in Python, run `npm run golden` first (its photos are cached in `out/`), then from the
repository's root `uv run python web/scripts/golden_cv.py`, `golden_detect.py`, `golden_edits.py` and `golden_session.py`, in that
order: the later ones use what the earlier ones wrote. `golden_dxf.py` (after `dxf_template.py`, if the DXF's template changes),
`golden_heif.py` and `golden_scoring.py` (also the test targets, `targets.json`) stand alone. `npm test` then shows where the port differs.

`npm run icons` (`scripts/icons.ts`) renders every icon from the master logo in `../brand/` (its README): the site's
`public/favicon.svg`, `favicon.ico` and `apple-touch-icon.png`, which `vite.config.ts` links from every page's `<head>`,
the web app manifests' `icon-192.png`, `icon-512.png` and `icon-maskable-512.png` (the manifests themselves,
`public/manifest.webmanifest` for the desktop page and `public/phone/manifest.webmanifest`, are written by hand),
the add-in's logo buttons and the store icons.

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

| Folder | What it is |
|---|---|
| `index.html`, `src/desktop/` | The desktop page, at the site's root; with `?fusion`, the page in the Fusion add-in's palette |
| `phone/index.html`, `src/phone/` | The phone page |
| `src/camera/`, `src/overlay/` | The phone page's camera view: the camera and its frames, and what is found, said and drawn over them |
| `src/core/` | The measuring engine's worker and the page's side of it |
| `src/pipeline/` | The pipeline in TypeScript, which the engine runs |
| `src/relay/` | Pairing, encryption and delivery between the phone and the desktop |
| `src/editor/`, `src/photo/` | The photo with its pins, as both pages show it for correcting |
| `src/opening/` | The opening words and the demo of a first visit, on both pages |
| `src/drawing/`, `src/ui/`, `src/styles/`, `src/fonts/` | What the pages share: the drawn chain, DOM helpers, tokens and base CSS, IBM Plex |
| `print/`, `buy/`, `privacy/`, `support/`, `phone/calibrate/`; `src/print/`, `src/calibrate/`, `src/buy/`, `src/pages/` | The small pages and the calibration wizard |
| `calibrate/`, `start/` | Old addresses that lead on (`src/pages/moved.ts`) |
| `spikes/`, `src/testbench/` | Test pages for real phones and for Fusion, on the live site too |
| `relay/`, `stock/` | The two Workers: the relay ([README](relay/README.md)) and the stock count beside `/buy/`'s button ([README](stock/README.md)) |
| `e2e/`, `scripts/` | The Playwright tests; the scripts behind the `npm run` commands and the golden files |
| `public/` | Files served as they are; part of it is made by `npm run assets` and `npm run icons` |

Each module says what it does and why at its top. A module's unit tests are beside it (`x.test.ts`) and run in Node, some with
happy-dom.

### The desktop page, `src/desktop/`

Its state is in one module; after every change `refresh()` draws the views again, synchronously, with lit-html (D36).

| Module | Job |
|---|---|
| `state.ts`, `main.ts` | What the page knows, and `refresh()`; starting the page, drawing it, page-wide events (dropped photos, Ctrl+C, Ctrl+Z) |
| `link.ts`, `status.ts` | Pairing, the relay and what the phone says; the link's status in words |
| `use-chain.ts` | The wizard's chain, carried by the pairing code until the phone reports it back |
| `list-view.ts`, `selection.ts`, `title.ts`, `when.ts` | The list of curves; which one is on show; the tab's title; times |
| `curve-view.ts`, `side-view.ts` | The page's middle (curve, readout, exports, or what stands there before a curve); the header and what is round the list |
| `plot.ts`, `spline.ts`, `qr.ts`, `svg.ts` | Drawing: the curve in mm, its spline, QR codes, icons |
| `curve-edits.ts`, `undo.ts`, `swap.ts`, `corners.ts` | Changes to a curve: Undo and Reset, Swap side, sharp corners (D27). `wrap-sim.ts` simulates the chain on corners, for tests only |
| `clipboard.ts`, `copy-as.ts`, `names.ts` | Copy points, Copy as SVG and OpenSCAD, the downloads' names |
| `cad.ts`, `cad-pick.ts`, `help.ts` | The CAD programs and the exports each shows; picking them; each one's install and import steps |
| `setup.ts`, `setup-view.ts`, `fold.ts`, `coach.ts` | The strip and the settings under the tool (D38); folding headings; the steps from pairing to the first curve |
| `here.ts`, `measure-settings.ts` | Measuring a photo on the computer (D9), loaded only then; its settings |
| `fusion.ts`, `fusion-ui.ts` | The `?fusion` mode: the bridge to the add-in and its contract; its controls |
| `wording.ts`, `confirm.ts`, `test-card.ts` | Warnings and notes in words; the question before Delete and Unpair; a chain card on the screen (`?debug`) |

### The phone page, `src/phone/`

A module that changes state calls `refresh(...topics)`, and every view registered for one of the topics is drawn again.

| Module | Job |
|---|---|
| `state.ts`, `main.ts` | The page's state and `refresh()`; mounting the views and loading |
| `library.ts`, `photos.ts`, `measurer.ts` | The photos and their measuring; their storage in IndexedDB; the queue, one photo at a time |
| `capture.ts`, `camera-view.ts`, `code-note.ts` | Scan and Upload; the camera view; what it says of a QR code it reads |
| `photo-edit.ts`, `taps.ts` | The selected photo's pins, side, count and colors; the double tap |
| `result-view.ts`, `expanded.ts`, `history-view.ts`, `outputs.ts` | The working curve's card and the expanded view; opening and closing that view; the tiles; Copy points and downloads |
| `link.ts`, `send.ts`, `pairings.ts`, `pairing-view.ts`, `curve.ts` | Pairing and sync; when a curve is sent (D26); the paired computers, one website and one Fusion at most; the computer pill; the curve message |
| `settings.ts`, `settings-view.ts` | The settings and their storage; Settings and the chain strip |
| `calibration.ts`, `colours.ts`, `card-error.ts` | The phone's calibrated chains; a chain's colors by name, or found from a photo; a refused chain card in words |
| `exif.ts`, `lenses.ts` | The focal length, remembered per lens (D17) |
| `intro.ts`, `setup.ts`, `setup-view.ts` | The opening on a phone with nothing yet (D42); the setup card (D37) |
| `wording.ts`, `labels.ts`, `drawings.ts`, `icons.ts` | Warnings, notes and errors in words (the desktop page's Measure a photo uses them too); a photo's name and tag; the page's drawings |
| `storage.ts`, `browser.ts`, `https.ts` | Private tabs and whether the browser keeps the data ([docs/storage.md](../docs/storage.md)); browser and phone model; the page's https address |
| `hell.ts`, `hell.css` | HELL MODE, a hidden look: 666 as the pins turns it on or off |

### The camera view, `src/camera/` and `src/overlay/`

| Module | Job |
|---|---|
| `camera/choose.ts`, `stream.ts`, `stream-control.ts` | Which camera (D16); the stream's size; opening it, switching lens, torch |
| `camera/frame-loop.ts`, `grab.ts`, `grab-worker.ts` | Each video frame, grabbed and searched in a worker, or on the page where that fails (`?grab=main` forces it) |
| `overlay/blobs.ts`, `region.ts`, `work-size.ts` | The fast detector of dots and rims; which part of the frame it reads, and how finely |
| `overlay/session.ts`, `reading.ts`, `coach.ts`, `pin-count.ts` | The loop; one frame's reading; what to tell the person and when to take the still; a wrong pin count |
| `overlay/words.ts`, `draw.ts`, `trace.ts`, `animate.ts` | What the view says; what it draws over the video |
| `camera/still.ts`, `focal.ts` | The still, or a video frame; focal lengths between stills and frames |
| `camera/qr-scan.ts`, `qr-worker.ts`, `qr.ts` | QR codes in the frames (jsQR); what a code means for the page |
| `camera/light.ts`, `nudge.ts`, `failure.ts`, `info.ts` | Low light; help when no photo is taken; a camera that can't be used; the figures debug mode shows |

The chain's order and tilt come from `src/pipeline/live.ts`, in a small worker of its own (D13). `overlay/snap-frames.ts` draws
frames of the snap-fit chain for the tests.

### The engine and the pipeline, `src/core/` and `src/pipeline/`

`core/client.ts` makes a page's typed calls, `core/rpc.ts` carries them (the live view's workers use it too), and
`core/engine.ts` answers in the worker. `core/remarks.ts` has the codes of warnings, notes and errors.

| `src/pipeline/` | Job | In Python |
|---|---|---|
| `decode.ts`, `heif.ts`, `photo-info.ts` | A photo's bytes to gray, or one color channel; HEIC through libheif (D28); its EXIF | `pipeline`, `session`, Pillow |
| `detect.ts`, `cv.ts` | Finding the fiducials (thick rings aren't ported: no preset uses them); the OpenCV operations it needs | `detect`, OpenCV |
| `order.ts`, `rectify.ts`, `contact.ts`, `edits.ts`, `measure.ts` | The steps, a person's corrections, and all of it together | `order`, `rectify`, `contact`, `edits`, `pipeline` |
| `lm.ts`, `numeric.ts` | Least squares and small numerics, as SciPy and NumPy compute them | SciPy, NumPy |
| `session.ts`, `drawing.ts`, `truth.ts` | A photo measured into the document the pages read | `session`, `pipeline` |
| `output.ts`, `dxf.ts`, `dxf-template.ts` | The files (D19) | `output`, `dxf`, `dxf_template` |
| `chain.ts`, `chainlink.ts` | The chain; a chain card's link ([docs/chain-link.md](../docs/chain-link.md)) | `chain`, `chainlink` |
| `live.ts`, `live-worker.ts`, `live-client.ts` | The live view's analysis and its worker | `live` |
| `scoring.ts`, `targets.ts` | Test photos scored against known shapes | `scoring`, `targets` |
| `trace.ts` | Every threshold decision of a run recorded, for debugging; off by default | |

`detect.test.ts` measures every rendered golden scene from its pixels with `SPLINELINK_FULL_GOLDEN=1`, once
`npm run golden` has rendered them (`out/`).

### The relay's client, `src/relay/`

| Module | Job |
|---|---|
| `crypto.ts`, `pairing.ts` | The secret, the room and the key (D11); the QR link, with the chain it may carry (`chain=`, `use=`; D37) |
| `messages.ts`, `files.ts` | The messages, checked on arrival, and the clipboard table; the packed output files (D14) |
| `link.ts`, `config.ts`, `device.ts` | The socket, reconnecting; the relay's address (`?relay=` for tests); this device's name |
| `outbox.ts`, `inbox.ts`, `sync.ts` | The phone's unsent curves; the desktop's curves; stars, names and deletions kept in step (D26) |
| `store.ts`, `stores.ts` | localStorage behind a small interface; the storage keys that several pages use |

### The opening, `src/opening/` (D42, D43)

`opening.ts` has the words, `hero.ts` runs the demo, `motion.ts` is the shot (what is where at each second), `things.ts` draws the
four things, `drawn.ts` moves the chain and the part over them, and `overlay.ts` is the phone's frame. `scenes/` is written by
`experiments/demo_video/export_web.py`, which refuses a thing that the chain can't be lifted off.

### The small pages (D33, D39)

`src/pages/shell.ts` has their header and footer, put in by the build; `public/404.html`, served as it is, repeats them.
`src/pages/pages.css` is their look. `public/to-phone.js` sends a phone that opens `/` to `/phone/`.

| Page | Code |
|---|---|
| `/print/` | `src/print/`: `length.ts` the pin count and the length it makes (D40), `calibrate.ts` the calibration's arithmetic. The model files come from `models/`, by `scripts/step_parts.py` in `npm run assets` |
| The calibration wizard, on `/print/` and `/phone/calibrate/` | `src/calibrate/`: `wizard.ts` the steps, `view.ts` their drawing, `jaws.ts` and `calipers.ts` the pictures; `computer.ts` ends in a pairing code and a card to print, `phone.ts` saves the chain on the phone |
| `/buy/` | `src/buy/`: `buy.ts` the checkout's button, from `VITE_BUY_URL`; `stock.ts` the count. There is no price in the code |
| `/privacy/`, `/support/` | Text only. `/privacy/` is kept in step with what the pages and the iPhone app do (D44) |

### Test pages

| Page | What it answers |
|---|---|
| `spikes/accuracy/`, with `src/testbench/` | How far a test photo is from its known shape ([docs/real-world-tests.md](../docs/real-world-tests.md)) |
| `spikes/decode-check/` | Whether a phone's browser decodes a JPEG to Pillow's pixels, and how fast the engine is there |
| `spikes/phone-capabilities/` | Which ways of getting a photo keep the focal length, and what the camera stream gives (S2, S3) |
| `spikes/fusion-palette/` | What a palette's browser can do in Fusion (S6), opened by `fusion/SplineWirePaletteSpike/` |

### End-to-end tests, `e2e/`

In Chromium, against native Python where something is measured (`native.py`).

| Tests | Cover |
|---|---|
| `core`, `decode` | The engine's worker; decoding against Pillow |
| `desktop`, `desktop-setup`, `desktop-paired`, `test-card`, `fusion` | The desktop page: measuring a photo, first visit and settings, paired with a test phone, the debug card, the `?fusion` mode |
| `phone`, `phone-intro` | The phone page and its opening (`skip-intro.ts` takes the other tests past it) |
| `camera`, `camera-snap`, `camera-qr` | The camera view, with Chromium's fake camera |
| `pages`, `calibrate-handoff` | The small pages; the wizard's chain sent to a phone |
| `csp`, `manifest` | The security headers and the web app manifests |
| `relay-demo`, `accuracy`, `decode-check`, `phone-capabilities`, `fusion-palette` | The relay's demo pages and the test pages |

## Rules of the road

- **Python is the reference** (D3, D18). Anything computed here that Python also computes
  (`messages.pointsTsv`, `blobs.ts` against `detect.py`) has a test pinning it to Python's output.
- **Contracts live in one file each** and say so at the top. Change a contract and its other side together:

  | File | Between |
  |---|---|
  | `src/core/protocol.ts` | page ↔ worker |
  | `src/core/types.ts` | ↔ `splinelink/session.py`: the measurement's document |
  | `src/core/remarks.ts` | ↔ `splinelink/remarks.py`: the codes of warnings, notes and errors; both are tested against `remarks-vectors.json` |
  | `relay/rules.ts` | page ↔ relay |
  | `src/relay/messages.ts` | phone ↔ desktop. The iPhone app uses these messages too, with `crypto.ts` and `relay/rules.ts` (D44): tell the owner before a change to them is deployed |
  | `src/desktop/fusion.ts` | page ↔ `fusion/splinelink/palette.py` |
  | `src/pipeline/chainlink.ts` | ↔ `splinelink/chainlink.py`: a chain card's link; both are tested against `chainlink-vectors.json` |

- **Logic is kept apart from the browser.** WebSocket, Worker, storage, timers and the camera are
  passed in, so every module here has tests that run in Node. Pages are thin.
- **Errors for people** follow the repo's rule: a Python `ValueError` (a `PipelineError` here) reaches the page as
  `Failure.kind === "person"`, and its message is shown under a heading and with advice picked by its `problem` code;
  anything else is a bug and is shown with its type.
- **Warnings, notes and errors are worded by code,** never by matching a sentence (`src/phone/wording.ts`,
  `src/desktop/wording.ts`). A code without words there does not compile.
- **Memory decides the shape of the core** (a 12-megapixel photo is 48 MB decoded, and detection takes some 235 MB more):
  few photos open in the worker at once, bytes transferred not copied, `CoreClient.restart()` to
  give the memory back.

## Deploying

`.github/workflows/deploy.yml` builds the site and deploys it, and the relay, to Cloudflare Workers
(D35 in `docs/web-build.md`): the site at `https://splinelink.com` (`wrangler.toml` in this folder:
`dist/` as static assets, no script), the relay at `wss://relay.splinelink.com` (`relay/wrangler.toml`;
`relay/README.md`, "Deploying", has the account steps). It runs only when started by hand (Actions,
Deploy, Run workflow), and can be started right after a push: its first job waits for the Web workflow
(`.github/scripts/web-passed.sh`) and nothing is deployed unless it passed on that commit, or on an
earlier one with the same files under `web.yml`'s paths. There is no staging address (D34). To undo a bad
deploy, revert the change on `main` and run Deploy again.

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
   browsers' preload list takes months). Both are set. Should a page still open over http, the
   camera's failure card offers the same page at `https://` (`src/phone/https.ts`).
2. **Secrets** (Settings, Secrets and variables, Actions, Secrets): `CLOUDFLARE_API_TOKEN`, a token
   made from Cloudflare's *Edit Cloudflare Workers* template, and `CLOUDFLARE_ACCOUNT_ID`, the
   account id shown in the Cloudflare dashboard. If a deploy is refused when it attaches a custom
   domain, give the token *Zone, DNS, Edit* on `splinelink.com` as well. The jobs fail without the
   token. It needs rights on the `splinelink.com` zone; the first deploy that takes `relay.splinewire.com` off the
   relay still needs the `splinewire.com` zone too, and later ones don't (`docs/open-items.md`, *The move to splinelink.com*).
3. **Variable** (same page, Variables): `RELAY_URL = wss://relay.splinelink.com`, no trailing slash.
   The build bakes it into the pages as `VITE_RELAY_URL` (`src/relay/config.ts`). It is not a secret:
   every page carries it. Without it the pages say they have no relay.
   `BUY_URL`, optional: the Stripe payment link's address (https), baked into `/buy/` as `VITE_BUY_URL`
   (`src/buy/buy.ts`). Unset, the page's Buy button is off. A new payment link changes the variable and is
   deployed again. Once it is set, Deploy also puts up the stock count's Worker (`stock/README.md` has its
   steps: the payment link's id, and the Stripe key as a Cloudflare secret, never in this repository).
4. **Guards on the cost,** all in place. The site's files are free; only the Workers are billed, and
   almost all of the relay's cost is Durable Objects. The risk is abuse, not visitors: hibernated sockets cost
   nothing, and a pairing takes a handful of requests.
   - *Spend limits* (Billing): one for Workers and a separate one for Durable Objects, since neither counts the
     other. At a limit Cloudflare stops that product until the limit is raised or the month turns: the site stays up
     and pairing stops. Metering can lag, so a little overspend is possible.
   - *A rate limiting rule* (Security, WAF) in the zone: `starts_with(http.request.uri.path, "/room/")`, by IP,
     30 requests per 10 seconds, Block. The free zone plan allows one rule a zone, and only the path in its
     expression, not the host; `/room/` is only the relay's. Blocked requests never reach the Worker and are not
     billed. Inside a connection the relay limits itself (`relay/README.md`).
   - *The budget alert*, Cloudflare's default at $10.
5. **Email.** `contact@` and `support@splinelink.com`, which the pages name, are forwarded by Cloudflare's Email
   Routing (in the zone: Email, Email Routing). `support@` also sends, from Gmail (*Send mail as*) through Cloudflare's Email
   Sending: `smtp.mx.cloudflare.net`, port 465, SSL, user name `api_token`. `contact@` only receives.

The relay accepts pages from `ALLOWED_ORIGINS` in `relay/wrangler.toml` only (`https://splinelink.com`; scheme and
host, no path). Pages served from anywhere else, `localhost` included, are refused: point a development page at a local
relay instead (`npm run relay` in `relay/`, which the pages use by default in development).

### The old address, splinewire.com (D35)

It only redirects, by a rule in the Cloudflare dashboard, on the same account. Nothing in the code supports it. In the
`splinewire.com` zone:

1. **DNS:** proxied records (orange cloud) for the apex and `www`, so that Cloudflare sees their requests: type `AAAA`,
   content `100::`.
2. **Rules, Redirect Rules,** one rule: *Custom filter expression*
   `(http.host eq "splinewire.com") or (http.host eq "www.splinewire.com")`; *Dynamic*,
   `concat("https://splinelink.com", http.request.uri.path)`, status **301**, *Preserve query string* on.
3. **Check:** `curl -sI "https://splinewire.com/phone/?x=1"` answers `301` with
   `location: https://splinelink.com/phone/?x=1`.

The Workers keep their names from before the rename, `splinewire-site` and `spline-wire-relay`: a new name would make a new
Worker and leave the old one holding its domain. `wrangler deploy` replaces a Worker's custom domains with its `routes`.

### What the build gives

The site needs no server configuration:

- **Paths.** `vite.config.ts` has `base: "./"`, so every address in the built pages is relative and
  the site works under any path without a rebuild. The phone page is `phone/` under it; `/phone`
  answers with a redirect to `/phone/` (`html_handling` in `wrangler.toml`), and browsers keep the
  `#…` part of a pairing or chain card's link across it. A missing file is a 404 with the site's
  `404.html` (`public/`, absolute URLs, so it works at any depth). `robots.txt` keeps `spikes/` out of search, and
  `third-party-notices.txt` lists the libraries and fonts the site ships, with their licenses.
- **Headers.** The build writes the security headers, with the content security policy, to `dist/_headers`
  (`vite.config.ts` `securityHeaders`; `e2e/csp.spec.ts` tests the pages under them). The site is
  not cross-origin isolated (COOP/COEP), and does not need to be: nothing in it uses `SharedArrayBuffer` (checked in `src/`, the built pages and libheif's `libheif.js`, a build
  without threads), and the end-to-end tests run against `vite preview`, which sends no such headers
  either (`e2e/desktop.spec.ts` asserts `crossOriginIsolated` is false).
- **Size.** `dist/` is about 6 MB in about 100 files, the largest libheif's wasm (1.5 MB, fetched only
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
them with photographs of a real chain when there are some (docs/open-items.md, *Before launch*). Everything else drawn on
the pages is SVG made in code, most of it from the chain's numbers (`src/drawing/chain-art.ts`; the wizard's chain and calipers, `src/calibrate/`). To make or replace a picture, follow the
`make-asset` skill (`.claude/skills/make-asset/`), whose `preview.mjs` shows one at the widths it has on the page.
