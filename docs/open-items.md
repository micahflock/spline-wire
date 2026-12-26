# Open items

[← Back to the README](../README.md)

What should be done. What might be done later is in [future-work.md](future-work.md); the website's decisions and status are in [web-build.md](web-build.md). An item that is done or dropped comes off this list: its result is in the document about its subject, or in the [log](web-build-log.md). Refer to a section by its name.

**Where things stand (2026-12-26).** The site is live with the pages as they will be at launch (Deploy run 101). Measuring with the snap-fit chain on an iPhone is characterized, on a 60.4 mm cylinder (*Real-world accuracy*), and a photo becomes a curve in a Fusion sketch on Windows in under 5 seconds with the add-in's palette, or about 10 with Copy points and Paste from splinelink ([real-world-tests.md](real-world-tests.md), phase 4). What is open, in risk order:

| | What | Needs | Where |
|---|---|---|---|
| – | **The iPhone app and the new curve message,** before anything is deployed | the owner | *Before the next Deploy* |
| 0 | **The launch audit's new fit on real photos.** Checked on simulated photos and one real frame only | the owner's test photos | *Real-world accuracy* |
| 1 | **Android.** The first readings were poor: 1–2 frames a second on one phone, and no lock on a Galaxy until its lens was set. Changed since (2026-12-26), not tried on a phone | an Android phone | *Android, in one sitting* |
| 2 | **What the pages need for launch:** Stripe, the 3MF, print settings, photographs | the owner | *Before launch* |
| 3 | **What is new on the phone page since 2026-12-02,** mostly not tried on a phone | an iPhone | *iPhone: what is new* |
| 4 | **The add-ins:** Onshape's feature has never been run, and nothing has been tried in Fusion on a Mac | Onshape, a Mac | *Workflow and CAD* |
| 5 | **The rest of the move to splinelink.com:** add-ins, the repository | the owner | *The move to splinelink.com* |

## Before the next Deploy

The curve's message and what the pages store changed on 2026-12-26 (warnings by code; D45).

- [ ] **The iPhone app** (the owner). It uses the same relay messages. The computer's page now takes only version 2 of a curve (`CURVE_VERSION`, `web/src/relay/messages.ts`): version 1, with warnings as sentences, is ignored without a word. Does the app send curves today, and can it be updated together with the website? If not, the computer's page has to take version 1 as well until it is.
- [ ] **Export the curves to keep.** Curves measured on the computer itself, and curves whose photo is no longer on the phone (it keeps the newest 10 by default), are gone after the deploy. The other photos are measured and sent again by themselves, and nothing needs pairing again.
- [ ] **On the day:** close any sketch open in Fusion, because curves sent again are inserted again. Reload the computer's page and the Fusion palette before the phone's.

## The move to splinelink.com

The site, the relay, the redirects from the old addresses, email and the guards on costs are done (how they are set up: [web/README.md](../web/README.md), *Deploying*; the decision: D35 in [web-build.md](web-build.md)). Left:

- [ ] **Reinstall the add-ins and pair again** (the owner expects it works). The palette of a Fusion add-in from before the move can't follow the redirect.
  - Fusion: in Utilities → Add-Ins, stop `splinewire`; delete the `splinewire` folder from the AddIns folder, drag in the new zip's `splinelink` folder (add-in 0.6.0) and restart Fusion. FreeCAD: replace the `splinewire` folder in `Mod` with `splinelink`. Blender: remove the *splinewire* extension and drag in the new zip.
  - The new site starts with nothing stored: pair the phone again and scan the chain's card again (or enter its pitch).
  - Pair the phone with **both** the desktop page and the Fusion palette. This has not been tried on a phone or in Fusion (built 2026-12-11). Does each curve reach both, and does the phone name each one?
- [ ] **The repository** (the owner: not yet). Make the `splinelink` organization on GitHub, transfer `micahflock/spline-wire` to it and rename it `splinelink` (GitHub redirects the old address). In the organization's People page, set your membership to private. Then:
  - Merge `claude/repo-owner-splinelink`, which points the repository's links at the new address. It conflicts with `main` in `CLAUDE.md`, `web/privacy/index.html` and this file (2026-12-22): keep `main`'s text, with the new address.
  - Check that Actions' secrets and variables (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `RELAY_URL`, `BUY_URL`, and the `production` environment) came with it. Deploy fails without them.
  - Install the Claude GitHub App on the organization, and point local clones at the new address (`git remote set-url`).
  - The names that the code keeps on purpose do not change: the relay Worker `spline-wire-relay` and the pairing salt `spline-wire/pairing@1`.
- [ ] **Refocus the README** (the owner's decision; not urgent, with the repository's move). It is to be about the project and how to use it: take out its personal sections, *Where the idea came from*, *My role and process* and *How it was built*.
- [ ] **The LLC in the licenses.** Merge `claude/splinelink-llc` once splinelink LLC exists, before or after the repository moves.
- [ ] **The old relay address, in Cloudflare's dashboard.** Once the relay is deployed without `relay.splinewire.com` (check that the address no longer answers), delete the rate rule in the `splinewire.com` zone and take that zone off the deploy token's rights. The redirects stay for as long as splinewire.com is registered.

## Real-world accuracy with the snap-fit chain

**Closed for the current workflow (2026-11-30, the owner: "closer to a ruler than a pair of calipers").** On a 60.4 mm cylinder, with the chain's card, the radius came out within 0.33 mm on every photo; the figures and conditions are in [real-world-tests.md](real-world-tests.md), phase 3. What is left is optional and blocks nothing, but for the first:

- [ ] **The cylinder and plaque photos through the new fit, first of all** (2026-12-26). Which way the camera was tilted is now chosen with the help of the rims' outlines (architecture.md, *Two planes can fit*), checked on simulated photos and one real frame, because the test photos aren't in the repo. On `main`, run `uv run splinelink score PHOTO... --target plaque-s` (or `plaque-tight`) on the plaque photos, and `uv run splinelink measure PHOTO --pitch 12.94` on the cylinder's; then the same on `142e9d9`, the last commit before it. The numbers should be the same, or better, with no warning that the camera's tilt is uncertain. If they are worse, revert `1868bb0` on `main` and run Deploy.
- **A pipe of about 45 mm across:** the chain's two ends then sit one pitch apart, and nothing tells the opening between them from a link, so the curve can be cut in the wrong place (2026-12-26, simulated).
- **Focal length.** The iPhone 16 Pro's camera data says 24 mm and is about 5% short: plaque photos fit best at about 25.0 mm (24.2–26.7), a provisional figure from half-size uploads of one phone. In simulation a 2% focal error costs up to 0.05 mm at 25° of tilt and 0.11 mm at 40°; 5% costs up to 0.12 and 0.27 mm. To settle it: 4–6 full-size photos of the S plaque at 30–40° on the test page, then a correction for each lens. Firefox, which measures a video frame with a remembered focal length, has not been compared.
- **Lens distortion.** Near the edge of the frame the S plaque measured 0.33–0.64 mm at worst, against 0.08–0.20 mm in the center, both with the best-fit focal length. Fit it from plaque photos taken in the corners. Until then, keep the chain near the middle.
- **Black, glossy head tops** reflect lamps, and the live view then loses rims (improved 2026-11-30, not cured). Matte tops would remove the cause.
- **Rims that aren't found, in simulation** (2026-12-26, [cv-robustness.md](cv-robustness.md), *What loses a chain*). The benchmark on the snap-fit chain recovers 127 of 161 photos, and the losses are nearly all rims that no candidate came close to, under a lamp's reflection or on a table brighter than the rim. To look at:
  - One lost chain, on terrazzo (`terrazzo-2`), gives no warning.
  - `ideal-1` loses its chain on a perfect print: when two candidates for one rim are merged, the coarser one is kept, and the end pin lands 9.6 px off.
  - With the candidate limit (`detect._MAX_CANDIDATES`) at 6,000 instead of 1,500, `random-007` is recovered and no other photo changes. What it costs in time on a phone isn't measured.
  - The rims are assumed to reflect 85% of what thick white plastic does. A photo of a real print beside a thick white one would settle it.
- **The bend limit** (`max_bend_deg: 110`) stays until real photos say otherwise: in simulation some bends of 100–102° read as cut, with a warning, at 35–40° of tilt.
- **The rest of the test series:** the gauges (phase 2) with the current chain, and creep.

## Snap-fit chain hardware

The launch chain is frozen: `models/3DP_Link_Ver_MF_deskew.step` with its start link and end pin, and its bend stops as they are. Its measured pitch and half width are in [snap-chain.md](snap-chain.md), *The owner's print, measured*. Still to learn from real chains:

- **Pitch from link to link.** How even is it, and does it drift with wear? An error in the pitch goes straight into the curve's size.
- **Joint friction.** Does the snap clip hold a pose firmly and evenly across the joints, and does its grip relax with use (PLA creep)?
- **Lengths other than 13 pins.** `/print/` offers 7 to 100 (D40). In simulation all of them measure, with the worst pin 0.06 mm off at 100. No real chain of another length has been tried, nor the camera view on a long one.
- **The smallest radius** that the chain must follow at a 13 mm pitch.

## Real phones and browsers

What only the owner can check, on real hardware. In Safari on the iPhone 16 Pro, the phone page, the camera view, pairing and chain cards passed on 2026-12-01 to 2026-12-03 ([log](web-build-log.md)). Most of what was built since then has run only in Chromium on a computer.

`?debug` after the address turns on debug mode. The camera view then shows its readings under the picture (*the info line*), and Settings has a Debug group.

### Android, in one sitting

What is known: Chrome on a friend's Galaxy found a few pins and never locked on until the lens was set (2026-12-11), and the first readings, on a phone whose model was not noted, were `frame 69+329 ms` to `167+585 ms`, 1–2 frames a second, where the iPhone reads `20+3 ms` (2026-12-05, a wooden table). The detector has since become 1.4–2 times faster on textured tables: better, not cured. Note the phone's model (Settings, About phone), and open `https://splinelink.com/phone/?debug`.

The launch audit (2026-12-26) found why a slow phone never locked on, and changed it, in throttled Chromium and simulation only: a hold now follows the phone's own pace, and a main camera whose lens isn't known is coached with an assumed 24 mm.

- [ ] 1. **Before the lens is set,** so do this first; on a phone used before, clear the site's data and its camera permission. Tap Scan and leave the browser's permission prompt up for 10 seconds, then allow it: the camera view should open. Hold the phone still over the chain with Pins right, and time it from Scan to the photo. It should come now without the lens. Take a screenshot of the info line (`focal estimated`, `analysis Z ms`, `qr`, the stream's size). Then **Set your phone's lens from a photo**: does it take a photo from the Camera app with the camera view still open? The info line's size should then end in `(fast)`.
- [ ] 2. **The live view's speed.** On the wooden table and on plain white paper, at about 25 cm, hold still for a few seconds and then move slowly, with Settings, Debug, **Live work size** at Standard, Small, Smaller and Auto. Take a screenshot of the info line each time: `frame X+Y ms` (X the grab, Y the detector), the region, the pins found, and whether the photo is taken. Then once at about 45 cm with Standard and with Smaller: "Move closer" should come at about there. A size that keeps every pin at a few times less Y is the one to offer outside debug mode. If X is over about 30 ms, the WebGPU note in future-work.md applies.
- [ ] 3. **The phone page.** As was done on the iPhone ([log](web-build-log.md), 2026-12-02): first and second visit, airplane mode, a photo from the library, the system camera, five photos in a row, correcting pins, Copy points, a download, dark mode. Note how long one photo takes to measure (its details line).
- [ ] 4. **Pairing** with the desktop page and with Fusion, from the Camera app and from Scan, and a curve sent to each.
- [ ] 5. **The rear camera** (D16): the page should open the main camera ("camera2 0, facing back" or similar in the info line) and never the ultra-wide, on the first Scan and on the second, also on a phone that runs one camera at a time. Settings, Camera, changes it.
- [ ] 6. **What the camera view says** (2026-12-26). With Pins one lower than the chain has: "N pins found, but Pins is set to …", and no photo. Two higher: the same kind of message after about 3 seconds, and if nothing is done, *No photo taken yet* after 15 to 25 seconds; try its three keys. With Pins right, slide the phone slowly along the chain without stopping: no photo until it stops. Then block the camera in the browser's site settings and tap Scan, and open the page from a link inside another app and tap Scan: does each message say what to do?

Worth having: a Pixel in Chrome and in Firefox, and a Galaxy in Chrome.

### Cropped photos, on both phones

- [ ] **Does a cropped photo keep its focal length?** (the launch audit, 2026-12-26). Crop a photo of the chain in the phone's Photos app, upload it, and see whether its details line names a focal length. If it does, the crop is measured with the wrong one and nothing says so: in simulation, with the middle half kept, 0.6 mm off at 15° of tilt and 1.2 mm at 25°; with the middle 80%, 0.2 and 0.35 mm. Then the page should say not to crop photos.

### iPhone: what is new

- [ ] 1. **The first visit, in a private tab,** which has nothing stored. Open `https://splinelink.com`: it should lead to the phone page and its opening. **Continue to setup**, then the three rows: scan the chain's card ("The chain is set.", with Undo), pair the computer, and set the lens with **Choose photo**.
- [ ] 2. **Private tabs** (built 2026-12-09; [storage.md](storage.md), section 5), in the same tab: does the page say that it looks like a private tab, and does Settings, Photos, Stored say "This visit only"? Are three Scans in a row all measured, and can one be deleted? In a new private tab, does pairing alone bring the chain back? Is the live view slower than in an ordinary tab in the same light (`frame X+Y ms`, with `?debug`)?
- [ ] 3. **The camera's tilt** (D42): between 15 and 25° it should say nothing about tilt and take the photo; past 25°, "Tilted too far" with the arrow.
- [ ] 4. **QR codes in Scan** (built 2026-12-15): point it at the desktop page's pairing code, a chain card, the *Phone debug mode* code (the desktop page with `?debug`, Test chain card) and any code that isn't ours. Each should be outlined where it is and get a note saying what it did. Take a code away for 5 seconds and bring it back: "QR code read again". Report an outline off its code, or a note in the way of the chain. With `?debug`, the `qr` row should say `page` 0–1 ms.
- [ ] 5. **A pairing link opened by the Camera app** asks before it pairs (Pair or Cancel). Scan inside the page pairs without asking.
- [ ] 6. **The calibration wizard** (built 2026-12-14; its drawings are from 2026-12-23): calibrate on the computer from `/print/`, scan the code it shows, and check that the phone is paired, its chain says Calibrated and its Pins are the wizard's; once more with another number of pins than 13. Do the drawings read well on a phone? Then once on the phone itself (`/phone/calibrate/`, from `/print/` with another number of pins picked).
- [ ] 7. **What the launch audit changed** (2026-12-26). Calibrate a chain on the phone while the phone page is open in another tab, then go back to that tab: its chain should be the calibrated one. With the computer asleep, measure a photo: the phone should not say that the curve was delivered until the computer has it. *Lens* in Settings on a phone that isn't a Pro: 26 mm.
- [ ] 8. **Storage** (built 2026-12-06; the steps and the expected answers are in [storage.md](storage.md), section 4). Safari clears a site's data after days without a tap on it, unless the site is on the Home Screen. Read Settings, Debug, Storage; tap **Keep this phone's data**; then do both again in the Home Screen app, and in the app try Scan, pairing, a chain card and a photo. The answers decide whether the page asks for storage by itself, whether the site recommends the Home Screen, and whether a paired phone whose computer has gone quiet says that the computer may have forgotten it (storage.md, section 3).

### Low light, on both phones

Built 2026-12-09 and 2026-12-10 ([experiments/low_light/README.md](../experiments/low_light/README.md)): the **Low light** note, the **Light** key, and a coach that keeps the phone's light out of the rims. The limits come from simulated frames. With `?debug`, on one surface:

- [ ] 1. Scan in daylight, in an ordinary lit room, and in the room where tracking failed, with a screenshot of the info line's `light` row each time. Does Low light come up only in the room that fails? Wood grain may trip its noise limit (2.6; the level limit is 30).
- [ ] 2. **Light** on, in the dim room: does the picture keep its size, do all the pins hold, and is the photo taken and sharp? Does the light stay on for the photo, go out, or flash?
- [ ] 3. **Light** on, straight over the chain, on the dark wooden table of 2026-12-10: "Glare from the phone's light" should come up with an arrow, and following the arrow should clear it and end in a photo with every pin.

Known and not fixed: straight over the chain, the phone's light also lights the floors of the rims' holes, and those pins are lost. Light from the side is better. A cure would be a rim found without its hole, or a matte or deeper hole floor.

### Colored rims (needs a chain printed in color)

Built 2026-11-28 and 2026-12-11, simulated only ([experiments/colour_channel/README.md](../experiments/colour_channel/README.md)). With orange rims on off-white links:

- [ ] 1. Settings, Chain, Colors, **Orange rims on white links**: does an uploaded photo on a dark surface and on white paper find every pin, where Light rims on dark links finds none on the dark one? The same in the desktop page's Measure a photo.
- [ ] 2. Scan with it, in daylight and in a dim room. In simulation the live view can't find the chain on darker tables in dim light.
- [ ] 3. **Find colors**, and **Try other colors** on a photo that found no chain: does it pick the right reading, and how long does it take on a phone? Each reading is a full measurement, up to 7 of them.
- [ ] 4. The card made on `/print/` from the filament colors sets the phone up. Do other filaments belong in the named list?

### Safari and Firefox on a computer

- [ ] The desktop page as one page, the small pages and the calibration wizard (D37 to D42), checked only in Chromium so far: the layout, pairing, Copy points, Copy as SVG and the downloads.

## Before launch: what the pages still need

From the owner, unless it says otherwise. The pages are written as they will be at launch (web-build.md, D42); what they lack has a placeholder in the code (search for `PLACEHOLDER`), and nothing is made up to fill it. Also before launch, listed elsewhere: *Android, in one sitting*, and Onshape's feature (*The other programs*), whose instructions the desktop page shows when it is picked.

**Photographs**

- [ ] **Real photos of the chain**, for the home page, `/buy/` and `/print/`, in place of the renders (web/README.md, *Pictures*). Suggested: the chain wrapped on a real object such as a banister, the chain lying flat after it is lifted off, a finished part fitted to the object, and the chain with its card for `/buy/`.
- [ ] **The opening's demo, on real devices** (D43). On the iPhone: all four drawings run smoothly, also in Low Power Mode, and Continue to setup, then Scan, works as before. On an old or cheap phone: evenly, if slower?

**Buy page: Stripe, the Buy button and the stock count**

On the live site since 2026-12-22 (Deploy run 95) the Buy button is off and there is no stock count: `BUY_URL` isn't set, so Deploy skipped the count's Worker (`web/stock/`). In this order, because people can buy as soon as step 4 is done; the details of each step are in [web/stock/README.md](../web/stock/README.md), *Setting it up*:

- [ ] 1. **The Stripe payment link**, with a payment limit equal to the stock, one chain per order (Stripe counts orders, not chains, so no adjustable quantity) and a custom sold-out message.
- [ ] 2. **The checkout page shows the price, ship date, shipping cost and return policy**, because `/buy/` says it does.
- [ ] 3. **The payment link's id** (`plink_…`, not secret) in `web/stock/wrangler.toml`, `PAYMENT_LINK_ID`, committed.
- [ ] 4. **The payment link's address** in the GitHub repository variable `BUY_URL`, then run Deploy. This turns the Buy button on and puts the count's Worker up for the first time. If Cloudflare refuses the Worker's route, the deploy token lacks *Workers Routes: Edit* on `splinelink.com`.
- [ ] 5. **A restricted, read-only Stripe key** (*Payment Links: Read* and nothing else, `rk_live_…`), stored in Cloudflare as the secret `STRIPE_KEY` of the Worker `splinelink-stock`, which exists once step 4 is done. Never in the repo. Until it is set the button works and no count shows.
- [ ] **A rate rule for `/api/stock`** (the launch audit, 2026-12-26), before step 4: each request to it runs a Worker, and nothing limits them. On the free plan a zone has one rate rule, and `splinelink.com`'s already guards the relay, so widen its expression to `starts_with(http.request.uri.path, "/room/") or starts_with(http.request.uri.path, "/api/stock")`.
- [ ] 6. **Check the count against Stripe itself**, which has not been done (only a stand-in for it): `https://splinelink.com/api/stock` answers with the number, and `/buy/` shows the same number on a computer and on a phone.
- [ ] 7. **Check one purchase from start to end:** the button opens the checkout, the order arrives in Stripe, and the count falls by one within about a minute.
- [ ] **To confirm: a payment link turned off by hand with chains left.** `/buy/` then shows no count and leaves the button on, and Stripe's own page says that the link is closed. It doesn't say "Sold out", because that would not be true (`chainsLeft` in `web/stock/worker.ts`).

**Link previews**

- [ ] **A picture and a title for shared links** (the launch audit, 2026-12-26; a design choice, so not built). A link to the site in a message or a forum shows no picture: no page has `og:image` or a Twitter card, and the home page's title is only "splinelink". It needs one picture of 1200 × 630 px and a title for each page. A `canonical` address on each page and a sitemap can go in with it.

**Print page**

- [ ] **The ready-to-print 3MF** in `models/`, which has only STEP and STL files now. The page offers the 13-pin STEP until then.
- [ ] **Print settings:** walls, infill, temperatures and print orientation. There is no tuned profile at launch, so people will rely on them.
- [ ] **The 13-pin file in a slicer** (D40; checked in a CAD kernel only). Does it come in ready to print, or does the slicer ask to split it? And is the color change at 12.65 mm right in the preview? The height is worked out from the model as it is laid to print, and the page tells people to check it.
- [ ] **Snapping the links together:** what breaks a link. The page shows how they go together (the owner's photos, 2026-12-23).

**Privacy**

- [ ] **Turn off Cloudflare's Web Analytics for `splinelink.com`** (in the dashboard). Cloudflare adds its script to every page (still there on 2026-12-22); the security policy blocks it, so nothing is sent, but each page logs an error, and turning it off keeps the "no analytics" line simple.
- [ ] **Read *The iPhone app* on `/privacy/` and `/support/` against the build that goes to Apple** (D44). Both describe the app as it will be: in the App Store, with iCloud on.

**Logo**

- [ ] **The logo.** Today's is a stand-in ([brand/README.md](../brand/README.md)). Keep it or replace it before it goes into the app stores; every icon is made from it.

## Workflow and CAD

### Fusion

Add-in 0.4 and 0.5 were confirmed on Windows on 2026-12-03: installing, the palette, fit points and sharp corners. Left:

- [ ] **On a Mac:** the desktop page's install steps (D25: the AddIns folder's path, whether Fusion starts the add-in by itself, the splinelink panel on the Solid and Sketch tabs), and then the palette ([fusion-palette.md](fusion-palette.md), *Trying it in Fusion*). Does a curve land in the open sketch within seconds, does one Cmd+Z undo it, and does the palette survive hiding, a change of workspace and a restart?
- [ ] **The curve's orientation** (add-in 0.5.4, not tried in Fusion): a curve put into a sketch on the XZ plane seen from the Front, on XY from the Top, and on a face at an angle should look as it does in the photo. Also a sketch inside a sub-component that was moved.
- [ ] **Cases from the code audit that need a real Fusion** (2026-12-11): the logo pressed while the Sketch plane dialog is open, another command started while that dialog is open (`isExecutedWhenPreEmpted` in `palette.py`: does the curve still go in?), the palette reloaded in the middle of an insert, a Paste that failed halfway and was undone, text with accents or symbols on the clipboard, and the palette refusing to leave the site's address.
- [ ] **`frame-ancestors` in the site's security policy,** so that no other site can frame the pages. Check it in Fusion's palette before it goes live, because the palette shows the page (`web/vite.config.ts`).
- [ ] **The Autodesk App Store** ([fusion-app-store.md](fusion-app-store.md) has the steps and the checklist; `uv run python fusion/app_store.py` builds the bundle). To decide first: Autodesk's guidelines say not to make a new toolbar panel, and the add-in makes one. Keep it and see whether the reviewer refuses, or move the logo to an existing panel (`toolbar.py` only). The owner also makes the publisher account, the screenshots and the listing's texts, measures the load time in Fusion, and tries Autodesk's installers. Someone with both the store's copy and the AddIns copy would have every button act twice.
- [ ] **After launch: Insert DXF gives a fixed curve** in Fusion, not one that can be edited by its points (2026-12-03). The add-in's two ways give an editable one.

### The other programs

Built 2026-12-11 and tested as far as a Linux container allows ([cad-targets.md](cad-targets.md), *Built so far*). What is left needs a real install, an account or a decision:

- [ ] **Onshape: run the feature.** `onshape/splinelink.fs` has never been compiled. Follow the desktop page's steps for Onshape, in Chrome, Safari and Firefox. Does it compile (accept Onshape's offer to update the `FeatureScript 1890;` line)? Do the curve and its sharp corners come out right, and does a curve that ends where it starts close? How long may the Points box be (`MaxLength` in the feature; 2,000 points is about 32 KB), and what does pasting do to the line breaks and to a byte-order mark? If it can't be tried before launch, take the download off the page.
- [ ] **Onshape: publish it** once it works. Make the document public and put its link on the desktop page in place of the file, so that nobody has to make a Feature Studio.
- [ ] **FreeCAD on Windows and a Mac,** and in 1.0 or 1.1, where the add-on did nothing until 0.2.1 (2026-12-26: those versions load only a package's `<workbench>` content; read in their source, not tried). Tested on Linux, 26.3, before that change: the zip's `splinelink` folder in `Mod`, *Edit → Paste from splinelink*, the button at the end of the Sketcher toolbar, a curve with sharp corners, and the error box. For the Addon Manager, optional: a repository of its own and a maintainer's email in `package.xml`, which is empty now.
- [ ] **Blender in the desktop app** (4.2 or later; tested with the `bpy` 5.0 module): the zip dragged onto the window, *Add → Curve → splinelink curve*, the redo panel (Bézier or Poly), whether Safari unzips the download by itself (then drag the folder's zip again, or install from disk), and the size in a scene set to mm. For extensions.blender.org, optional: check whether it takes the manifest's MIT license, or wants `SPDX:GPL-3.0-or-later`.
- [ ] **Inkscape on Windows and macOS:** Copy as SVG from Chrome or Edge, then *Edit → Paste*. On Linux it pastes at 1:1. If it fails, Save as SVG works, and an Inkscape extension is the fallback.
- [ ] **OpenSCAD in the editor:** Copy as OpenSCAD pasted into a file shows the curve (the command line rendered it).
- [ ] **SOLIDWORKS, NX, Creo, AutoCAD:** try the import steps, each marked *To check* in [cad-import.md](cad-import.md), in whichever of these the owner or a tester can reach, and correct them there and on the desktop page.
- [ ] **SOLIDWORKS: build a macro or not.** It would give Fusion's two clicks. First find out whether SOLIDWORKS for Makers runs macros.

### The desktop page

- [ ] **Save as TSV: keep it or cut it** (the owner, 2026-12-06). It is Copy points as a file. The toast after a failed copy points to it, and it is the only file for a curve that arrived without its files, so cutting it means changing both.

## Code and repository

What is left of the code audits of 2026-12-11 and 2026-12-26 that isn't in a section above. All small:

- [ ] **Delete the merged branches on GitHub** (the owner; a session's access can't): `claude/dreamy-curie-sgpbh0`, `claude/hopeful-ritchie-99uc5m`, `claude/sharp-cannon-flft5o`, `claude/adoring-gates-x30ts2`, `claude/elegant-galileo-f2s7r6`, `claude/photos-not-in-backups`, `claude/relaxed-knuth-jdifo8` and `claude/support-page`. Each has nothing that `main` lacks (2026-12-26). **Keep** `claude/repo-owner-splinelink` and `claude/splinelink-llc`, which aren't merged yet (*The move to splinelink.com*).
- [ ] **Photos kept in memory in a private tab** (`memBlobs`): up to 30 originals when Settings keeps 30. Cap them lower or not?
- [ ] **Advisories in the development tools** (`npm audit`, 2026-12-26): vitest's tinypool, and wrangler's miniflare and ws. None is in what the site or the relay ships (`npm audit --omit=dev` finds nothing). Update them after launch.
- [ ] **Small points from the launch audit, to decide** (2026-12-26). The Buy button gives no reason while it is off (nothing to do once `BUY_URL` is set). A sharp corner on the desktop page can be marked only with a pointer, not with the keyboard. The camera view waits without a time limit when it asks the camera for another picture size, also just before the photo (`applyConstraints` in `camera/stream-control.ts`); the photo itself has one, 20 s. No phone has been seen not to answer.
- [ ] **Exports that only tests use:** `relativeTime` (`desktop/when.ts`), `toScreen` (`editor/viewport.ts`), `workSize` (`overlay/blobs.ts`) and `applyLink` (`pipeline/chainlink.ts`). Remove them with their tests, or keep them.

Accepted, nothing to do: the spike pages stay on the live site, because the owner tests with them. The cost is 2 MB of test images, unescaped HTML on the accuracy page, and two relay connections each time the palette spike opens.
