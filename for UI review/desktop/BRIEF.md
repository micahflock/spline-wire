# splinelink desktop page: the landing (maximalist draft)

**Status: draft for m to cut down (2026-12-07).** Not approved, not built. Open `mockup.html` in a browser from this
folder (it loads the fonts from `web/src/fonts/`). The dark strip at the top is the bench: Not paired / Paired, Phone
sends a curve, the theme, and the motion speed (⅓× to study the transition, Reduced for `prefers-reduced-motion`).
Screenshots: `shot-unpaired.png`, `shot-flight.png` (mid-transition at ⅓×), `shot-paired.png`, `shot-landing-full.png`.

## The idea

splinelink.com's root is what gets linked, so the **unpaired** desktop page becomes the landing: what splinelink is,
the tutorial, the add-in, downloads, a chain to buy or print. Once a phone pairs, the page **becomes the tool**
(today's layout), and the landing's sections don't vanish: each section's head **flies into a row of a new dock** in
the left column, under the curves. Click a row later and the flight runs backwards, opening the landing at that section,
with **← Back to curves** in the header.

## Unpaired: the landing, top to bottom

The header is the tool's header (wordmark, chain strip, link pill, Measure a photo…) plus a section nav, so the two
states share one top bar.

1. **Hero.** "A RULER FOR CURVES." with a lede, Get a chain (ink key), Watch the 2-minute tutorial, small links.
   Under it the **pairing card** (today's QR and its A B C steps, a green top edge, "Waiting for a phone…").
   On the right a **live demo**, drawn, not a video: 13 pins of constant curvature wrap a 60.4 mm pipe (pitch kept exact),
   lift off, the camera's corners close and the pins ring green one by one, the blue curve draws (R 30.2 mm), then a
   sketch window frames it. Four step keys under it (Wrap, Lift off, Photograph, Into CAD) show progress and jump.
2. **Spec strip** (McMaster): radius ±0.33 mm, every point ≤0.6 mm, 2 clicks into Fusion, 0 reference objects,
   0 installs, photos stay on the phone.
3. **01 How it works:** four panels with drawings.
4. **02 Tutorial:** a video frame (to be shot; 2:04 is a placeholder), six chapters with ticks kept in the browser,
   links to /start/ and the tips, and **Try a sample photo** (measured on this computer; the sample doesn't exist yet).
5. **03 Get a chain:** Buy a calibrated chain (run status chip from `BUY_URL`, no price in code) | Print your own
   (recipe, model files, calculator).
6. **04 Into CAD · Fusion add-in:** Paste (two clicks) vs Palette (no clicks), Windows/macOS install tabs picked from
   the platform, Download the add-in, App Store "coming"; DXF · SVG · CSV · JSON for every other CAD.
7. **05 Downloads:** one table of every file (add-in zip, both STEP files, card, sample photo, App Store bundle) and the
   licences.
8. **06 How accurate:** the phase 3 numbers from `docs/real-world-tests.md` and an illustration (labelled as one).
9. **07 Questions:** Wi-Fi, privacy, phones, bends, corners, reference objects, calibration, other CAD.
10. A big footer with site links and the build.

## Paired: the tool

Today's layout (curves | drawing | readout) with one addition: a **dock** at the bottom of the left column, under a
2 px rule, "GUIDES & DOWNLOADS": Pair another phone (a small QR), Tutorial (chapters seen, 2/6), Fusion add-in,
Get a chain, Downloads, Questions. Rows are 44 px. "Waiting for a curve" keeps the demo looping in its box.

## The transition (~0.7 s at 1×)

- The pill's lamp turns green with a ping; the section nav fades up.
- Each landing section head (icon + title) flies to its dock row, shrinking from 26 px to 13.5 px, staggered 55 ms.
  Heads scrolled off screen start from just below the stage and fade in. The big QR shrinks into the dock row's small QR.
  The hero demo flies into the main panel (the "Waiting for a curve" box, or the drawing once there is a curve).
- The landing fades and drops 18 px; the tool fades in behind the ghosts; each end is hidden until its ghost lands.
- Backwards for a dock row, a click on the wordmark, or unpairing. Reduced motion: a cross-fade only.

## Open questions for m

- Should a returning, already paired visitor ever see the landing first? The draft: no, straight to the tool.
- A phone opening splinelink.com gets this desktop page today. Send it to /phone/, or show a phone-sized landing?
- What /start/, /print/ and /buy/ become: the landing repeats much of /start/; keep both or fold /start/ in?
- The video, the sample photo and the price don't exist yet: cut them, or keep placeholders?
- The dock's tutorial progress needs a little storage (chapters seen); worth it?
