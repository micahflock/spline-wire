# Architecture

[← Back to the README](../README.md)

The system is a pipeline: physical curve → posed chain → phone photo → pin positions → curve points → CAD. Stages hand off plain data, so each can be developed and tested alone.

## 1. Chain (hardware)

- Rigid links of fixed **pitch** `p` (pin-to-pin distance): 13 mm in the default snap-fit chain (`data/chain-snap.yaml`, 13 pins, about 16.5 cm long), 10 mm in the O-ring dot chain (`data/chain.yaml`).
- Links are bars of **half-width** `w` (pin line to contact edge; 4.39 mm in the snap-fit chain's preset, 4 mm in the O-ring chain's) with semicircular ends centered on the pins. This shape is what the contact model in stage 5 assumes. The snap-fit chain (`data/chain-snap.yaml`, `docs/snap-chain.md`) touches with a round sleeve and head about each pin instead (`contact: round`), and its fiducial is a thin white rim round each head's top edge.
- Joint friction holds the pose under gravity and handling but allows posing by hand.
- Planar: no out-of-plane twist.
- **One fiducial centered on every pin**, on one face only: a light 5 mm dot on the dark link (`fiducial: dot` in `data/chain.yaml`; or a dark one on a light link, `fiducial_shade: dark`, a person's setting), chosen because it is the simplest to make; a ring (`fiducial: ring`) is also supported and slightly more robust (`docs/cv-robustness.md` §5). There are no labels or IDs, and no separate skew/end marker.

The pitch is the only dimension the software relies on to deskew the photo, so it must be accurate and consistent. The fiducial size only needs to be roughly right: it predicts the pitch in the image and helps reject look-alikes.

Fiducials go on the pins because pin-to-pin distance is fixed. The distance between link *centers* shrinks as a joint bends (`p·cos(θ/2)`), which would break the deskew constraint.

Fiducials go on one face only because a chain photographed from the other side is a mirror image, and nothing in an unlabeled dot or ring pattern can reveal that.

## 2. Photo

- Lay the posed chain flat, fiducial side up, on a plain contrasting surface.
- Take one photo with the phone (the camera inside the phone page, or a photo from the library), with the whole chain in view. A moderate tilt is fine: it is corrected.
- The photo's EXIF 35 mm-equivalent focal length is used (see stage 4). Screenshots, crops or messaging apps that strip EXIF lose it; `--focal-35mm` overrides.

## 3. Detection and ordering — `detect.py`, `order.py`

Detection is stress-tested on simulated phone photos of the snap-fit chain in 27 environments plus random ones; see `docs/cv-robustness.md` for the results.

`detect_fiducials` dispatches on the chain's fiducial. Rings are described first; dots and thin rims reuse the same pyramid, thresholds and edge fitting.

- **Ring candidates:** on an image pyramid (full, ½, ¼, ⅛ size), so every ring is also seen where it is a few dozen pixels across. There, area downsampling erases the extrusion lines of a 3D print, which catch a lamp as stripes 0.4 mm apart and can bridge a ring to its surroundings. Each level is binarized with 25 px windows, about one to two rings wide, so the threshold stays on the link instead of being dragged by the table beside it, a shadow edge or a glare hotspot: above/below the local mean (both polarities), and "well above" (mean + 0.8 local standard deviations, where there is contrast), which covers a black chain on a black table and a link that sheen has made lighter than the table. Connected components that could be a ring by size and fill are traced; a candidate has exactly one hole (noise specks under 2% of the ring are ignored) and roughly concentric elliptical edges, with the inner/outer ratio roughly the spec's (the accepted range is lopsided upward because thresholding, defocus, undersized printed windows and recess walls all thin the band).
- **Ring refinement:** on the full-resolution gray image, 32–180 rays through each candidate. On each ray the inner and outer edges are where the profile crosses halfway between that ray's own dark and bright levels, so a shadow or glare gradient across a ring does not shift them. Ellipses are fitted to the sub-pixel edge points with outlier rejection (seam blobs, dust). The center is the mean of the two ellipse centers weighted by fit quality and area: a print defect pulls a small circle's fitted center further than a large one's. On simulated prints the error is ~0.1 px median.
- **Dots** have no hole to tell them from other bright blobs, so each candidate (outer outline only: a dot wider than the threshold window comes out hollow) must show a dark margin all round, as a dot on a link does: along every ray, the margin 1.15–1.45 radii out must be a steady fraction of the dot's brightness (a ratio, so a shadow edge darkens both alike). The edge is fitted as for a ring. Candidates of different sizes on the same centre are all refined: a halo of table around a dark patch must not stand in for the dot.
- **Colours:** detection wants light fiducials on dark links. A chain the other way round (`fiducial_shade: dark`, set by the person) is read from the inverted gray image (`detect.shaded`), where it is one; the live view inverts its frames the same way.
- **Thin rims** (a ring whose hole is at least 0.6 of its diameter: the snap-fit chain's rim) are found by their hole, measured as a dot is but dark on light, with the rim as its margin (`detect_rims`), starting from the hole's outline grown 6% (the threshold mask's comes out small, and the rim is too thin to start from it). The hole's blob must be solid: in a close-up, over about 380 px from pin to pin, the rim's band is wider than the threshold window and shows a thin ring of its own, which was taken for the hole and lost the rim. Nothing dark need lie outside such a rim, so its outer edge cannot be relied on; `docs/snap-chain.md` has the reasons.
- **Order:** the rings carry no IDs, so order comes from geometry. Walk from ring to ring stepping about one pitch, preferring the smallest turn, with joints limited to the chain's `max_bend_deg` (125° for the O-ring chain, 110° for the snap-fit one, 80° for the print-in-place one). A step does not pass over an unvisited pin that lies about a pitch from both its ends. A ~2-pitch step counts as one missing ring (a *gap*), unless a detection that passes for a pin lies where the missing one would be: then that pin is there, and only a bend past the limit kept the walk from it, so the chain is read as cut there rather than with a pin in the wrong place. Each ring's ellipse predicts the step length (pitch = 2 ring diameters, foreshortened at most by the ellipse's own axis ratio), and neighbours must be within 35% of each other's size and have about the same ellipse shape (all pins lie on one plane), which keeps printed letters, washers and speckle off the chain. Light-on-dark and dark-on-light fiducials are never mixed (letters are dark on light). Every ring is tried as the start and the longest walk wins, though none counts as longer than the chain's pin count, nor for more pins than it has in one stretch of that length, the pins it steps over included: round a 50 mm pipe the chain's ends are about two pitches apart, and a walk from inside the chain could step across the opening as if over a missing pin. Among equals the walk whose detections stand out most, pin for pin, wins; among walks over the same detections, the one with the fewest steps off a whole pitch, then gaps, then the least total turning. Total turning that differs by less than 1e-9 rad counts as equal and the earlier start wins: the two directions along one chain turn alike, and which adds up a hair less depends on the platform's `atan2` in its last bit (glibc, Pyodide's musl, MSVC and V8 differ), so without this the chain's direction differed between platforms. Rings off the walk are rejected as strays.
- **Misfits:** after deskewing, a pin whose ring is more than 12% bigger or smaller (in mm) than its neighbours, or an end pin whose link is far from one pitch, is dropped and the chain re-solved: a washer that happened to sit one pitch past the end. With more pins in a row than the chain is set to have, the end that looks least like its neighbours goes. This is repeated up to four times.
- Direction along the chain is arbitrary and doesn't matter for the curve.
- **Hand corrections** (`edits.py`): the app lets a person remove a detection or add a pin by clicking the photo; both are lists of photo-pixel points (`Edits`), applied between detection and ordering. Detection is slow and does not change when only the edits do, so the app keeps each photo's detections and decoded image and an edit only re-orders and re-rectifies (about half a second). A removal drops the detection under the point. An added pin is, in order of preference: the detection under the click (this is how a detection the ordering left out is brought back); the fiducial `snap_fiducial` finds there, which thresholds the blob under the click out of a small window and hands it to the detector's own sub-pixel refinement and acceptance tests, so a click several pixels off still gets the dot's real centre (on the simulated environments it snaps 98% of clicks to 0.1 px median error, and on the photos where glare hid the dots from the detector it snaps none, rather than wrongly); or, failing both, the click itself. An added pin takes its size, shape and polarity from the nearest chain pins, is exempt from the misfit tests (a person's word that it is a pin outranks how it looks), and still has to sit about one pitch from its neighbours to join the chain, else it is left out with a warning. A pin placed by click alone is then fitted to the chain: the plane is solved from the links between measured pins only, and `pin_to_pitch` moves each clicked pin as little as it must to make its links exactly one pitch long. That takes a click 3 px off (0.2–0.4 mm) to about 0.03 mm for a single hidden pin, and 0.1 mm for two in a row (where an elbow's flex is left to the clicks); nearly straight stretches stay as exact as the click perpendicular to the chain, because link lengths barely depend on it there.

Known limits: joints bending more than `max_bend_deg`, or two parts of the chain lying within about half a pitch of each other, can confuse ordering; remove the offending detection or add the missing pin by hand. A lamp reflected in shiny filament can wash out the fiducials entirely (matte filament avoids it, and clicking the pins by hand is the fallback; see `docs/cv-robustness.md`). The preview image shows the chosen order for checking.

## 4. Deskew — `rectify.py`

All pins lie on one plane. With a pinhole camera of known focal length `f`, each detected pin defines a ray, and a plane `{X : m·X = 1}` places pin `i` at `X_i = ray_i / (m·ray_i)`. The three unknowns in `m` (plane tilt and distance) are solved by least squares so that every consecutive pair of pins is exactly `p` apart. Multiple starting tilts avoid local minima.

- With 12 links there are 12 equations for 3 unknowns, so the problem is well over-determined. At least 5 links (6 pins) are required, 6 without a focal length: a two-joint test piece is too short to measure.
- Without `f` it becomes a 4th unknown. That works for strongly curved chains but is weak for nearly straight ones, and the CLI warns.
- A straight chain's tilt is unobservable, but that doesn't affect the result: a straight chain reconstructs straight either way.
- **Two planes can fit.** On a gentle arc, pins 0.05–0.1 mm out of place (a real print's) can make a plane tilted 40–60° fit the links slightly better than the true, nearly level one, with residuals that look perfect and a curve 5–15 mm off. The fiducials tell the two apart: a circle seen at 50° is a third narrower than long. So of the fits the starting tilts lead to, the one kept suits the links and the fiducials' outlines together (`_score`): each outline is compared, as a vector (ln(major/minor) at twice the major axis's angle), with what a circle on that plane looks like along that pin's own ray, and the median over the pins counts, with an allowance of 0.07 (false planes are 0.15–0.7 out). An outline narrower than the plane's is no evidence against it, up to a point: a rim read from its hole has its far side covered by the rim's inner wall at a tilt, by 0.04–0.08 at 40° in renders but 0.14 at 21° in the one real frame at hand (`experiments/live_view/data/wood-table-iphone.png`). Without that allowance (`_RELIEF`), simulated photos with such rims were given a false plane now and then, and 2% of the good ones a false warning. The plane kept is always one that fits the links alone, so a photo that was read right gives the same numbers as before. Pins added by hand have no outline of their own and are left out.
- **When even that is in doubt**, `rims_disagree` fits a plane to the links and the outlines together, and if it moves the curve by more than 6% of the pitch (0.8 mm) while the outlines are clearly at odds with the plane kept, the result has a warning with the size of the difference. That is nearly always a chain of few pins, or a nearly straight one, at a steep tilt. In simulated photos (7–50 pins, tilts 0–40°, pins 0–0.1 mm out of place), errors over 1 mm without a warning went from 52 to 15 in 3,000 photos of the snap-fit chain (over 3 mm: 24 to 0) and from 50 to 10 in 3,000 of the O-ring chain (22 to 0); with a focal length 5% short, as iPhones' EXIF has it, from 99 to 74 in 2,000 (23 to 5), most of what is left being the focal length's. No photo of a whole chain came out worse by 0.1 mm, and none of 13,500 good ones got the new warning.
- Output axes follow the photo (+x right, +y up), with the origin at the first pin.

Accuracy from `experiments/self_rectification.py` (worst pin error, mm, 12-link chain, 25° tilt, ~8 px/mm):

| pin-center noise | assume top-down | deskew, known f | deskew, estimated f |
|---|---|---|---|
| 0.5 px | 2.5–6.1 | 0.14–0.20 | 0.17–0.55 |
| 1 px | 2.3–5.7 | 0.28–0.38 | 0.32–0.90 |
| 3 px | 2.3–5.9 | 0.84–1.03 | 1.06–1.35 |

Error grows roughly linearly with pin-center noise. Classical dot or ring detection (~0.2 px) is far inside the 1 mm target; LLM-style estimates (several px) are not. That is why an LLM does not do localization.

## 5. Contact offset and curve — `contact.py`

The target touches the chain's edge, not its pin line:

- **Chain bent around the object** (convex target): each link's straight edge is tangent to the target near its middle, and the pins stand off by `w` plus the chord sag `p²/8R`. Contact point: link midpoint offset by `w`.
- **Chain bent away from the object** (concave target): straight edges bridge across and the rounded link ends touch. Contact point: pin offset by `w` along the joint bisector.

- **Round contact** (`contact: round`, the snap-fit chain): a sleeve or head of radius `w` about every pin touches, whichever way the chain bends. Contact point: pin offset by `w` along the joint bisector; an end pin's continues the turn of the joint next to it.

All are exact for circular arcs and a close approximation for slowly varying curvature. Where a pin was not found, the pins either side of it are not joined by a link, so no point is given between them and the curve bridges the gap from the points either side (0.16 mm off on a pipe of 30 mm radius; the middle of the line between those pins, given as a point, would be 1.1 mm inside it). Adding the pin by hand closes the gap. Which side the object was on is `--side inside` (default: the object is on the side the chain curls toward) or `--side outside`. The apps make no guess and take no tap on the photo (since 2026-12-03): a **Swap side** key on the phone and desktop pages moves the curve to the other side of the chain, and the person checks it by eye.

The curve is a cubic spline through the contact points (chord-length parameter, not-a-knot ends).

## 6. Output and CAD — `output.py`

`splinelink measure PHOTO` writes:

- `PHOTO.json` — schema `splinelink/points@1` (the website writes it with `JSON.stringify` since 2026-12-14: the same document, but whole-number floats as `1` where Python writes `1.0`, and text as UTF-8 rather than `\u` escapes):
  ```json
  {
    "schema": "splinelink/points@1",
    "units": "mm",
    "curve_points": [[x, y], ...],
    "pin_points": [[x, y], ...],
    "object_side": "inside",
    "diagnostics": {"pins_found": 13, "missing_pins": 0, "rejected_detections": 0,
                    "focal_px": 3005.0, "focal_estimated": false, "tilt_deg": 25.0,
                    "link_residual_rms_mm": 0.002, "link_residual_max_mm": 0.004},
    "warnings": [],
    "notes": ["ignored 3 look-alike detection(s) not on the chain"]
  }
  ```
  `warnings` are things that may make the measurement wrong (missing pins, link lengths off the pitch, no focal length); the app shows a photo with any in orange. `notes` are for information only (look-alikes left out, a truth file not compared). Each has a code in `splinelink/remarks.py`, with the sentence written here; the website's own documents and relay messages carry the code and its numbers instead, and its pages have their own words for each. With `--truth`, `truth_comparison` holds the error against the test part.
- `PHOTO-curve.csv` — the curve points.
- `PHOTO-curve.svg` — 1:1 drawing in mm (fitted curve, pins, curve points) for SVG import.
- `PHOTO-preview.jpg` — the photo with detections and chain order drawn on, for checking.

- `PHOTO-curve.dxf` — the curve as a spline plus its points, in mm (`$INSUNITS`), for Insert > Insert DXF: R2000, our entities in ezdxf's document frozen as a template (`splinelink/dxf.py`, `web/scripts/dxf_template.py`; Fusion refused our own minimal file), the same every time for the same curve.
- `PHOTO-fusion-cm.csv` — headerless `x,y,z` in cm for Fusion's built-in ImportSplineCSV script.

Into Fusion, the main path is the `fusion/splinelink` add-in: Copy points on the desktop page, then Insert → Paste from splinelink in a sketch, or the splinelink palette paired with the phone. See `docs/fusion-import.md` for the options compared and the test protocol.

## Website — `web/`

The app is a static website (https://splinelink.com/) and a small relay. The phone page takes the photo with the camera inside the page (or from the photo library), measures it in the browser with the TypeScript port of the pipeline (`web/src/pipeline/`, checked against Python with golden files), and offers pin editing and Swap side. The curve and its output files, never the photo, go to the paired desktop page through the relay, end-to-end encrypted with a secret from the pairing QR code. The phone can be paired with the desktop page and the Fusion add-in's palette at once. The desktop page has Copy points, Copy as SVG and OpenSCAD, the downloads, the Fusion add-in zip and the other programs' add-ons (FreeCAD, Blender, Onshape). Focal length comes from the still's EXIF, else the value remembered for that phone's lens, else a saved setting, else the estimate from the chain. Design, decisions and status: `docs/web-build.md`; code map: `web/README.md`.

The earlier Windows app (`SplineWire.exe`, a local web server with a LAN phone upload page) was retired on 2026-11-18; it is in git history before that date.

## Testing without hardware

- `splinelink synth` renders a photo of a posed chain through a simulated tilted phone camera (with EXIF), plus a truth file. `--env PRESET` renders a realistic photo instead (`scene.py`): the O-ring chain's printed plaque, or the snap-fit chain with `--chain data/chain-snap.yaml` (`scene_snap.py`, from the link's mesh), with FDM defects for a 0.4 mm nozzle, on one of several tables, under lamp light with glare and shadows, through a phone camera with defocus, shake, residual lens distortion, noise, sharpening and JPEG. `experiments/cv_benchmark.py` runs the pipeline on the snap-fit chain over the presets and random environments; `experiments/fiducial_study.py` compares fiducial designs the same way (`docs/cv-robustness.md`).
- `splinelink test-part` writes a paper-printable SVG of a chain with exactly known pins, plus a truth file.
- `splinelink test-plaque` writes a 3D-printable version (STLs plus printing notes and truth): a 1.6 mm white base trimmed to the chain's outline plus a 1.5 mm rim (the caliper bar hangs off it on a short bridge), one manual filament swap, then a 0.4 mm black chain layer with a window over each pin (a dot, or a ring, as `chain.yaml` says) and a 50 mm caliper bar. About 3 cm³ of plastic; the earlier full rectangular plate took 14–25 cm³. The table shows around the part, so detection is tested on dark, grey and white tables. White goes underneath because white PLA is translucent; black is opaque in two layers, which keeps the window walls shallow.
- The print-in-place and O-ring chain generators were retired on 2026-11-18 (`docs/printed-chain.md` keeps their design).
- Truth comparisons report the error after a rigid fit and after a scale fit. The scale fit removes the test part's own print or paper scale error, and the fitted scale shows how far off-size the part (or the pitch setting) is.

- `experiments/relief_bias.py` ray-casts tilted photos of the plaque with its real window walls. For the plaque's 0.4 mm black layer, and for twice that (0.8 mm), every pin is found up to 40° tilt, for dots and rings alike, and the worst pin is within 0.011 mm of the truth (0.003–0.006 mm for a flat print), because the walls shift every fiducial about the same way. Clean renders only (blur and noise, no lamp or print defects); real photos are still the open item.
