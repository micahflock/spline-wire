# Detection robustness and fiducial design

[← Back to the README](../README.md)

How the detector holds up in realistic simulated photos of the snap-fit chain, and how fiducial designs compare for a 0.4 mm nozzle. Everything here is simulated; what real photos gave is in [real-world-tests.md](real-world-tests.md).

## Summary

- **The whole chain is recovered in 127 of 161 simulated photos** of the snap-fit chain: 67 of 81 over 27 named environments (three photos each) and 60 of 80 random ones. The random ones are meant to be harsh.
- **What is recovered is accurate.** The worst pin of a recovered chain is off by 0.025 mm (median), 0.087 mm (95th percentile), 0.27 mm at most.
- **Two things lose most chains**: a lamp reflected in the black head tops, which makes a rim's hole nearly as light as the rim (15 of the 34 lost), and a table that photographs brighter than the rim (12). Matte black filament helps: 27 of 32 random photos, against 25 of 34 in standard PLA and 8 of 14 in glossy.
- **A lost chain is reported**: 33 of the 34 raise an error or a warning (the exception is a terrazzo photo). Pins can then be added by hand on the photo.

![Simulated photos](img/environments.jpg)

## 1. The simulator: `splinelink/scene.py`

`render_scene(pins, spec, env)` renders a phone photo and returns it with the place of each pin's centre in it. `PRESETS` holds the named environments (one hard factor at a time, then combinations); `random_environment` draws every factor at once. `uv run splinelink synth --chain data/chain-snap.yaml --env glare` writes one as a JPEG with EXIF.

It draws two kinds of chain. The snap-fit chain (`scene_snap.py`) is the link's own mesh from `models/`, posed pin by pin, standing 13 mm high on the table. The O-ring chain is flat: a printed plaque, a bare chain or a paper print, which the fiducial study (§5) uses.

| factor | model | range (random) |
|---|---|---|
| **Snap-fit chain** | The mesh in the camera's perspective, so sleeves, arms and head flanks show at a tilt. Head and arm tops carry printed lines that break a lamp's reflection into stripes, as on real prints. Rims stand 0.4 mm proud, with walls. The chain throws a shadow and darkens the table at its foot. | |
| **Print** (0.4 mm nozzle) | Over-extrusion moves every rim edge, smooth wobble (~1 mm correlation), a seam blob on every circular edge, lines that modulate brightness and gloss | over-extrusion −0.08…+0.15 mm, wobble ≤0.04 mm, seams ≤0.15 mm |
| **Filament** | black and white PLA albedo; specular reflectance and lobe width by type: matte, standard ("basic"), glossy or silk | 35% / 45% / 20% |
| **Table** | paper, graph paper, printed text (ring-like letters), wood, black, gray, green cutting mat, woven fabric, terrazzo; glossy tables reflect the lamp | |
| **Clutter** | washers (6–10 mm; one always in line with a chain end), nuts, coins | 0–8 objects |
| **Light** | ambient and a lamp, optionally placed so that its reflection lands on the chain; gradient; a soft shadow edge or band across the chain; vignetting | ambient 20–90%, penumbra 2–20 mm |
| **Camera** | 12 MP, 24–28 mm equivalent; tilt, roll, chain anywhere in the frame; residual radial distortion; defocus from the real aperture; hand shake; lens blur | 3.5–17 px/mm, tilt 0–40°, k1 ±0.015 |
| **Sensor, ISP** | centre-weighted auto-exposure with a highlight shoulder, shot and read noise, edge-preserving denoise, sharpening, sRGB, JPEG | gain 1–16×, JPEG 70–95 |

`tests/test_scene.py` checks the truth: on a perfect print the detected rims land within 0.2 px of the true pins, and the chain's outline agrees with `synthetic.render_snap_photo`, which draws it another way.

**Assumed, not measured:** the rims reflect 85% of what thick white PLA does, since 0.4 mm of white over black lets some light through. The result depends on it a little: with fully white rims the benchmark recovers 135 of 161 chains instead of 127.

**Not modelled:** colour (the detector works on gray), chromatic aberration, rolling shutter, HDR artefacts, a warped print, fingers or objects over the chain, light reflected between the links, and joint play.

## 2. Benchmark: `experiments/cv_benchmark.py`

Five poses of the 13-pin chain within its 110° bend limit (an S-curve, a 30 mm radius pipe, a 60 mm radius cove, a molding profile, a hook), three photos per preset from different directions, and 80 random environments. "Chain" is the whole chain recovered in order, with no look-alike taken for a pin; the worst pin is over the recovered photos.

| environment | chain | worst pin, mm |
|---|---|---|
| ideal (perfect print, even light) | 2/3 | 0.002 |
| daylight (typical: paper, lamp) | 3/3 | 0.025 |
| far / very far (5, 3.2 px/mm) | 3/3, 2/3 | 0.032, 0.045 |
| close (18 px/mm) | 3/3 | 0.034 |
| steep (45°) | 3/3 | 0.053 |
| misfocus, shake, dim | 3/3 each | ≤0.036 |
| shadow edge / shadow band | 1/3, 3/3 | 0.025, 0.036 |
| black, gray table | 3/3, 3/3 | 0.032, 0.037 |
| wood, graph paper, printed text, clutter | 3/3 each | ≤0.036 |
| cutting mat, fabric | 2/3, 2/3 | 0.038, 0.023 |
| terrazzo | 1/3 | 0.018 |
| lens (k1 = 0.03, chain in a corner) | 3/3 | 0.081 |
| JPEG 45 at 4 px/mm | 2/3 | 0.027 |
| bad print | 3/3 | 0.063 |
| worst (several at once) | 3/3 | 0.096 |
| lamp reflected in matte / standard / glossy PLA | 3/3, 1/3, 0/3 | 0.017, 0.089, – |
| **random environments** | **60/80** | 0.272 |
| **all** | **127/161** | median 0.025, 95th percentile 0.087 |

Random environments with the lamp reflected on the chain: 6 of 14. Without: 54 of 66.

Detection takes 0.6 s a photo (median; 4.2 s at most) with four photos at a time on a 4-core machine.

### What loses a chain

Each lost photo by its main cause:

| cause | photos | which |
|---|---|---|
| Head tops lit by the lamp until the hole is nearly as light as the rim | 15 | glare (2), glossy print (3), cutting mat, fabric, 8 random |
| Table brighter than the rim | 12 | ideal, shadow edge, 10 random |
| Rims too small (3–4 px/mm) | 3 | very far, JPEG, 1 random |
| Terrazzo chips taken into the chain | 2 | terrazzo |
| Shadow edge across a rim | 1 | shadow edge |
| More spots than the candidate limit (§3.1) | 1 | random (cutting mat with heavy noise) |

In most of these the rim can still be measured; it is not found. Of the 129 pins missed, the sub-pixel fit accepts 101 when started from the rim's true outline, and for 90 no candidate came close to it. Detection work should therefore go into finding candidates, not into the fit.

## 3. How the detector copes

`detect.py` holds the details; in short:

- **Candidates come from an image pyramid** (full to ⅛ size) with a 25 px threshold window at each level, so each fiducial is also seen where stripes, seams and noise have averaged away.
- **Edges are fitted from gray levels** along rays, halfway between each ray's own dark and bright, so a shadow or gradient across a fiducial does not shift it.
- **Ordering predicts each step** from the fiducial's own ellipse, and neighbours must match in size and shape, which keeps letters and washers out of the chain.

### 3.1 Busy backgrounds seen close up

Woven fabric, terrazzo and print seen close up resolve into tens of thousands of round, light spots. Three bounds keep time and memory in hand:

- Detection refines only the 1,500 largest candidates (`detect._MAX_CANDIDATES`). One benchmark photo exceeds this with its pins ranked beyond it (random-007, about 1,700th) and loses its chain; with a limit of 6,000 it is recovered, and no other chain is gained or lost.
- Ordering starts walks from at most 600 detections (`order._MAX_STARTS`), the most end-like.
- With more than 600 detections, `measure` tells the person to lay the chain on a plain surface when the chain is not found or looks wrong.

## 4. Where the remaining error comes from

- **Print defects dominate.** The three daylight photos are off by 0.018–0.025 mm; rendered with a perfect print, by 0.002–0.004 mm; with the defects but ideal light and camera, by 0.016–0.021 mm. Seams and wobble move a printed circle off its pin, and a small circle most.
- **Lens distortion is minor** (`experiments/lens_distortion.py`, 12 MP, 300 mm away, 0.1 px noise):

  | k1 | chain centred | chain in a corner |
  |---|---|---|
  | 0 | 0.03 mm | 0.02–0.04 mm |
  | 0.01 | 0.03 mm | 0.03–0.04 mm |
  | 0.02 | 0.03–0.04 mm | 0.05–0.07 mm |
  | 0.04 | 0.03–0.05 mm | 0.09–0.14 mm |

  Adding k1 to the deskew fixes straight and S-shaped chains, but on arcs, where distortion and curvature trade off, it makes things worse: 0.15–0.26 mm even with no distortion at all. `rectify_chain(estimate_distortion=True)` exists for the experiment; the pipeline leaves it off.
- **Perspective bias of ellipse centres** (the image of a circle's centre is not the centre of its image ellipse) is ~f·(r/Z)²·sin(2·tilt)/2: about 0.07 px for a 12 MP photo from 300 mm at 25°, 4× that from half the distance. It is nearly the same shift for every pin, so the measured shape moves by ~0.002 mm (the ideal photos).
- **Relief** makes the rims look as if they lay half their height (0.2 mm) down: one plane, so the deskew is unaffected (`experiments/relief_bias.py`).
- **Glare** limits detection, not accuracy: at the mirror angle the highlight of standard black PLA is about as bright as white PLA.

## 5. Fiducial options for a 0.4 mm nozzle — `experiments/fiducial_study.py`

All designs are windows cut into the black top layer over white, centred on the pin, inside the 8 mm link of the O-ring chain (`splinelink/fiducials.py`). The study was made for that chain, with the detectors of the time; the snap-fit chain's thin rim is not among the designs. A 0.4 mm nozzle lays ~0.42 mm lines: two lines (0.8 mm) is the narrowest band that prints dependably, convex black corners round off by ~0.2 mm, and white gaps under ~0.2 mm fill in.

![Designs as drawn, as a typical print and as a bad print](img/fiducials-printed.png)

| design | narrowest feature | black margin to link edge | notes |
|---|---|---|---|
| **ring** 5.0/2.0 mm | 1.5 mm band (3.5 lines), 2.0 mm centre | 1.5 mm | supported: `fiducial: ring` |
| ring-6 6.0/2.4 mm | 1.8 mm band, 2.4 mm centre | 1.0 mm | |
| **dot**, 5.0 mm (the O-ring chain's) | 5.0 mm disc | 1.5 mm | no hole: told from other bright blobs by the dark link around it |
| bullseye 6.0 mm | 0.8 mm bands, 1.2 mm centre dot | 1.0 mm | four edges to fit |
| ring-x 6.2 mm | 0.8 mm band and gap, checker corner in a 3.0 mm disc | 0.9 mm | centre from the checker's saddle point (`cv2.cornerSubPix`), exact under perspective |
| ArUco 4×4, 5.6 mm | 0.93 mm cells | 0.04 mm at a round chain end | printed inverted (white border); ids give the order |
| ArUco 4×4, 4.8 mm | 0.8 mm cells | 0.4 mm | |

Each design went through the same renderer and a detector suited to it (the production ring detector; for the dot, blobs checked for a uniformly bright inside and a steadily darker margin all round; all four edges for the bullseye; ring then saddle point for ring-x; OpenCV ArUco with id ordering), then the same ordering and deskewing.

**Environments** (26 presets × 2 photos + 40 random, 92 photos): chain recovered / worst-pin error of recovered photos, median · 95th percentile.

| ring | ring-6 | dot | bullseye | ring-x | ArUco 5.6 | ArUco 4.8 |
|---|---|---|---|---|---|---|
| **87/92**<br>0.026 · 0.069 mm | **87/92**<br>0.020 · 0.062 mm | 86/92<br>0.025 · 0.076 mm | 77/92<br>0.023 · 0.053 mm | 76/92<br>0.024 · 0.126 mm | 2/92<br>0.087 mm | 16/92<br>0.049 · 0.172 mm |

**Resolution** (typical conditions, 3 photos each): the lowest px/mm at which every photo worked.

| ring | ring-6 | dot | bullseye | ring-x | ArUco 5.6 | ArUco 4.8 |
|---|---|---|---|---|---|---|
| 2.5 | **2.0** | 3.5 (one dot missed at 3.0) | 4.0 | 4.0 | never (≤6.5) | none of 3 at ≤5, 2/3 at 6.5 |

**Hand shake** at 8 px/mm: the rings and the dot work up to a 16 px (2 mm) streak; bullseye and ring-x fail from 12 px.

What it shows:

- **Plain rings are the most robust**, and their accuracy is far better than needed. Their 1.5–1.8 mm bands survive blur, distance and bad prints (see the figure), and the hole makes them hard to mistake for clutter.
- **ring-6 vs ring**: equally robust here, ~20% more accurate and usable from further away, because print defects move a larger circle's centre less and it has more edge pixels. The cost is the black margin: 1.0 mm instead of 1.5 mm. With less margin, sheen and blur bridge the ring to its surroundings more easily, and the reading of what surrounds each ring (used to reject a ring-sized washer) picks up the rim: on the plaque it read 185 instead of ~95 at two pins.
- **The dot** is nearly as good as the ring with a detector that checks for the dark link around it: 86/92 photos against 87/92, and the same median accuracy. What it gives up: a slightly longer error tail (95th percentile 0.076 vs 0.069 mm, worst 0.16 vs 0.08 mm, with one edge instead of two to average), a little range (3.5 vs 2.5 px/mm), and ~40 false detections per photo on busy tables that ordering then has to sort out.
- **Bullseye and ring-x** have the most precise centres when they are found (ring-x's saddle point is good to ~0.01 mm on a clean print), but their 0.8 mm features need 4 px/mm, fail with shake, and distort visibly in a bad print. The saddle point also follows print defects near the pin, so its worst case (0.34 mm) is the worst of any ring-type design.
- **ArUco** cannot work here. Square markers big enough for 0.4 mm-nozzle cells don't leave a dark quiet zone inside a round-ended 8 mm link (the 5.6 mm marker loses both end pins every time), corner localisation is 2–5× worse than an ellipse fit, and the cells need ≥6.5 px/mm. Ids would solve ordering and mirror detection, but ordering is already reliable.

**Recommendation for a flat chain:** the plain ring, 5.0/2.0 mm, as windows in a two-layer **matte** black top over white. The dot is easier to make and as accurate. For any size: band ≥1.5 mm (≥3.5 lines), centre ≥2 mm, inner/outer ≈ 0.4, ≥1.5 mm of black around it.

## 6. Photo and print guidance

- **Matte black filament**, and no ironing, which makes the top glossy.
- **Keep lamps out of the reflection.** If the black heads look gray or striped on the phone's screen, move the light or tilt the phone a little. Diffuse light is best.
- **Prefer a table that is not brighter than the rims**: gray, wood or black rather than strongly lit white paper.
- **Distance matters little from 5 px/mm up** (random photos at 5–7 px/mm: 12 of 16; over 13 px/mm: 19 of 26). At 3–4 px/mm rims start to be missed, which photos shrunk by a messaging app reach sooner.
- **A tilt up to about 40° does no harm** (30–40°: 15 of 16 random photos). Printed pages, wood and clutter are handled; terrazzo is not.

## Reproduce

```bash
uv run python experiments/cv_benchmark.py                       # §2 (renders cached in out/)
uv run python experiments/cv_benchmark.py --baseline <rev>      # the same photos through another revision too
uv run python experiments/fiducial_study.py                     # §5, ~40 min: environments, resolution, blur
uv run python experiments/fiducial_study.py --figure docs/img/fiducials-printed.png
uv run python experiments/contact_sheet.py docs/img/environments.jpg
uv run python experiments/lens_distortion.py
uv run splinelink synth --chain data/chain-snap.yaml --env glare --shape pipe   # look at one
```
