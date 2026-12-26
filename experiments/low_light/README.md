# Low light: the camera view in a dim room

The owner (2026-12-09): the camera view degrades badly at light levels that do not look dim to the eye. A phone keeps its picture's brightness in a dim room by exposing longer (up to 1/30 s at 30 fps: a hand's movement smears the rims) and by gain (noise); the eye adapts, so the room looks ordinary. The 2026-12-06 clip (docs/web-build-log.md) was ISO ~1000 at 1/30 s.

- `make_frames.py`: the snap-fit chain (S-curve pose, 13 pins) at the fast stream's 1440×1920, spans 0.40 and 0.25 (~25 and ~45 cm), on five tables (paper, grey and wood from `scene.py`; flat mid-gray 120; a dark table at 50, like the clip's sofa), written once without noise.
- `live.ts`: applies a light level to each (`LEVELS`: darkening once the camera runs out of exposure and gain, motion blur as a share of a rim's diameter at 30°, signal-dependent noise σ at mid gray, spatially correlated as denoised video is), a fresh draw every video frame, and runs the camera view's tracker (`overlay/region.ts`), detector (`overlay/blobs.ts`) and analysis (`pipeline/live.ts`): **cold**, 16 frames from a cold start, the analysis every third, the frame where all 13 pins were first ordered; **tracked**, seeded with the true pins, 6 draws, rims found and pins ordered. Also the scan's whole frame's noise as `noiseSigma` reads it, and the detector's time. `BLOBS='{"maxCandidates": 2000}'` tries other settings; `--only LEVEL`, `--tables`, `--spans`, `--json FILE`.

| level | noise σ (mid gray) | blur (rim) | picture |
|---|---|---|---|
| bright | 1 | 0 | as exposed |
| indoor | 3 | 0 | as exposed |
| dim | 6, correlated | 0 / 0.25 | as exposed |
| dimmer | 9, correlated | 0 / 0.25 | ×0.8 |
| dark | 12, correlated | 0 / 0.35 | ×0.6 |

```bash
uv run python experiments/low_light/make_frames.py out/low_light          # ~10 s
cd web
npx esbuild ../experiments/low_light/live.ts --bundle --platform=node --format=esm --outfile=../out/low_light/live.mjs
node ../out/low_light/live.mjs ../out/low_light [--json FILE]             # ~25 min
```

## Findings (2026-12-09)

**Tracking holds; the scan does not.** Seeded with the chain, the tracked region orders 12–13 pins on every table at every level without blur (wood at "dim" 10.0, "dark" 10.3–12.7). From a cold start, the scan found the chain in 43 of 80 cases: at span 0.25 it failed on four of five tables from "dimmer" down, and at "dim" on paper; on wood it failed even in daylight.

**Why: the scan tested the wrong candidates.** The detector tests at most `BLOBS.maxCandidates` (400) components of each mask, the largest. Noise fills the masks: a dim quarter of the scan (864×1152 work px) had 6,000–7,700 dark-mask components against 122 clean, and ranked by their boxes' area the rims' holes came 470th to 1,400th, behind sprawling clusters of specks with large boxes and few pixels (median fill 0.21–0.27 in the top 400). A hole is a filled disc, fill ~0.78. The same on clean wood grain: 7,034 components, holes ranked ~1,000th.

| ranked by | grey, dimmer | wood, daylight | wood, dimmer | paper, dimmer | paper, dark |
|---|---|---|---|---|---|
| box area (before) | 473–775 | 970–1425 | 966–1330 | 776–1217 | — |
| pixels | 3–32 | 42–112 | 167–284 | 21–84 | 131–277 |
| **pixels × fill** (now) | **0–12** | **0–12** | **0–13** | **0–12** | **0–12** |

(Ranks of the 13 holes among a span-0.25 quarter's dark candidates.)

So `largest()` now ranks by pixels × fill (`boxScore`, `blobs.ts`). Raising the cap instead also works (5,000: every dim cold start at frame 0) but costs the scan 1.2–2.5×. A frame within the cap is unchanged: every candidate is tested, in row order, as before; so is every tracked region here (none overflowed: tracked results identical to the last digit).

| | before | after |
|---|---|---|
| cold starts that ordered all 13 (of 80) | 43 | **67** |
| of those without blur (of 50) | 33 | **50** |
| tracked pins ordered, sum | 925.3 | 925.3 |
| any case worse | | none |

What is left is motion blur: at a quarter of a rim of smear the rims on light paper are lost even while tracked (2–5 of 13), and at a third ("dark+blur") the scan finds nothing on most tables. The detector cannot undo a smear; light (the torch) shortens the exposure.

**Ordinary light is not worse.** `experiments/live_view/work_size.ts` on the textured tables (9 tables, two spans, 3 noise draws at σ 3 and 6, and the real iPhone wood frame; 115 frames), at Standard, Small and Smaller work sizes, before and after: tracked pins found identical at every size (54/54, 52/54, 12/12, 7/7 at Standard), detector times the same within noise, and the scan better: at Standard "scan orders all 13" at span 0.25 12/18 → 16/18, on wood at 0.25 1/4 → 4/4, at 0.40 16/18 both; at Smaller 4/18 → 8/18 at 0.40. `real_frame.ts` on the iPhone frame: the chain ordered the same at every work size (13, no gaps, the same tilt); more look-alikes now pass the ring test there (whole frame at 1200 px: 25 → 40 blobs), which the ordering drops, at a few ms more for the whole frame.

**A tracker bug found on the way:** look-alikes on wood once gave the tracked pins a ~1,100 px "velocity", the next box lay wholly off the frame, and the region came out NaN (on the page, every frame's `getImageData` would have thrown and the tracker never moved on). The tracker now scans again (`region.ts`; `region.test.ts`).

**The light meter** (`web/src/camera/light.ts`) needs a reading the browser gives. Chrome on Android reports the exposure time (and ISO) in `track.getSettings()`; Safari reports neither, and opens the stream at a fixed 30 fps (the 2026-12-06 log). So on an iPhone the gain, seen as noise, is the one sign before the picture darkens. What the meter reads from the scan's whole frame (`frameLight`: `noiseSigma`, the median Laplacian response, brought to mid gray and to video pixels; the median gray), by `live.ts` on its first frame:

| level | noise, flat tables (paper, grey, mid, dark) | noise, wood 0.40 / 0.25 | picture level |
|---|---|---|---|
| bright | 0.8–1.2 | 2.0 / 4.2 | 50 (dark table) – 230 (paper) |
| indoor | 2.1–2.2 | 2.8 / 4.6 | 50–230 |
| dim | 3.0–3.1 | 3.5 / 5.1 | 50–230 |
| dimmer | 4.4–4.5 | 4.7 / 5.7 | 40–184 |
| dark | 5.9–6.0 | 6.1 / 6.7 | 30–138 |

Brought to mid gray, the noise no longer depends on the table (the dark table reads as paper does). The limit is set between indoors and dim (`LIGHT.noise`, 2.6 to warn, 2.4 to keep warning). Wood grain reads as noise (4.2 at span 0.25 in daylight), and a variant using only the flattest blocks did no better: the meter may warn on a grained table in good light. The picture's level cannot tell a dark table from a dim room (a dark table in daylight reads 50, paper in the "dark" level 138), so it warns only under 30, nearly black. All of it is a model of a phone's sensor and denoising: the readings are shown in debug mode's diagnostics ("light …") to set the limits from a phone.

## The owner's clip with the torch (2026-12-10)

The owner, iPhone, Safari, build 83, the 14-pin chain on a dark wooden table at night, the torch on: the camera view went from 14 pins to 6–8 and back, every hold was broken ("holds broken pins-missing"), and no still was taken. The light meter read level 101, noise 1.3: not low light. (A first recording with Colors set to dark showed only look-alikes; the owner had the setting wrong.) A Camera app video of the same table, with the torch on (`IMG_5160.mov`, 1080×1920 HLG, tone-mapped to gray by ffmpeg, median gray 101–133 as Safari's frames), was replayed through `experiments/live_view/coach_clip.ts` (`--pins 14 --focal estimate`).

**Look-alikes hid real rims.** `detectBlobs` keeps the first of two finds closer than 0.4 of the larger's diameter, as one ring found by its hole and again by its rim. Look-alikes 3–5 rims across (d 112–206 px against the rims' ~40, contrast 17–31: a dark patch of links and shadow ringed by lighter table) were found first and hid every rim within ~80 px: 1–8 pins at a time, the pins falling out together as the owner saw. A merged hole (the hole joined through a gap in the rim's line to the dark link beside it, a box twice the hole's) did the same to its own rim, and its offset centre was not ordered. Now two finds are one ring only if their sizes agree within `BLOBS.sameRing` (1.5×); a hole and a rim of one ring agree within ~15%.

| the clip, 30 fps, per second 0–14 | before | after |
|---|---|---|
| whole frame (full resolution) orders all 14 | 1–29 frames | 28–30 |
| tracked all 14, seconds 1–11 | 6–30 of 30 | 30 of 30 |
| stills the coach would take (autoCapture off) | 5 | 8 |

(Test: `blobs.test.ts`, on a tracked region of this clip, `overlay/test-data/lookalike-wood.png`: 12 of 14 rims before, 14 after.)

**What the torch does to the holes.** In the clip's last 1.5 s the phone is straight over the chain: the torch, beside the lens, lights each hole's floor (the printed top of the black head below the rim) and its printed lines catch it, so the hole reads mid-gray and striped, nearly as bright as the rim. The dark mask breaks it into pieces and no candidate is a hole; the rim merges with the light table in the bright mask. Those pins are not found before or after (14–16 s: 0–18 of 30 frames tracked with all pins). It happens where the head's top faces the lens, near the middle of the picture, so it comes and goes as the phone moves. Not fixed: a rim found without its hole, at the pins the tracker expects, would be a new test; a matte or deeper hole floor would be a change to the link.

**Where the glare starts, by angle (the coach's glare limit).** The torch shines back from a head whose top faces the lens, that is, from pins whose line of sight is near the table's normal: near the point straight below the phone. On the same clip, for 3,307 pins, the angle between each pin's line of sight and the table's normal (from the live tilt and the estimated focal length), against the hole's gray over the rim's and the share found:

| angle from the normal | hole / rim | found |
|---|---|---|
| over 24° | 0.11–0.14 | 100% |
| 18–22° | 0.19–0.27 | 100% |
| 16–18° | 0.32 | 99% |
| 14–16° | 0.34 | 95% |
| 10–14° | 0.49–0.62 | 72–83% |

And the frame's largest link residual (the live rectification, the pitch's misfit), by the frame's smallest angle: 0.080–0.093 mm at 18° and more, 0.099 mm at 15–18°, 0.111 mm (p90 0.881) at 12–15° (3 frames), 0.554 mm at 9–12°. So with the torch on the coach asks for every pin 16° off the normal before a hold (`COACH.glareDeg`, enter 16, keep 14), and says **Light glare: move the phone aside**, with an arrow the way that clears every pin soonest (`overlay/reading.ts` `glareOf`: the point below the phone in the picture is the centre less f·tan(tilt) along the tilt's way; 32 ways tried, the point stepped 0.02 f at a time). There is no nudge toward straighter: straight over the chain is where the glare is (with the torch off there was one until 2026-12-22). Tested on 15 projected tilted chains: the angle within 0.3° of the truth (`reading.test.ts`).

Replayed with the glare check (`coach_clip.ts --pins 14 --focal estimate --torch`): the same 8 stills as without it (seconds 1–8), "Light glare" in 17 frames of second 15–16, where the phone is straight over the chain and pins are lost. A gap: at 14.0–14.5 s the angle fell from 19° to 14° during a hold, and once pins dropped the live tilt jumped (46°), so the glare was not seen for 14.5–14.9 s ("pins missing" instead). The tilt read from a chain with pins missing is the weak point.
