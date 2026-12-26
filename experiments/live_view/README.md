# Live view: cost and reach of the camera view's detector

Measures the phone page's live detector (`web/src/overlay/blobs.ts`), the regions it reads (`web/src/overlay/region.ts`) and the analysis (`web/src/pipeline/live.ts`) on synthetic frames of the default snap-fit chain (the S-curve pose, 13 pins), at several work resolutions and chain spans. Span is the chain's extent (its pins' greatest distance plus a link's width) as a share of the frame's short side. Findings, before and after (2026-11-19): **Findings** below; the phone readings and later changes are in [docs/web-build-log.md](../../docs/web-build-log.md) (2026-11-19 to 2026-11-23); why this is CPU work: [docs/future-work.md](../../docs/future-work.md) (WebGPU detection).

- `make_frames.py`: the 12 MP renders, and each scaled by area to 480–2016 px on the long side.
- `bench.ts`: per work size and span, the threshold (one pass against the two it replaced), the detector, pins found, the analysis; `toGray`; the still's detector.
- `regions.ts`: (1) pins found against the rim's size in work pixels (sets `REGIONS.target`); (2) the tracker frame by frame from a cold start, still and moving; (3) the scan's cost; (4) sharpness read by the old 800 px frame and by a tracked region on blurred renders.
- `still_by_span.py`: the still's accuracy (worst pin, full pipeline) by span, for the coach's `minSpan`.
- `tilt_direction.py`: whether the analysis can tell which way to move the phone to look straight down (`tilt_dir`, the coach's arrow): pins projected through a known tilted camera with noise on their centres, one reading at a time and through the arrow's limits (`coach.ts` `nextArrow`). Findings in `coach.ts` (`COACH.arrowAgree`). Since 2026-12-22 the arrow shows only past the 25° limit; the study keeps the 12° it was made with.
- `real_frame.ts`: the detector and the analysis on a real iPhone frame (`data/wood-table-iphone.png`, the video area of the owner's camera-view screenshot, 2026-11-21: the snap-fit chain on a grained wooden table), the whole frame drawn at 640–2016 px. It found the chain only up to 1008 px until the largest candidates were tested first (`BLOBS.maxCandidates`).
- `motion.ts`: the tracker against a moving picture: the snap-fit chain sliding back and forth at 0.25–3 links per processed frame, and jumping 1–8 links in one frame, with the analysis every frame (a known focal length) or one in 15 (none); frames with all 13 pins, and frames that fell back to scanning.
- `coach_clip.ts`: the tracker, the analysis and the coach on a real phone clip (the Camera app's video, read as gray frames by ffmpeg), frame by frame, next to what the whole frame at full resolution orders; findings in [docs/web-build-log.md](../../docs/web-build-log.md) (2026-12-01, the coach on the Camera app's own video; 2026-12-02, a second clip: `REGIONS.target.ring` 18 → 34 and faint look-alikes left out). `--pins N` for another chain, `--faint R` and `--target PX` to compare settings.
- `fused_threshold.ts`: the first prototype of the one-pass threshold (now `thresholds()` in `blobs.ts`).
- `work_size.ts`: the work size for slow phones (debug mode's Live work size, `overlay/work-size.ts`): the regions scaled by k on the texture frames and the real wood frame, with fresh noise drawn several times: work pixels, detector time, pins found, and whether the scan finds the chain; findings below (2026-12-06, work size).
- `make_texture_frames.py`, `texture_frames.ts`, `texture.ts`, `texture_ab.ts`, `texture_still.ts`: the detector on textured tables (the 2026-12-05 Android reading). `make_texture_frames.py` puts the chain on scene.py's tables (wood twice, cutting mat, fabric, graph paper, terrazzo, plain grey and paper) and on a flat one, at the Android phone's 1440×1920 video and spans 0.40 and 0.25, with sensor noise σ 1, 3 and 6 (`--still`: 12 MP stills). `texture.ts` draws the regions the camera view reads from each (the tracked region; the scan's full frame and quarters), and from the real iPhone frame with noise added, and times `detectBlobs` stage by stage (thresholds, components, ring tests, with the candidates' counts); `--json`/`--compare` check that a change leaves every region's blobs the same. `texture_ab.ts` times an earlier revision's `blobs.ts` and today's by turns in one process and compares their blobs. `texture_still.ts` times the still's `detectFiducials`.

## Findings (2026-11-19, live view resolution)

The live detector read the whole frame scaled to 800 px on the long side, and that, not the still, limited how far the phone could be: the 13-pin snap-fit chain was lost below a span of ~0.40 (span: the pins' greatest distance plus a link's width, over the frame's short side), exactly the coach's old `minSpan`. Now (these scripts, synthetic frames, Node on a machine about 2× the docs' reference; Chromium headless, no GPU):

- **One-pass threshold** (`blobs.ts`, `thresholds()`): both masks from running window sums in one pass, buffers kept between frames, padded masks so the components need no bounds checks, the components' stack preallocated. The masks are bit-identical to `localThreshold`'s (`blobs.test.ts`), and the detections identical on all 105 frame/fiducial combinations of the benchmark. `detectBlobs` per frame, before → after: 800 px 10–13 → 3–4 ms, 1200 px 23–29 → 8 ms, 1600 px 40–54 → 11–15 ms (the thresholds alone at 800 px: 7.9 → 2.7 ms).
- **Regions** (`overlay/region.ts`): while the chain is tracked, only the box round it (1.5 links of margin, plus a link per pin not seen) is drawn, at the scale that makes its rims 18 work px across (all rims are found from ~14.5 px: 13/13 at 14.3–14.9, 9/13 at 13.1–13.7), never finer than 2016 px equivalent. With no chain: the whole frame at 1200 px, then each quarter (0.6 of each side) at 2016 px equivalent, in turn. A chain is followed from frame to frame (as trace.ts follows it) and dropped after 4 frames without 3 of its pins, or 2 analyses that find no chain.

  | Span | Pins found, 800 px frame (before) | After: found, from a cold start | Tracked region, detector per frame |
  |---|---|---|---|
  | 0.55 | 13 | 13 from the first frame | 0.17 MP, 2 ms |
  | 0.40 | 12 | 13 from the first frame | 0.09 MP, 1.4 ms |
  | 0.30 | 0 | 13 from the first frame | 0.07 MP, 1.2 ms |
  | 0.22 | 0 | 13 from the second frame (a quarter) | 0.07 MP, 1.3 ms |
  | 0.16 | 0 | 12 (rims 14 px at 2016 px) | 0.06 MP, 1.0 ms |

  Scanning costs 7–9 ms a frame (1.1 MP), against 10–13 ms for the old 800 px frame. Still or moving at a fifth of a link a frame (twice the coach's motion limit), the tracker keeps all 13 pins. Sharpness is read at the old full frame's scale (`Window.refScale`), so the coach's limits keep their meaning: on blurred renders the old frame and a tracked region read 0.60 / 0.62 (σ 4 px) and 0.41 / 0.41 (σ 7); only mild blur reads sharper (0.77 / 0.89 at σ 2).
- **The grab in a worker** (`camera/grab.ts`, `grab-worker.ts`): `createImageBitmap(video, …)` costs the page as long as drawing it (37 of 37 ms for a 12 MP frame in headless Chromium), but taking a `VideoFrame` of the video costs ~0 ms, so the page hands the frame to a worker that draws the region, reads it back and finds the blobs. A first check compares the worker's copy of a region with the page's own (orientation and pixels); without VideoFrame (Firefox on Android may lack it), after a failed check, an error or no answer in 2 s, or with `?grab=main`, the page grabs as before. In Chromium (`e2e/camera.spec.ts`, the O-ring chain): the page's own time per frame ~39 ms (grab 34 + detector 4.8) → 0.1–0.2 ms, and a 16 ms timer late by median 26 / p95 45 / max 91 ms → 0.2 / 2.7 / 7 ms; the worker's grab is still ~35–40 ms per 12 MP frame there (no GPU), the detector 1.4–1.8 ms.
- **Coach** (`coach.ts`): `minSpan` 0.40 / 0.33 → 0.26 / 0.22 (enter / keep, of the pins' bounding box, at least 0.23 in the span above). The still measures its worst pin to 0.003–0.004 mm from span 0.40 to 0.26 and 0.007 mm at 0.22, and loses a pin at 0.18 (`still_by_span.py`, four poses, clean renders). Nothing else in the coach depends on the work size.
- **Tests**: `blobs.test.ts` (masks bit for bit; windows; spans 0.30 and 0.22 on three tables, ordered by the real analysis), `region.test.ts`, `session.test.ts` (the trace lands on the pins in video pixels), `grab.test.ts`; `e2e/camera-snap.spec.ts` at spans 0.55 (page grab), 0.30 (tracked, the still taken and measured) and 0.22 (tracked, all 13 pins, "Move closer", no still).

## Findings (2026-12-06, textured tables)

The 2026-12-05 Android reading (Chrome 158, a grained wooden table indoors): frame 69+329 to 167+585 ms, the detector (Y) the bottleneck, against the iPhone's 20+3. `texture.ts` on `make_texture_frames.py`'s frames and the real iPhone frame (Node, this container's Xeon, busy with other jobs: times are the fastest of 9–15 runs, before and after taken by turns in one process by `texture_ab.ts`):

- **Where the time goes.** On a flat table with little noise the tracked region (0.09–0.23 MP) costs 1–3 ms; on texture 6–15 ms, the real wood frame's region (0.32 MP) 13–15 ms. Sensor noise alone does much of it: on the flat table σ 6 makes the tracked region 12 ms against 3.5 at σ 1, as the masks fill with specks (3,600 candidates against 24). Before, on the wood renders' tracked region (0.23 MP): thresholds 1.8–2.2 ms, components 2.8–3.7, ring tests 7.6–10.8 (400 of ~1,100 dark candidates and ~300 bright ones tested, 20–40 passing); the real frame: 2.4–4.0, 2.8–5.1, 5.0–8.1. The scan's full frame (1.08 MP) on wood: 10 + 15 + 18 ms.
- **The ring tests** (`ringAt`, `dotAt`): the rays' first readings (hole and rim; a dot's inside and margin) are read first, spread round the circle (0, 8, 4, 12, ...), and a candidate is dropped as soon as so many rays have failed that its share or median cannot pass; the margins, the hole's edges and the widths only for those that pass. A thin rim's edge read from the rim (`holeEdge`) only where the rim is a bright band, and the roundness rays stop once too few are left. A failing candidate now reads ~9 of its 16 rays. Ring tests per tracked region, before → after: real wood 5.7 → 2.0 ms, wood 7.3 → 4.1, terrazzo 5.7 → 1.9, grey (σ 3) 5.5 → 1.4; least on the cutting mat (8.7 → 7.9), whose grid squares pass as rims (100 blobs; the ordering rejects them).
- **The thresholds** without a branch (`thresholds()`): each test is the sign bit of an integer difference. On texture the answers are too ragged for the CPU to predict, so the threshold cost twice as long on wood as on a flat table: now the same on both, tracked region on wood 2.0 → 1.1 ms, the scan's full frame 9.9 → 5.4 ms, the real frame 2.8 → 1.5 ms. The still's `adaptiveMeanThreshold` (`pipeline/cv.ts`) the same way: on a 12 MP still on wood 98–112 → 83 ms, on the flat table 81–89 → 83–85.
- **Tried and dropped** (no faster in Node): a fast path in `sample()` (it stops V8 inlining it: the cutting mat's tracked region 7.3 → 12.2 ms), the same rays read through a clamp-free sampler, a run-length union-find for `components` (1.1× slower on noise), a branch-free flood fill (1.15× slower), the flood fill without a division per pixel (no change). `components` is now the largest stage on texture (~3–4 ms of a tracked region, 15 ms of the full frame on wood).
- **Same detections.** Every region of every frame (342: 9 tables, 2 spans, 3 noise levels, the real frame at 3 noise levels; tracked, full and quarters) gives the same blobs to the last digit before and after, and the dot test on the same regions (228, light and dark dots); `real_frame.ts` the same counts at every work size, and `regions.ts` the same pins, regions and sharpness at every scale, frame and span (all but the times); `blobs.test.ts` and `cv.test.ts` (OpenCV's masks) pass; the still's `detectFiducials` the same fiducials on the 12 MP stills (`texture_still.ts`).

| Tracked region, ms (median over spans and noise) | flat | paper | grey | wood | wood 2 | cutting mat | fabric | graph | terrazzo | real wood |
|---|---|---|---|---|---|---|---|---|---|---|
| before | 5.1 | 7.4 | 7.6 | 12.2 | 9.3 | 12.1 | 7.1 | 8.8 | 9.3 | 13.5 |
| after | 3.4 | 3.5 | 3.5 | 8.2 | 7.5 | 10.8 | 3.5 | 5.4 | 5.2 | 8.1 |
| scan region, before | 19.4 | 21.0 | 22.3 | 42.0 | 32.8 | 43.5 | 21.2 | 30.8 | 29.8 | 22.3 |
| scan region, after | 13.7 | 15.4 | 15.9 | 33.4 | 24.1 | 40.2 | 15.0 | 22.1 | 21.2 | 15.9 |

On the phone, by the real frame's ratio (1.6–1.7× on its tracked region) the detector's 329–585 ms would be ~200–360 ms: better, not fixed. The tracked region on the real wood frame costs 8–10 ms here, so the phone is running the detector ~25–40× slower than this machine, more than texture explains (5–10×, and the phone's region, 722×605, is 1.4× the frame's): a slow phone, its noise, or something else. Its reading on plain paper tells which.

## Findings (2026-12-06, work size for slow phones)

Even 1.4–2× faster, the detector would take ~200–360 ms a frame on the Android phone. The next lever is fewer work pixels. `work_size.ts` scales the regions by a factor k (`RegionTracker.workScale`, the debug setting **Live work size**, `overlay/work-size.ts`): the tracked rims' size (`REGIONS.target`, 34 px) and the scan's full frame and quarters (`fullLongSide`, `tileLongSide`), on the texture frames (9 tables, 1440×1920 like the phone's fast stream, spans 0.40 and 0.25, three fresh noise draws each at σ 3 and 6: 54 frames a span) and the real wood frame (σ 0, 3, 6: 7 frames). Pins found: renders, true pins with a rim found on them; the real frame, pins the analysis orders (13 on the whole frame). Times are the fastest of 7 runs in Node on this container's Xeon, still noisy (±20%: k 0.75 at span 0.25 draws the very region k 1 does, 4.8 against 5.6 ms); work pixels are exact.

| k | rims, work px (0.40 / 0.25) | tracked region at 0.40: px, ms (wood) | at 0.25 | real wood frame | all pins found (0.40 / 0.25 / real) | scan: largest region, ms | scan finds the chain (0.40 / 0.25) |
|---|---|---|---|---|---|---|---|
| **1 (Standard)** | 33.6 / 21.0 | 229k, 10.7 (17.0) | 90k, 5.6 | 324k, 17.0 | 54/54, 52/54, 7/7 | 1.08 MP, 35.5 | 16/18, 14/18 |
| 0.85 | 28.9 / 21.0 | 169k, 8.9 (9.8) | 90k, 6.2 | 249k, 10.9 | 51/54, 52/54, 7/7 | 0.79 MP, 30.8 | 16/18, 14/18 |
| **0.75 (Small)** | 25.5 / 21.0 | 132k, 5.8 (7.8) | 90k, 4.8 | 194k, 8.5 | 54/54, 52/54, 7/7 | 0.62 MP, 19.1 | 16/18, 14/18 |
| **0.6 (Smaller)** | 20.4 / 20.4 | 84k, 3.5 (7.3) | 85k, 4.4 | 124k, 5.5 | 53/54, 54/54, 7/7 | 0.39 MP, 13.0 | 16/18, 12/18 |
| 0.5 | 17.0 / 17.0 | 59k, 2.4 (5.5) | 59k, 2.9 | 86k, 2.8 | 53/54, 45/54, 7/7 | 0.27 MP, 7.9 | 16/18, 8/18 |
| 0.75, finest too | 25.5 / 16.6 | 132k, 5.6 (7.2) | 56k, 3.2 | 194k, 5.7 | 54/54, 45/54, 7/7 | 0.62 MP, 17.8 | 16/18, 14/18 |
| 0.6, finest too | 20.4 / 13.3 | 84k, 3.9 (5.6) | 36k, 1.5 | 124k, 3.7 | 53/54, 27/54, 7/7 | 0.39 MP, 12.7 | 16/18, 12/18 |

("Scan finds the chain": one of the scan's five regions lets the analysis order 3 or more pins, enough to start tracking; per table, span and noise level.)

- **Where the pins go.** Today's losses are the cutting mat's (4/6 at 0.25: its grid squares pass as rims), as are k 0.85's (3/6 at 0.40) and k 0.6's one at 0.40 (a draw with 11 pins). Rims drawn at 17 px (k 0.5 at 0.25) lose a pin on every draw on paper and half on graph paper; shrinking the finest scale too (rims 16.6 and 13.3 px at 0.25) loses every draw on paper, and at 13.3 px on the flat table, graph paper and terrazzo too. So the work size scales the rims and the scan but not the finest scale (`finestLongSide`): on the 1440×1920 stream the rims are ~21 video px at span 0.25 and are drawn at ~21 px (1:1) there at every size offered, as today.
- **Offered** (debug mode, Settings, Debug, **Live work size**): **Standard** (k 1, as today and the default); **Small** (0.75: rims 25.5 px, the tracked region at ~25 cm 0.58× the work pixels, the scan 0.57×, no pin lost on the renders that Standard keeps); **Smaller** (0.6: rims 20.4 px, the tracked region at ~25 cm 0.37× and on the real frame 0.38×, the scan 0.37×; one draw of 54 lost two pins on the cutting mat; the scan found the chain on 12 of 18 at 0.25 against 14). Not 0.5: paper at 0.25. Not 0.85: 0.74× for a loss on the cutting mat. At ~45 cm the tracked region is about the same at every size offered (its rims are ~21 video px, under Small's 25.5 already); only the scan shrinks there, and the tracked region at ~45 cm has ~0.4 of the work pixels it has at ~25 cm anyway.
- **Auto** (off unless chosen): starts at Standard and steps down a size each time the detector's median over the last 6 tracked frames is over 40 ms, never back up while the view is open. The iPhone's tracked frames cost ~3 ms (build 24), so it never steps; the Android phone's would step twice in a few seconds. Scan frames do not count (their regions are several times larger by design: 1.08 MP against 0.09–0.32).
- **On the phone**, if its detector time goes with the work pixels as here (the real frame: 17.0 → 8.5 → 5.5 ms), the expected ~200–360 ms at ~25 cm would be ~120–210 ms at Small and ~75–140 ms at Smaller. The renders' rims are cleaner than a real one's soft white line: on the owner's clip of 2026-12-02 rims drawn at ~27 px lost a pin in one reading in nine and no hold completed (34 px: 1, three holds), which is why Standard draws them at 34. So whether the hold completes at Small and Smaller is the phone's question, not the renders'.

Before and after a change: run the same script in a worktree of the old revision (`git worktree add --detach ../before <rev>`, with `web/node_modules` linked in).

```bash
mkdir -p out/live_view
uv run python experiments/live_view/make_frames.py out/live_view          # 12 MP renders, scaled by area to 480–2016 px
cd web
npx esbuild ../experiments/live_view/bench.ts --bundle --platform=node --format=esm --outfile=../out/live_view/bench.mjs
node ../out/live_view/bench.mjs ../out/live_view                          # per-stage times, pins found, analysis time, still detection
npx esbuild ../experiments/live_view/fused_threshold.ts --bundle --platform=node --format=esm --outfile=../out/live_view/fused.mjs
node ../out/live_view/fused.mjs ../out/live_view                          # both thresholds in one pass vs today's two
npx esbuild ../experiments/live_view/regions.ts --bundle --platform=node --format=esm --outfile=../out/live_view/regions.mjs
node ../out/live_view/regions.mjs ../out/live_view                        # reach by scale, the tracker, the scan, sharpness
npx esbuild ../experiments/live_view/motion.ts --bundle --platform=node --format=esm --outfile=../out/live_view/motion.mjs
node ../out/live_view/motion.mjs                                          # the tracker at speed (~4 min)
npx esbuild ../experiments/live_view/real_frame.ts --bundle --platform=node --format=esm --outfile=../out/live_view/real_frame.mjs
node ../out/live_view/real_frame.mjs ../experiments/live_view/data/wood-table-iphone.png   # a real frame on a grained table, by work size
npx esbuild ../experiments/live_view/coach_clip.ts --bundle --platform=node --format=esm --outfile=../out/live_view/coach_clip.mjs
ffmpeg -v error -i CLIP.mov -f rawvideo -pix_fmt gray - | node ../out/live_view/coach_clip.mjs 1080 1920 30 [--focal estimate|PX] [--latency 3]   # a phone clip, frame by frame
cd .. && uv run python experiments/live_view/still_by_span.py             # the still's accuracy by span (~1 min)
uv run python experiments/live_view/tilt_direction.py arrow               # the arrow through the coach's limits (~10 min; no argument: one reading too, ~25 min)
```

```bash
uv run python experiments/live_view/make_texture_frames.py out/live_view/texture           # 1440×1920 frames on 9 tables (~20 s)
uv run python experiments/live_view/make_texture_frames.py out/live_view/texture-still --still   # 12 MP stills, flat and wood
cd web
npx esbuild ../experiments/live_view/texture.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture.mjs
node ../out/live_view/texture.mjs ../out/live_view/texture [--json FILE] [--compare FILE] [--quick]   # stage by stage (~2 min)
git show REV:web/src/overlay/blobs.ts | sed -e 's#"\.\./pipeline/#"../../web/src/pipeline/#; s#"\./types"#"../../web/src/overlay/types"#' > ../out/live_view/blobs-baseline.ts
npx esbuild ../experiments/live_view/texture_ab.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture_ab.mjs
node ../out/live_view/texture_ab.mjs ../out/live_view/texture [--track] [--runs N]                  # REV against today, by turns (~10 min)
npx esbuild ../experiments/live_view/texture_still.ts --bundle --platform=node --format=esm --outfile=../out/live_view/texture_still.mjs
node ../out/live_view/texture_still.mjs ../out/live_view/texture-still                              # the still's detector
npx esbuild ../experiments/live_view/work_size.ts --bundle --platform=node --format=esm --outfile=../out/live_view/work_size.mjs
node ../out/live_view/work_size.mjs ../out/live_view/texture [--seeds 3] [--runs 7] [--only "k 0.6"]   # work size against pins (~25 min)
```

`fused_threshold.ts` checks that its masks equal `localThreshold`'s; `blobs.test.ts` checks `thresholds()`'s.
