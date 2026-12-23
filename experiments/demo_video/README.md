# Demo video: better pictures for the opening's demo

The opening's demo (`web/src/opening/hero.ts`) is four flat pictures a subject, changed every 1.8 s. Here it is one continuous shot, made three ways from the same motion, and compared on one page (`web/index.html`). A study: nothing on the site uses it yet.

The shot (9.6 s): the chain wraps along the subject at true scale (13 pins, 13 mm pitch, the real link's shape); it slides off to the bare table as the camera swings over it; the phone's frame, the shutter, a ring on every pin and the curve; the curve in a sketch, the part extruded from it; the printed part on the subject. `motion.clearance` checks that the chain never passes through the subject on the way.

- `motion.py`: the timing, the chain laid along an edge, the wrap. `web/motion.js` is the same for the browser.
- `subjects.py`: the subjects (edge, model, the part made from the curve) and their camera.
- `render.py`: Blender's Cycles, on the CPU. While only the chain moves it renders only the patch round it. `film.py` puts the pictures together (holds, dissolves, the phone's overlay) and encodes them.
- `export_web.py`, `web/live3d.js`: the same scene live in three.js. `web/drawn.js`: the same as one shaded SVG.
- `meshes.py`: the chain's three parts from the print page's STEP files.

## Run

Rendering needs a Python 3.13 with `pip install bpy shapely` (about 1.1 GB). STEP files: `npm run assets` in `web/`.

```bash
uv run --no-project --python 3.12 --with cadquery-ocp python experiments/demo_video/meshes.py out/demo/m            # --coarse for export_web.py
python experiments/demo_video/render.py banister out/demo/banister --meshes out/demo/m --size 800x450 --samples 20
uv run python experiments/demo_video/film.py out/demo/banister out/demo/banister.mp4
```

The comparison page needs its data beside it: `ukulele.json` and `.bin` (`export_web.py ukulele DIR --meshes COARSE`), `now.json` (today's pictures: `heroFrames` of each of `THINGS`), three.js 0.180.0's `three.module.min.js` and `three.core.min.js`, the films with their stills, and `NAME-wrap.jpg` and `NAME-fit.jpg` for each subject (`--frames real@2.3,fit@9.6`).

Weights, render times and what is not checked: [docs/web-build.md](../../docs/web-build.md), Log, 2026-12-22.
