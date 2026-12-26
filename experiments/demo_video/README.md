# The opening's demo: its things, and films of it

The demo on the site's opening (`web/src/opening/`, D43) is one continuous shot of about ten seconds: the chain wraps along a thing at true scale (13 pins, 13 mm pitch); it is lifted off to a bare table; the phone's frame, the shutter, a ring on every pin and the curve; the curve in a sketch and the part extruded from it; the printed part on the thing. The site draws it, from the edges measured here. Its timing is in the site's `motion.ts`; the film's, 9.6 s, in `motion.py`. The same shot can be rendered as a film, which was the study this began as (three looks compared: [docs/web-build-log.md](../../docs/web-build-log.md), 2026-12-22; its comparison page is in git at `3486299`, and the site's live 3D version of it at `b6e0aab`).

- `motion.py`: the timing, the chain laid along an edge, the wrap. `web/src/opening/motion.ts` is the same for the browser. `clearance` and `comes_off` check that the chain, keeping its shape, goes on and comes off without passing through the thing.
- `subjects.py`: the things (edge, model, the part made from the curve) and their camera. Six are modeled; `export_web.py` `ON_THE_SITE` lists the four on the site. A new one needs a key in `web/src/opening/hero.ts` (`THINGS`) and a drawing in `things.ts` (`DRAW`) as well.
- `export_web.py`: writes `web/src/opening/scenes/`. It stops at a thing that the chain can't be put on or lifted off.
- `render.py`: films, in Blender's Cycles, on the CPU. While only the chain moves it renders only the patch round it. `film.py` puts the pictures together (holds, dissolves, the phone's overlay) and encodes them.
- `meshes.py`: the chain's three parts for the films, from the print page's STEP files.

## Run

```bash
uv run python experiments/demo_video/export_web.py                                 # the site's scenes, a second
```

A film needs a Python 3.13 with `pip install bpy shapely` (about 1.1 GB) and the STEP files (`npm run assets` in `web/`), and takes about 20 minutes:

```bash
uv run --no-project --python 3.12 --with cadquery-ocp python experiments/demo_video/meshes.py out/demo/m
python experiments/demo_video/render.py banister out/demo/banister --meshes out/demo/m --size 800x450 --samples 20
uv run python experiments/demo_video/film.py out/demo/banister out/demo/banister.mp4
```
