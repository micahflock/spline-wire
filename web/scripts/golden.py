"""Golden files for the TypeScript pipeline (web/src/pipeline/): Python's
detections and measurements on the cv_benchmark scenes (the snap-fit chain,
data/chain-snap.yaml: thin rims, round contact), on 24 plain renders of the
same chain and 17 of its detections alone (seen_scenes), and on 24
realistic photos of the O-ring dot chain (data/chain.yaml), whose detector
the port has too, so the port is checked against the reference
implementation (docs/web-build.md, D3).

For every scene: the image size, the true focal length, every fiducial
detect_fiducials found, and what pipeline.measure made of them in a few
variants (focal known or estimated, the side by name or by a photo point,
edge or round contact, the dot chain's sharpest bend 125 or 80 degrees), or the
message of the ValueError it raised. Also order_chain without sizes on
the same centres.

    uv run python web/scripts/golden.py            # all 226 scenes (renders cached by cv_benchmark)
    uv run python web/scripts/golden.py --quick    # 56 scenes

The plain and the dot chain's photos are rendered once, into out/golden-snap/
and out/golden-dot/.

Writes web/src/pipeline/golden/scenes.json.gz. Floats are written with
repr, so they reach JavaScript unchanged.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import cv_benchmark as bench  # noqa: E402
from fiducial_study import SHAPES as DOT_SHAPES  # noqa: E402

from splinelink.camera import focal_px_from_35mm, look_at_plane  # noqa: E402
from splinelink.chain import chain_presets, load_chain_spec, pins_from_turns  # noqa: E402
from splinelink.detect import detect_fiducials  # noqa: E402
from splinelink.live import analyse  # noqa: E402
from splinelink.order import order_chain  # noqa: E402
from splinelink.pipeline import measure  # noqa: E402
from splinelink.scene import PRESETS  # noqa: E402
from splinelink.synthetic import circle_wrap_pins, render_snap_photo, s_curve_pins, seen_fiducials  # noqa: E402

OUT = REPO / "web" / "src" / "pipeline" / "golden" / "scenes.json.gz"
SNAP_DIR = REPO / "out" / "golden-snap"
SNAP_SIZE = (2000, 1500)
DOT_DIR = REPO / "out" / "golden-dot"
DOT_SPEC = load_chain_spec(chain_presets()["oring"])
# The dot chain's photos: (scene.py's preset, view, pose).
DOT_SCENES = [
    ("ideal", 1, "cove"), ("daylight", 1, "s-curve"), ("very-far", 0, "wave"), ("close", 1, "wave"), ("steep", 2, "wave"),
    ("misfocus", 0, "tight"), ("shake", 0, "pipe"), ("dim", 1, "pipe"), ("shadow", 2, "pipe"), ("shadow-band", 0, "s-curve"),
    ("glare", 1, "s-curve"), ("glare-matte", 2, "s-curve"), ("black-table", 1, "wave"), ("wood", 0, "tight"),
    ("cutting-mat", 1, "tight"), ("fabric", 0, "cove"), ("terrazzo", 0, "s-curve"), ("text", 1, "s-curve"),
    ("clutter", 1, "tight"), ("lens", 2, "tight"), ("jpeg", 0, "cove"), ("paper-print", 0, "tight"),
    ("bare-chain", 2, "s-curve"), ("worst", 1, "pipe"),
]


def variants(spec, focal: float, size: tuple[int, int]) -> list[dict]:
    w, h = size
    middle = [w / 2.0, h / 2.0]
    if spec.fiducial == "dot":
        last = dict(name="bend80-point-round", spec=replace(spec, max_bend_deg=80.0, contact="round"))
    else:
        last = dict(name="edge-point", spec=replace(spec, contact="edge"))
    return [
        dict(name="focal-inside", spec=spec, focal=focal, side="inside"),
        dict(name="estimated-outside", spec=spec, focal=None, side="outside"),
        dict(**last, focal=focal, side=middle),
    ]


def one(args: tuple[str, Path]) -> dict:
    """A photo bench.render_one drew: a cv_benchmark scene, or one of the dot chain's."""
    sid, folder = args
    spec = DOT_SPEC if folder == DOT_DIR else bench.SPEC
    meta = json.loads((folder / f"{sid}.json").read_text(encoding="utf-8"))
    img = cv2.imread(str(folder / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    return record(sid, img, spec, meta["focal_px"], variants(spec, meta["focal_px"], img.shape[::-1]))


def dot_scenes() -> list[tuple]:
    """bench.render_one's arguments for the dot chain's photos."""
    out = []
    for name, view, pose in DOT_SCENES:
        env = PRESETS[name]
        env = replace(env, tilt_direction_deg=env.tilt_direction_deg + 97 * view, roll_deg=env.roll_deg + 61 * view)
        out.append((f"dot-{name}-{view}", env, pose, view))
    return out


def snap_scenes() -> list[tuple]:
    """(id, shape, table gray, tilt, tilt direction, roll) for the snap-fit chain."""
    shapes = ["s-curve", "pipe", "cove", "wave"]
    out = []
    for k in range(24):
        out.append((f"snap-{k:02d}", shapes[k % 4], (250, 120, 40)[k % 3], (0.0, 20.0, 35.0, 40.0)[(k // 3) % 4],
                    37.0 * k, (-15.0, 10.0, 30.0)[(k // 2) % 3]))
    return out


def snap_one(scene: tuple) -> dict:
    """A rendered snap-fit chain photo (rendered once, cached in out/golden-snap/)."""
    sid, shape, table, tilt, direction, roll = scene
    spec = load_chain_spec(chain_presets()["snap"])
    focal = focal_px_from_35mm(26, SNAP_SIZE)
    path = SNAP_DIR / f"{sid}.png"
    if not path.exists():
        pins = {"s-curve": s_curve_pins(spec), "pipe": circle_wrap_pins(spec, 40.0),
                "cove": circle_wrap_pins(spec, 60.0, concave=True),
                "wave": pins_from_turns(spec.pitch_mm, np.radians(25.0 * np.sin(0.9 * np.arange(spec.n_pins - 2))))}[shape]
        cam = look_at_plane(focal, SNAP_SIZE, 300.0, tilt_deg=tilt, tilt_direction_deg=direction, roll_deg=roll,
                            target_mm=tuple(pins.mean(axis=0)))
        img = render_snap_photo(pins, spec, cam, rng=np.random.default_rng(int(sid[-2:])), table_gray=table)
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        (SNAP_DIR / f"{sid}.json").write_text(json.dumps({"focal_px": focal, "pins_mm": pins.tolist(),
                                                           "spec": asdict(spec)}), encoding="utf-8")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return record(sid, img, spec, focal, variants(spec, focal, SNAP_SIZE))


def seen_scenes() -> list[dict]:
    """Photos of the snap-fit chain with no photo rendered (synthetic.seen_fiducials),
    for what the renders above don't reach: gentle bends whose links fit two
    planes, some that even the rims' outlines can't settle (a warning), deep
    rims, which look narrower than their tilt makes them, and chains that
    nearly close round a 50 mm pipe."""
    def scene(sid, pins, seed, tilt, scatter, distance=320.0, relief=0.0):
        return dict(sid=sid, pins=pins, seed=seed, tilt=tilt, scatter=scatter, distance=distance, relief=relief)

    spec = load_chain_spec(chain_presets()["snap"])
    out = [scene(f"arc-r{r}-{tilt}-{seed}", circle_wrap_pins(spec, r), seed, tilt, scatter)
           for r, tilt, scatter, seed in ((100, 5, 0.05, 2), (100, 5, 0.05, 46), (150, 5, 0.05, 10), (200, 5, 0.05, 46),
                                          (100, 5, 0.1, 58), (60, 35, 0.05, 26), (60, 40, 0.1, 1))]
    out += [scene(f"unsure-{n}-{seed}", pins_from_turns(spec.pitch_mm, np.radians(np.full(n - 2, bend))), seed, 39, 0.1, 300.0)
            for n, bend, seed in ((9, 3.0, 91), (9, 3.0, 323), (7, 2.0, 2))]
    out += [scene(f"deep-{r}-{seed}", circle_wrap_pins(spec, r), seed, 33, scatter, relief=0.35)
            for r, scatter, seed in ((100, 0.0, 1), (100, 0.0, 26), (120, 0.02, 16))]
    out += [scene(f"pipe-50-{seed}", circle_wrap_pins(spec, 25.0), seed, 20, 0.05, 230.0) for seed in (41, 43, 93, 94)]
    return out


def seen_one(scene: dict) -> dict:
    size, focal, pins = (4032, 3024), focal_px_from_35mm(24, (4032, 3024)), scene["pins"]
    spec = replace(load_chain_spec(chain_presets()["snap"]), n_pins=len(pins))
    rng = np.random.default_rng(scene["seed"])
    cam = look_at_plane(focal, size, scene["distance"], tilt_deg=scene["tilt"], tilt_direction_deg=rng.uniform(0, 360),
                        roll_deg=rng.uniform(-180, 180), target_mm=tuple((pins.max(axis=0) + pins.min(axis=0)) / 2))
    fids = seen_fiducials(pins + rng.normal(0, scene["scatter"], pins.shape), spec, cam, scene["relief"])
    return record(scene["sid"], np.zeros(size[::-1], np.uint8), spec, focal, [
        dict(name="focal-inside", spec=spec, focal=focal, side="inside"),
        dict(name="estimated-outside", spec=spec, focal=None, side="outside"),
    ], fids)


def record(sid: str, img: np.ndarray, spec, focal: float, runs: list[dict], fids=None) -> dict:
    h, w = img.shape[:2]
    fids = fids or detect_fiducials(img, spec)
    rec = {
        "id": sid, "size": [w, h], "focal_px": focal,
        "fiducials": [[*f.center_px, *f.outer_axes_px, f.contrast, f.polarity, f.surround, f.angle_deg] for f in fids],
        "runs": [],
    }
    # The overlay's analysis (live.analyse) on the same blobs, as a 640 px work frame sees them.
    k = 640.0 / max(w, h)
    pts = [[f.center_px[0] * k, f.center_px[1] * k] for f in fids]
    dia = [f.outer_axes_px[0] * k for f in fids]
    small = (int(round(w * k)), int(round(h * k)))
    rec["live"] = [{"points": pts, "diameters": dia, "size": list(small), "focal_px": fpx, "chain": asdict(spec),
                    "result": analyse(pts, dia, small, spec, fpx)} for fpx in (focal * k, None)]
    if len(fids) >= 3:
        o = order_chain(np.array([f.center_px for f in fids]), max_turn_deg=80.0)
        rec["plain_order"] = {"indices": [int(i) for i in o.indices], "links": [list(map(int, ln)) for ln in o.links],
                              "gaps": [int(g) for g in o.gaps]}
    for v in runs:
        side = v["side"] if isinstance(v["side"], str) else tuple(v["side"])
        run = {"name": v["name"], "spec": asdict(v["spec"]), "focal_px": v["focal"], "side": v["side"]}
        try:
            m = measure(img, v["spec"], v["focal"], side=side, detected=fids)
        except ValueError as err:
            run["error"] = getattr(err, "problem", None) or str(err)
        else:
            r = m.rectification
            run["result"] = {
                "indices": [int(i) for i in m.order.indices],
                "links": [list(map(int, ln)) for ln in m.order.links],
                "gaps": [int(g) for g in m.order.gaps],
                "rejected": [int(i) for i in m.order.rejected],
                "pins_mm": r.pins_mm.tolist(), "focal_px": r.focal_px, "tilt_deg": r.tilt_deg,
                "residual_rms_mm": r.residual_rms_mm, "residual_max_mm": r.residual_max_mm,
                "shape_misfit": r.shape_misfit,
                "depth_mm": r.depth_mm.tolist(),
                "object_side": m.object_side, "object_sign": m.object_sign,
                "contacts_mm": m.contacts_mm.tolist(),
                "warnings": [w.to_json() for w in m.warnings], "notes": [n.to_json() for n in m.notes],
            }
        rec["runs"].append(run)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="56 scenes, for a quick look")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    scenes, dots = bench.scene_list(80, 3), dot_scenes()
    if args.quick:
        scenes, dots = scenes[::6][:27], dots[::4]
    bench.render_suite(scenes, bench.OUT, args.workers)
    bench.render_suite(dots, DOT_DIR, args.workers, DOT_SPEC, DOT_SHAPES)
    with ProcessPoolExecutor(args.workers) as ex:
        recs = list(ex.map(one, [(sid, bench.OUT) for sid, *_ in scenes] + [(sid, DOT_DIR) for sid, *_ in dots]))
        recs += list(ex.map(snap_one, snap_scenes()[::4] if args.quick else snap_scenes()))
        recs += list(ex.map(seen_one, seen_scenes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"chain": asdict(bench.SPEC), "scenes": recs}, separators=(",", ":"))
    with gzip.GzipFile(args.out, "wb", mtime=0) as f:
        f.write(data.encode("utf-8"))
    n_runs = sum(len(r["runs"]) for r in recs)
    n_err = sum("error" in run for r in recs for run in r["runs"])
    print(f"{len(recs)} scenes, {n_runs} runs ({n_err} ValueErrors), "
          f"{sum(len(r['fiducials']) for r in recs)} fiducials -> {args.out} ({args.out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
