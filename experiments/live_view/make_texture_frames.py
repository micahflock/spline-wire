"""Video frames of the snap-fit chain on textured tables, for texture.ts.

The 2026-12-05 Android reading (docs/web-build.md Log): on a grained wooden
table the live detector took 329-585 ms a frame. These frames put the chain
(synthetic.render_snap_photo, the S-curve pose, 13 pins) on scene.py's tables
(wood, cutting mat, fabric, graph paper, terrazzo, plain grey and paper) and on
a flat table (the "mat" the detector was tuned on), at the Android phone's
video size (1440x1920) and two spans (0.40 and 0.25 of the short side: the
coach's ~25 and ~45 cm), each with sensor noise of a few levels.

render_snap_photo draws a flat table. It is linear in the table's gray, so
the chain is drawn twice without noise, on a black and on a white table: the
difference is how much of the table each pixel sees (alpha), and the frame is
chain + alpha * texture + noise. The texture is scene._background's albedo at
the rim plane's coordinates (the table lies 13 mm lower; the shift does not
matter here), made gray as sRGB would (albedo ** (1 / 2.2)).

    uv run python experiments/live_view/make_texture_frames.py out/live_view/texture
    uv run python experiments/live_view/make_texture_frames.py out/live_view/texture-still --still

--still: 12 MP stills (3024x4032) instead, on the flat table and the two wood
tables, noise σ 3, for the still's detector (texture_still.ts).
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from splinewire import scene
from splinewire.camera import apply_homography, focal_px_from_35mm, look_at_plane
from splinewire.chain import default_chain_path, load_chain_spec
from splinewire.synthetic import render_snap_photo, s_curve_pins

STILL = "--still" in sys.argv
W, H = (3024, 4032) if STILL else (1440, 1920)
SPANS = (0.40, 0.25)
NOISE = (3.0,) if STILL else (1.0, 3.0, 6.0)
# name -> scene background (None: a flat table of that gray)
TABLES: dict[str, str | int] = {
    "flat": 205, "paper": "paper", "grey": "grey", "wood": "wood", "wood2": "wood",
    "cutting-mat": "cutting-mat", "fabric": "fabric", "graph": "graph", "terrazzo": "terrazzo",
}
TABLES_ALL = list(TABLES)
if STILL:
    TABLES = {k: TABLES[k] for k in ("flat", "wood", "wood2")}


def table_gray(kind: str, cam, seed: int) -> np.ndarray:
    """The table's gray at every pixel, as seen by cam."""
    Hinv = np.linalg.inv(cam.plane_homography)
    xs, ys = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    XY = apply_homography(Hinv, np.c_[xs.ravel(), ys.ravel()])
    X = XY[:, 0].reshape(H, W).astype(np.float32)
    Y = XY[:, 1].reshape(H, W).astype(np.float32)
    footprint = np.float32(1.0 / (cam.K[0, 0] / np.linalg.norm(cam.t)))   # mm per pixel, about
    albedo, _ = scene._background(kind, X, Y, footprint, np.random.default_rng(seed), 0.0)
    return 255.0 * np.clip(albedo, 0, 1) ** (1 / 2.2)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    spec = load_chain_spec(default_chain_path())
    pins = s_curve_pins(spec)
    extent = float(np.linalg.norm(pins[:, None] - pins[None], axis=2).max()) + 2 * spec.half_width_mm
    focal = focal_px_from_35mm(24.0, (W, H))
    meta = {"chain": asdict(spec), "focal_px": focal, "size": [W, H], "frames": [], "pins": {}, "rim_px": {}}
    for span in SPANS:
        distance = focal * extent / (span * min(W, H))
        cam = look_at_plane(focal, (W, H), distance, tilt_deg=12.0, tilt_direction_deg=30.0, roll_deg=70.0,
                            target_mm=tuple(pins.mean(axis=0)))
        black = render_snap_photo(pins, spec, cam, table_gray=0, noise_gray=0.0).astype(np.float64)
        white = render_snap_photo(pins, spec, cam, table_gray=255, noise_gray=0.0).astype(np.float64)
        alpha = (white - black) / 255.0
        meta["pins"][str(span)] = np.asarray(cam.project(pins)).tolist()
        meta["rim_px"][str(span)] = spec.fiducial_mm * focal / distance
        for name, kind in TABLES.items():
            k = list(TABLES_ALL).index(name)
            table = np.full((H, W), float(kind)) if isinstance(kind, int) else table_gray(kind, cam, seed=11 + k)
            clean = black + alpha * table
            for sigma in NOISE:
                rng = np.random.default_rng(int(100 * span) + k * 10 + int(sigma))
                img = np.clip(np.round(clean + rng.normal(0.0, sigma, clean.shape)), 0, 255).astype(np.uint8)
                file = f"{name}-s{span}-n{sigma:g}.gray"
                img.tofile(out / file)
                meta["frames"].append({"table": name, "span": span, "noise": sigma, "file": file})
            print(f"span {span} {name}: table gray {table.mean():.0f} ± {table.std():.1f}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
