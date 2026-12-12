"""Clean video frames of the snap-fit chain, for live.ts's light levels.

The owner (2026-12-09): the camera view degrades badly at light levels that
do not look dim to the eye. A phone in a dim room keeps its picture's brightness
by gain (ISO ~1000 at 1/30 s in the 2026-12-06 clip), so what reaches the
detector is noise, and a hand's movement during the long exposure is blur;
past the longest exposure and the highest gain the picture darkens too.

This writes each table and span once, without noise (float32, gray levels):
live.ts applies a light level to it (darkening, motion blur, signal-dependent
noise with a little spatial correlation, as a phone's denoised video has),
with a fresh draw for every video frame. Built like make_texture_frames.py:
the chain drawn on a black and a white table, alpha the difference, the frame
chain + alpha * table.

    uv run python experiments/low_light/make_frames.py out/low_light
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_view"))
from make_texture_frames import table_gray  # noqa: E402  (W, H there: 1440x1920)

from splinelink.camera import focal_px_from_35mm, look_at_plane
from splinelink.chain import default_chain_path, load_chain_spec
from splinelink.synthetic import render_snap_photo, s_curve_pins

W, H = 1440, 1920
SPANS = (0.40, 0.25)
# name -> scene background, or a flat table of that gray. "dark": the 2026-12-06 clip's dark sofa.
TABLES: dict[str, str | int] = {"paper": "paper", "grey": "grey", "wood": "wood", "mid": 120, "dark": 50}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    spec = load_chain_spec(default_chain_path())
    pins = s_curve_pins(spec)
    extent = float(np.linalg.norm(pins[:, None] - pins[None], axis=2).max()) + 2 * spec.half_width_mm
    focal = focal_px_from_35mm(24.0, (W, H))
    meta = {"chain": asdict(spec), "focal_px": focal, "size": [W, H], "frames": []}
    for span in SPANS:
        distance = focal * extent / (span * min(W, H))
        cam = look_at_plane(focal, (W, H), distance, tilt_deg=12.0, tilt_direction_deg=30.0, roll_deg=70.0,
                            target_mm=tuple(pins.mean(axis=0)))
        black = render_snap_photo(pins, spec, cam, table_gray=0, noise_gray=0.0).astype(np.float32)
        white = render_snap_photo(pins, spec, cam, table_gray=255, noise_gray=0.0).astype(np.float32)
        alpha = (white - black) / 255.0
        for k, (name, kind) in enumerate(TABLES.items()):
            table = np.full((H, W), float(kind), np.float32) if isinstance(kind, int) else table_gray(kind, cam, seed=11 + k)
            clean = (black + alpha * table).astype(np.float32)
            file = f"{name}-s{span}.f32"
            clean.tofile(out / file)
            meta["frames"].append({"table": name, "span": span, "file": file,
                                   "pins": np.asarray(cam.project(pins)).tolist(),
                                   "rim_px": spec.fiducial_mm * focal / distance})
            print(f"span {span} {name}: table gray {table.mean():.0f}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
