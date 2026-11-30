"""Is the ~1% ellipticity of the cylinder photos the focal length, or noise?

The first wrap-lift-lay-flat run (docs/real-world-tests.md, phase 3: the
snap-fit chain round a 60.4 mm cylinder, iPhone, pitch 12.94, half width 4.44)
fitted an ellipse to each photo's 13 contact points and found the axes
0.14-0.52 mm apart (median ~0.4). Two explanations:

- the EXIF focal length, ~5% short on this phone (phase 1), stretches a
  tilted photo along its tilt;
- a conic through 13 points over 258 degrees is noisy, and the points carry
  ~0.1-0.2 mm of noise each (the untouched chain's photos differ by
  0.21-0.31 mm rms after a rigid fit).

This puts the cylinder's chain on a plane, photographs it with a camera whose
true focal length is 25.2 mm (35 mm equivalent) at 0-30 degrees of tilt,
measures it with 24 mm (the EXIF) and with 25.2 mm, with and without noise on
the pins, and fits an ellipse to the contact points the way the phase 3
table does (all 13 points). No rendering: the pins are projected exactly, so
what is measured is the geometry and the noise, not detection.

Run:  uv run python experiments/ellipticity.py [--trials 400] [--json out.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from splinewire.camera import focal_px_from_35mm, look_at_plane  # noqa: E402
from splinewire.chain import chain_presets, load_chain_spec  # noqa: E402
from splinewire.contact import contact_points  # noqa: E402
from splinewire.rectify import rectify_chain  # noqa: E402
from splinewire.scoring import fit_circle  # noqa: E402
from splinewire.synthetic import circle_wrap_pins  # noqa: E402

SIZE = (4032, 3024)
RADIUS_MM = 30.2               # the cylinder, 60.4 mm across
PITCH_MM, HALF_WIDTH_MM = 12.94, 4.44   # the owner's chain card
TRUE_FOCAL_35MM = 25.2         # phase 1: the EXIF's 24 mm is ~5% short
EXIF_FOCAL_35MM = 24.0
DISTANCE_MM = 250.0
TILTS = (0.0, 10.0, 20.0, 30.0)
NOISES_MM = (0.0, 0.05, 0.10, 0.15)   # per coordinate, on each pin, in the plane

# The phase 3 table, axes in mm (major, minor).
OBSERVED = {"wrap 1": (30.58, 30.12), "wrap 2": (30.05, 29.76), "wrap 3": (30.62, 30.19),
            "photo 1": (30.51, 29.99), "photo 2": (30.34, 30.00), "photo 3": (30.41, 30.20)}


def fit_ellipse(pts: np.ndarray) -> tuple[float, float, float]:
    """Semi-axes (major, minor) and the major axis's direction (degrees, 0-180),
    by least squares on the Sampson distance, started from the fitted circle."""
    c, r = fit_circle(pts)

    def res(p):
        cx, cy, a, b, th = p
        ct, st = math.cos(th), math.sin(th)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u, v = ct * dx + st * dy, -st * dx + ct * dy
        f = (u / a) ** 2 + (v / b) ** 2 - 1
        g = 2 * np.hypot(u / a ** 2, v / b ** 2)
        return f / g

    best = None
    for th0 in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
        s = least_squares(res, [c[0], c[1], r * 1.01, r * 0.99, th0])
        if best is None or s.cost < best.cost:
            best = s
    _, _, a, b, th = best.x
    a, b = abs(a), abs(b)
    if b > a:
        a, b, th = b, a, th + math.pi / 2
    return a, b, math.degrees(th) % 180.0


def measure(pins_true: np.ndarray, spec, tilt: float, direction: float, focal_35mm: float,
            noise_mm: float, rng: np.random.Generator) -> dict:
    pins = pins_true + rng.normal(0.0, noise_mm, pins_true.shape) if noise_mm else pins_true
    cam = look_at_plane(focal_px_from_35mm(TRUE_FOCAL_35MM, SIZE), SIZE, DISTANCE_MM, tilt_deg=tilt,
                        tilt_direction_deg=direction, roll_deg=0.0, target_mm=tuple(pins.mean(axis=0)))
    px = cam.project(pins)
    links = [(i, i + 1) for i in range(len(px) - 1)]
    rect = rectify_chain(px, links, spec.pitch_mm, SIZE, focal_px_from_35mm(focal_35mm, SIZE))
    # The object is on the side the chain bends towards (convex wrap).
    pts = rect.pins_mm
    (ax, ay), (bx, by) = pts[1] - pts[0], pts[2] - pts[1]
    cross = ax * by - ay * bx
    contacts = contact_points(pts, spec.half_width_mm, int(np.sign(cross)) or 1, round_contact=True)
    _, r = fit_circle(contacts)
    a, b, th = fit_ellipse(contacts)
    # The tilt direction as the photo sees it: rectified axes follow the image,
    # and with roll 0 plane +x is image +x, so the lean's direction is `direction`.
    off = (th - direction) % 180.0
    return {"radius": r, "major": a, "minor": b, "diff": a - b,
            "major_vs_tilt_deg": min(off, 180.0 - off)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=400, help="noisy trials per case")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    base = load_chain_spec(chain_presets()["snap"])
    spec = dataclasses.replace(base, pitch_mm=PITCH_MM, half_width_mm=HALF_WIDTH_MM)
    pins = circle_wrap_pins(spec, RADIUS_MM)
    rng = np.random.default_rng(1)
    out: dict = {"observed": {k: {"major": a, "minor": b, "diff": round(a - b, 3)} for k, (a, b) in OBSERVED.items()}}

    print(f"Snap-fit chain round a {2 * RADIUS_MM} mm cylinder, {len(pins)} pins, pitch {PITCH_MM}, "
          f"half width {HALF_WIDTH_MM}; true focal {TRUE_FOCAL_35MM} mm, {DISTANCE_MM:.0f} mm away.")
    obs = sorted(a - b for a, b in OBSERVED.values())
    print(f"Observed (phase 3): axes differ by {', '.join(f'{d:.2f}' for d in obs)} mm "
          f"(median {np.median(obs):.2f}).\n")

    print("1. No noise: what the focal length alone does (worst over 12 tilt directions)")
    print(f"{'tilt':>5}  {'focal':>6}  {'radius err':>11}  {'axes differ':>11}  {'major vs lean':>13}")
    exact = []
    for tilt in TILTS:
        for f in (TRUE_FOCAL_35MM, EXIF_FOCAL_35MM):
            rs = [measure(pins, spec, tilt, d, f, 0.0, rng) for d in np.arange(0.0, 180.0, 15.0)]
            worst = max(rs, key=lambda m: m["diff"])
            row = {"tilt": tilt, "focal_35mm": f,
                   "radius_err_mm": [round(min(m["radius"] for m in rs) - RADIUS_MM, 4),
                                     round(max(m["radius"] for m in rs) - RADIUS_MM, 4)],
                   "diff_mm_max": round(worst["diff"], 4),
                   "major_vs_tilt_deg": round(worst["major_vs_tilt_deg"], 1)}
            exact.append(row)
            print(f"{tilt:>4.0f}°  {f:>5.1f}  {row['radius_err_mm'][0]:+.3f}..{row['radius_err_mm'][1]:+.3f}"
                  f"  {row['diff_mm_max']:>10.3f}  {row['major_vs_tilt_deg']:>12.0f}°")
    out["exact"] = exact

    print(f"\n2. With noise on the pins ({args.trials} trials each, random tilt direction): "
          "axes differ by, median / 90th percentile, mm")
    print(f"{'noise':>6}  {'tilt':>5}  {'focal':>6}  {'median':>7}  {'p90':>6}  {'P(>=0.3)':>8}  radius sd")
    noisy = []
    for noise in NOISES_MM[1:]:
        for tilt in (0.0, 20.0):
            for f in (TRUE_FOCAL_35MM, EXIF_FOCAL_35MM):
                if tilt == 0.0 and f != TRUE_FOCAL_35MM:
                    continue
                ms = [measure(pins, spec, tilt, rng.uniform(0, 180), f, noise, rng) for _ in range(args.trials)]
                d = np.array([m["diff"] for m in ms])
                r = np.array([m["radius"] for m in ms])
                row = {"noise_mm": noise, "tilt": tilt, "focal_35mm": f,
                       "diff_median": round(float(np.median(d)), 3), "diff_p90": round(float(np.percentile(d, 90)), 3),
                       "p_ge_0_3": round(float(np.mean(d >= 0.3)), 3), "radius_sd": round(float(r.std()), 3),
                       "pin_point_rms_mm": round(noise * math.sqrt(2), 3)}
                noisy.append(row)
                print(f"{noise:>5.2f}  {tilt:>4.0f}°  {f:>5.1f}  {row['diff_median']:>7.3f}  {row['diff_p90']:>6.3f}"
                      f"  {row['p_ge_0_3']:>8.2f}  {row['radius_sd']:.3f}")
    out["noisy"] = noisy

    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
