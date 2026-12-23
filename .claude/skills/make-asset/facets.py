"""What is seen of a part from one side, in mm: its flat faces, each with its outline, and a shaded picture.

    uv run python .claude/skills/make-asset/facets.py --out DIR [--mesh models/snap-link.stl.gz] [--view top] [--faces 12]

For drawing a part from its model file. x runs right and y down, as in an SVG, from the mesh's own origin (the
snap-fit link's is its pin axis, at its foot). `up` is how far a face is towards the eye, `facing` its normal in
the same axes: right, down, towards the eye. An outline is the whole face's, also where another face covers it.
A curved surface is many narrow faces: raise --faces to list them, or read its radius from the STEP file with
experiments/snap_link_geometry.py. The mesh is the untilted reference link (docs/snap-chain.md)."""
from __future__ import annotations

import argparse
import gzip
import io
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[3]
# Each view's axes in the model's: right, down, towards the eye.
VIEWS = {
    "top": ((1, 0, 0), (0, -1, 0), (0, 0, 1)), "bottom": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "front": ((1, 0, 0), (0, 0, -1), (0, -1, 0)), "back": ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "left": ((0, -1, 0), (0, 0, -1), (-1, 0, 0)), "right": ((0, 1, 0), (0, 0, -1), (1, 0, 0)),
}


def seen(tri, normals, px):
    """The face in front at each pixel, `px` pixels to a mm, -1 for none; and the picture's corner in mm."""
    lo = tri[..., :2].reshape(-1, 2).min(0) - 0.25
    w, h = np.ceil((tri[..., :2].reshape(-1, 2).max(0) + 0.25 - lo) * px).astype(int)
    near, face = np.full((h, w), -np.inf), np.full((h, w), -1)
    for i in np.flatnonzero(normals[:, 2] > 1e-3):
        p = (tri[i, :, :2] - lo) * px
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9:
            continue
        (x0, y0), (x1, y1) = np.floor(p.min(0)).astype(int), np.ceil(p.max(0)).astype(int) + 1
        x, y = np.meshgrid(np.arange(x0, min(x1, w)), np.arange(y0, min(y1, h)))
        a = ((p[1, 1] - p[2, 1]) * (x - p[2, 0]) + (p[2, 0] - p[1, 0]) * (y - p[2, 1])) / d
        b = ((p[2, 1] - p[0, 1]) * (x - p[2, 0]) + (p[0, 0] - p[2, 0]) * (y - p[2, 1])) / d
        z = a * tri[i, 0, 2] + b * tri[i, 1, 2] + (1 - a - b) * tri[i, 2, 2]
        on = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6) & (z > near[y, x])
        near[y[on], x[on]], face[y[on], x[on]] = z[on], i
    return face, lo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, default=ROOT / "models" / "snap-link.stl.gz")
    ap.add_argument("--view", choices=VIEWS, default="top")
    ap.add_argument("--faces", type=int, default=12)
    ap.add_argument("--scale", type=int, default=40, help="the picture's pixels to a mm")
    a = ap.parse_args()

    axes = np.array(VIEWS[a.view], float)
    raw = a.mesh.read_bytes()
    mesh = trimesh.load(io.BytesIO(gzip.decompress(raw) if a.mesh.suffix == ".gz" else raw), file_type=a.mesh.name.split(".")[1], force="mesh")
    tri, normals = mesh.triangles @ axes.T, mesh.face_normals @ axes.T
    face, lo = seen(tri, normals, a.scale)

    # One flat face: the triangles of one plane that touch.
    plane = np.column_stack([np.round(normals, 2), np.round((normals * tri[:, 0]).sum(1), 1)])
    pairs = mesh.face_adjacency[(plane[mesh.face_adjacency[:, 0]] == plane[mesh.face_adjacency[:, 1]]).all(1)]
    part = trimesh.graph.connected_component_labels(pairs, node_count=len(tri))
    count = np.bincount(part[face[face >= 0]], minlength=part.max() + 1)
    print(f"{a.mesh.name} from the {a.view}: {np.ptp(tri[..., 0]):.2f} x {np.ptp(tri[..., 1]):.2f} mm, {np.ptp(tri[..., 2]):.2f} deep; {np.count_nonzero(count)} faces seen")
    for k in np.argsort(-count)[: a.faces]:
        if not count[k]:
            break
        mine = part == k
        n, up = normals[mine][0], tri[mine][..., 2]
        outline = unary_union([Polygon(t).buffer(0.002) for t in tri[mine][..., :2]]).buffer(-0.002).simplify(0.03)
        print(f"\nseen {count[k] / a.scale**2:.2f} mm2, up {up.min():.2f} to {up.max():.2f}, facing {n[0]:.2f} {n[1]:.2f} {n[2]:.2f}")
        for poly in getattr(outline, "geoms", [outline]):
            if poly.area < 0.01:                # a sliver left by the joins
                continue
            for name, ring in [("outline", poly.exterior), *(("hole", r) for r in poly.interiors)]:
                p = np.array(ring.coords)[:-1]
                c, r = (p.min(0) + p.max(0)) / 2, np.ptp(p, axis=0).max() / 2
                circle = len(p) > 12 and np.ptp(np.hypot(*(p - c).T)) < 0.06
                print(f"  {name}: " + (f"circle at {c[0]:.2f} {c[1]:.2f}, radius {r:.3f}" if circle else " ".join(f"{x:.2f},{y:.2f}" for x, y in p)))

    a.out.mkdir(parents=True, exist_ok=True)
    light = np.array([-0.45, -0.5, 0.75]) / np.linalg.norm([-0.45, -0.5, 0.75])         # from the upper left, as the site's drawings
    shade = np.append(60 + 185 * np.clip(normals @ light, 0, 1), 255)
    path = a.out / f"{a.mesh.name.split('.')[0]}-{a.view}.png"
    Image.fromarray(shade[face].astype(np.uint8)).save(path)
    print(f"\n{path} (its corner is at {lo[0]:.2f} {lo[1]:.2f}, {a.scale} px to a mm)")


if __name__ == "__main__":
    main()
