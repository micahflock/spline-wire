"""The snap-fit link's dimensions, read from its STEP file.

The link is designed by hand in Fusion; data/chain-snap.yaml and the snap
renderer (synthetic.render_snap_photo) take their numbers from it. This
reads the solid and prints what they need: the pitch, the rim, the heights
of the head and the sleeve below the rim, the radius that touches the
target at the pin (the head) and at the sleeve, the joint's range, found
by turning a second link about the pin until the two solids overlap, and
how the links snap together: the turn at which the least of the hook is in
the pin's way.

    uv run --with cadquery-ocp python experiments/snap_link_geometry.py [file.step]
    uv run --with cadquery-ocp python experiments/snap_link_geometry.py [file.step] --mesh models/snap-link.stl.gz

--mesh writes the link as a gzipped STL for splinelink.fixed_chain (the
fixed-chain test plaque), placed with its pin axis on the origin, its sleeve
axis on the -x axis and its foot on z = 0, so nothing else needs OpenCascade.

The default file is models/3DP_Link_Ver_MF.step (2026-11-17),
the reference. Don't point this at 3DP_Link_Ver_MF_deskew.step, the file the
owner prints: its sleeve is tilted 1 degree to correct the print and it holds
three bodies (docs/snap-chain.md).
The link lies with its pin axis and sleeve axis along x, the pin's at the
larger x, both vertical, the part standing on z = its lowest point.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh

STEP = Path(__file__).resolve().parent.parent / "models" / "3DP_Link_Ver_MF.step"


def load(path: Path, sag_mm: float = 0.005, step_rad: float = 0.05) -> trimesh.Trimesh:
    """The STEP solid as a fine triangle mesh (OpenCascade, via cadquery-ocp): its triangles at most `sag_mm` off the
    surface, and turning at most `step_rad` from one to the next on a curved one."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    reader.ReadFile(str(path))
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, sag_mm, False, step_rad, True)
    verts, faces = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            tr, base = loc.Transformation(), len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(tr)
                verts.append((p.X(), p.Y(), p.Z()))
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    a, b = b, a
                faces.append((base + a - 1, base + b - 1, base + c - 1))
        explorer.Next()
    mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    mesh.merge_vertices()
    return mesh


def axes(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """(pin axis, sleeve axis) in plan: the rim's centre, and the centre of
    the circle through the sleeve's outer edge at its foot, on the side away
    from the arm."""
    z0, z1 = mesh.bounds[:, 2]
    rim = _section(mesh, z1 - 0.05)
    pin = np.array(rim.centroid.coords[0])
    foot = _section(mesh, z0 + 0.6)
    pts = np.concatenate([np.array(g.exterior.coords) for g in getattr(foot, "geoms", [foot])])
    far = pts[pts[:, 0] < pts[:, 0].min() + 1.5]              # the outer arc only, away from the arm
    A = np.c_[2 * far, np.ones(len(far))]
    cx, cy, _ = np.linalg.lstsq(A, (far ** 2).sum(1), rcond=None)[0]
    return pin, np.array([cx, cy])


def _section(mesh: trimesh.Trimesh, z: float):
    """The solid's cross-section at height z, as shapely polygons (each
    closed outline flips inside and outside, so holes stay holes)."""
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])[:, :, :2]
    merged = shapely.line_merge(shapely.union_all(shapely.multilinestrings(np.round(segments, 9))))
    region = shapely.Polygon()
    for ring in shapely.get_parts(merged):
        if ring.is_ring:
            region = region.symmetric_difference(shapely.Polygon(ring.coords))
    return region


def radius(mesh: trimesh.Trimesh, axis: np.ndarray, z: float, away_from: np.ndarray | None = None) -> float:
    """The largest distance from the axis to the solid's outline at height z
    (only on the side facing away from `away_from`, to leave out the arm)."""
    sec = _section(mesh, z)
    pts = np.concatenate([np.array(g.exterior.coords) for g in getattr(sec, "geoms", [sec])])
    if away_from is not None:
        d = axis - away_from
        pts = pts[(pts - axis) @ d > 0]
    near = np.linalg.norm(pts - axis, axis=1)
    near = near[near < 6.0]
    return float(near.max()) if len(near) else 0.0


def joint_range(mesh: trimesh.Trimesh, pin: np.ndarray, sleeve: np.ndarray) -> tuple[float, float]:
    """How far the joint turns each way before two links overlap (degrees):
    a second link with its sleeve on this link's pin, turned about it."""
    shift = trimesh.transformations.translation_matrix([*(pin - sleeve), 0.0])

    def overlap(deg: float) -> float:
        turn = trimesh.transformations.rotation_matrix(np.radians(deg), [0, 0, 1], point=[*pin, 0.0])
        other = mesh.copy()
        other.apply_transform(turn @ shift)
        both = trimesh.boolean.intersection([mesh, other], engine="manifold")
        return both.volume if len(both.vertices) else 0.0

    def limit(sign: int) -> float:
        lo = 0.0
        hi = next(d for d in range(10, 181, 10) if overlap(sign * d) > 1e-3)
        lo = hi - 10.0
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if overlap(sign * mid) > 1e-3 else (mid, hi)
        return lo

    return limit(+1), limit(-1)


def overlap(placed: trimesh.Trimesh, turn: float, away: float, off: float = 0.0) -> float:
    """How much of two links is in one place (mm3), one of them (placed) with its pin at the hook of the other. The other
    is turned `turn` degrees about that pin from a straight chain, with joint_range's sign, and its hook is still `away` mm
    from the pin, straight ahead of the pin's own link, or `off` degrees to the side."""
    t, o = np.radians(turn), np.radians(off)
    other = placed.copy()
    other.apply_transform(trimesh.transformations.rotation_matrix(t, [0, 0, 1]))
    pitch = np.linalg.norm(axes(placed)[1])
    other.apply_translation([pitch * np.cos(t) + away * np.cos(o), pitch * np.sin(t) + away * np.sin(o), 0])
    both = trimesh.boolean.intersection([placed, other], engine="manifold")
    return float(both.volume) if len(both.vertices) else 0.0


def in_the_way(placed: trimesh.Trimesh, turn: float, off: float = 0.0) -> float:
    """The most that overlaps while the pin goes in (mm3): what the hook has to spring aside for."""
    return max(overlap(placed, turn, away, off) for away in np.arange(0.5, 11, 0.75))


def place(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """The link with its pin axis on the origin, its sleeve axis on -x and its foot on z = 0."""
    pin, sleeve = axes(mesh)
    d = (sleeve - pin) / np.linalg.norm(sleeve - pin)
    turn = np.arctan2(-d[1], -d[0])                 # bring the sleeve onto -x
    placed = mesh.copy()
    placed.apply_translation([-pin[0], -pin[1], -mesh.bounds[0, 2]])
    placed.apply_transform(trimesh.transformations.rotation_matrix(-turn, [0, 0, 1]))
    return placed


def export_mesh(mesh: trimesh.Trimesh, out: Path) -> None:
    """The link, placed, as a gzipped binary STL."""
    import gzip

    placed = place(mesh)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(placed.export(file_type="stl"), 9, mtime=0))
    print(f"wrote {out}: {len(placed.faces)} faces, {out.stat().st_size // 1024} KB")


def main() -> None:
    args = [a for a in sys.argv[1:]]
    if "--mesh" in args:
        i = args.index("--mesh")
        out = Path(args[i + 1])
        del args[i:i + 2]
        export_mesh(load(Path(args[0]) if args else STEP), out)
        return
    path = Path(args[0]) if args else STEP
    mesh = load(path)
    z0, z1 = mesh.bounds[:, 2]
    pin, sleeve = axes(mesh)
    print(f"{path.name}: {mesh.volume:.0f} mm3, plan {np.ptp(mesh.bounds[:, 0]):.2f} x {np.ptp(mesh.bounds[:, 1]):.2f} mm, "
          f"height {z1 - z0:.2f} mm")
    print(f"pitch (pin axis to sleeve axis): {np.linalg.norm(pin - sleeve):.3f} mm")

    # The rim: the top 0.4 mm, a ring about the pin.
    top = _section(mesh, z1 - 0.05)
    outer = 2 * float(np.max(np.linalg.norm(np.array(top.exterior.coords) - pin, axis=1)))
    inner = 2 * float(np.min([np.linalg.norm(np.array(i.coords) - pin, axis=1).min() for i in top.interiors]))
    zs = np.round(np.arange(z0 + 0.01, z1, 0.01), 3)
    solid_top = next(z for z in zs[::-1] if _section(mesh, z).area > 1.5 * top.area)
    print(f"rim: {outer:.3f} mm outside, {inner:.3f} inside ({inner / outer:.3f}), band {(outer - inner) / 2:.3f} mm, "
          f"{z1 - solid_top:.2f} mm tall")

    # Radii about each axis, by depth below the rim's top (every 0.05 mm, printed every 0.5).
    print("depth below the rim top: head radius (about the pin), sleeve radius (about the sleeve, away from the arm)")
    rows = []
    for depth in np.arange(z1 - solid_top + 0.01, z1 - z0, 0.05):
        z = z1 - depth
        rows.append((depth, radius(mesh, pin, z, away_from=sleeve), radius(mesh, sleeve, z, away_from=pin)))
    for depth, h, s in rows[::10]:
        print(f"  {depth:5.2f}  {h:5.3f}  {s:5.3f}")
    sleeve_top = min(d for d, _, s in rows if s > 0)
    print(f"widest: head {max(h for _, h, _ in rows):.3f} mm (at the rim), sleeve {max(s for _, _, s in rows):.3f} mm; "
          f"sleeve top {sleeve_top:.2f} mm below the rim top, the part's foot {z1 - z0:.2f} mm")

    plus, minus = joint_range(mesh, pin, sleeve)
    print(f"joint range: +{plus:.1f} / -{minus:.1f} degrees before the links overlap")

    placed = place(load(path, 0.03, 0.2))           # coarser: the overlaps are of mm3
    way = {turn: in_the_way(placed, turn) for turn in (0, -90, -105, -120, -130, -135, -140, -150)}
    best = min(way, key=way.__getitem__)
    print("snapping on, the most of the hook in the pin's way, by the turn from straight: "
          + ", ".join(f"{t}: {v:.0f} mm3" for t, v in way.items()))
    print(f"easiest at {best}, straight along the pin's own link; 10 degrees off that line: "
          f"{in_the_way(placed, best, -10):.0f} and {in_the_way(placed, best, 10):.0f} mm3")


if __name__ == "__main__":
    main()
